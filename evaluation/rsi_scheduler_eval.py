"""Compare operator schedules with common frozen signals and equal trial budgets."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FAMILIES = ("trust", "boundary", "conflict", "context")
SEEDS = (31, 71, 107, 131, 163, 191, 223, 251, 277, 311, 347, 373, 401, 419, 457, 499)
ROUNDS = 8
SIZES = (0.25, 0.5, 1.0, 1.5)
FAULT_COST = 0.001
MODES = ("frozen", "fixed", "credit", "context", "adaptive")


def dump(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(folder, part):
    with np.load(folder / f"{part}.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    if not all(len(v) == len(arrays["labels"]) for v in arrays.values()):
        raise ValueError(f"Misaligned arrays in {part}")
    if not np.isfinite(arrays["anchor"]).all() or not np.isfinite(arrays["corrections"]).all():
        raise ValueError(f"Non-finite scores in {part}")
    return arrays


def scale_fit(x):
    return x.mean(axis=0), np.maximum(x.std(axis=0), 0.1)


def scaled(x, center, spread):
    return np.clip((x - center) / spread, -6.0, 6.0)


def unit_weights(groups, y):
    """Give each class equal mass and each family equal mass within each class."""
    out = np.zeros(len(y))
    classes = np.unique(y)
    for label in classes:
        ids = np.flatnonzero(y == label)
        _, g, counts = np.unique(groups[ids], return_inverse=True, return_counts=True)
        out[ids] = 1 / (counts[g] * len(counts) * len(classes))
    return out


def weights(data, ids):
    return unit_weights(data["groups"][ids], data["labels"][ids])


def logloss(z, y):
    return np.logaddexp(0.0, z) - y * z


def initial(fit):
    location, span = scale_fit(fit["anchor"])
    a = scaled(fit["anchor"], location, span)
    y = fit["labels"]
    sample_weights = unit_weights(fit["groups"], y) * len(y)
    head = LogisticRegression(C=0.35, max_iter=300).fit(a, y, sample_weight=sample_weights)
    mean, std = scale_fit(fit["corrections"])
    # Keep the intercept correction active after standardization.
    intercept_id = 3
    mean[intercept_id], std[intercept_id] = 0.0, 1.0
    return {"center": location.tolist(), "spread": span.tolist(), "anchor": head.coef_[0].tolist(),
            "intercept": float(head.intercept_[0]), "correction_center": mean.tolist(), "correction_spread": std.tolist()}


def prepare(data, frozen):
    base = scaled(data["anchor"], frozen["center"], frozen["spread"]) @ frozen["anchor"] + frozen["intercept"]
    x = scaled(data["corrections"], frozen["correction_center"], frozen["correction_spread"])
    if frozen["variant"] == "transfer":
        # Outside the uncertain region, preserve the frozen model's judgment.
        confidence = expit(base / 2)
        x *= (4 * confidence * (1 - confidence))[:, None]
    return {**data, "base": base, "x": x}


def rounds(data, seed):
    clusters = defaultdict(list)
    for index, key in enumerate(data["groups"]):
        clusters[key].append(index)
    buckets = defaultdict(list)
    for key, indices in clusters.items():
        labels = data["labels"][indices]
        buckets[(int(labels.min()), int(labels.max()))].append(key)
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(2 * ROUNDS)]
    for j, keys in enumerate(buckets.values()):
        keys.sort()
        keys = rng.permutation(keys)
        for i, key in enumerate(keys):
            bins[(i + j) % len(bins)].extend(clusters[key])
    if any(len(b) == 0 for b in bins):
        raise ValueError("Too few groups for the frozen number of rounds")
    return [(np.asarray(a), np.asarray(b)) for a, b in zip(bins[::2], bins[1::2])]


def moments(data, ids, coefficient):
    x, y = data["x"][ids], data["labels"][ids]
    z = data["base"][ids] + x @ coefficient
    probability = expit(z)
    w = weights(data, ids)
    gradient = ((y - probability) * w) @ x
    curvature = ((probability * (1 - probability)) * w) @ (x ** 2)
    return gradient, curvature


def loss(data, ids, coefficient):
    value = data["base"][ids] + data["x"][ids] @ coefficient
    return float(weights(data, ids) @ logloss(value, data["labels"][ids]))


def schedule(data, stream, mode, variant, order=tuple(range(4))):
    beta = np.zeros(data["x"].shape[1])
    if mode == "frozen":
        return beta.tolist(), []
    selected_count = np.zeros(4)
    rewards, ratios, residuals = np.zeros(4), np.zeros(4), np.zeros(4)
    review, gates, history = [], [], []
    for i, (recent, gate) in enumerate(stream):
        review.extend(recent.tolist())
        cumulative = np.array(review)
        all_gates = np.array([*gates, *gate.tolist()])
        current_g, current_h = moments(data, recent, beta)
        average_g, average_h = moments(data, cumulative, beta)
        direction = np.clip((0.55 * current_g + 0.45 * average_g) /
                            (0.55 * current_h + 0.45 * average_h + 0.15), -0.6, 0.6)
        forecast = (current_g * direction - 0.5 * current_h * direction ** 2).reshape(4, -1).sum(axis=1)
        reliability = np.clip(1 + 0.6 * ratios / (2 + selected_count), 0.55, 1.65)
        bonus = 0.00025 / (1 + selected_count)
        priority = {"context": forecast, "adaptive": forecast * reliability + bonus,
                    "credit": rewards / (2 + selected_count) + bonus}
        if variant == "transfer":
            pooled_forecast = (average_g * direction - 0.5 * average_h * direction ** 2).reshape(4, -1).sum(axis=1)
            transferable = np.minimum(forecast, pooled_forecast)
            transfer_adjustment = residuals / (2 + selected_count)
            priority["context"] = transferable
            priority["adaptive"] = transferable + transfer_adjustment + bonus
        operator = order[i % len(order)] if mode == "fixed" else int(np.argmax(priority[mode]))
        active = slice(3 * operator, 3 * (operator + 1))
        candidates = []
        before_feedback = 0.55 * loss(data, recent, beta) + 0.45 * loss(data, cumulative, beta)
        for step in SIZES:
            candidate = beta.copy()
            candidate[active] = np.clip(beta[active] + step * direction[active], -1.5, 1.5)
            rating = 0.55 * loss(data, recent, candidate) + 0.45 * loss(data, cumulative, candidate)
            candidates.append((rating, candidate))
        candidates.sort(key=lambda item: item[0])
        before_recent, before_pooled = loss(data, gate, beta), loss(data, all_gates, beta)
        trials = [(before_recent - loss(data, gate, candidate),
                   before_pooled - loss(data, all_gates, candidate), candidate)
                  for _, candidate in candidates[:2]]
        forward, pooled, choice = max(trials, key=lambda row: (min(row[0], row[1]), row[0]))
        accepted = forward >= FAULT_COST and pooled >= 0.0001
        # The development-ranked first candidate gives a forward signal even when rejected.
        observed = trials[0][0]
        selected_count[operator] += 1
        rewards[operator] += observed
        ratios[operator] += np.clip(observed / max(abs(forecast[operator]), 0.003) - 1, -2, 2)
        if variant == "transfer":
            residuals[operator] += np.clip(observed - (before_feedback - candidates[0][0]), -0.05, 0.05)
        if accepted:
            beta = choice
        gates.extend(gate.tolist())
        history.append({"round": i + 1, "operator": FAMILIES[operator], "accepted": bool(accepted),
                        "observed": observed, "accepted_forward_gain": forward if accepted else 0.0,
                        "forecast": forecast.tolist(), "reliability": reliability.tolist(),
                        "priority": priority.get(mode, np.zeros(4)).tolist(),
                        "feedback_groups": len(set(data["groups"][recent])), "gate_groups": len(set(data["groups"][gate])),
                        "development_trials": len(candidates), "forward_trials": len(trials),
                        "pooled_trials": len(trials)})
    return beta.tolist(), history


def score(data, coefficient):
    return data["base"] + data["x"] @ coefficient


def threshold(z, y, budget, groups=None):
    if groups is None:
        values = np.sort(z[y == 0])
        index = max(0, len(values) - 1 - int(len(values) * budget))
    else:
        index_by_group = defaultdict(list)
        for value, label, group in zip(z, y, groups):
            if label == 0:
                index_by_group[group].append(value)
        values = np.sort([max(v) for v in index_by_group.values()])
        index = int(np.ceil((len(values) + 1) * (1 - budget))) - 1
        index = min(index, len(values) - 1)
    return float(values[index])


def run_fit(args, source, names):
    fitting, feedback = (read(args.evidence, part) for part in ("initial", "feedback"))
    development_groups = set(fitting["groups"]) | set(feedback["groups"])
    calibration = read(args.evidence, "calibration")
    keep = ~np.isin(calibration["groups"], sorted(development_groups))
    calibration = {key: values[keep] for key, values in calibration.items()}
    anchor = {**initial(fitting), "variant": args.variant}
    data = prepare(feedback, anchor)
    streams = [rounds(data, seed) for seed in SEEDS]
    fixed_orders = tuple(itertools.permutations(range(len(FAMILIES))))
    if set(fitting["groups"]) & set(feedback["groups"]):
        raise ValueError("Development and feedback share groups")
    protocol = {
        "source_sha256": digest(args.evidence / "sources.json"), "scheduler_sha256": digest(Path(__file__)),
        "test": names, "variant": args.variant,
        "seeds": SEEDS, "rounds": ROUNDS, "families": FAMILIES, "all_fixed_orders": 24,
        "budgets": {"family_per_round": 1, "feedback_trials": 4, "forward_trials": 2, "pooled_trials": 2,
                    "extra_retrieval_or_model_calls_per_schedule": 0},
        "primary": "adaptive minus fixed improvement in family/class-balanced log loss; 95% paired family bootstrap",
        "stability": "mean fixed order, share of positive feedback schedules and domain transfer",
        "calibration_scope": "thresholds fit separately on identical calibration rows, frozen before external scoring",
        "split": {"initial_groups": len(set(fitting["groups"])), "feedback_groups": len(set(feedback["groups"])),
                  "calibration_groups": len(set(calibration["groups"])), "calibration_rows": int(keep.sum()),
                  "calibration_removed_rows": int((~keep).sum())},
        "historical_caveat": source["freshness"],
        "gate": {"forward_improvement": FAULT_COST, "pooled_improvement": 0.0001},
        "inputs": {name: digest(args.evidence / f"{name}.npz") for name in
                   ("initial", "feedback", "calibration", *names)},
    }
    dump(args.output / "protocol.json", protocol)
    results = []
    for seed, stream in zip(SEEDS, streams):
        policies, histories = {}, {}
        for mode in MODES:
            policies[mode], histories[mode] = schedule(data, stream, mode, args.variant)
        rotations = [schedule(data, stream, "fixed", args.variant, order)[0] for order in fixed_orders]
        results.append({"seed": seed, "policies": policies, "histories": histories, "fixed_orders": rotations})
    dump(args.output / "frozen.json", {"anchor": anchor, "runs": results})
    return anchor, results, development_groups, calibration


def bootstrap(deltas, data, random):
    values = unit_weights(data["groups"], data["labels"])
    _, indices = np.unique(data["groups"], return_inverse=True)
    numerator = np.bincount(indices, weights=deltas * values)
    denominator = np.bincount(indices, weights=values)
    size = len(numerator)
    quantiles = []
    for block in range(20):
        draw = random.multinomial(size, np.full(size, 1.0 / size), size=250)
        quantiles.extend(((draw @ numerator) / (draw @ denominator)).tolist())
    return [float(x) for x in np.quantile(quantiles, (0.025, 0.975))]


def outcome_deltas(adaptive, fixed, data, cutoffs, budgets):
    y, groups = data["labels"], data["groups"]
    output = {}
    for key in ("raw", *(name for name, _ in budgets)):
        calls = []
        for mode, scores in (("adaptive", adaptive), ("fixed", fixed)):
            edges = [cutoffs[str(seed)][mode][key] for seed in SEEDS] if key != "raw" else [0.0] * len(SEEDS)
            calls.append(scores > np.asarray(edges)[:, None])
        difference = calls[0].astype(float) - calls[1]
        effects = {}
        for name, label, sign in (("less_false_positive", 0, -1), ("less_false_negative", 1, 1)):
            mask = y == label
            if mask.any():
                values = sign * difference[:, mask].mean(axis=0)
                ci = bootstrap(values, {"groups": groups[mask], "labels": y[mask]}, np.random.default_rng(3361))
                effects[name] = {"case_rate": float(values.mean()), "family_rate_95ci": ci,
                                 "family_rate": float(unit_weights(groups[mask], y[mask]) @ values)}
        output[key] = effects
    return output


def human_concordance(data, results):
    groups, ratings = data["groups"], data["human_rating"]
    pairs = []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        better, worse = np.where(ratings[rows, None] > ratings[rows])
        if len(better):
            pairs.append((rows[better], rows[worse]))

    def concordance(scores):
        return np.array([(np.mean(scores[high] > scores[low]) + 0.5 * np.mean(scores[high] == scores[low]))
                         for high, low in pairs])

    per_run = {mode: np.array([concordance(score(data, run["policies"][mode])) for run in results])
               for mode in MODES}
    per_run["mean_rotation"] = np.array([
        np.mean([concordance(score(data, beta)) for beta in run["fixed_orders"]], axis=0) for run in results
    ])
    draws = np.random.default_rng(2123).integers(len(pairs), size=(5000, len(pairs)))
    effects = {}
    for method, outcomes in per_run.items():
        if method == "adaptive":
            continue
        delta = per_run["adaptive"] - outcomes
        sampled = delta.mean(axis=0)[draws].mean(axis=1)
        effects[method] = {"gain": float(delta.mean()), "paired_95ci": np.quantile(sampled, [0.025, 0.975]).tolist(),
                           "positive_seeds": int((delta.mean(axis=1) > 1e-10).sum())}
    return {"comparison": effects, "method": {k: float(v.mean()) for k, v in per_run.items()},
            "number_of_pairs": sum(len(a) for a, _ in pairs), "n_groups": len(pairs),
            "binary_secondary": "zero-cut projections of the original human ratings"}


def assess(args, model, results, source, names, development_groups, calibration):
    cal = prepare(calibration, model)
    risk_profiles = (("1pct", 0.01), ("5pct", 0.05)) if source["track"] == "PIDS" else (("10pct_scene", 0.10),)
    assessments = {}
    static_thresholds = {}
    scopes = cal["groups"] if source["track"] == "disclosure" else None
    for row in results:
        static_thresholds[str(row["seed"])] = {
            mode: {name: threshold(score(cal, coefficient), cal["labels"], budget, scopes)
                   for name, budget in risk_profiles}
            for mode, coefficient in row["policies"].items()
        }
    dump(args.output / "thresholds.json", static_thresholds)
    for name in names:
        data = prepare(read(args.evidence, name), model)
        if (development_groups | set(calibration["groups"])) & set(data["groups"]):
            raise ValueError(f"Frozen test family appears in development: {name}")
        y = data["labels"]
        w = unit_weights(data["groups"], y)
        errors = {m: [] for m in MODES}
        readings = {m: [] for m in ("adaptive", "fixed")}
        stats = {m: {"auc": [], "profiles": defaultdict(list)} for m in MODES}
        rotations = []
        rotation_loss = np.zeros(len(y))
        for row in results:
            for mode, beta in row["policies"].items():
                z = score(data, beta)
                if mode in readings:
                    readings[mode].append(z)
                errors[mode].append(logloss(z, y))
                if np.unique(y).size > 1:
                    stats[mode]["auc"].append(roc_auc_score(y, z))
                bounds = static_thresholds[str(row["seed"])][mode]
                for key, cut in {"raw": 0.0, **bounds}.items():
                    guess = z > cut
                    stats[mode]["profiles"][key].append([
                        int((guess & (y == 0)).sum()), int((~guess & (y == 1)).sum()),
                        int(np.unique(data["groups"][guess & (y == 0)]).size),
                    ])
            fixed_losses = np.array([logloss(score(data, beta), y) for beta in row["fixed_orders"]])
            rotations.append(fixed_losses @ w)
            rotation_loss += fixed_losses.mean(axis=0) / len(results)
        errors = {mode: np.asarray(losses) for mode, losses in errors.items()}
        totals = {mode: loss @ w for mode, loss in errors.items()}
        comparison = {}
        for reference in ("fixed", "credit", "context", "frozen"):
            diff = errors[reference] - errors["adaptive"]
            by_seed = diff @ w
            comparison[reference] = {"loss_gain": float(by_seed.mean()),
                                     "paired_95ci": bootstrap(diff.mean(axis=0), data, np.random.default_rng(1977)),
                                     "positive_seeds": int((by_seed > 1e-10).sum()),
                                     "zero_seeds": int((abs(by_seed) <= 1e-10).sum()),
                                     "n_seeds": len(SEEDS), "seed_gains": by_seed.tolist()}
        rotation_matrix = np.asarray(rotations)
        against = rotation_matrix - totals["adaptive"][:, None]
        rotation_delta = rotation_loss - errors["adaptive"].mean(axis=0)
        summary = {}
        for mode in MODES:
            entry = stats[mode]
            summary[mode] = {"balanced_logloss": float(totals[mode].mean()),
                             "auc": float(np.mean(entry["auc"])) if entry["auc"] else None,
                             "profiles": {key: {"mean_false_positive": float(values[:, 0].mean()),
                                                "mean_false_negative": float(values[:, 1].mean()),
                                                "mean_affected_groups": float(values[:, 2].mean())}
                                          for key, entries in entry["profiles"].items()
                                          for values in [np.asarray(entries)]}}
        assessments[name] = {
            "n": len(y), "n_groups": len(set(data["groups"])), "negatives": int((y == 0).sum()),
            "positives": int((y == 1).sum()),
            "models": summary, "adaptive_vs": comparison,
            "adaptive_vs_fixed_decisions": outcome_deltas(np.asarray(readings["adaptive"]), np.asarray(readings["fixed"]),
                                                           data, static_thresholds, risk_profiles),
            "all_fixed_orders": {"mean_gain": float(against.mean()),
                                 "mean_paired_95ci": bootstrap(rotation_delta, data, np.random.default_rng(1977)),
                                 "best_fixed_gain": float(against.mean(axis=0).min()),
                                 "positive_fraction": float((against > 1e-10).mean()),
                                 "gain_by_order": against.mean(axis=0).tolist()},
        }
        if "human_rating" in data:
            assessments[name]["human_concordance"] = human_concordance(data, results)
        print(f"{name}: {len(y)} records, paired gain {comparison['fixed']['loss_gain']:+.6f}", flush=True)
    dump(args.output / "metrics.json", assessments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("diagnostic", "transfer"), default="diagnostic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.evidence / "sources.json").read_text())
    names = source["test"]
    model, results, development_groups, calibration = run_fit(args, source, names)
    assess(args, model, results, source, names, development_groups, calibration)


if __name__ == "__main__":
    main()
