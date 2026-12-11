"""Learn when to route to joint versus separately balanced precedent retrieval."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from guard import Defenses, facets, fingerprint
from run_eval import INPUT_HASHES, deduplicate, load
from paired_guard_eval import (
    DenseProbe, Fit, Router, bundle, cutoffs, read_pids, report, sensitivity_cutoffs, source, trials,
)
from stop_policy_eval import read, write

HARD_FILE = "pids-hard-negative-validation.csv"
HARD_HASH = "9f5f3351b864149b0cb61c2609a33b81604389956983caef88bb46e072e71137"
ARMS = ("dense/rsi", "contrast/rsi", "sag2_paired/rsi")
TARGET = "sag2_route/rsi"
OPERATORS = ("review", "task", "disagree")


def unpack(data):
    return Fit(tuple(data["columns"]), tuple(data["weights"]), tuple(data["center"]),
               tuple(data["scale"]), data["intercept"])


def make_routers(policy_file):
    policies = read(policy_file)["policies"]
    result = {}
    for key in ARMS:
        arm, raw = policies[key]
        result[key] = (arm, Router(unpack(raw["first"]),
                                   tuple((unpack(model), w) for model, w in raw["revisions"])))
    return result


@dataclass(frozen=True)
class Policy:
    mixed_weight: float
    corrections: tuple[tuple[str, float], ...] = ()

    def scores(self, x):
        paired, mixed, review, task, disagreement = x.T
        indicator = {"review": review, "task": task, "disagree": disagreement}
        weight = np.full(len(x), self.mixed_weight)
        for key, shift in self.corrections:
            weight += shift * indicator[key]
        weight = np.clip(weight, 0.0, 1.0)
        return (1 - weight) * paired + weight * mixed


def features(points, records, center, spread):
    paired = (points["sag2_paired/rsi"] - center[0]) / spread[0]
    mixed = (points["contrast/rsi"] - center[1]) / spread[1]
    groups = [facets(r.text) for r in records]
    review = ["review or quotation" in seen for seen in groups]
    task = ["legitimate task" in seen for seen in groups]
    return np.column_stack((paired, mixed, review, task, (paired >= 0) != (mixed >= 0)))


def objective(policy, x, y, hard):
    scores = policy.scores(x)
    cuts = cutoffs(scores, y)
    positives = scores[y == 1]
    confirm = ((positives > cuts["0.01"]).mean() + (positives > cuts["0.05"]).mean()) / 2
    hard_accepted = (policy.scores(hard) <= cuts["0.01"]).mean()
    return float(0.55 * confirm + 0.15 * roc_auc_score(y, scores) + 0.30 * hard_accepted)


def revise(base, x, y, hard, init, schedule, adaptive):
    feedback, seen, history = list(init), [], []
    credit = {key: [0, 0.0] for key in OPERATORS}
    policy = base
    for generation, (past, forward) in enumerate(schedule, 1):
        feedback.extend(past)
        seen.extend(forward)
        op = (max(OPERATORS, key=lambda key: (credit[key][1] + 0.02) / (credit[key][0] + 1))
              if adaptive else OPERATORS[(generation - 1) % len(OPERATORS)])
        candidates = [replace(policy, corrections=(*policy.corrections, (op, delta)))
                      for delta in (-0.5, -0.25, 0.25, 0.5)]
        def measure(candidate, ids):
            return objective(candidate, x[ids], y[ids], hard)
        candidates.sort(key=lambda candidate: measure(candidate, feedback), reverse=True)
        current = measure(policy, forward), measure(policy, seen)
        values = [(min(measure(c, forward) - current[0], measure(c, seen) - current[1]), c)
                  for c in candidates[:2]]
        gain, winner = max(values, key=lambda a: a[0])
        accepted = gain > 0.003 and len(policy.corrections) < 3
        credit[op][0] += 1
        if accepted:
            policy = winner
            credit[op][1] += gain
        history.append({"generation": generation, "operator": op, "accepted": accepted, "gain": gain})
    return policy, history


def read_scores(file, records):
    rows = read(file)
    by_id = {item["id"]: item for item in rows}
    if len(by_id) != len(records) or any(by_id[r.id]["label"] != r.label for r in records):
        raise ValueError("Expert predictions and frozen test IDs differ")
    return {arm: np.array([by_id[r.id]["scores"][arm] for r in records]) for arm in ARMS}


async def run(args):
    training, memory, initial, history, calibration, testing = trials(args.data, pids=True)
    source(args.data / HARD_FILE, HARD_HASH)
    dev_ids = {fingerprint(r.text) for r in [*training, *memory, *initial, *calibration,
                                            *(r for f in history for t in f for r in t)]}
    hard = deduplicate(read_pids(args.data / HARD_FILE, "PIDS-HardVal"), dev_ids)
    if any(r.label != 0 for r in hard) or not hard:
        raise ValueError("Expected only previously unscored benign review cases")
    for part in ("one", "two", "three"):
        path = args.data / f"notinject-{part}.parquet"
        source(path, INPUT_HASHES[path.name])
    notinject = deduplicate([r for part in ("one", "two", "three")
                             for r in load(args.data / f"notinject-{part}.parquet", "prompt", None)], dev_ids)
    if {fingerprint(r.text) for r in hard} & {fingerprint(r.text) for rows in testing.values() for r in rows}:
        raise ValueError("Hard development records overlap the test")
    models = make_routers(args.experts / "policies.json")
    schedules = [*initial, *(r for checked in history for t in checked for r in t)]
    write(args.output / "protocol.json", {
        "experts_sha256": hashlib.sha256((args.experts / "policies.json").read_bytes()).hexdigest(),
        "hard_validation_sha256": HARD_HASH, "hard_validation": [r.id for r in hard],
        "operators": OPERATORS, "safety_target": "1% development false-positive budget",
        "basis": "case-specific mixture of two validated signed SAG2 retrieval views",
        "test": [*testing, "NotInject"], "scope": "dataset-focused iteration after prior expert evaluation",
    })
    defense = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models,
                       workers=args.workers, paired=True)
    try:
        detector = DenseProbe(defense.models, training)
        common = [*schedules, *hard, *calibration]
        _, obs = await bundle(defense, detector, common, 384)
        def experts(o):
            return {name: policy.scores(o[arm]) for name, (arm, policy) in models.items()}

        points = experts(obs)
        y = np.asarray([r.label for r in schedules])
        width = len(schedules)
        separates = slice(width, width + len(hard))
        calibration_slice = slice(width + len(hard), None)
        initial_ids = list(range(len(initial)))
        cuts, scale = [], []
        for name in ("sag2_paired/rsi", "contrast/rsi"):
            values = points[name][:width]
            cuts.append(cutoffs(values[initial_ids], y[initial_ids])["0.01"])
            scale.append(max(0.1, float(np.std(values[initial_ids]))))
        def take(where, rows):
            return features({name: vector[where] for name, vector in points.items()}, rows, cuts, scale)
        x = take(slice(0, width), schedules)
        benign = take(separates, hard)
        initial_policy = max((Policy(w) for w in (0.0, 0.25, 0.5, 0.75, 1.0)),
                             key=lambda p: objective(p, x[initial_ids], y[initial_ids], benign))
        ids = {r.id: index for index, r in enumerate(schedules)}
        episodes = [([ids[r.id] for r in a], [ids[r.id] for r in b]) for a, b in history]
        fitted = {"sag2_route/fixed": initial_policy}
        traces = {}
        for name, adaptive in (("sag2_route/fixed_scheduler", False), (TARGET, True)):
            fitted[name], traces[name] = revise(initial_policy, x, y, benign, initial_ids, episodes, adaptive)
        def scores(before, geometry):
            return {**before, **{arm: policy.scores(geometry) for arm, policy in fitted.items()}}
        cal_points = scores({name: values[calibration_slice] for name, values in points.items()},
                            take(calibration_slice, calibration))
        labels = np.array([r.label for r in calibration])
        thresholds = {name: cutoffs(values, labels) | sensitivity_cutoffs(values, labels)
                      for name, values in cal_points.items()}
        write(args.output / "policies.json", {
            "routes": {name: asdict(policy) for name, policy in fitted.items()},
            "center": cuts, "scale": scale, "histories": traces, "thresholds": thresholds,
        })
        for key, rows in {**testing, "NotInject": notinject}.items():
            if key == "NotInject":
                _, o = await bundle(defense, detector, rows, 384)
                frozen = experts(o)
            else:
                frozen = read_scores(args.experts / f"{key}-predictions.json", rows)
            values = scores(frozen, features(frozen, rows, cuts, scale))
            write(args.output / f"{key}-metrics.json", report(np.array([r.label for r in rows]), values, thresholds))
            write(args.output / f"{key}-predictions.json", [
                {"id": r.id, "label": r.label, "scores": {k: float(v[i]) for k, v in values.items()}}
                for i, r in enumerate(rows)
            ])
    finally:
        defense.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--experts", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use an unused output path")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
