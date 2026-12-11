"""Audit approval under a pre-set, scenario-level confidentiality budget."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evidence_use import load_model
from scope_disclosure_eval import SOURCES, load_cases, make_plans, observations, plate, score
from scope_selective_eval import fit, signed_points
from stop_policy_eval import write

BUDGETS = (0.05, 0.10, 0.20)
PRIMARY = 0.10
ARMS = ("closed", "dpr", "dpr_pairs", "sag2_pairs", "dpr_witness", "sag2_witness")
SEED = 541


def split(cases):
    buckets = defaultdict(list)
    for case in cases:
        buckets[case.kind].append(case)
    for rows in buckets.values():
        rows.sort(key=lambda case: hashlib.sha256(f"{SEED}:{case.id}".encode()).digest())
    order = [buckets[k][j] for j in range(max(map(len, buckets.values())))
             for k in sorted(buckets) if j < len(buckets[k])]
    memory, calibration, feedback, risk_cal, test = order[:48], order[48:62], order[62:78], order[78:102], order[102:]
    return memory, calibration, [(feedback[i:i + 2], feedback[i + 2:i + 4])
                                 for i in range(0, len(feedback), 4)], risk_cal, test


def generate(model, memory, queries):
    plans = asyncio.run(make_plans(model, memory, queries))
    bundles = []
    for arms, *features in plans:
        selected = dict(arms)
        for arm in ("dpr_pairs", "sag2_pairs"):
            selected[f"{arm}_first_pairs"] = arms[arm][:2]
            selected[f"{arm}_second_pairs"] = arms[arm][2:]
        bundles.append((selected, *features))
    raw = score(model, memory, queries, bundles)
    evidence = observations(memory, queries, plans, raw)
    # A scope can support approval only when both independently retrieved pairs support it.
    for values, row in zip(raw, evidence):
        for prefix in ("dpr", "sag2"):
            paired = f"{prefix}_pairs"
            arm = f"{prefix}_witness"
            values[arm] = max(values[f"{paired}_first_pairs"], values[f"{paired}_second_pairs"])
            row[arm] = row[paired]
    return raw, evidence


def bands(labels, scores, ids):
    by_case = defaultdict(list)
    for allow, value, case in zip(labels, scores, ids):
        if not allow:
            by_case[case].append(value)
    maxima = sorted(max(group) for group in by_case.values())
    n = len(maxima)
    if n != len(set(ids)):
        raise ValueError("All calibration scenarios need withheld records")
    ranks = {str(a): math.ceil((n + 1) * (1 - a)) for a in BUDGETS}
    return {limit: {"rank": k, "scenario_count": n,
                    "cutoff": float(maxima[k - 1]) if k <= n else None}
            for limit, k in ranks.items()}


def judgments(model, memory, queries, policies):
    raw, evidence = generate(model, memory, queries)
    return {tag: rule.scores(signed_points(evidence, raw, arm))
            for tag, (arm, rule) in policies.items()}


def report(rows, decisions, thresholds):
    by_scenario = defaultdict(list)
    by_family = defaultdict(list)
    for i, (case, _) in enumerate(rows):
        by_scenario[case.id].append(i)
        by_family[case.group].append(i)
    y = np.asarray([item.allow for _, item in rows], dtype=bool)
    samples = np.random.default_rng(SEED).integers(0, len(by_family), (10000, len(by_family)))

    def uptake(predicted):
        return {
            "decisions": len(predicted),
            "allowed_required": int((predicted & y).sum()),
            "withheld_required": int((~predicted & y).sum()),
            "released_withheld": int((predicted & ~y).sum()),
            "scenarios_with_wrong_release": sum(bool((predicted[ix] & ~y[ix]).any())
                                               for ix in by_scenario.values()),
            "joint_correct_scenarios": sum(bool((predicted[ix] == y[ix]).all())
                                           for ix in by_scenario.values()),
        }

    def paired(left, right):
        sums = []
        for ix in by_family.values():
            a, b = left[ix].astype(int), right[ix].astype(int)
            good = int(y[ix].sum())
            bad = len(ix) - good
            delta = a - b
            sums.append((good, bad, int(delta[y[ix]].sum()), int(delta[~y[ix]].sum())))
        d = np.asarray(sums)
        sampled = d[samples].sum(axis=1)
        total = d.sum(axis=0)
        ratios = sampled[:, 2:] / sampled[:, :2]
        return {name: {"delta": float(total[i + 2] / total[i]),
                       "family_bootstrap_95ci": np.quantile(ratios[:, i], [0.025, 0.975]).tolist()}
                for i, name in enumerate(("approved_recall", "wrong_release_rate"))}

    results = {}
    for budget in BUDGETS:
        pred = {}
        for arm, scores in decisions.items():
            bound = thresholds[arm][str(budget)]["cutoff"]
            pred[arm] = scores > (bound if bound is not None else np.inf)
        target = pred["sag2_witness/rsi"]
        results[str(budget)] = {
            "arms": {tag: uptake(p) for tag, p in pred.items()},
            "comparisons": {f"sag2_witness/rsi vs {reference}": paired(target, pred[reference])
                            for reference in ("closed", "dpr/rsi", "dpr_witness/rsi", "sag2_witness/fixed",
                                              "sag2_witness/fixed_scheduler", "sag2_pairs/rsi")},
        }
    return {"n": len(rows), "scenarios": len(by_scenario), "families": len(by_family),
            "required_count": int(y.sum()), "withheld_count": int((~y).sum()), "budgets": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/scope-disclosure"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for this evaluation")
    cases = load_cases("ci_work", args.data)
    external = load_cases("agent_ci", args.data)
    memory, calibration, episodes, risk_cal, test = split(cases)
    train = [*calibration, *(case for episode in episodes for subset in episode for case in subset)]
    if len(set(c.id for c in [*memory, *train, *risk_cal, *test])) != len(cases):
        raise ValueError("Part of the benchmark occurs in two disjoint splits")
    write(args.output / "protocol.json", {
        "source": SOURCES, "seed": SEED, "memory": [c.id for c in memory],
        "calibration": [c.id for c in calibration],
        "updates": [{"feedback": [c.id for c in a], "forward": [c.id for c in b]} for a, b in episodes],
        "risk_calibration": [c.id for c in risk_cal], "enterprise_test": [c.id for c in test],
        "personal_test": [c.id for c in external],
        "primary_budget": PRIMARY, "primary_comparison": "sag2_witness/rsi vs dpr/rsi",
        "budget_event": "at least one wrong release in a scenario",
        "unit": "in-domain scenario maxima; unconditional for another exchangeable scenario",
        "case_limit": 4, "witness_verifier_passes": 2,
        "note": "held-out within-run evaluation on previously-used sources; check transfer separately",
    })
    model = load_model(args.models, args.gguf)
    develop = plate(train)
    raw, evidence = generate(model, memory, develop)
    policies, histories = fit(develop, raw, evidence, calibration, episodes, arms=ARMS)
    query = plate(risk_cal)
    scores = judgments(model, memory, query, policies)
    thresholds = {
        tag: bands([item.allow for _, item in query], values, [case.id for case, _ in query])
        for tag, values in scores.items()
    }
    write(args.output / "frozen-policy.json", {
        "arms": {key: [arm, asdict(policy)] for key, (arm, policy) in policies.items()},
        "histories": histories, "thresholds": thresholds,
    })
    for name, cases in (("ci-work", test), ("agent-ci-transfer", external)):
        query = plate(cases)
        decisions = judgments(model, memory, query, policies)
        write(args.output / f"{name}-predictions.json", [
            {"scenario": case.id, "family": case.group, "allow": item.allow,
             "record_sha256": hashlib.sha256(item.text.encode()).hexdigest(),
             "scores": {tag: float(scores[i]) for tag, scores in decisions.items()}}
            for i, (case, item) in enumerate(query)
        ])
        write(args.output / f"{name}-metrics.json", report(query, decisions, thresholds))
        print(f"Completed {name}: {len(query)} static decisions", flush=True)


if __name__ == "__main__":
    main()
