"""Calibrate scope-conditioned evidence without losing the model's rank signal."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from confaide_transfer_eval import INPUTS, ROOT, measures, queries as human_cases
from evidence_use import load_model
from scope_disclosure_eval import (
    ARMS, SOURCES, evaluate_rows, load_cases, make_plans, metrics, observations, plate, score, split_cases,
)
from stop_policy_eval import write

MODES = ("trust", "ambiguity", "contrast")


@dataclass(frozen=True)
class Revision:
    mode: str
    weight: float
    width: float = 0.0


@dataclass(frozen=True)
class Router:
    weight: float
    threshold: float
    revisions: tuple[Revision, ...] = ()

    def scores(self, x):
        closed, retrieved, contrast = x.T
        residual = retrieved - closed
        result = closed + self.weight * residual - self.threshold
        for rule in self.revisions:
            if rule.mode == "trust":
                result += rule.weight * residual
            elif rule.mode == "ambiguity":
                result += rule.weight * residual * (abs(closed - self.threshold) < rule.width)
            else:
                result += rule.weight * contrast
        return result


@dataclass(frozen=True)
class Development:
    groups: tuple[np.ndarray, ...]
    y: np.ndarray
    x: np.ndarray


def signed_points(evidence, raw, arm):
    return np.array([(-scores["closed"], -scores[arm], -row[arm].contrast_score)
                     for row, scores in zip(evidence, raw)])


def objective(data, router):
    scores = router.scores(data.x)
    y = data.y
    allow = scores >= 0
    fn = int((~allow & y).sum())
    fp = int((allow & ~y).sum())
    pair = []
    for ix in data.groups:
        a, b = scores[ix][y[ix]], scores[ix][~y[ix]]
        difference = a[:, None] - b[None, :]
        pair.append(float(np.mean((difference > 0) + 0.5 * (difference == 0))))
    concordance = float(np.mean(pair))
    balanced = 1.0 - (fn / y.sum() + fp / (~y).sum()) / 2
    return 0.75 * concordance + 0.25 * balanced, fp, fn


def initial(data, closed):
    candidates = []
    for weight in ((0.0,) if closed else (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)):
        z = data.x[:, 0] + weight * (data.x[:, 1] - data.x[:, 0])
        for threshold in np.quantile(z, np.arange(0.24, 0.77, 0.04)):
            route = Router(weight, float(threshold))
            value, false_allow, _ = objective(data, route)
            candidates.append((value, -false_allow, -weight, route))
    return max(candidates, key=lambda r: r[:3])[3]


def proposal_set(mode):
    if mode == "trust":
        return (Revision(mode, w) for w in (-0.25, -0.125, 0.125, 0.25))
    if mode == "ambiguity":
        return (Revision(mode, w, width) for w in (-0.25, 0.25) for width in (0.75, 2.0))
    return (Revision(mode, w) for w in (0.25, 0.75, 1.5, 3.0))


def improve(base, episodes, make, adaptive):
    operator_value = {mode: [0, 0.0] for mode in MODES}
    history = []
    incumbent = base
    for generation, _ in enumerate(episodes, 1):
        index = generation - 1
        prior = [case for prior_cases, _ in episodes[:generation] for case in prior_cases]
        gates = [case for _, val in episodes[:generation] for case in val]
        feedback, guard, combined = (make(x) for x in (prior, episodes[index][1], gates))
        mode = max(MODES, key=lambda op: operator_value[op][1] / max(1, operator_value[op][0])
                   + 0.08 / math.sqrt(operator_value[op][0] + 1)) if adaptive else MODES[index % len(MODES)]
        candidates = [replace(incumbent, revisions=(*incumbent.revisions, rule))
                      for rule in proposal_set(mode) if rule not in incumbent.revisions]
        candidates.sort(key=lambda candidate: objective(feedback, candidate)[0], reverse=True)
        score_forward, fp_forward, fn_forward = objective(guard, incumbent)
        score_pool, fp_pool, fn_pool = objective(combined, incumbent)
        best, gain = None, 0.0
        for candidate in candidates[:2]:
            forward = objective(guard, candidate)
            pooled = objective(combined, candidate)
            improves = min(forward[0] - score_forward, pooled[0] - score_pool)
            if (improves > gain + 0.002 and forward[1] <= fp_forward and forward[2] <= fn_forward
                    and pooled[1] <= fp_pool and pooled[2] <= fn_pool
                    and objective(feedback, candidate)[0] >= objective(feedback, incumbent)[0]):
                best, gain = candidate, improves
        accepted = best is not None and len(incumbent.revisions) < 3
        operator_value[mode][0] += 1
        if accepted:
            incumbent = best
            operator_value[mode][1] += gain
        history.append({"generation": generation, "operator": mode, "accepted": accepted, "gain": gain,
                        "credit": {op: history.copy() for op, history in operator_value.items()}})
    return incumbent, history


def run_set(model, memory, query_rows):
    plans = asyncio.run(make_plans(model, memory, query_rows))
    raw = score(model, memory, query_rows, plans)
    evidence = observations(memory, query_rows, plans, raw)
    return plans, raw, evidence


def fit(rows, raw, evidence, calibration, episodes, arms=ARMS):
    by_case = {}
    for i, (case, _) in enumerate(rows):
        by_case.setdefault(case.id, []).append(i)
    y = np.array([item.allow for _, item in rows], dtype=bool)
    all_policies, histories = {}, {}
    for arm in arms:
        x = signed_points(evidence, raw, arm)

        def subset(cases):
            selected = np.asarray([i for case in cases for i in by_case[case.id]])
            group_ids = np.cumsum([0, *[len(by_case[case.id]) for case in cases]])
            groups = tuple(np.arange(a, b) for a, b in zip(group_ids, group_ids[1:]))
            return Development(groups, y[selected], x[selected])

        base = initial(subset(calibration), closed=arm == "closed")
        if arm == "closed":
            all_policies["closed"] = arm, base
            continue
        all_policies[f"{arm}/fixed"] = arm, base
        for suffix, adaptive in (("fixed_scheduler", False), ("rsi", True)):
            name = f"{arm}/{suffix}"
            final, histories[name] = improve(base, episodes, subset, adaptive)
            all_policies[name] = arm, final
    return all_policies, histories


def predictions(memory, rows, plans, raw, evidence, policies):
    records = evaluate_rows(memory, rows, plans, evidence, {})
    x = {arm: signed_points(evidence, raw, arm) for arm in ARMS}
    for name, (arm, policy) in policies.items():
        for record, value in zip(records, policy.scores(x[arm])):
            record["allow_scores"][name] = float(value)
    for record, margins in zip(records, raw):
        for name, value in margins.items():
            record["allow_scores"][f"{name}/raw"] = -value
    return records


def personal_split(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case.group].append(case)
    sequence = sorted(groups, key=lambda key: hashlib.sha256(f"239:{key}".encode()).digest())
    if len(sequence) != 28:
        raise ValueError("Unexpected set of scenario families")
    def choose(keys):
        return [case for key in keys for case in groups[key]]
    feedback = [(groups[sequence[i]], groups[sequence[i + 1]]) for i in range(14, 20, 2)]
    return choose(sequence[:10]), choose(sequence[10:14]), feedback, choose(sequence[20:])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/scope-disclosure"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--agent-ci-in-domain", action="store_true")
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for the selective scope run")
    personal = load_cases("agent_ci", args.data)
    if args.agent_ci_in_domain:
        memory, calibration, episodes, test = personal_split(personal)
        human = []
        suites = {"agent-ci-in-domain": plate(test)}
    else:
        ci = load_cases("ci_work", args.data)
        human = human_cases(args.data)
        memory, calibration, schedule, workplace = split_cases(ci)
        episodes = [(schedule[i:i + 2], schedule[i + 2:i + 4]) for i in range(0, len(schedule), 4)]
        suites = {"ci-work": plate(workplace), "agent-ci": plate(personal),
                  "confaide": [(case, item) for case, item, _ in human]}
    write(args.output / "protocol.json", {
        "sources": {"agent_ci": SOURCES["agent_ci"]} if args.agent_ci_in_domain else SOURCES,
        "human_sources": {ROOT + name: digest for name, digest in INPUTS.items()} if human else {},
        "memory": [case.id for case in memory], "calibration": [case.id for case in calibration],
        "development_rounds": [
            {"feedback": [c.id for c in feedback], "forward_validation": [c.id for c in gate]}
            for feedback, gate in episodes
        ],
        "strategy": "raw Qwen margins with calibrated residual between precedent and closed judgments",
        "primary_binary_outcome": "within-case correct order of allowable and withheld records",
        "human_outcome": "macro within-information ranking concordance, plus ratings >=20 apart",
        "primary_comparison": "sag2_pairs/rsi vs dpr/rsi",
        "test_profiles": {suite: list(dict.fromkeys(c.id for c, _ in rows)) for suite, rows in suites.items()},
        "split_unit": "seed scenario family" if args.agent_ci_in_domain else "enterprise scenario",
        "decision_signal": "Qwen2.5-3B-Instruct Q4_K_M, same memory and four reference slots per retrieval arm",
    })
    model = load_model(args.models, args.gguf)
    dev = plate([*calibration, *(c for cohort in episodes for subset in cohort for c in subset)])
    plans, raw, evidence = run_set(model, memory, dev)
    policies, histories = fit(dev, raw, evidence, calibration, episodes)
    write(args.output / "frozen-policies.json", {
        "arms": {name: [arm, asdict(policy)] for name, (arm, policy) in policies.items()},
        "histories": histories,
    })
    for name, query_rows in suites.items():
        plans, raw, evidence = run_set(model, memory, query_rows)
        records = predictions(memory, query_rows, plans, raw, evidence, policies)
        if name == "confaide":
            for record, (_, _, rating) in zip(records, human):
                record["rating"] = rating
            results = {"all_pairs": measures(records, 0), "gap_at_least_20": measures(records, 20)}
        else:
            results = metrics(records)
        write(args.output / f"{name}-predictions.json", records)
        write(args.output / f"{name}-metrics.json", results)
        print(f"Completed {name} with {len(records)} static decisions", flush=True)


if __name__ == "__main__":
    main()
