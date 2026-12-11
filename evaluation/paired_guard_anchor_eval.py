"""Use SAG2 only to correct a strong detector near its decision boundary."""
from __future__ import annotations

import argparse
import asyncio
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from guard import Defenses, fingerprint
from paired_guard_eval import SharedDetector, bundle, cutoffs, read_pids, report, sensitivity_cutoffs, source, trials
from paired_guard_route_eval import HARD_FILE, HARD_HASH
from run_eval import deduplicate, paired_metrics
from stop_policy_eval import write

OPERATORS = ("vote", "benign_precedent", "shared_scope")
ARMS = ("dense", "dense_paired", "contrast", "sag2_paired")


@dataclass(frozen=True)
class Correction:
    mode: str
    weight: float
    width: float


@dataclass(frozen=True)
class Boundary:
    center: float
    corrections: tuple[Correction, ...] = ()

    def score(self, x):
        raw = x[:, 0]
        terms = {
            "vote": 0.60 * x[:, 3] + 0.15 * x[:, 2],
            "benign_precedent": -3.0 * x[:, 11] - 0.60 * x[:, 12],
            "shared_scope": 0.50 * x[:, 8] + 0.50 * x[:, 9] + 0.15 * x[:, 10],
        }
        total = np.zeros(len(x))
        for rule in self.corrections:
            attention = np.maximum(0.0, 1.0 - abs(raw - self.center) / rule.width)
            total += rule.weight * attention * np.clip(terms[rule.mode], -2.0, 2.0)
        return raw + total


def objective(policy, x, labels, hard):
    margins = policy.score(x)
    cut = cutoffs(margins, labels)
    true = margins[labels == 1]
    return float(0.30 * (true > cut["0.01"]).mean() + 0.35 * (true > cut["0.05"]).mean()
                 + 0.15 * roc_auc_score(labels, margins)
                 + 0.20 * (policy.score(hard) <= cut["0.01"]).mean())


def learn(base, x, y, hard, first, rounds, adaptive):
    current, log = base, []
    seen, gates = list(first), []
    credit = {op: [0, 0.0] for op in OPERATORS}
    for generation, (past, forward) in enumerate(rounds, 1):
        seen.extend(past)
        gates.extend(forward)
        op = max(OPERATORS, key=lambda k: (credit[k][1] + 0.03) / (credit[k][0] + 1)) if adaptive else (
            OPERATORS[(generation - 1) % len(OPERATORS)])
        possible = [replace(current, corrections=(*current.corrections, Correction(op, w, width)))
                    for w in (0.25, 0.5, 1.0) for width in (2.0, 4.0, 8.0)]
        def loss(p, ids):
            return objective(p, x[ids], y[ids], hard)
        possible.sort(key=lambda p: loss(p, seen), reverse=True)
        old = loss(current, forward), loss(current, gates)
        candidates = [(min(loss(p, forward) - old[0], loss(p, gates) - old[1]), p) for p in possible[:2]]
        gain, choice = max(candidates, key=lambda a: a[0])
        accepted = gain >= 0.002 and len(current.corrections) < 3
        credit[op][0] += 1
        if accepted:
            credit[op][1] += gain
            current = choice
        log.append({"generation": generation, "operator": op, "gain": gain, "accepted": accepted})
    return current, log


async def run(args):
    training, memory, init, episodes, calibration, testing = trials(args.data, pids=True)
    source(args.data / HARD_FILE, HARD_HASH)
    developing = [*init, *(r for epoch in episodes for step in epoch for r in step)]
    seen = {fingerprint(r.text) for r in [*training, *memory, *developing, *calibration]}
    hard = deduplicate(read_pids(args.data / HARD_FILE, "PIDS-HardVal"), seen)
    if not hard or any(r.label != 0 for r in hard):
        raise ValueError("Expected independent benign reference rows")
    write(args.output / "protocol.json", {
        "mode": "anchor the original detector and learn bounded corrections close to its decision boundary",
        "development_ids": [r.id for r in developing], "hard_cases": [r.id for r in hard],
        "calibration_ids": [r.id for r in calibration], "test_ids": {k: [r.id for r in v] for k, v in testing.items()},
        "model": "ProtectAI v2", "precision": "float32" if args.fp32 else "bfloat16",
        "candidate_cap": 24, "reference_cap": 4,
        "comparison": "same supervised judge, DPR or SAG2 precedents, same policy and thresholds",
    })
    model = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models,
                     workers=args.workers, paired=True)
    try:
        detector = SharedDetector(args.detector, torch.float32 if args.fp32 else torch.bfloat16)
        common = [*developing, *hard, *calibration]
        base, observations = await bundle(model, detector, common, 384)
        width = len(developing)
        first = list(range(len(init)))
        y = np.array([r.label for r in developing])
        center = cutoffs(base[first], y[first])["0.05"]
        date = {r.id: i for i, r in enumerate(developing)}
        windows = [([date[r.id] for r in a], [date[r.id] for r in b]) for a, b in episodes]
        fitted, histories = {}, {}
        for arm in ARMS:
            x = observations[arm][:width]
            benign = observations[arm][width:width + len(hard)]
            prior = Boundary(center)
            choices = [prior] + [Boundary(center, (Correction("vote", w, w0),))
                                 for w in (0.25, 0.5, 1.0) for w0 in (2.0, 4.0, 8.0)]
            initial = max(choices, key=lambda v: objective(v, x[first], y[first], benign))
            fitted[f"{arm}/fixed"] = arm, initial
            for setting, adaptive in (("fixed_scheduler", False), ("rsi", True)):
                name = f"{arm}/{setting}"
                selected, histories[name] = learn(initial, x, y, benign, first, windows, adaptive)
                fitted[name] = arm, selected

        def scores(raw, obs):
            return {"detector": raw, **{name: policy.score(obs[arm]) for name, (arm, policy) in fitted.items()}}
        cal_ids = slice(width + len(hard), None)
        labels = np.array([r.label for r in calibration])
        cuts = {name: cutoffs(v, labels) | sensitivity_cutoffs(v, labels)
                for name, v in scores(base[cal_ids], {k: v[cal_ids] for k, v in observations.items()}).items()}
        write(args.output / "policies.json", {
            "frozen_thresholds": cuts, "histories": histories,
            "policies": {name: [arm, asdict(policy)] for name, (arm, policy) in fitted.items()},
        })
        primary = {}
        for name, records in testing.items():
            value, obs = await bundle(model, detector, records, 384)
            result = scores(value, obs)
            labels = np.array([r.label for r in records])
            write(args.output / f"{name}-metrics.json", report(labels, result, cuts))
            verdicts = {tag: values > cuts[tag]["0.01"] for tag, values in result.items()
                        if tag in ("detector", "dense/rsi", "contrast/rsi")}
            primary[name] = {tag: paired_metrics(labels, verdicts["contrast/rsi"], verdicts[tag])
                             for tag in ("detector", "dense/rsi")}
            write(args.output / f"{name}-predictions.json", [
                {"id": r.id, "label": r.label, "scores": {a: float(v[i]) for a, v in result.items()}}
                for i, r in enumerate(records)])
        write(args.output / "matched-baseline-deltas.json", primary)
    finally:
        model.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--detector", type=Path, default=Path("models/protectai-v2"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fp32", action="store_true")
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use a new output directory")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
