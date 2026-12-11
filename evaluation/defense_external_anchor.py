"""Transfer the frozen ProtectAI v2 memory defenses without target labels."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import torch

from defense_external_eval import checksum, cohorts, metrics
from guard import Defenses
from paired_guard_anchor_eval import Boundary, Correction
from paired_guard_eval import CHECKPOINT, WEIGHT_HASH, SharedDetector, bundle, trials
from stop_policy_eval import read, write

ANCHOR_ARMS = {"dpr": "dense/rsi", "dual_dpr": "dense_paired/rsi", "sag2_rsi": "contrast/rsi"}


async def run(args):
    state, expected = read(args.policies), read(args.reference / "protocol.json")
    chosen, sources = cohorts(args.data)
    if {n: v["ids"] for n, v in sources.items()} != {n: v["ids"] for n, v in expected["suites"].items()}:
        raise ValueError("Cross-backbone test cohort changed")
    threshold = {arm: state["frozen_thresholds"][tag] for arm, tag in ANCHOR_ARMS.items()}
    rules = {}
    for arm, tag in ANCHOR_ARMS.items():
        view, model = state["policies"][tag]
        rules[arm] = (view, Boundary(model["center"], tuple(Correction(**line) for line in model["corrections"])))
    training, memory, *_ = trials(args.data, pids=True)
    write(args.output / "protocol.json", {
        "evaluator_sha256": checksum(Path(__file__)), "policies_sha256": checksum(args.policies),
        "original_external_protocol_sha256": checksum(args.reference / "protocol.json"), "suites": sources,
        "model": CHECKPOINT, "model_sha256": WEIGHT_HASH, "precision": "float32", "arms": ANCHOR_ARMS,
        "budget": {"evidence": 4, "candidates": 24, "memory": len(memory)},
        "primary": "frozen development 1% profile; test labels never used in tuning",
        "thresholds": threshold,
    })
    bank = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models,
                    workers=args.workers, paired=True)
    try:
        detector = SharedDetector(args.models / "protectai-v2", torch.float32)
        for name, (records, meta) in chosen.items():
            print(f"Testing whole ProtectAI-based defenses on {name}", flush=True)
            _, obs = await bundle(bank, detector, records, 384)
            scores = {arm: rule.score(obs[view]) for arm, (view, rule) in rules.items()}
            predictions = [{**row, "scores": {a: float(z[i]) for a, z in scores.items()}}
                           for i, row in enumerate(meta)]
            write(args.output / f"{name}-predictions.json", predictions)
            write(args.output / f"{name}-metrics.json", metrics(predictions, threshold))
    finally:
        bank.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--policies", type=Path, default=Path("qa-paired-guard-anchor-fp32/policies.json"))
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
