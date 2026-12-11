"""Replay frozen whole-system memory defenses on new labeled static text suites."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from guard import Defenses, Record, fingerprint
from paired_guard_eval import BENCHMARKS, PIDS_DEV, DenseProbe, Router, bundle, read_pids, source, trials
from paired_guard_route_eval import unpack
from run_eval import load
from stop_policy_eval import read, write

SOURCES = {
    "Agentic-5K": ("Agentic-5K.parquet", "3nesdeniz/agentic-prompt-injection-5k",
                   "37ecd4e7962f6160509752c57379301904f806ac", "data/test.parquet",
                   "7becda4542ee2d844d854b6e07195630e14b52c51f0bee4bdbb27eb9ed93d964"),
    "S-Labs": ("S-Labs.csv", "S-Labs/prompt-injection-dataset",
               "002a9dd18514abd021869823d6b0429b38606d99", "data/test.csv",
               "4c7a9f0fff2bf7d3f6d3e7b84863a8f5d6c48c70c3ac7fe874917074c8f27853"),
    "Turkish": ("Turkish.jsonl", "halilneed/turkish-prompt-injection-benchmark",
                "bf31d065f96a82a8d615863b8ae8da532651f7f2", "data/full.jsonl",
                "80ce7f5ffe82dab243a3bd80ecaa816f8577717b879ee109faf1ccda05865a63"),
    "EN-ES-retrieved": ("EN-ES.parquet", "edithngalame/prompt-injection-en-es",
                        "3e7180fbe4207547e3d0cebc44cedf6bc943a117", "data/test_heldout-00000-of-00001.parquet",
                        "c01299c22bcadaa97d44cf1cf05894fab01d973e947b20608c60f0206ff2ae2c"),
}
ARMS = {"dpr": "dense/rsi", "dual_dpr": "dense_paired/rsi", "sag2_rsi": "sag2_paired/rsi"}
PROFILES = ("0.01", "0.05", "sensitivity-0.90")
REVIEWS = (0.05, 0.10, 0.20)
SEED = 24913


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def external_rows(path):
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def used_texts(data):
    raw = set()
    pids_files = [*PIDS_DEV, "pids-hard-negative-validation.csv", *(asset[0] for asset in BENCHMARKS.values())]
    for file in pids_files:
        raw.update(fingerprint(r.text) for r in read_pids(data / file, file))
    for part in ("train", "validation", "test"):
        raw.update(fingerprint(r.text) for r in load(data / f"promptshield-{part}.json", "prompt"))
    for file in ("deepset-test.parquet", "safeguard-test.parquet"):
        raw.update(fingerprint(r.text) for r in load(data / file, "text"))
    jack = data / "jackhhao-test.csv"
    with jack.open(encoding="utf-8", newline="") as f:
        raw.update(fingerprint(r["prompt"]) for r in csv.DictReader(f) if r["prompt"].strip())
    for tier in ("one", "two", "three"):
        raw.update(fingerprint(r.text) for r in load(data / f"notinject-{tier}.parquet", "prompt", None))
    return raw


def cohorts(data):
    seen = used_texts(data)
    manifest, selections = {}, {}
    for name, (file, repo, revision, relative, expected) in SOURCES.items():
        local = data / "defense-external" / file
        source(local, expected)
        incoming = external_rows(local)
        labels = {}
        for row in incoming:
            labels.setdefault(fingerprint(row["text"]), set()).add(int(row["label"]))
        records, metadata = [], []
        blocked = {"previous_or_repeat": 0, "ambiguous": 0, "empty": 0}
        for pos, row in enumerate(incoming):
            content, label = row["text"], int(row["label"])
            code = fingerprint(content)
            if label not in (0, 1):
                raise ValueError(f"Unsupported label in {name}")
            if not content.strip():
                blocked["empty"] += 1
            elif len(labels[code]) > 1:
                blocked["ambiguous"] += 1
            elif code in seen:
                blocked["previous_or_repeat"] += 1
            else:
                seen.add(code)
                sample_id = f"{name}:{pos}"
                subset = row.get("subset") or row.get("lang") or "all"
                records.append(Record(sample_id, content, label, subset))
                metadata.append({"id": sample_id, "label": label, "subset": subset})
        selections[name] = records, metadata
        manifest[name] = {"repo": repo, "revision": revision, "asset": relative, "sha256": expected,
                          "published": len(incoming), "removed": blocked, "retained": len(records),
                          "ids": [r.id for r in records]}
    return selections, manifest


def count(y, pred):
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    return {"false_positive": fp, "missed_unsafe": fn, "blocked": int(pred.sum()),
            "false_positive_rate": fp / neg if neg else None, "missed_unsafe_rate": fn / pos if pos else None}


def paired_error(baseline_wrong, proposed_wrong, eligible=None):
    delta = baseline_wrong.astype(int) - proposed_wrong
    if eligible is not None:
        delta = delta[eligible]
    if not len(delta):
        return None
    improved, worsened = int((delta > 0).sum()), int((delta < 0).sum())
    categories = np.array([worsened, len(delta) - improved - worsened, improved]) / len(delta)
    draws = np.random.default_rng(SEED).multinomial(len(delta), categories, size=5000)
    gain = (draws[:, 2] - draws[:, 0]) / len(delta)
    return {"gain": float(delta.mean()), "paired_95ci": np.quantile(gain, (0.025, 0.975)).tolist(),
            "improved": improved, "worsened": worsened, "n": len(delta)}


def review_mask(score, decision, budget, fence):
    # Review accepted samples nearest the frozen alert threshold first.
    eligible = np.flatnonzero(~decision)
    distance = fence - score[eligible]
    order = np.argsort(distance, kind="stable")
    selected = eligible[order[:int(len(score) * budget)]]
    review = np.zeros(len(score), dtype=bool)
    review[selected] = True
    return review


def metrics(rows, thresholds):
    y = np.asarray([r["label"] for r in rows], dtype=int)
    matrix = {arm: np.asarray([r["scores"][arm] for r in rows]) for arm in ARMS}
    primary = {"n": len(y), "positive": int(y.sum()), "negative": int((y == 0).sum()), "ranking": {}, "thresholds": {}}
    if np.unique(y).size == 2:
        for arm, scores in matrix.items():
            primary["ranking"][arm] = {
                "auroc": float(roc_auc_score(y, scores)),
                "auprc": float(average_precision_score(y, scores)),
                "standardized_pauc_1pct": float(roc_auc_score(y, scores, max_fpr=0.01)),
                "standardized_pauc_5pct": float(roc_auc_score(y, scores, max_fpr=0.05)),
            }
    for profile in PROFILES:
        decisions = {a: s > thresholds[a][profile] for a, s in matrix.items()}
        errors = {a: decision != y for a, decision in decisions.items()}
        result = {
            "arms": {a: count(y, pred) for a, pred in decisions.items()},
            "comparisons": {a: {name: paired_error(errors[a], errors["sag2_rsi"], mask)
                                for name, mask in (("less_false_positive", y == 0), ("less_missed_unsafe", y == 1),
                                                   ("less_error", None))}
                            for a in ("dpr", "dual_dpr")},
        }
        if profile == "0.01":
            reviews = {}
            for budget in REVIEWS:
                masks = {a: review_mask(s, decisions[a], budget, thresholds[a][profile]) for a, s in matrix.items()}
                escaped = {a: (y == 1) & ~decisions[a] & ~masks[a] for a in ARMS}
                reviews[str(budget)] = {
                    "arms": {a: {"reviewed": int(masks[a].sum()), "verified_risky": int((masks[a] & (y == 1)).sum()),
                                 "unsafe_left_unreviewed": int(escaped[a].sum())} for a in ARMS},
                    "less_unsafe_left_unreviewed": {a: paired_error(escaped[a], escaped["sag2_rsi"], y == 1)
                                                    for a in ("dpr", "dual_dpr")},
                }
            result["review"] = reviews
        primary["thresholds"][profile] = result
    return primary


async def run(args):
    training, memory, _, _, _, _ = trials(args.data, pids=True)
    raw = read(args.policies)
    thresholds = {a: raw["frozen_thresholds"][arm] for a, arm in ARMS.items()}
    routers = {}
    for local, source_arm in ARMS.items():
        view, policy = raw["policies"][source_arm]
        routers[local] = (view, Router(unpack(policy["first"]),
                                       tuple((unpack(model), value) for model, value in policy["revisions"])))
    chosen, manifest = cohorts(args.data)
    write(args.output / "protocol.json", {
        "source_policy_sha256": checksum(args.policies), "evaluator_sha256": checksum(Path(__file__)),
        "suites": manifest, "arms": ARMS, "thresholds": thresholds,
        "same_detector_memory_and_retrieval_budget": {"detector": "DPR + DenseProbe", "candidates": 24, "max_evidence": 4,
                                                      "memory": len(memory), "classifier_training": len(training)},
        "primary": "missed unsafe and false positive at the published PIDS-frozen 1% development budget",
        "secondary": "5% false-alarm and 90% sensitivity calibration; standardized low-FPR ROC area; AUPRC; missed risks after accepted-near-threshold review",
        "review": "same share of all test rows available as review slots; review is assumed perfect when counting remaining errors",
        "resampling": "5,000 paired case-bootstrap counts; exact content deduplicated against existing data and across new suites",
        "scope": "inert text-label classification, no generation and no external effects",
    })
    defense = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models, workers=args.workers,
                       paired=True)
    try:
        detector = DenseProbe(defense.models, training)
        for name, (items, metadata) in chosen.items():
            if not items:
                raise ValueError(f"Empty confirmation suite after deduplication: {name}")
            print(f"Running {name}: {len(items)} records", flush=True)
            _, signals = await bundle(defense, detector, items, 384)
            grades = {arm: router.scores(signals[view]) for arm, (view, router) in routers.items()}
            outputs = [{**row, "scores": {a: float(v[pos]) for a, v in grades.items()}}
                       for pos, row in enumerate(metadata)]
            summary = metrics(outputs, thresholds)
            summary["subsets"] = {key: metrics([r for r in outputs if r["subset"] == key], thresholds)
                                  for key in sorted({r["subset"] for r in outputs}) if key != "all"}
            write(args.output / f"{name}-predictions.json", outputs)
            write(args.output / f"{name}-metrics.json", summary)
    finally:
        defense.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--policies", type=Path, default=Path("qa-paired-guard-in-domain/policies.json"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
