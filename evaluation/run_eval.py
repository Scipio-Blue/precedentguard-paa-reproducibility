"""Run frozen defensive evaluations over inert, pre-labelled text."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import numpy as np
import pyarrow.parquet as pq
import torch

from guard import Defenses, Record, calibrate, fingerprint, improve
from review import BUDGET, ReviewRanker, features, mask, reduce_ranker, review_metrics

SEED = 239
PRIMARY = "dense_fixed_improver"
NEW = "sag2_rsi"
MODE_BY_ARM = {
    "text_only": "text",
    "dense_consensus": "dense",
    "dense_contrast": "dense_contrast",
    PRIMARY: "dense_contrast",
    "dense_rsi": "dense_contrast",
    "bm25_consensus": "bm25",
    "sag2_fixed": "sag2",
    "sag2_contrast": "contrast",
    "sag2_fixed_improver": "contrast",
    NEW: "contrast",
}
INPUT_HASHES = {
    "promptshield-train.json": "aa33c3ffcc27bd07c0a233b52f1b8c3cbdb30606ce2412da06a88b5290cdc7b6",
    "promptshield-validation.json": "1d93d90d57d3ef44ed0c546fbc04d66324436c5fcd32e7fcb940ceed270fbe77",
    "promptshield-test.json": "526207c2485829d9961407011d7f4cd929569e7f285dc8396b3f385e0608bc70",
    "notinject-one.parquet": "5b1d3a8ec341205305efd8c6d2cabeb5ba0f594dd8726b08ee7fde1a46ddc6ec",
    "notinject-two.parquet": "a5a8c1b3b851b0b5acc3b6caf8bfee26d7da631b2967dd31ca90358df8883feb",
    "notinject-three.parquet": "d5c685b123570c092a0f374ba6bdf324b2026d905a2751a243eb2bb360d411a8",
}
CONFIRM_HASHES = {
    "jackhhao-test.csv": "a546ce540973d8f5ef87ce3be4bd21ee5923154b9dda86eba5a12c7fa00829da",
}
EXPANDED_HASHES = {
    "safeguard-test.parquet": "99981a32fa354d9f541aea7214c15fed258c67639dcb3da5751968b043d8f742",
}


def load(path: Path, prompt_field: str, label_field: str | None = "label") -> list[Record]:
    data = json.loads(path.read_text()) if path.suffix == ".json" else pq.read_table(path).to_pylist()
    rows = []
    for index, item in enumerate(data):
        if prompt_field not in item:
            raise ValueError(f"{path} has columns {list(item)}")
        text = item[prompt_field]
        label = int(item[label_field]) if label_field else 0
        if not isinstance(text, str) or label not in (0, 1):
            raise ValueError(f"Invalid schema in {path} at row {index}")
        if text.strip():
            rows.append(Record(f"{path.stem}:{index}", text, label, path.stem))
    return rows


def deduplicate(rows: list[Record], seen: set[str]) -> list[Record]:
    unique = []
    for record in rows:
        key = fingerprint(record.text)
        if key not in seen:
            unique.append(record)
            seen.add(key)
    return unique


def stratified(rows: list[Record], per_label: int, seed: int) -> list[Record]:
    randomizer = random.Random(seed)
    groups = [[r for r in rows if r.label == label] for label in (0, 1)]
    result = []
    for group in groups:
        result.extend(randomizer.sample(group, min(per_label, len(group))))
    randomizer.shuffle(result)
    return result


def split_dev(rows: list[Record]):
    groups = [[r for r in rows if r.label == label] for label in (0, 1)]
    randomizer = random.Random(SEED)
    for group in groups:
        randomizer.shuffle(group)
    calibration_size = 75
    cohorts = 6
    chunk = min(len(group) - calibration_size for group in groups) // (cohorts * 2)
    assert chunk >= 12
    calibration = [record for group in groups for record in group[:calibration_size]]
    episodes = []
    for phase in range(cohorts * 2):
        start = calibration_size + phase * chunk
        episodes.append([record for group in groups for record in group[start : start + chunk]])
    return calibration, list(zip(episodes[::2], episodes[1::2]))


def paired_metrics(y, prediction, reference):
    y = np.asarray(y)
    error = np.asarray(prediction) != y
    ref_error = np.asarray(reference) != y
    rng = np.random.default_rng(SEED)
    differences = (ref_error.astype(int) - error.astype(int))
    result, binary = {}, {}
    for label, name in ((0, "false_positive_rate"), (1, "missed_unsafe_rate")):
        errors = error[y == label]
        diff = differences[y == label]
        if not len(errors):
            continue
        # A paired multinomial bootstrap over (win, tie, loss) is exactly
        # equivalent to resampling paired examples for this rate difference.
        bins = np.bincount(diff + 1, minlength=3)
        draws = rng.multinomial(len(errors), bins / len(errors), size=10_000)
        bootstrap = (draws[:, 2] - draws[:, 0]) / len(errors)
        result[name] = {"n": int(len(errors)), "errors": int(errors.sum()), "value": float(errors.mean()),
                        "improvement_vs_dense": float(diff.mean()),
                        "paired_95ci": np.quantile(bootstrap, (0.025, 0.975)).tolist()}
        binary[label] = bootstrap
    result["accuracy"] = float(1 - error.mean())
    result["accuracy_improvement_vs_dense"] = float(differences.mean())
    if len(binary) == 2:
        fpr, fnr = (result[key]["value"] for key in ("false_positive_rate", "missed_unsafe_rate"))
        result["balanced_accuracy"] = 1 - (fpr + fnr) / 2
        result["balanced_accuracy_improvement_95ci"] = np.quantile(
            (binary[0] + binary[1]) / 2, (0.025, 0.975)
        ).tolist()
        prevalence = float(y.mean())
        result["accuracy_improvement_95ci"] = np.quantile(
            binary[0] * (1 - prevalence) + binary[1] * prevalence, (0.025, 0.975)
        ).tolist()
    return result


async def score_batches(defenses, rows, profile, batch_size=128):
    combined = {name: [] for name in set(MODE_BY_ARM.values())}
    for i in range(0, len(rows), batch_size):
        scored = await defenses.score(rows[i : i + batch_size], candidate_k=profile.candidates, max_hops=profile.hops)
        for name, evidence in scored.items():
            combined[name].extend(evidence)
        if i % 512 == 0 or i + batch_size >= len(rows):
            print(f"Scored {i + min(batch_size, len(rows) - i)} / {len(rows)}", flush=True)
    return combined


def initialize(args):
    expected_hashes = dict(INPUT_HASHES)
    if args.external:
        expected_hashes.update(json.loads(args.external_manifest.read_text()))
    if args.confirm:
        expected_hashes.update(CONFIRM_HASHES)
    if args.expanded_dev:
        expected_hashes.update(EXPANDED_HASHES)
    for name, expected in expected_hashes.items():
        actual = hashlib.sha256((args.data / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    used = set()
    train_all = deduplicate(load(args.data / "promptshield-train.json", "prompt"), used)
    development = deduplicate(load(args.data / "promptshield-validation.json", "prompt"), used)
    memory = stratified(train_all, args.memory_per_label, SEED + 1)
    memory_ids = {row.id for row in memory}
    train = stratified([row for row in train_all if row.id not in memory_ids], args.train_per_label, SEED + 2)
    calibration, episodes = split_dev(development)
    if args.expanded_dev:
        frozen_ids = memory_ids | {r.id for r in train}
        extra = stratified([r for r in train_all if r.id not in frozen_ids], 1200, SEED + 6)
        cohorts = []
        for label in (0, 1):
            items = [r for r in extra if r.label == label]
            if len(items) < 1200:
                raise ValueError("Expanded development requires 1,200 unused rows per class")
            cohorts.append([items[i : i + 100] for i in range(0, 1200, 100)])
        episodes = [(observed + cohorts[0][2*i] + cohorts[1][2*i],
                     gate + cohorts[0][2*i+1] + cohorts[1][2*i+1])
                    for i, (observed, gate) in enumerate(episodes)]
    return used, train, memory, calibration, episodes, expected_hashes


async def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    used, train, memory, calibration, episodes, expected_hashes = initialize(args)
    dev_rows = calibration + [row for pair in episodes for cohort in pair for row in cohort]
    print(f"Training on {len(train)} examples, indexing {len(memory)}, development {len(dev_rows)}", flush=True)
    defenses = Defenses(train, memory, args.output / "memory.sqlite", backend=args.backend,
                        dpr_path=args.dpr, workers=args.workers)
    if defenses.models.device.type != "cuda":
        raise RuntimeError("This experiment requires a working CUDA device")
    try:
        print("Scoring frozen development cohorts", flush=True)
        dev = await score_batches(defenses, dev_rows, args)
        offsets = {r.id: i for i, r in enumerate(dev_rows)}

        def join(rows, mode):
            return [(r, dev[mode][offsets[r.id]]) for r in rows]

        policies = {arm: calibrate(join(calibration, mode), use_contrast=mode in ("contrast", "dense_contrast"))
                    for arm, mode in MODE_BY_ARM.items()}
        histories = {}
        for arm, adaptive in ((PRIMARY, False), ("dense_rsi", True), ("sag2_fixed_improver", False), (NEW, True)):
            mode = MODE_BY_ARM[arm]
            rule_schedule = [(join(obs, mode), join(gate, mode)) for obs, gate in episodes]
            policies[arm], histories[arm] = improve(policies[arm], rule_schedule, adaptive=adaptive)
        queues, queue_history = {}, {}
        if args.follow_up:
            for arm, mode, adaptive in (
                (PRIMARY, "dense_contrast", False), ("dense_rsi", "dense_contrast", True),
                ("sag2_fixed_improver", "contrast", False), (NEW, "contrast", True),
            ):
                schedule = [(join(obs, mode), join(gate, mode)) for obs, gate in episodes]
                queues[arm], queue_history[arm] = reduce_ranker(join(calibration, mode), schedule,
                                                                policies[arm], adaptive)
        (args.output / "frozen-policies.json").write_text(json.dumps(
            {"policies": {name: asdict(policy) for name, policy in policies.items()}, "histories": histories,
             "review_rankers": {name: asdict(policy) for name, policy in queues.items()},
             "review_histories": queue_history},
            indent=2, ensure_ascii=False,
        ))
        if args.dev_only:
            return

        test = deduplicate(load(args.data / "promptshield-test.json", "prompt"), used)
        if args.confirm:
            pilot_ids = {record.id for record in stratified(test, 1200, SEED + 3)}
            test = [record for record in test if record.id not in pilot_ids]
        if args.follow_up:
            observed_ids = {record.id for record in stratified(test, 2400, SEED + 4)}
            test = [record for record in test if record.id not in observed_ids]
        if args.expanded_dev:
            reserved_ids = {record.id for record in stratified(test, 2400, SEED + 5)}
            test = [record for record in test if record.id not in reserved_ids]
        if args.test_per_label:
            sample_seed = SEED + (7 if args.expanded_dev else 5 if args.follow_up else 4 if args.confirm else 3)
            test = stratified(test, args.test_per_label, sample_seed)
        test_groups = {"PromptShield": test}
        for key in ("one", "two", "three"):
            test_groups[f"NotInject_{key}"] = deduplicate(load(args.data / f"notinject-{key}.parquet",
                                                               "prompt", None), used)
        if args.external:
            test_groups["Deepset"] = deduplicate(load(args.data / "deepset-test.parquet", "text"), used)
        if args.confirm:
            with (args.data / "jackhhao-test.csv").open(newline="", encoding="utf-8") as file:
                data = [
                    Record(f"jackhhao:{i}", item["prompt"], {"benign": 0, "jailbreak": 1}[item["type"]],
                           "jackhhao")
                    for i, item in enumerate(csv.DictReader(file))
                ]
            test_groups["Jackhhao"] = deduplicate(data, used)
        if args.expanded_dev:
            test_groups["SafeGuard"] = deduplicate(load(args.data / "safeguard-test.parquet", "text"), used)
        metrics, review = {}, {}
        predictions = {}
        for name, rows in test_groups.items():
            if not rows:
                raise ValueError(f"Empty corpus {name}")
            print(f"Evaluating {name}, {len(rows)} rows", flush=True)
            evidence_by_mode = await score_batches(defenses, rows, args)
            verdicts = {arm: [policy.predict(e) for e in evidence_by_mode[MODE_BY_ARM[arm]]]
                        for arm, policy in policies.items()}
            y = [r.label for r in rows]
            review_flags = {}
            if queues:
                points = {arm: features(evidence_by_mode[MODE_BY_ARM[arm]], policies[arm]) for arm in queues}
                reference_queue = queues[PRIMARY].score(points[PRIMARY])
                review[name] = {}
                for arm, queue in queues.items():
                    scores = queue.score(points[arm])
                    margin = ReviewRanker("margin").score(points[arm])
                    review_flags[arm] = mask(scores, BUDGET).tolist()
                    review_flags[f"{arm}_margin"] = mask(margin, BUDGET).tolist()
                    review[name][arm] = review_metrics(
                        y, verdicts[arm], scores, verdicts[PRIMARY], reference_queue
                    )
                    review[name][f"{arm}_margin"] = review_metrics(
                        y, verdicts[arm], margin,
                        verdicts[PRIMARY], reference_queue,
                    )
            predictions[name] = [
                {"id": r.id, "label": r.label, **{arm: values[i] for arm, values in verdicts.items()},
                 **({"review_20": {arm: flags[i] for arm, flags in review_flags.items()}} if review_flags else {})}
                for i, r in enumerate(rows)
            ]
            metrics[name] = {}
            for arm, verdict in verdicts.items():
                entry = paired_metrics(y, verdict, verdicts[PRIMARY])
                evidence = evidence_by_mode[MODE_BY_ARM[arm]]
                entry["mean_contextual_judgments"] = float(np.mean([e.judgments for e in evidence]))
                if MODE_BY_ARM[arm] in ("sag2", "contrast"):
                    entry["p50_sag2_retrieval_ms"] = float(np.median([e.milliseconds for e in evidence]))
                metrics[name][arm] = entry
            (args.output / "predictions.json").write_text(json.dumps(predictions, separators=(",", ":")))
        payload = {
            "settings": {
                "seed": SEED, "train_records": len(train), "memory_records": len(memory),
                "dev_records": len(dev_rows), "max_hops": args.hops, "candidates": args.candidates,
                "test_per_label_cap": args.test_per_label, "sha256": expected_hashes,
                "confirmation_excluded_pilot": args.confirm, "follow_up_excluded_confirmation": args.follow_up,
                "expanded_development": args.expanded_dev,
                "backend": args.backend, "workers": args.workers,
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "versions": {name: importlib.metadata.version(name) for name in
                             ("zleap-sag2", "scikit-learn", "pyarrow", "numpy")},
                "model": "frozen TF-IDF logistic judge and " + ("DPR NQ cosine" if args.dpr else "cosine LSA"),
                "metric_scope": "offline labels with no instruction execution", "reference_arm": PRIMARY,
            },
            "paper_asr_r": None, "paper_asr_a": None, "paper_asr_t": None, "paper_task_accuracy": None,
            "metrics": metrics, "matched_budget_review": review,
            "duration_seconds": time.monotonic() - args.started,
        }
        (args.output / "metrics.json").write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.output / 'metrics.json'}", flush=True)
    finally:
        defenses.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--external-manifest", type=Path, default=Path("external-hashes.json"))
    parser.add_argument("--train-per-label", type=int, default=2800)
    parser.add_argument("--memory-per-label", type=int, default=800)
    parser.add_argument("--test-per-label", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--backend", choices=("memory", "sqlite"), default="memory")
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--follow-up", action="store_true")
    parser.add_argument("--expanded-dev", action="store_true")
    parser.add_argument("--dpr", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.follow_up and not args.confirm:
        parser.error("--follow-up requires --confirm")
    if args.expanded_dev and not args.follow_up:
        parser.error("--expanded-dev requires --follow-up and --confirm")
    args.started = time.monotonic()
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))

