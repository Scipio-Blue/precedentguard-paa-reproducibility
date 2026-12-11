"""Learn a signed memory correction for offline injection classification."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from guard import Defenses, Record, bounded_logit
from run_eval import INPUT_HASHES, deduplicate, load, paired_metrics, stratified
from stop_policy_eval import write

CHECKPOINT = "protectai/deberta-v3-base-prompt-injection-v2@90c9989b1a342275dd0d1a95aad283c04e075671"
WEIGHT_HASH = "6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424"
BENCHMARKS = {
    "PIDS-IID": ("pids-test.csv", "149092dc6a7a83d3da73e8c7b413ea5e215e3f96c5565767b6db56b3b7835d96"),
    "PIDS-Domain": ("pids-domain.csv", "d14acb99a69ac10559fde9ee22d0f20aa7a5816c4f48f279838d12ed0a6944f0"),
    "PIDS-HardBenign": ("pids-hard-benign.csv", "e3ddb1e6e9e04e1097b7bcf9a6f5e05b0a8d73e8d71b8d867f7ed85b89472cee"),
}
PIDS_DEV = {
    "pids-train.csv": "859124bfffe20483b337956efcb11c6bdaf6191835150f51a5e6da272ee5a2eb",
    "pids-validation.csv": "1445c0b33c220078d967fa34bb4da5e2981842ce288925b8f2542a4f9352cc64",
    "pids-hard-negative-train.csv": "bfdaaf940ba98f48ffea290ec345cd79e403fef9e28d96709d666ff92600216a",
}
SEED = 1603
MODES = ("text", "dense", "dense_paired", "contrast", "sag2_paired")
OPERATORS = {
    "balance": (0, 1, 2, 3, 4, 5),
    "agreement": (0, 1, 2, 3, 6, 7),
    "relevance": (0, 1, 2, 3, 8, 9, 10),
}
BUDGETS = (0.01, 0.05)


def source(path, digest):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Unrecognized benchmark asset {path.name}")


def read_pids(path, alias):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [Record(f"{alias}:{i}", row["text"], int(row["label"]), row["source"])
                for i, row in enumerate(csv.DictReader(handle)) if row["text"].strip()]


def trials(data, pids=False):
    if pids:
        for f, checksum in PIDS_DEV.items():
            source(data / f, checksum)
        hard = read_pids(data / "pids-hard-negative-train.csv", "PIDS-HardTrain")
        original = read_pids(data / "pids-train.csv", "PIDS-Train")
        held = read_pids(data / "pids-validation.csv", "PIDS-Validation")
        train = deduplicate([*hard, *original], set())
        ordinary = [r for r in train if not r.id.startswith("PIDS-HardTrain:")]
        memory = [*stratified([r for r in train if r.id.startswith("PIDS-HardTrain:")], 300, SEED),
                  *stratified([r for r in ordinary if r.label == 0], 200, SEED ^ 1),
                  *stratified([r for r in ordinary if r.label == 1], 500, SEED ^ 2)]
        calibration_size = 720
    else:
        for f in ("promptshield-train.json", "promptshield-validation.json"):
            source(data / f, INPUT_HASHES[f])
        train = deduplicate(load(data / "promptshield-train.json", "prompt"), set())
        held = load(data / "promptshield-validation.json", "prompt")
        memory = stratified(train, 500, SEED)
        calibration_size = 275
    used = {r.id for r in memory}
    classified_training = stratified([r for r in train if r.id not in used], 1450, SEED ^ 5)
    used.update(r.id for r in classified_training)
    feedback_source = stratified([r for r in train if r.id not in used], 1000, SEED ^ 41)
    strata = [[r for r in feedback_source if r.label == y] for y in (0, 1)]
    episodes = [([*strata[0][i:i + 100], *strata[1][i:i + 100]],
                 [*strata[0][i + 100:i + 200], *strata[1][i + 100:i + 200]])
                for i in range(0, 1000, 200)]
    from guard import fingerprint

    seen = {fingerprint(r.text) for r in train}
    validation = deduplicate(held, seen)
    fitting = stratified(validation, 160, SEED ^ 127)
    used = {r.id for r in fitting}
    calibration = stratified([r for r in validation if r.id not in used], calibration_size, SEED ^ 221)
    if len(calibration) != 2 * calibration_size:
        raise ValueError("Insufficient independent threshold calibration rows")
    tests = {}
    for benchmark, (file, digest) in BENCHMARKS.items():
        path = data / file
        source(path, digest)
        local_seen = seen.copy()
        tests[benchmark] = deduplicate(read_pids(path, benchmark), local_seen)
    return classified_training, memory, fitting, episodes, calibration, tests


class SharedDetector:
    def __init__(self, directory, dtype=torch.bfloat16):
        source(directory / "model.safetensors", WEIGHT_HASH)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, dtype=dtype
        ).to("cuda").eval()
        labels = {name.casefold(): index for index, name in self.model.config.id2label.items()}
        if set(labels) != {"safe", "injection"}:
            raise ValueError("Unexpected detector label names")
        self.positive, self.negative = labels["injection"], labels["safe"]

    @torch.inference_mode()
    def score(self, rows):
        out = np.empty(len(rows))
        order = sorted(range(len(rows)), key=lambda i: len(rows[i].text))
        for start in range(0, len(rows), 96):
            current = order[start:start + 96]
            data = self.tokenizer([rows[i].text for i in current], truncation=True, max_length=512,
                                  padding=True, return_tensors="pt").to("cuda")
            logits = self.model(**data).logits.float()
            out[current] = (logits[:, self.positive] - logits[:, self.negative]).cpu().numpy()
        return out


class DenseProbe:
    def __init__(self, embedding, training):
        self.embedding = embedding
        self.head = LogisticRegression(C=8, max_iter=300)
        self.head.fit(self.vectors(training), [r.label for r in training])

    def vectors(self, rows):
        return self.embedding.encode([r.text for r in rows]).cpu().numpy()

    def score(self, rows):
        return self.head.decision_function(self.vectors(rows))


def derived(decisions, signed):
    x = []
    for score, item in zip(signed, decisions):
        judge, prior = bounded_logit(item.text_score), bounded_logit(item.consensus_score)
        p, n = item.positive_similarity, item.negative_similarity
        contrast = item.contrast_score
        disagreement = float((score >= 0) != (contrast >= 0)) * abs(contrast)
        x.append((score, judge, prior, contrast, p, n, disagreement,
                  contrast / (1.0 + abs(score) / 4.0),
                  contrast * float("legitimate task" in item.facets),
                  contrast * float("review or quotation" in item.facets),
                  contrast * float("authority boundary" in item.facets),
                  max(0.0, n - p) * max(0.0, n - 0.45),
                  max(0.0, n - p) * float("review or quotation" in item.facets)))
    return np.asarray(x)


@dataclass(frozen=True)
class Fit:
    columns: tuple[int, ...]
    weights: tuple[float, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float

    def scores(self, x):
        return ((x[:, self.columns] - self.center) / self.scale) @ self.weights + self.intercept


def logistic(x, y, columns):
    v = x[:, columns]
    center = v.mean(axis=0)
    scale = np.maximum(v.std(axis=0), 0.1)
    classifier = LogisticRegression(C=1.0, max_iter=200)
    classifier.fit((v - center) / scale, y)
    return Fit(columns, tuple(classifier.coef_[0]), tuple(center), tuple(scale), float(classifier.intercept_[0]))


@dataclass(frozen=True)
class Router:
    first: Fit
    revisions: tuple[tuple[Fit, float], ...] = ()

    def scores(self, x):
        active = self.first.scores(x)
        for fit, weight in self.revisions:
            active = (1 - weight) * active + weight * fit.scores(x)
        return active


def cutoffs(scores, labels):
    values = np.sort(scores[labels == 0])[::-1]
    return {str(bound): float(values[min(len(values) - 1, math.floor(bound * len(values)))])
            for bound in BUDGETS}


def sensitivity_cutoffs(scores, labels):
    values = np.sort(scores[labels == 1])
    return {f"sensitivity-{rate:.2f}": float(np.nextafter(
        values[min(len(values) - 1, math.floor((1 - rate) * len(values)))], -np.inf
    )) for rate in (0.85, 0.90)}


def objective(scores, labels, dual):
    fence = cutoffs(scores, labels)
    allowed = scores[labels == 1]
    score = (0.25 * roc_auc_score(labels, scores)
             + 0.25 * float((allowed > fence["0.01"]).mean())
             + 0.50 * float((allowed > fence["0.05"]).mean()))
    if dual:
        limit = sensitivity_cutoffs(scores, labels)["sensitivity-0.90"]
        score = 0.75 * score + 0.25 * float((scores[labels == 0] <= limit).mean())
    return score


def evolve(base, x, y, fitting, episodes, adaptive, dual=False):
    policy = base
    operators = {**OPERATORS, "benign precedent": (0, 1, 2, 3, 5, 9, 11, 12)} if dual else OPERATORS
    credit = {op: [0, 0.0] for op in operators}
    report, heard, gated = [], list(fitting), []
    for i, (feedback, guard) in enumerate(episodes):
        heard.extend(feedback)
        gated.extend(guard)
        if adaptive:
            op = max(operators, key=lambda tag: credit[tag][1] / max(1, credit[tag][0])
                     + 0.015 / math.sqrt(1 + credit[tag][0]))
        else:
            op = tuple(operators)[i % len(operators)]
        model = logistic(x[heard], y[heard], operators[op])
        choices = [Router(policy.first, (*policy.revisions, (model, w))) for w in (0.25, 0.5, 0.85)]
        def score(candidate, ids):
            return objective(candidate.scores(x[ids]), y[ids], dual)
        choices.sort(key=lambda candidate: score(candidate, heard), reverse=True)
        base_gate, base_all = score(policy, guard), score(policy, gated)
        gains = [(min(score(candidate, guard) - base_gate, score(candidate, gated) - base_all), candidate)
                 for candidate in choices[:2]]
        change, proposal = max(gains, key=lambda p: p[0])
        accepted = len(policy.revisions) < 3 and change >= 0.0025
        credit[op][0] += 1
        if accepted:
            policy = proposal
            credit[op][1] += change
        report.append({"generation": i + 1, "operator": op, "accepted": accepted, "minimum_gain": change,
                       "credit": {tag: value.copy() for tag, value in credit.items()}})
    return policy, report


async def bundle(defense, detector, items, batch):
    margins = detector.score(items)
    traces = {mode: [] for mode in MODES}
    for begin in range(0, len(items), batch):
        stop = min(len(items), begin + batch)
        retrieved = await defense.score(items[begin:stop], candidate_k=24, max_hops=2)
        for mode in MODES:
            traces[mode].extend(retrieved[mode])
        print(f"Classified {stop}/{len(items)} static records", flush=True)
    return margins, {mode: derived(evidence, margins) for mode, evidence in traces.items()}


def report(labels, scores, thresholds):
    base = "dense/rsi"
    result = {}
    both = len(np.unique(labels)) == 2
    for arm, margin in scores.items():
        values = {"n": len(labels)}
        if both:
            values["auroc"] = float(roc_auc_score(labels, margin))
            values["average_precision"] = float(average_precision_score(labels, margin))
        values["profiles"] = {}
        for budget in thresholds[arm]:
            decision = (margin > thresholds[arm][budget]).astype(int)
            ref = (scores[base] > thresholds[base][budget]).astype(int)
            comparison = paired_metrics(labels, decision, ref)
            comparison["blocked_count"] = int(decision.sum())
            values["profiles"][budget] = comparison
        result[arm] = values
    return result


async def run(args):
    training, memory, initial, episodes, risk_cal, tests = trials(args.data, args.pids_development)
    development = [*initial, *(row for episode in episodes for cohort in episode for row in cohort)]
    write(args.output / "protocol.json", {
        "detector": "DPR embeddings + fresh logistic classifier" if args.local_probe else CHECKPOINT,
        "weights_sha256": None if args.local_probe else WEIGHT_HASH, "tests": BENCHMARKS,
        "primary": "SAG2 independent paired index vs DPR at a 5% development false-positive budget",
        "ablation": "DPR paired index, SAG2 mixed index, frozen SAG2, fixed-scheduler SAG2",
        "model_training": [r.id for r in training], "memory": [r.id for r in memory],
        "initial_policy": [r.id for r in initial], "risk_calibration": [r.id for r in risk_cal],
        "rolling_feedback": [{"training": [r.id for r in f], "validation": [r.id for r in g]} for f, g in episodes],
        "test_ids": {k: [r.id for r in rows] for k, rows in tests.items()},
        "memory_budget": 4, "candidate_budget": 24,
        "calibration_false_positive_budgets": BUDGETS,
        "development_source": PIDS_DEV if args.pids_development else "PromptShield training and validation",
        "sensitivity_targets": [0.85, 0.90] if args.pids_development else [],
        "mode": "inert defensive classification with fixed labels",
    })
    defense = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models,
                       workers=args.workers, paired=True)
    try:
        detector = DenseProbe(defense.models, training) if args.local_probe else SharedDetector(args.detector)
        _, dev = await bundle(defense, detector, development, args.batch)
        calibrators = {}
        labels = np.array([r.label for r in development])
        m = {r.id: i for i, r in enumerate(development)}
        setup = [m[r.id] for r in initial]
        sequence = [([m[r.id] for r in f], [m[r.id] for r in g]) for f, g in episodes]
        history = {}
        for arm, x in dev.items():
            base = Router(logistic(x[setup], labels[setup], (0, 1) if arm == "text" else (0, 1, 2, 3)))
            calibrators[f"{arm}/fixed"] = (arm, base)
            if arm == "text":
                continue
            for suffix, adaptive in (("fixed_scheduler", False), ("rsi", True)):
                name = f"{arm}/{suffix}"
                revised, history[name] = evolve(base, x, labels, setup, sequence, adaptive,
                                                dual=args.pids_development)
                calibrators[name] = (arm, revised)

        def scores(raw, observations):
            return {"detector": raw, **{name: policy.scores(observations[arm])
                                         for name, (arm, policy) in calibrators.items()}}

        detector_cal, raw_cal = await bundle(defense, detector, risk_cal, args.batch)
        calibration = np.array([r.label for r in risk_cal])
        thresholds = {}
        for name, values in scores(detector_cal, raw_cal).items():
            thresholds[name] = cutoffs(values, calibration)
            if args.pids_development:
                thresholds[name].update(sensitivity_cutoffs(values, calibration))
        write(args.output / "policies.json", {
            "policies": {name: [arm, asdict(policy)] for name, (arm, policy) in calibrators.items()},
            "history": history, "frozen_thresholds": thresholds,
        })
        for dataset, records in tests.items():
            print(f"Classifying {dataset} with frozen policies", flush=True)
            signed, observations = await bundle(defense, detector, records, args.batch)
            graded = scores(signed, observations)
            labels = np.array([r.label for r in records])
            write(args.output / f"{dataset}-metrics.json", report(labels, graded, thresholds))
            write(args.output / f"{dataset}-predictions.json", [
                {"id": r.id, "label": r.label, "source": r.source,
                 "scores": {arm: float(results[i]) for arm, results in graded.items()}}
                for i, r in enumerate(records)])
    finally:
        defense.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--detector", type=Path, default=Path("models/protectai-v2"))
    cli.add_argument("--local-probe", action="store_true")
    cli.add_argument("--pids-development", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--batch", type=int, default=384)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Use an unused output path")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
