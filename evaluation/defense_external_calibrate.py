"""Evaluate whole defenses after equal amounts of labeled domain feedback."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from defense_external_eval import ARMS, SOURCES, checksum, cohorts, external_rows, metrics, used_texts
from guard import Defenses, Record, fingerprint
from paired_guard_eval import DenseProbe, Router, bundle, cutoffs, logistic, sensitivity_cutoffs, source, trials
from paired_guard_route_eval import unpack
from stop_policy_eval import read, write

VALIDATION = {
    "Agentic-5K": ("Agentic-5K-validation.parquet", "data/validation.parquet",
                   "e21a7ee7e2e6a12a424c8c8490aae3d9c18aab3d67765e2e997813d1c148d213"),
    "S-Labs": ("S-Labs-validation.csv", "data/validation.csv",
               "c7d14d24a14dd30a37ebe0de928b8ccdcdf6639c3c2e830b59561e2dd5fb7b55"),
}
SEED = 61479
MOVES = (
    ("model", (0, 1, 14)),
    ("precedents", (0, 1, 2, 3, 4, 5, 14)),
    ("conflict", (0, 1, 3, 6, 7, 14)),
    ("context", (0, 1, 3, 8, 9, 10, 11, 12, 14)),
)
BLENDS = (0.25, 0.50, 0.75, 1.0)


def reserve(data, name, unavailable):
    stem, _, digest = VALIDATION[name]
    path = data / "defense-external" / stem
    source(path, digest)
    rows = external_rows(path)
    groups = defaultdict(set)
    for row in rows:
        groups[fingerprint(row["text"])].add(int(row["label"]))
    out = []
    used = unavailable.copy()
    for index, row in enumerate(rows):
        key = fingerprint(row["text"])
        if key in used or len(groups[key]) > 1 or not row["text"].strip():
            continue
        used.add(key)
        out.append(Record(f"validation:{name}:{index}", row["text"], int(row["label"]), name))
    return out


def stream(rows):
    # Seven disjoint windows, with labels balanced by the official binary targets.
    by_class = [[r for r in rows if r.label == label] for label in (0, 1)]
    slots = [[] for _ in range(7)]
    for part in by_class:
        order = sorted(part, key=lambda r: hashlib.sha256(f"{SEED}:{r.id}".encode()).digest())
        if len(order) < 120:
            raise ValueError("Insufficient independent target-domain labels")
        stop = int(0.30 * len(order))
        slots[-1].extend(order[:stop])
        for index, block in enumerate(np.array_split(order[stop:], 6)):
            slots[index].extend(block.tolist())
    return [r for window in slots for r in window], np.cumsum([0, *(len(x) for x in slots)])


def criterion(z, y):
    return (0.55 * roc_auc_score(y, z, max_fpr=0.05)
            + 0.25 * roc_auc_score(y, z, max_fpr=0.10)
            + 0.20 * roc_auc_score(y, z))


def vectors(obs, router):
    old = router.scores(obs)
    # Curvature and signed retrieval signals remain separate from the original score.
    return np.column_stack((obs, old ** 2 / (1.0 + old ** 2), old))


def project(x, repairs):
    result = x[:, -1]
    for model, strength in repairs:
        result = (1 - strength) * result + strength * model.scores(x)
    return result


def evolve(x, y, boundaries):
    heard, checked, changes, journal = [], [], [], []
    history = {name: [] for name, _ in MOVES}
    for turn in range(3):
        a, b, c = boundaries[2 * turn:2 * turn + 3]
        heard.extend(range(a, b))
        current = list(range(b, c))
        checked.extend(current)
        proposals = []
        for tag, cols in MOVES:
            fit = logistic(x[heard], y[heard], cols)
            blend = max(BLENDS, key=lambda weight: criterion(
                project(x[heard], [*changes, (fit, weight)]), y[heard]))
            potential = criterion(project(x[heard], [*changes, (fit, blend)]), y[heard])
            prior = sum(history[tag]) / (2 + len(history[tag]))
            proposals.append((potential + 0.25 * prior, tag, fit, blend))
        _, name, model, strength = max(proposals, key=lambda item: item[0])
        candidate = [*changes, (model, strength)]
        forward = criterion(project(x[current], candidate), y[current]) - criterion(
            project(x[current], changes), y[current])
        pooled = criterion(project(x[checked], candidate), y[checked]) - criterion(
            project(x[checked], changes), y[checked])
        history[name].append(forward)
        accepted = forward >= 0.002 and pooled >= 0.001
        if accepted:
            changes = candidate
        journal.append({"round": turn + 1, "operator": name, "strength": strength,
                        "forward_gain": forward, "pooled_gain": pooled, "accepted": bool(accepted)})
    return changes, journal


def profile(score, y):
    return cutoffs(score, y) | sensitivity_cutoffs(score, y)


async def run(args):
    base, selection = read(args.policies), read(args.frozen / "protocol.json")
    if selection["source_policy_sha256"] != checksum(args.policies):
        raise ValueError("External confirmation policies differ")
    chosen, _ = cohorts(args.data)
    seen = used_texts(args.data) | {fingerprint(r.text) for items, _ in chosen.values() for r in items}
    streams = {name: stream(reserve(args.data, name, seen)) for name in VALIDATION}
    for name, (rows, _) in streams.items():
        expected = [r["id"] for r in chosen[name][1]]
        if expected != selection["suites"][name]["ids"]:
            raise ValueError("Test IDs changed after the frozen external evaluation")
    write(args.output / "protocol.json", {
        "base_policy_sha256": checksum(args.policies), "anchor_evaluator_sha256": checksum(Path(__file__)),
        "previous_protocol_sha256": checksum(args.frozen / "protocol.json"),
        "validation": {n: {"dataset": SOURCES[n][1], "revision": SOURCES[n][2],
                           "asset": VALIDATION[n][1], "sha256": VALIDATION[n][2],
                           "ordered_ids": [r.id for r in rows], "boundaries": ids.tolist()}
                       for n, (rows, ids) in streams.items()},
        "same_budgets": {
            "retrieval": "identical four-evidence and 24 candidate budget with frozen case bank and detector",
            "learning": "equal labeled examples; three forward gates; four feature groups, four blend weights",
        },
        "primary": "both false-positive and missed-risk rates with 5% new-domain validation false-positive calibration",
        "secondary": "1%, 90% sensitivity and low-FPR ranking; threshold-only recalibration of both frozen arms",
        "unchanged_corpus": "same external held-out text cohorts; calibration never reads test scores or test labels",
    })
    fit = {}
    for arm, key in ARMS.items():
        view, row = base["policies"][key]
        fit[arm] = (view, Router(unpack(row["first"]), tuple((unpack(f), w) for f, w in row["revisions"])))
    train, memory, *_ = trials(args.data, pids=True)
    defense = Defenses(train, memory, args.output / "unused.sqlite", dpr_path=args.models,
                       workers=args.workers, paired=True)
    try:
        detector = DenseProbe(defense.models, train)
        frozen = {}
        for name, (rows, ids) in streams.items():
            print(f"Adjudicated feedback for {name}: {len(rows)} rows", flush=True)
            _, val = await bundle(defense, detector, rows, 384)
            y = np.asarray([r.label for r in rows])
            cal = slice(ids[-2], ids[-1])
            thresholds, old_thresholds, learned, traces = {}, {}, {}, {}
            for arm, (view, router) in fit.items():
                x = vectors(val[view], router)
                repairs, journal = evolve(x, y, ids)
                thresholds[arm] = profile(project(x[cal], repairs), y[cal])
                old_thresholds[arm] = profile(x[cal, -1], y[cal])
                learned[arm], traces[arm] = repairs, journal
            frozen[name] = (thresholds, old_thresholds, learned)
            write(args.output / f"{name}-frozen.json", {
                "thresholds": thresholds, "threshold_only": old_thresholds,
                "history": traces, "feedback_rows": int(ids[-2]), "calibration_rows": int(len(rows) - ids[-2]),
                "accepted_repairs": {a: [[asdict(model), strength] for model, strength in changes]
                                     for a, changes in learned.items()},
            })
        for name in streams:
            thresholds, original, learned = frozen[name]
            records, meta = chosen[name]
            previous = read(args.frozen / f"{name}-predictions.json")
            if [(r["id"], r["label"]) for r in previous] != [(r["id"], r["label"]) for r in meta]:
                raise ValueError("Test identities differ from the first run")
            print(f"Scoring {name} with frozen feedback rules", flush=True)
            _, obs = await bundle(defense, detector, records, 384)
            new = {}
            for arm, (view, router) in fit.items():
                x = vectors(obs[view], router)
                if not np.allclose(x[:, -1], [r["scores"][arm] for r in previous], atol=1e-4, rtol=1e-5):
                    raise ValueError(f"Original score replay differs for {name} {arm}")
                new[arm] = project(x, learned[arm])
            outputs = [{**row, "scores": {a: float(z[i]) for a, z in new.items()}} for i, row in enumerate(meta)]
            write(args.output / f"{name}-predictions.json", outputs)
            write(args.output / f"{name}-metrics.json", {
                "threshold_only": metrics(previous, original), "feedback_updated": metrics(outputs, thresholds),
            })
    finally:
        defense.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--policies", type=Path, default=Path("qa-paired-guard-in-domain/policies.json"))
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
