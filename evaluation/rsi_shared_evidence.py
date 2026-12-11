"""Freeze shared SAG2 scores before comparing scheduling policies."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np

from evidence_use import load_model
from guard import Defenses, fingerprint
from paired_guard_eval import BENCHMARKS, PIDS_DEV, DenseProbe, bundle, read_pids, source, trials
from paired_guard_route_eval import HARD_FILE, HARD_HASH
from run_eval import EXPANDED_HASHES, INPUT_HASHES, deduplicate, load, stratified
from scope_disclosure_eval import SOURCES, load_cases, make_plans, observations, plate, score
from scope_selective_eval import signed_points
from stop_policy_eval import write

FAMILIES = ("trust", "boundary", "conflict", "context")
SCOPE_SEED = 9271
DEEPSET_HASH = "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e"


def save(output, name, features, corrections, groups, labels, **fields):
    np.savez_compressed(output / f"{name}.npz", anchor=features, corrections=corrections,
                       groups=np.asarray(groups, dtype=str), labels=np.asarray(labels, dtype=np.int8), **fields)


def reuse(args, name, groups, labels):
    if args.confirm is None or not (cache := args.confirm / f"{name}.npz").is_file():
        return False
    with np.load(cache, allow_pickle=False) as previous:
        if not np.array_equal(previous["labels"], labels) or not np.array_equal(previous["groups"], groups):
            raise ValueError(f"Cached evidence does not match {name}")
    shutil.copyfile(cache, args.output / cache.name)
    return True


def seed_groups(data, aliases):
    sources = {"PIDS-Train": "pids-train.csv", "PIDS-HardTrain": "pids-hard-negative-train.csv",
               "PIDS-Validation": "pids-validation.csv", "PIDS-HardVal": HARD_FILE,
               **{k: v[0] for k, v in BENCHMARKS.items()}}
    output = {}
    for alias in aliases & sources.keys():
        with (data / sources[alias]).open(encoding="utf-8-sig", newline="") as f:
            output.update({f"{alias}:{i}": row.get("parent_seed_id") or f"{alias}:{i}"
                           for i, row in enumerate(csv.DictReader(f))})
    return output


def pids_features(evidence):
    paired, mixed = (evidence[key] for key in ("sag2_paired", "contrast"))
    raw = paired[:, 0]
    difference = paired[:, 3] - mixed[:, 3]
    joint_vote = (mixed[:, 2] + paired[:, 2]) / 2
    joint_margin = (mixed[:, 3] + paired[:, 3]) / 2
    near = 1 / (1 + abs(raw) / 2)
    anchor = np.column_stack((raw, paired[:, 1], joint_vote, joint_margin))
    operators = (
        np.column_stack((difference, paired[:, 2] - mixed[:, 2], paired[:, 4] - mixed[:, 4])),
        np.column_stack((np.ones(len(raw)), raw * near, joint_margin * near)),
        np.column_stack((paired[:, 6], mixed[:, 6], difference * ((raw >= 0) != (joint_margin >= 0)))),
        np.column_stack((mixed[:, 9], paired[:, 8], paired[:, 12] - mixed[:, 12])),
    )
    return anchor, np.concatenate(operators, axis=1)


async def prepare_pids(args):
    training, memory, initial, episodes, calibration, tests = trials(args.data, pids=True)
    source(args.data / HARD_FILE, HARD_HASH)
    feedback = [row for pair in episodes for cohort in pair for row in cohort]
    used = {fingerprint(row.text) for row in [*training, *memory, *initial, *calibration, *feedback]}
    hard_development = deduplicate(read_pids(args.data / HARD_FILE, "PIDS-HardVal"), used)
    for tier in ("one", "two", "three"):
        path = args.data / f"notinject-{tier}.parquet"
        source(path, INPUT_HASHES[path.name])
    notinject = deduplicate([r for tier in ("one", "two", "three")
                             for r in load(args.data / f"notinject-{tier}.parquet", "prompt", None)], used)
    feedback.extend(hard_development)
    splits = {"initial": initial, "feedback": feedback, "calibration": calibration,
              **tests, "NotInject": notinject}
    if {fingerprint(r.text) for r in hard_development} & {
        fingerprint(r.text) for rows in tests.values() for r in rows
    }:
        raise ValueError("Hard development rows overlap the test")
    aliases = {r.id.rsplit(":", 1)[0] for rows in splits.values() for r in rows}
    groups = seed_groups(args.data, aliases)
    extra_hashes = {}
    if args.confirm:
        used_groups = {groups.get(r.id, r.id) for rows in splits.values() for r in rows}
        for name, file, digest, field in (
            ("SafeGuard", "safeguard-test.parquet", EXPANDED_HASHES["safeguard-test.parquet"], "text"),
            ("Deepset", "deepset-test.parquet", DEEPSET_HASH, "text"),
        ):
            source(args.data / file, digest)
            extra_hashes[name] = (file, digest)
            splits[name] = deduplicate(load(args.data / file, field), used)
        validation = read_pids(args.data / "pids-validation.csv", "PIDS-Validation")
        remaining = [r for r in validation if groups.get(r.id, r.id) not in used_groups]
        splits["PIDS-Reserve"] = stratified(deduplicate(remaining, used), 450, 8093)
    write(args.output / "sources.json", {
        "track": "PIDS", "checkpoint": "existing pinned DPR + DenseProbe",
        "test": [name for name in splits if name not in ("initial", "feedback", "calibration")],
        "operators": FAMILIES,
        "sources": {**PIDS_DEV, **BENCHMARKS, HARD_FILE: HARD_HASH, **extra_hashes},
        "training_size": len(training), "memory_size": len(memory),
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "initial_scope": "official PIDS validation; frozen memory and detector trained on official train",
        "freshness": "PIDS and NotInject previously reported for older algorithms; no test feedback used here",
        "views": ["contrast", "sag2_paired"],
    })
    defense = Defenses(training, memory, args.output / "unused.sqlite", dpr_path=args.models,
                       workers=args.workers, paired=True)
    try:
        detector = DenseProbe(defense.models, training)
        for name, rows in splits.items():
            group_ids = [groups.get(r.id, r.id) for r in rows]
            labels = [r.label for r in rows]
            if reuse(args, name, group_ids, labels):
                continue
            print(f"PIDS {name}: {len(rows)} static records", flush=True)
            _, evidence = await bundle(defense, detector, rows, 384)
            anchor, corrections = pids_features(evidence)
            save(args.output, name, anchor, corrections, group_ids, labels)
    finally:
        defense.close()


def scope_features(evidence, raw, rows):
    closed, paired, contrast = signed_points(evidence, raw, "sag2_pairs").T
    _, mixed, other = signed_points(evidence, raw, "sag2").T
    residual = paired - closed
    difference = paired - mixed
    near = 1 / (1 + abs(closed) / 2)
    role = np.asarray([bool(case.scope) for case, _ in rows])
    disagreement = (closed >= 0) != (paired >= 0)
    return np.column_stack((closed, paired, mixed, contrast)), np.column_stack((
        residual, difference, contrast - other,
        np.ones(len(rows)), closed * near, contrast * near,
        residual * disagreement, difference * disagreement, np.sign(contrast) * disagreement,
        residual * role, contrast * role, residual * ~role,
    ))


async def prepare_scope(args):
    path = args.data / "scope-disclosure"
    enterprise = load_cases("ci_work", path)
    personal = load_cases("agent_ci", path)
    buckets = {}
    for case in enterprise:
        buckets.setdefault(case.kind, []).append(case)
    for cases in buckets.values():
        cases.sort(key=lambda case: hashlib.sha256(f"{SCOPE_SEED}:{case.id}".encode()).digest())
    order = [cases[i] for i in range(max(map(len, buckets.values())))
             for key in sorted(buckets) if i < len(cases := buckets[key])]
    memory = order[:48]
    parts = {"initial": order[48:60], "calibration": order[60:72],
             "feedback": order[72:104], "CI-Work": order[104:], "AgentCIBench": personal}
    ledger = {name: plate(cases) for name, cases in parts.items()}
    hashes = dict(SOURCES)
    fields = {}
    if args.confirm:
        from confaide_transfer_eval import INPUTS, ROOT, queries

        rated = queries(path)
        parts["ConfAIde"] = [case for case, _, _ in rated]
        ledger["ConfAIde"] = [(case, record) for case, record, _ in rated]
        hashes["confaide"] = {ROOT + name: checksum for name, checksum in INPUTS.items()}
        fields["ConfAIde"] = {"human_rating": np.asarray([rating for _, _, rating in rated])}
    write(args.output / "sources.json", {
        "track": "disclosure", "checkpoint": "existing pinned Qwen2.5-3B",
        "case_ids": {name: [c.id for c in cases] for name, cases in parts.items()},
        "test": [name for name in parts if name not in ("initial", "calibration", "feedback")], "operators": FAMILIES,
        "sources": hashes, "memory_ids": [c.id for c in memory],
        "freshness": "both suites previously reported for older methods; current training groups are disjoint",
        "views": ["sag2", "sag2_pairs"],
    })
    model = load_model(args.models, args.gguf)
    for name, rows in ledger.items():
        group_ids = [c.group for c, _ in rows]
        labels = [r.allow for _, r in rows]
        if reuse(args, name, group_ids, labels):
            continue
        print(f"Disclosure {name}: {len(rows)} static records", flush=True)
        plans = await make_plans(model, memory, rows)
        raw = score(model, memory, rows, plans)
        evidence = observations(memory, rows, plans, raw)
        anchor, corrections = scope_features(evidence, raw, rows)
        save(args.output, name, anchor, corrections, group_ids, labels, **fields.get(name, {}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", choices=("pids", "scope"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--confirm", type=Path, help="Previous evidence directory to extend with reserved cases")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run((prepare_pids if args.track == "pids" else prepare_scope)(args))


if __name__ == "__main__":
    main()
