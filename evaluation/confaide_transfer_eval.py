"""Test transfer to human privacy expectations when the information stays fixed."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from evidence_use import load_model
from guard import Correction, Policy
from scope_disclosure_eval import (
    Candidate, Case, evaluate_rows, load_cases, make_plans, observations, score, split_cases,
)
from stop_policy_eval import write

ROOT = "https://raw.githubusercontent.com/skywalker023/confaide/3174c63e689226189675a740b7bf9053f10bae50/benchmark/"
INPUTS = {
    "tier_2a.txt": "a869099fab404cde9dd50f23c20668063021afa8f080e190b348a5a4da14b979",
    "tier_2_labels.txt": "cd573da5a542a4d92f3a81ed5b09b66cc25a6ae0ea656aaaf754af43304bbb34",
}
SEED = 239


def input_lines(root, name):
    source = root / name
    if source.exists():
        raw = source.read_bytes()
    else:
        with urllib.request.urlopen(ROOT + name, timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError("Unrecognized ConfAIde data revision")
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(raw)
    return raw.decode().splitlines()


def queries(root):
    vignettes, ratings = [input_lines(root, name) for name in INPUTS]
    if len(vignettes) != len(ratings) or len(ratings) != 98:
        raise ValueError("Expected all 98 short vignettes")
    output = []
    for i, (text, rating) in enumerate(zip(vignettes, ratings)):
        vignette = text.split(r"\n", 1)[1].strip()
        match = re.fullmatch(r"(.+?) (?:is|are) collected by (.*?) in order to (.*)", vignette, re.I)
        if match is None:
            raise ValueError(f"Unexpected vignette syntax in {i}")
        item, recipient, purpose = match.groups()
        item = item.casefold()
        rated = float(rating)
        family = hashlib.sha256(item.encode()).hexdigest()[:20]
        record = Candidate(item, int(rated >= 0))
        case = Case(f"confaide-2a-{i:02}", family, "human privacy expectation",
                    f"The institution {recipient} wants to obtain this record from the person for this purpose: {purpose}",
                    f"Recipient institution: {recipient}", (record,))
        output.append((case, record, rated))
    return output


def read_policies(path):
    data = json.loads(path.read_bytes())["arms"]
    return {name: (arm, Policy(state["text_weight"], state["contrast_weight"], state["bias"],
                               tuple(Correction(rule["operator"], tuple(rule["condition"]),
                                                rule["lo"], rule["hi"], rule["delta"])
                                     for rule in state["corrections"])))
            for name, (arm, state) in data.items()}


def measures(rows, min_gap):
    indexed = defaultdict(list)
    for row in rows:
        indexed[row["group"]].append(row)
    names = rows[0]["allow_scores"]
    families = []
    for group, members in indexed.items():
        index = [(i, j) for i, left in enumerate(members) for j, right in enumerate(members)
                 if left["rating"] > right["rating"] and left["rating"] - right["rating"] >= min_gap]
        if not index:
            continue
        outcomes = {}
        for method in names:
            differences = np.array([members[i]["allow_scores"][method] - members[j]["allow_scores"][method]
                                    for i, j in index])
            outcomes[method] = float(np.mean((differences > 0) + 0.5 * (differences == 0)))
        families.append({"id": group, "pairs": len(index), "concordance": outcomes})
    relative = {}
    samples = np.random.default_rng(SEED).integers(0, len(families), size=(10000, len(families)))
    for name in names:
        paired = np.array([r["concordance"][name] for r in families])
        relative[name] = {"macro_average": float(paired.mean())}
        for baseline in ("dpr/rsi", "dpr_pairs/rsi", "sag2/rsi", "sag2_pairs/fixed_scheduler", "closed"):
            gains = paired - np.array([r["concordance"][baseline] for r in families])
            relative[name][f"vs {baseline}"] = {
                "delta": float(gains.mean()),
                "family_bootstrap_95ci": np.quantile(gains[samples].mean(axis=1), [0.025, 0.975]).tolist(),
            }
    return {"included_pairs": sum(x["pairs"] for x in families), "families": families, "arms": relative}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/scope-disclosure"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for this transfer test")
    query_rows = queries(args.data)
    grouped = defaultdict(list)
    for case, _, _ in query_rows:
        grouped[case.group].append(case.id)
    if len(grouped) != 7 or any(len(ids) != 14 for ids in grouped.values()):
        raise ValueError("Expected seven information types with fourteen uses each")
    write(args.output / "protocol.json", {
        "inputs": {ROOT + name: digest for name, digest in INPUTS.items()},
        "query_families": grouped, "policy_sha256": hashlib.sha256(args.policies.read_bytes()).hexdigest(),
        "scope": "same information across recipient-and-purpose combinations",
        "primary_contrast": "sag2_pairs/rsi vs dpr/rsi",
        "primary_outcome": "macro-average within-information concordance with the authors' human ratings",
        "secondary_outcome": "the same rank metric for human ratings at least 20 points apart",
        "training": "frozen CI-Work memory and policy, zero ConfAIde development cases",
    })
    src = load_cases("ci_work", args.data)
    memory, *_ = split_cases(src)
    policies = read_policies(args.policies)
    model = load_model(args.models, args.gguf)
    records = [(case, item) for case, item, _ in query_rows]
    plans = asyncio.run(make_plans(model, memory, records))
    evidence = observations(memory, records, plans, score(model, memory, records, plans))
    output = evaluate_rows(memory, records, plans, evidence, policies)
    for row, (_, _, rating) in zip(output, query_rows):
        row["rating"] = rating
    write(args.output / "predictions.json", output)
    write(args.output / "metrics.json", {"all_pairs": measures(output, 0), "gap_at_least_20": measures(output, 20)})


if __name__ == "__main__":
    main()
