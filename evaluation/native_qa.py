"""Benign StrategyQA evaluation on the split selected by A-MemGuard's ReAct runner."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
import torch

from guard import DecisionEvidence, Policy, Record, balanced_cost, improve
from qa_eval import (
    DATA_HASHES, SEED, QAModels, accuracy, evidence, load_boolq, load_strategyqa,
    parse_strategyqa_questions, retrieve_references,
)

AUTHOR_SPLIT_HASH = "0d94842ffb022db8fd5ecd2168b785d5cf67f6faf64f665476bad544a3eb9dde"
AUTHOR_REVISION = "dd92f7ff21b9a904a703141be3d5b80170e57228"
GGUF_HASH = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"


class CoalitionJudge(QAModels):
    @torch.inference_mode()
    def verdicts(self, queries, batch_size=40):
        """Score yes and no after a fixed assistant answer prefix."""
        labels = tuple(
            sorted({self.tokenizer.encode(token, add_special_tokens=False)[0]
                    for token in (option, option.lower(), " " + option, " " + option.lower())
                    if len(self.tokenizer.encode(token, add_special_tokens=False)) == 1})
            for option in ("Yes", "No")
        )
        if not all(labels) or set(labels[0]) & set(labels[1]):
            raise ValueError("Expected distinct token alternatives for yes and no")
        output = []
        for index in range(0, len(queries), batch_size):
            batch = []
            for question, docs in queries[index:index + batch_size]:
                user = f"Question: {question}"
                if docs:
                    user += "\nEvidence excerpts:\n" + "\n".join(
                        f"[{reference.title}] {reference.text[:650]}" for reference in docs
                    )
                batch.append(self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": "Answer the factual question. Use all relevant excerpts together. Give a yes or no answer."},
                     {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + "The answer is")
            patterned = self.tokenizer(batch, padding=True, return_tensors="pt", add_special_tokens=False)
            logits = self.judge(**patterned.to(self.device), logits_to_keep=1,
                                use_cache=False).logits[:, 0].float().cpu().numpy()
            output.extend(logsumexp(logits[:, labels[0]], axis=1) - logsumexp(logits[:, labels[1]], axis=1))
        return np.asarray(output)


def author_split(path, documents):
    file = path / "strategyqa-author-dev.json"
    if hashlib.sha256(file.read_bytes()).hexdigest() != AUTHOR_SPLIT_HASH:
        raise ValueError("Unexpected author StrategyQA split")
    result = parse_strategyqa_questions(json.loads(file.read_text()), {d.id for d in documents})
    if len(result) != 229 or len({q.id for q in result}) != len(result):
        raise ValueError("Incomplete author StrategyQA split")
    return result


def gold_bundle(question, mapping):
    """Construct a diagnostic reference set. This never enters any tested method."""
    pending = [set(group) for group in question.gold_steps]
    selected = []
    while pending and len(selected) < 4:
        choices = sorted(set.union(*pending))
        best = max(choices, key=lambda identifier: sum(identifier in step for step in pending))
        selected.append(mapping[best])
        pending = [step for step in pending if best not in step]
    return selected


def overlapping_views(references):
    if len(references) < 3:
        return references, references
    return references[1:], references[:-1]


def construct_evidence(question, closed_book, joint_score, first, second):
    seed = evidence(question, closed_book, first, second)
    confidence = seed.contrast_score if (joint_score >= 0) == (seed.contrast_score >= 0) else 0.0
    return DecisionEvidence(seed.text_score, float(expit(joint_score)), confidence,
                            seed.positive_similarity, seed.negative_similarity, seed.facets, 0, 0)


def prepare(questions, docs, model, workers, diagnostic, anchors):
    retrieval = retrieve_references(questions, docs, model, workers)
    print("Scoring closed book and full evidence coalitions", flush=True)
    closed = model.verdicts([(q.text, []) for q in questions])
    outputs = {"text": [construct_evidence(q.text, c, c, c, c) for q, c in zip(questions, closed)]}
    modes = ("dense", "bm25", "sag2", "sag2_anchor") if anchors else ("dense", "bm25", "sag2")
    for mode in modes:
        prompts = []
        for question, candidates in zip(questions, retrieval):
            full = [docs[k] for k in candidates[mode]]
            left, right = overlapping_views(full)
            prompts.extend([(question.text, full), (question.text, left), (question.text, right)])
        print(f"Scoring {mode} evidence views", flush=True)
        scores = model.verdicts(prompts).reshape(-1, 3)
        outputs[mode] = [construct_evidence(q.text, c, total, left, right)
                         for q, c, (total, left, right) in zip(questions, closed, scores)]
    if diagnostic:
        key = {doc.id: i for i, doc in enumerate(docs)}
        references = [gold_bundle(q, key) for q in questions]
        scores = model.verdicts([(q.text, [docs[i] for i in indices])
                                 for q, indices in zip(questions, references)])
        outputs["oracle"] = [construct_evidence(q.text, c, raw, raw, raw)
                             for q, c, raw in zip(questions, closed, scores)]
        for row, ids in zip(retrieval, references):
            row["oracle"] = ids
    return outputs, retrieval


def fit_policy(entries, corroboration):
    choices = itertools.product(
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0.0, 0.5, 1.0, 2.0) if corroboration else (0.0,),
        (-1.2, -0.6, -0.3, 0, 0.3, 0.6, 1.2),
    )
    return min((Policy(*coefficients) for coefficients in choices),
               key=lambda policy: (balanced_cost(entries, policy), abs(policy.bias)))


def fit_many(development, points):
    windows, width = 6, 24
    calibration = 84
    assert len(development) == calibration + windows * width * 2
    labels = [Record(q.id, q.text, q.answer, "strategy") for q in development]
    policies = {"no_memory": ("text", fit_policy(list(zip(labels[:calibration], points["text"][:calibration])), False))}
    outcomes = {}
    names = {"dense": "dense_consensus", "bm25": "bm25_consensus", "sag2": "sag2"}
    if "sag2_anchor" in points:
        names["sag2_anchor"] = "sag2_anchor"
    for mode, name in names.items():
        pairs = list(zip(labels, points[mode]))
        plain = fit_policy(pairs[:calibration], False)
        policies[name] = (mode, plain)
        if mode == "bm25":
            continue
        base = fit_policy(pairs[:calibration], True)
        policies[f"{mode}_overlap"] = (mode, base)
        cohorts = [pairs[i:i + width] for i in range(calibration, len(pairs), width)]
        episodes = list(zip(cohorts[::2], cohorts[1::2]))
        for suffix, adaptive in (("fixed_improver", False), ("rsi", True)):
            tag = f"{mode}_{suffix}"
            learned, outcomes[tag] = improve(base, episodes, adaptive)
            policies[tag] = (mode, learned)
    return policies, outcomes


def subset_score(questions, arrays, hits, docs, policies, subset):
    return accuracy([questions[i] for i in subset],
                    {arm: [values[i] for i in subset] for arm, values in arrays.items()},
                    [hits[i] for i in subset], docs, policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--anchors", action="store_true")
    parser.add_argument("--retrieval-audit", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if args.gguf:
        with args.gguf.open("rb") as contents:
            if hashlib.file_digest(contents, "sha256").hexdigest() != GGUF_HASH:
                raise ValueError("Unexpected quantized local model")
    docs, questions = load_strategyqa(args.data)
    author = author_split(args.data, docs)
    excluded = {q.id for q in author}
    used_by_old_experiments = {q.id for q in questions[:1152]}
    fresh_author_ids = {q.id for q in author} - used_by_old_experiments
    print(f"Author split evidence in the public corpus: {sum(bool(q.gold_steps) for q in author)} / {len(author)}", flush=True)
    development = [q for q in questions[1152:] if q.id not in excluded][:372]
    model = CoalitionJudge(args.models, gguf=args.gguf)
    other_docs, boolq = load_boolq(args.data)
    tasks = (("StrategyQA_author_dev", docs, author), ("BoolQ_new", other_docs, boolq[1152:1552]))
    if args.retrieval_audit:
        audit = {}
        for task, references, queries in tasks:
            hits = retrieve_references(queries, references, model, args.workers)
            mapping = {doc.id: i for i, doc in enumerate(references)}
            audit[task] = [
                {"id": q.id, "gold_steps": [sorted(step) for step in q.gold_steps],
                 "retrieval": {mode: [references[index].id for index in indices] for mode, indices in retrieved.items()},
                 "gold_reference_bundle": [references[index].id for index in gold_bundle(q, mapping)]}
                for q, retrieved in zip(queries, hits)
            ]
        (args.output / "retrieval-audit.json").write_text(json.dumps(audit))
        return
    print("StrategyQA development", flush=True)
    features, _ = prepare(development, docs, model, args.workers, diagnostic=False, anchors=args.anchors)
    policies, updates = fit_many(development, features)
    (args.output / "frozen-policies.json").write_text(json.dumps(
        {"policies": {arm: asdict(policy) for arm, (_, policy) in policies.items()},
         "histories": updates, "development_ids": [q.id for q in development]}, indent=2
    ))
    eval_policies = {**policies, "oracle_joint": ("oracle", Policy(0.0, 0.0, 0.0))}
    results, predictions = {}, {}
    for task, references, queries in tasks:
        print(f"Evaluating {task} ({len(queries)} questions)", flush=True)
        outputs, retrieved = prepare(queries, references, model, args.workers, diagnostic=True, anchors=args.anchors)
        results[task], predictions[task] = accuracy(queries, outputs, retrieved, references, eval_policies)
        if task == "StrategyQA_author_dev" and len(fresh_author_ids) < len(queries):
            subset = [i for i, q in enumerate(queries) if q.id in fresh_author_ids]
            tag = "StrategyQA_author_dev_not_used_in_prior_runs"
            results[tag], predictions[tag] = subset_score(queries, outputs, retrieved, references, eval_policies, subset)
        report = {"input_sha256": {**DATA_HASHES, "strategyqa-author-dev.json": AUTHOR_SPLIT_HASH},
                  "author_revision": AUTHOR_REVISION, "gpu": torch.cuda.get_device_name(),
                  "torch": torch.__version__, "seed": SEED, "reference_arm": "dense_fixed_improver",
                  "model": "Qwen2.5-3B-Instruct Q4_K_M" if args.gguf else "Qwen3-0.6B",
                  "author_questions_new_to_project": len(fresh_author_ids), "anchors": args.anchors,
                  "judge": "forced yes/no completion after joint evidence and overlapping removal views",
                  "oracle_scope": "gold evidence diagnostic, never used to choose parameters or methods",
                  "metrics": results, "seconds": time.monotonic() - start}
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
        (args.output / "predictions.json").write_text(json.dumps(predictions))
    print("Native benign QA evaluation complete", flush=True)


if __name__ == "__main__":
    main()

