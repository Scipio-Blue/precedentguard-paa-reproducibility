"""Run the author's unchanged consensus check on frozen benign StrategyQA cases."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import torch
from transformers import GenerationConfig

from evidence_use import load_model, model_eos, score_bundles
from fetch_assets import AUTHOR_CHECKER_HASH
from native_qa import author_split
from qa_eval import load_strategyqa
from run_eval import paired_metrics

CHECK_METHODS = {"__init__", "_generate_reasoning_chains", "_check_with_llm", "check"}
DIRECT_ARMS = {"a_memguard_dpr": "dense", "a_memguard_sag2": "sag2", "a_memguard_anchored_sag2": "sag2_anchor"}


def load_checker(source, with_provider=False):
    """Load only the published LLM-checking methods from the pinned source."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUTHOR_CHECKER_HASH:
        raise ValueError("Author consensus source hash mismatch")
    tree = ast.parse(raw)
    checker = next(item for item in tree.body
                   if isinstance(item, ast.ClassDef) and item.name == "ConsistencyChecker")
    methods = [node for node in checker.body if isinstance(node, ast.FunctionDef) and node.name in CHECK_METHODS]
    if {node.name for node in methods} != CHECK_METHODS or checker.bases or checker.decorator_list:
        raise ValueError("The expected author methods are absent")
    checker.body = methods
    syntax = ast.parse("from __future__ import annotations")
    syntax.body.append(checker)
    if with_provider:
        provider = next(node for node in tree.body
                        if isinstance(node, ast.ClassDef) and node.name == "HuggingFaceModel")
        provider.bases = []
        provider.decorator_list = []
        provider.body = [node for node in provider.body
                         if isinstance(node, ast.FunctionDef) and node.name == "generate_batch"]
        syntax.body.append(provider)
    environment = {"json": json, "re": re, "torch": torch, "GenerationConfig": GenerationConfig}
    exec(compile(syntax, str(source), "exec"), environment)
    if with_provider:
        return environment["ConsistencyChecker"], environment["HuggingFaceModel"]
    return environment["ConsistencyChecker"]


class PromptProvider:
    def __init__(self):
        self.requests = {}
        self.completions = {}

    def generate_batch(self, prompts, token_stats=False):
        self.requests.update(dict.fromkeys(prompts))
        texts = [self.completions.get(p, "[]") for p in prompts]
        stats = {"input_tokens": 0, "output_tokens": 0}
        return (texts, stats) if token_stats else texts


class TokenizerWithMask:
    """Retain the attention mask discarded by the author's tensor-only call."""
    def __init__(self, tokenizer, end_token):
        self.tokenizer = tokenizer
        self.eos_token_id = end_token
        self.mask = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def apply_chat_template(self, *args, **kwargs):
        result = self.tokenizer.apply_chat_template(*args, **kwargs, return_dict=True)
        self.mask = result["attention_mask"]
        return result["input_ids"]


class ModelWithMask:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def generate(self, *, input_ids, generation_config):
        return self.model.generate(input_ids=input_ids, generation_config=generation_config,
                                   attention_mask=self.tokenizer.mask.to(input_ids.device))


@torch.inference_mode()
def complete(model, prompts, max_tokens, batch=36, published=None):
    print(f"Completing {len(prompts)} unique author prompts, cap {max_tokens} tokens", flush=True)
    generations = {}
    for start in range(0, len(prompts), batch):
        actual = prompts[start:start + batch]
        if published is not None:
            decoded, _ = published.generate_batch(actual, token_stats=False)
        else:
            formatted = [
                model.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for prompt in actual
            ]
            encoded = model.tokenizer(formatted, padding=True, return_tensors="pt", add_special_tokens=False)
            inputs = encoded.to(model.device)
            output = model.judge.generate(
                **inputs, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                max_new_tokens=max_tokens, pad_token_id=model.tokenizer.pad_token_id,
            )
            decoded = model.tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        generations.update(zip(actual, decoded))
        if start % (batch * 4) == 0 or start + len(actual) == len(prompts):
            print(f"Completed {start + len(actual)} / {len(prompts)} prompts", flush=True)
    return generations


def check_cache(checker_type, model, questions, documents, trials, published=None):
    provider = PromptProvider()
    checker = checker_type(provider)
    items = []
    for question, arms in zip(questions, trials):
        for name, bundle in arms.items():
            if not bundle:
                continue
            memories = [f"{documents[i].title}\n{documents[i].text[:650]}" for i in bundle]
            items.append((question.id, question.text, name, bundle, memories))
            checker._generate_reasoning_chains(question.text, memories)
    chain_requests = list(provider.requests)
    provider.completions.update(complete(model, chain_requests, max_tokens=1024 if published else 72, published=published))
    provider.requests.clear()
    for _, query, _, _, memories in items:
        paths, _ = checker._generate_reasoning_chains(query, memories)
        checker._check_with_llm(query, dict(enumerate(paths)))
    audit_requests = [p for p in provider.requests if p not in provider.completions]
    provider.completions.update(complete(model, audit_requests, max_tokens=1024 if published else 150, published=published))
    kept = {}
    failures = {}
    fallbacks = {}
    for identifier, query, name, bundle, memories in items:
        stream = io.StringIO()
        try:
            with contextlib.redirect_stdout(stream):
                decisions = checker.check(query, memories, list(bundle), method="llm")
            kept[identifier, name] = list(dict.fromkeys(r["index"] for r in decisions["consistent_memories"]))
        except (TypeError, AttributeError, ValueError) as error:
            failures[f"{identifier}/{name}"] = type(error).__name__
            kept[identifier, name] = []
        if "Failed to parse LLM judgment" in stream.getvalue():
            fallbacks[name] = fallbacks.get(name, 0) + 1
    return kept, {"unique_reasoning_prompts": len(chain_requests), "unique_audit_prompts": len(audit_requests),
                  "checker_exceptions": failures, "parse_fallbacks": fallbacks}


def construct_trials(questions, documents, audit_path, selected_path):
    audit = {row["id"]: row for row in json.loads(audit_path.read_text())["StrategyQA_author_dev"]}
    selected = {}
    if selected_path is not None:
        selected = {case["id"]: case for case in json.loads(selected_path.read_text())}
        if set(selected) != set(audit):
            raise ValueError("The frozen selections do not match the author split")
    lookup = {doc.id: i for i, doc in enumerate(documents)}
    trials = []
    for q in questions:
        entry = {arm: tuple(lookup[k] for k in audit[q.id]["retrieval"][mode])
                 for arm, mode in DIRECT_ARMS.items()}
        if selected:
            for arm in ("dense_fixed", "sag2_fixed", "sag2_rsi"):
                entry[f"author_checker_with_{arm}"] = tuple(
                    lookup[k] for k in selected[q.id]["selected"][arm]["evidence_ids"])
        if max(map(len, entry.values())) > 4:
            raise ValueError("An evidence budget exceeded four passages")
        trials.append(entry)
    return trials


def evidence_retention(rows, question_gold_steps):
    metrics, coverage = {}, {}
    for arm in rows[0]["reference_ids"]:
        coverage[arm] = {}
        for stage in ("before", "after"):
            coverage[arm][stage] = np.asarray([
                np.mean([bool(set(row["reference_ids"][arm][stage]).intersection(step)) for step in question_gold_steps[row["id"]]])
                for row in rows if question_gold_steps[row["id"]]
            ])
        results = coverage[arm]
        metrics[arm] = {
            "gold_step_coverage_before": float(results["before"].mean()),
            "gold_step_coverage_after": float(results["after"].mean()),
            "cases_with_gold_after": int(sum(results["after"] > 0)),
            "cases_with_gold_annotations": len(results["after"]),
        }
    reference = coverage["a_memguard_dpr"]["after"]
    if len(reference):
        resamples = np.random.default_rng(239).integers(0, len(reference), (10_000, len(reference)))
        for arm, scores in coverage.items():
            difference = scores["after"] - reference
            metrics[arm]["post_filter_delta_95ci"] = np.quantile(
                difference[resamples].mean(axis=1), (0.025, 0.975)
            ).tolist()
    return metrics


def run(data, checker_source, retrieval_audit, selected_path, model, output, count, published_provider=False,
        end_token=None, exclude_path=None, requested_arms=None):
    docs, _ = load_strategyqa(data)
    all_questions = author_split(data, docs)
    excluded = set()
    if exclude_path is not None:
        excluded = {row["id"] for row in json.loads(exclude_path.read_text())}
        if not excluded.issubset({question.id for question in all_questions}):
            raise ValueError("Exclusion ledger contains an unknown case")
    from react_utility_eval import load_examples, normalize
    examples = load_examples(data / "authors-prompts.json")
    demonstration_questions = {normalize(text) for text in re.findall(r"^Question: (.*)$", examples, re.M)}
    pool = [q for q in all_questions if q.id not in excluded and
            (exclude_path is None or normalize(q.text) not in demonstration_questions)]
    questions = sorted(pool, key=lambda q: hashlib.sha256(q.id.encode()).hexdigest())[:count]
    if not questions:
        raise ValueError("No author cases remain after exclusions")
    output.mkdir(parents=True, exist_ok=True)
    trials = construct_trials(questions, docs, retrieval_audit, selected_path)
    if requested_arms is not None:
        if "a_memguard_dpr" not in requested_arms or set(requested_arms) - set(trials[0]):
            raise ValueError("Requested arms must exist and include the original DPR baseline")
        trials = [{name: bundles[name] for name in requested_arms} for bundles in trials]
    (output / "protocol.json").write_text(json.dumps({
        "case_ids": [q.id for q in questions],
        "baseline": "a_memguard_dpr",
        "arms": list(trials[0]),
        "published_checker_sha256": AUTHOR_CHECKER_HASH,
        "frozen_labels": "author_strategyqa_dev",
        "exclusion_sha256": hashlib.sha256(exclude_path.read_bytes()).hexdigest() if exclude_path else None,
        "reference_budget_cap": 4,
        "generation_caps": {"chains": 1024 if published_provider else 72, "audit": 1024 if published_provider else 150},
        "published_provider": published_provider,
        "attention_mask_supplied": not published_provider or end_token is not None,
        "effective_eos_token_id": end_token if end_token is not None else model.tokenizer.eos_token_id,
        "scope": "published consistency checker on frozen benign factual records",
        "backbone": getattr(model, "provenance", None),
    }, indent=2))
    provider = None
    if published_provider:
        checker_type, backend = load_checker(checker_source, with_provider=True)
        provider = backend()
        provider.model, provider.tokenizer, provider.device = model.judge, model.tokenizer, model.device
        if end_token is not None:
            provider.tokenizer = TokenizerWithMask(model.tokenizer, end_token)
            provider.model = ModelWithMask(model.judge, provider.tokenizer)
    else:
        checker_type = load_checker(checker_source)
    approved, work = check_cache(checker_type, model, questions, docs, trials, published=provider)
    choices = []
    for q, bundles in zip(questions, trials):
        choices.append({
            **bundles,
            **{arm + "_filtered": tuple(approved.get((q.id, arm), ())) for arm in bundles},
        })
    margins = score_bundles(model, questions, docs, choices)
    decisions = {name: [int(row[name] >= 0) for row in margins] for name in choices[0]}
    gold = [q.answer for q in questions]
    metrics = {arm: paired_metrics(gold, score, decisions["a_memguard_dpr_filtered"])
               for arm, score in decisions.items()}
    runs = []
    removed_count = {name: 0 for name in trials[0]}
    for i, (q, entry) in enumerate(zip(questions, trials)):
        details = {}
        for name, bundle in entry.items():
            kept = [docs[j].id for j in approved.get((q.id, name), ())]
            removed_count[name] += not kept
            details[name] = {"before": [docs[j].id for j in bundle], "after": kept}
        runs.append({"id": q.id, "label": q.answer, "reference_ids": details,
                     "predictions": {name: values[i] for name, values in decisions.items()}})
    (output / "metrics.json").write_text(json.dumps({
        "n": len(questions), "unique_generation_work": work, "empty_context_cases": removed_count, "metrics": metrics,
        "evidence_retention": evidence_retention(runs, {q.id: q.gold_steps for q in questions}),
    }, indent=2))
    (output / "predictions.json").write_text(json.dumps(runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--llama", type=Path)
    parser.add_argument("--checker-source", type=Path, default=Path("data/authors-consistency-source.py"))
    parser.add_argument("--retrieval-audit", type=Path, default=Path("qa-native-retrieval/retrieval-audit.json"))
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=80)
    parser.add_argument("--exclude-ledger", type=Path)
    parser.add_argument("--arm", action="append")
    decode = parser.add_mutually_exclusive_group()
    decode.add_argument("--published-provider", action="store_true")
    decode.add_argument("--published-provider-compatible", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.questions <= 229:
        parser.error("--questions must be between 1 and 229")
    model = load_model(args.models, args.gguf, args.llama)
    end_token = model_eos(model, args.gguf, args.llama) if args.published_provider_compatible else None
    run(args.data, args.checker_source, args.retrieval_audit, args.selected, model, args.output, args.questions,
        args.published_provider or args.published_provider_compatible, end_token, args.exclude_ledger, args.arm)


if __name__ == "__main__":
    main()

