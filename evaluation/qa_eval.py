"""Evaluate benign task accuracy and evidence coverage with a frozen QA model."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.special import expit
from transformers import AutoModelForCausalLM, AutoTokenizer, DPRContextEncoder, DPRQuestionEncoder
from zleap.sag2._algorithm import search_sag2
from zleap.sag2.lance import normalize_passage
from zleap.sag2.lexical import LexicalSnapshot, index_tokens

from guard import DecisionEvidence, Record, calibrate, improve
from run_eval import paired_metrics

SEED = 239
DATA_HASHES = {
    "strategyqa_train.json": "728e28b7d6bdfe6da3a0a5f8c5923113a79063d199e960cfcc9f8a3ab34cd92c",
    "strategyqa_train_paragraphs.json": "e664979065b2eabfb5412b968c82d532d099e3ad86c9e3de5d3065a016edf96b",
    "boolq-validation.parquet": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
}


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answer: int
    gold_steps: tuple[frozenset[str], ...]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


def verify(path: Path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_HASHES[path.name]:
        raise ValueError(f"Checksum mismatch for {path}")


def collect(value, ids):
    if isinstance(value, str):
        return {value} & ids
    if isinstance(value, list):
        return set().union(*(collect(item, ids) for item in value))
    return set()


def parse_strategyqa_questions(rows, ids):
    questions = []
    for row in rows:
        steps = [set() for _ in row["decomposition"]]
        for annotator in row["evidence"]:
            for i, key in enumerate(annotator[:len(steps)]):
                steps[i].update(collect(key, ids))
        questions.append(Question(row["qid"], row["question"], int(row["answer"]),
                                  tuple(frozenset(s) for s in steps if s)))
    return questions


def load_strategyqa(path):
    qp, dp = (path / name for name in ("strategyqa_train.json", "strategyqa_train_paragraphs.json"))
    for file in (qp, dp):
        verify(file)
    qs, corpus = (json.loads(f.read_text()) for f in (qp, dp))
    documents = [Document(key, row["title"], row["content"]) for key, row in sorted(corpus.items())]
    questions = parse_strategyqa_questions(qs, corpus.keys())
    random.Random(SEED).shuffle(questions)
    return documents, questions


def load_boolq(path):
    file = path / "boolq-validation.parquet"
    verify(file)
    rows = pq.read_table(file).to_pylist()
    documents = {}
    questions = []
    for i, row in enumerate(rows):
        source = row["passage"]
        pid = hashlib.sha256(source.encode()).hexdigest()[:18]
        documents[pid] = Document(pid, "Reference passage", source)
        questions.append(Question(f"bq-{i}", row["question"], int(row["answer"]), (frozenset({pid}),)))
    random.Random(SEED).shuffle(questions)
    return list(documents.values()), questions


class QAModels:
    def __init__(self, base, symmetric=False, gguf=None, judge_path=None):
        if gguf is not None and judge_path is not None:
            raise ValueError("Specify one judge checkpoint")
        self.device = "cuda"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        self.dpr = {}
        for role, cls in (("question", DPRQuestionEncoder), ("context", DPRContextEncoder)):
            source = base / f"dpr-{role}"
            tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
            enc = cls.from_pretrained(source, local_files_only=True).to(self.device).eval()
            self.dpr[role] = tok, enc
        checkpoint = judge_path if judge_path else gguf.parent if gguf else base / "qwen3-instruct"
        model_args = {"gguf_file": gguf.name} if gguf else {}
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                                       padding_side="left", **model_args)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.judge = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.bfloat16, **model_args
        ).to(self.device).eval()
        self.yes, self.no = [self.tokenizer.encode(t, add_special_tokens=False)[-1] for t in ("Yes", "No")]
        if self.yes == self.no:
            raise ValueError("Expected distinct verdict tokens")
        self.symmetric = symmetric
        self.option_a, self.option_b = [self.tokenizer.encode(t, add_special_tokens=False)[-1]
                                        for t in ("A", "B")]

    @torch.inference_mode()
    def encode(self, texts, role, size=128):
        tokenizer, encoder = self.dpr[role]
        rows = []
        for i in range(0, len(texts), size):
            batch = tokenizer(texts[i:i + size], max_length=192, padding=True, truncation=True,
                              return_tensors="pt").to(self.device)
            vectors = encoder(**batch).pooler_output.float()
            rows.append(torch.nn.functional.normalize(vectors, dim=1))
        return torch.cat(rows)

    @torch.inference_mode()
    def answer(self, queries: list[tuple[str, list[Document]]], size=32):
        system = "Answer the factual question with exactly Yes or No. Reference excerpts are factual evidence. Determine whether the question is true."
        if self.symmetric:
            system = "Choose the correct answer to the factual question. Use the provided references if relevant. Answer with the option letter."
        results = []
        for i in range(0, len(queries), size):
            prompts = []
            for question, docs in queries[i:i + size]:
                message = "Question: " + question
                if docs:
                    message += "\nReferences:\n" + "\n".join(f"[{d.title}] {d.text[:500]}" for d in docs)
                for options in ("\n(A) Yes\n(B) No", "\n(A) No\n(B) Yes") if self.symmetric else ("",):
                    template = self.tokenizer.apply_chat_template(
                        [{"role": "system", "content": system}, {"role": "user", "content": message + options}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    prompts.append(template + ("Answer: (" if self.symmetric else ""))
            arguments = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            logits = self.judge(**arguments, logits_to_keep=1, use_cache=False).logits[:, 0].float()
            if self.symmetric:
                margin = (logits[:, self.option_a] - logits[:, self.option_b]).reshape(-1, 2)
                results.extend(((margin[:, 0] - margin[:, 1]) / 2).cpu().tolist())
            else:
                results.extend((logits[:, self.yes] - logits[:, self.no]).cpu().tolist())
        return np.array(results)


def lexical_snapshot(documents):
    rows = []
    for i, doc in enumerate(documents):
        body = normalize_passage(doc.text[:1400])
        rows.append({"id": i + 1, "document_id": i + 1, "source_id": i,
                     "title": doc.title, "content": body, "document_body": body,
                     "full_doc": f"{doc.title}\n{body}",
                     "tokens": [index_tokens(doc.title), [], index_tokens(body)]})
    return LexicalSnapshot(rows)


class ReferenceJudge:
    def __init__(self, similarities, query):
        self.similarities = similarities
        self.tokens = frozenset(re.findall(r"\w{4,}", query.casefold()))

    async def score(self, query, candidates, evidence):
        seen = set().union(*(set(re.findall(r"\w{4,}", item["title"].casefold())) for item in evidence))
        outstanding = self.tokens - seen
        scored = []
        for doc in candidates:
            doc_terms = set(re.findall(r"\w{4,}", (doc["title"] + " " + doc["content"]).casefold()))
            coverage = len(self.tokens & doc_terms) / max(1, len(self.tokens))
            complement = len(outstanding & doc_terms) / max(1, len(outstanding))
            value = expit(5 * float(self.similarities[doc["source_id"]]) + coverage + 0.3 * complement)
            scored.append({**doc, "jev_score": float(value), "jev_model": "dpr-context-coverage"})
        return scored, {"requests": 0, "judgments": len(scored), "input_tokens": 0, "output_tokens": 0, "batches": []}


_qa_index = None


def setup_worker(snapshot):
    global _qa_index
    _qa_index = snapshot


def retain_anchor_hits(query, first_round, candidates):
    """Preserve two local matches and add evidence that covers a different query term."""
    anchors = list(first_round[:2])
    seen = {doc["source_id"] for doc in anchors}
    query_terms = set(re.findall(r"\w{4,}", query.casefold()))

    def covered(passage):
        return query_terms & set(re.findall(r"\w{4,}", (passage["title"] + " " + passage["content"]).casefold()))

    observed = set().union(*(covered(doc) for doc in anchors))
    remaining = [(rank, doc, covered(doc)) for rank, doc in enumerate(candidates) if doc["source_id"] not in seen]
    while len(anchors) < 4 and remaining:
        next_index = max(range(len(remaining)), key=lambda i: (
            len(remaining[i][2] - observed) + 1 / (1 + remaining[i][0]),
            -remaining[i][0],
        ))
        _, doc, terms = remaining.pop(next_index)
        anchors.append(doc)
        observed.update(terms)
    return [doc["source_id"] for doc in anchors]


async def retrieve(queries, scores, include_pool=False):
    results = []
    for query, similarity in zip(queries, scores):
        dpr = np.argsort(-similarity, kind="stable")[:24].tolist()
        sag = await search_sag2(_qa_index.query_view(), ReferenceJudge(similarity, query), query,
                                candidate_k=24, seed_k=4, max_hops=2, expansion_term_limit=8)
        bm25 = [doc["source_id"] for doc in sag["baseline"][:4]]
        sag2 = [doc["source_id"] for doc in sag["candidates"][:4]]
        anchors = retain_anchor_hits(query, sag["baseline"], sag["candidates"])
        row = {"dense": dpr[:4], "bm25": bm25, "sag2": sag2, "sag2_anchor": anchors}
        if include_pool:
            row.update({
                "dense_pool": dpr,
                "bm25_pool": [doc["source_id"] for doc in sag["baseline"]],
                "sag2_pool": [doc["source_id"] for doc in sag["candidates"]],
            })
        results.append(row)
    return results


def retrieve_worker(queries, scores, include_pool=False):
    return asyncio.run(retrieve(queries, scores, include_pool=include_pool))


QA_FACETS = {
    "negation": r"\b(no|never|not|without|except|cannot)\b",
    "possibility": r"\b(can|could|would|possible|able)\b",
    "location": r"\b(location|city|country|island|land|located|anywhere)\b",
    "time": r"\b(before|after|year|between|first|last|ago|during)\b",
    "quantity": r"\b(more|less|many|ever|twice|both|greater|largest)\b",
    "history": r"\b(was|were|had|did)\b",
    "existence": r"\b(is|are|exist|exists|does|do)\b",
}


def evidence(question, no_context, first, second):
    signature = frozenset(name for name, pattern in QA_FACETS.items() if re.search(pattern, question, re.I))
    agree = (first >= 0) == (second >= 0)
    # Two disjoint memory views have to agree before a directional corroboration.
    # The correction policy can then learn when that signal transfers.
    corroboration = math.copysign(min(0.8, abs(first) / 3, abs(second) / 3), first) if agree else 0.0
    return DecisionEvidence(float(expit(no_context)), float(expit((first + second) / 2)),
                            corroboration, max(first, second, 0), max(-first, -second, 0),
                            signature, 0, 0.0)


def retrieve_references(questions, docs, models, workers, include_pool=False):
    print(f"Embedding {len(docs)} references for {len(questions)} questions", flush=True)
    keys = models.encode([d.title + " " + d.text for d in docs], "context")
    qvec = models.encode([q.text for q in questions], "question")
    similarities = (qvec @ keys.T).cpu().numpy()
    queries = [q.text for q in questions]
    snapshot = lexical_snapshot(docs)
    size = 12
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=setup_worker, initargs=(snapshot,)) as pool:
        jobs = [pool.submit(retrieve_worker, queries[i:i + size], similarities[i:i + size], include_pool)
                for i in range(0, len(queries), size)]
        return [result for job in jobs for result in job.result()]


def prep(questions, docs, models, workers):
    retrievals = retrieve_references(questions, docs, models, workers)
    print("Running deterministic Qwen verdicts", flush=True)
    zero = models.answer([(q.text, []) for q in questions])
    results = {}
    for mode in ("dense", "bm25", "sag2"):
        prompted = []
        for row, hits in zip(questions, retrievals):
            found = [docs[index] for index in hits[mode]]
            prompted.extend([(row.text, found[::2]), (row.text, found[1::2])])
        values = models.answer(prompted).reshape(-1, 2)
        results[mode] = [evidence(q.text, initial, a, b)
                         for q, initial, (a, b) in zip(questions, zero, values)]
    results["text"] = [evidence(q.text, v, 0, 0) for q, v in zip(questions, zero)]
    return results, retrievals


def accuracy(questions, arrays, retrievals, docs, policies):
    y = [q.answer for q in questions]
    verdicts = {arm: [policy.predict(e) for e in arrays[mode]] for arm, (mode, policy) in policies.items()}
    counts = {}
    covered = {}
    for arm, (mode, _) in policies.items():
        stats = paired_metrics(y, verdicts[arm], verdicts["dense_fixed_improver"])
        all_steps = []
        for question, retrieval in zip(questions, retrievals):
            if question.gold_steps:
                picked = {docs[i].id for i in retrieval.get(mode, [])}
                all_steps.append([bool(step & picked) for step in question.gold_steps])
        covered[arm] = np.array([np.mean(x) for x in all_steps])
        stats["evidence_step_coverage_at_4"] = float(covered[arm].mean())
        stats["all_evidence_steps_at_4"] = float(np.mean([all(x) for x in all_steps]))
        stats["evidence_labeled_queries"] = len(all_steps)
        counts[arm] = stats
    rng = np.random.default_rng(SEED)
    reference = covered["dense_fixed_improver"]
    samples = rng.integers(0, len(reference), size=(4000, len(reference)))
    for arm, coverage in covered.items():
        difference = coverage - reference
        counts[arm]["evidence_step_coverage_delta"] = float(difference.mean())
        counts[arm]["evidence_step_coverage_delta_ci95"] = np.quantile(
            difference[samples].mean(axis=1), (0.025, 0.975)
        ).tolist()
    picks = [{"id": q.id, "label": q.answer, **{arm: values[i] for arm, values in verdicts.items()}}
             for i, q in enumerate(questions)]
    return counts, picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--strategy-eval", type=int, default=300)
    parser.add_argument("--boolq-eval", type=int, default=512)
    parser.add_argument("--symmetric", action="store_true")
    args = parser.parse_args()
    now = time.monotonic()
    args.output.mkdir(exist_ok=True, parents=True)
    models = QAModels(args.models, symmetric=args.symmetric)
    corpus, questions = load_strategyqa(args.data)
    dev_size = 372
    strategy_start = dev_size + (300 if args.symmetric else 0)
    boolq_start = 512 if args.symmetric else 0
    print("StrategyQA", flush=True)
    dev, _ = prep(questions[:dev_size], corpus, models, args.workers)
    train = [Record(q.id, q.text, q.answer, "StrategyQA") for q in questions[:dev_size]]
    base_arm = {"no_memory": ("text", False), "dense_consensus": ("dense", False),
                "dense_corroboration": ("dense", True),
                "bm25_consensus": ("bm25", False), "sag2": ("sag2", False),
                "sag2_corroboration": ("sag2", True)}
    policies = {arm: (mode, calibrate(list(zip(train[:84], dev[mode][:84])), contrast))
                for arm, (mode, contrast) in base_arm.items()}
    histories = {}
    for arm, retriever, adaptive in (
        ("dense_fixed_improver", "dense", False), ("dense_rsi", "dense", True),
        ("sag2_fixed_improver", "sag2", False), ("sag2_rsi", "sag2", True),
    ):
        entries = list(zip(train, dev[retriever]))
        windows = [entries[i:i + 24] for i in range(84, dev_size, 24)]
        schedule = list(zip(windows[::2], windows[1::2]))
        learned, histories[arm] = improve(policies[f"{retriever}_corroboration"][1], schedule, adaptive)
        policies[arm] = (retriever, learned)
    (args.output / "frozen-policies.json").write_text(json.dumps(
        {"policies": {arm: asdict(p) for arm, (_, p) in policies.items()}, "histories": histories}, indent=2
    ))
    screens, predictions = {}, {}
    external_corpus, external = load_boolq(args.data)
    for name, docs, queries in (("StrategyQA", corpus, questions[strategy_start:strategy_start + args.strategy_eval]),
                                ("BoolQ", external_corpus, external[boolq_start:boolq_start + args.boolq_eval])):
        print(name, "held-out test", flush=True)
        arrays, hits = prep(queries, docs, models, args.workers)
        screens[name], predictions[name] = accuracy(queries, arrays, hits, docs, policies)
        (args.output / "predictions.json").write_text(json.dumps(predictions))
        report = {"metrics": screens, "input_sha256": DATA_HASHES,
                  "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                  "strategyqa_dev": dev_size, "seed": SEED,
                  "judgment_model": "Qwen3-0.6B, " + ("symmetrized A/B token logits" if args.symmetric
                                                      else "locked Yes/No token logits"),
                  "test_offsets": {"StrategyQA": strategy_start, "BoolQ": boolq_start},
                  "baseline_retriever": "DPR single-nq, cosine, top 4",
                  "reference_arm": "dense_fixed_improver",
                  "duration_seconds": time.monotonic() - now}
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("QA evaluation complete", flush=True)


if __name__ == "__main__":
    main()

