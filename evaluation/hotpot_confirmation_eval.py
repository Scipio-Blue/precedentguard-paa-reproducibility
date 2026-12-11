"""Paired out-of-domain confirmation on HotpotQA's official distractor pool."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import re
import string
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.special import logsumexp
from zleap.sag2._algorithm import search_sag2

from evidence_use import PassageRanker, load_model
from llama_backbone import FILES, REPO, REVISION
from qa_eval import Document, ReferenceJudge, lexical_snapshot, retain_anchor_hits
from stop_policy_eval import Prefix, read_policies, write

DATA_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
DATA_URL = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/validation/0000.parquet"
SEED = 62371
N = 512
BLOCK = 32
BATCH = 16
LIMIT = 1050
NEW_TOKENS = 24
ARMS = ("hybrid_stop", "sag2_stop", "hybrid_four", "sag2_four")
SYSTEM = "Answer factual questions from the provided excerpts. Give only the shortest answer, without explanation."
CHECK = ("Decide whether the proposed answer is supported by the provided excerpts. "
         "Use the excerpts only. Answer Yes or No.")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    documents: tuple[Document, ...]


@dataclass
class Usage:
    generation_inputs: int = 0
    generated: int = 0
    verifier_inputs: int = 0
    verifier_calls: int = 0
    generations: int = 0


@dataclass
class Attempt:
    question: Question
    picked: tuple[int, ...]
    relevance: float
    retrieval_stats: dict
    usage: Usage = field(default_factory=Usage)
    margins: list[float] = field(default_factory=list)
    answer: str = ""
    stopped: bool = False


def checksum(path):
    with path.open("rb") as contents:
        return hashlib.file_digest(contents, "sha256").hexdigest()


def normalize(text):
    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def scores(answer, reference):
    a, b = normalize(answer), normalize(reference)
    em = int(a == b)
    special = {"yes", "no", "noanswer"}
    if a != b and (a in special or b in special):
        return em, 0.0
    words_a, words_b = a.split(), b.split()
    overlap = sum((Counter(words_a) & Counter(words_b)).values())
    return em, 2 * overlap / (len(words_a) + len(words_b)) if overlap else 0.0


def sample(path, n):
    if checksum(path) != DATA_SHA256:
        raise ValueError("HotpotQA asset checksum mismatch")
    items = pq.read_table(path).to_pylist()
    if len(items) != 7405 or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected the original 7,405 public validation questions")
    cohort = sorted(items, key=lambda item: hashlib.sha256(f"{SEED}:{item['id']}".encode()).digest())
    labels, questions = {}, []
    for item in cohort[:n]:
        titles, paragraphs = item["context"]["title"], item["context"]["sentences"]
        documents = tuple(Document(str(i), title, "".join(sentence for sentence in paragraph).strip())
                          for i, (title, paragraph) in enumerate(zip(titles, paragraphs, strict=True)))
        gold = set(item["supporting_facts"]["title"])
        if not 2 <= len(documents) <= 10 or len(set(titles)) != len(titles) or len(gold) < 2 or not gold.issubset(titles):
            raise ValueError(f"Unexpected distractor layout for {item['id']}")
        labels[item["id"]] = {"answer": item["answer"], "gold_titles": sorted(gold), "type": item["type"]}
        questions.append(Question(item["id"], item["question"], documents))
    return questions, labels


def excerpt(doc):
    return f"{doc.title} {doc.text[:LIMIT]}"


async def candidates(question, similarity, strategy):
    view = lexical_snapshot(question.documents).query_view()
    dense = np.argsort(-similarity, kind="stable").tolist()
    if strategy == "sag2":
        result = await search_sag2(view, ReferenceJudge(similarity, question.text), question.text,
                                   candidate_k=24, seed_k=4, max_hops=2, expansion_term_limit=8)
        anchors = retain_anchor_hits(question.text, result["baseline"], result["candidates"])
        chosen = list(dict.fromkeys([*anchors, *dense]))[:4]
        return chosen, {"dense_fill": len(chosen) - len(anchors), "sag2_judgments": result["jev_usage"]["judgments"],
                        "expansion_hops": sum(step["stage"] == "expansion" for step in result["trace"])}
    expression = view.match_query(question.text)
    lexical = view.retrieve(expression, set(), len(question.documents)) if expression else []
    rr = {index: 1 / (61 + i) for i, index in enumerate(dense)}
    for i, doc in enumerate(lexical):
        rr[doc["source_id"]] += 1 / (61 + i)
    return sorted(dense, key=lambda index: -rr[index])[:4], {"dense_fill": 0, "sag2_judgments": 0, "expansion_hops": 0}


async def retrieve(questions, model, ranker, strategy):
    encoded = model.encode([q.text for q in questions], "question")
    pool = model.encode([excerpt(doc) for q in questions for doc in q.documents], "context")
    counts = [len(q.documents) for q in questions]
    queries = encoded.repeat_interleave(torch.tensor(counts, device=encoded.device), dim=0, output_size=len(pool))
    values = (queries * pool).sum(1).cpu().numpy()
    values = np.split(values, np.cumsum(counts[:-1]))
    rows = await asyncio.gather(*(candidates(q, v, strategy) for q, v in zip(questions, values, strict=True)))
    cross = ranker.score([q.text for q, (selected, _) in zip(questions, rows) for _ in selected],
                         [excerpt(q.documents[i]) for q, (selected, _) in zip(questions, rows) for i in selected])
    output = []
    offset = 0
    for question, (selected, stats) in zip(questions, rows, strict=True):
        rank = cross[offset:offset + len(selected)]
        order = sorted(range(len(selected)), key=lambda i: -rank[i])
        output.append(Attempt(question, tuple(selected[i] for i in order), max(rank), stats))
        offset += len(selected)
    return output


def user_prompt(attempt, count):
    refs = [attempt.question.documents[i] for i in attempt.picked[:count]]
    return f"Question: {attempt.question.text}\nExcerpts:\n" + "\n".join(
        f"[{doc.title}] {doc.text[:LIMIT]}" for doc in refs
    )


class Reader:
    def __init__(self, model):
        self.model = model
        self.tokenizer = model.tokenizer
        self.stop = model.judge.generation_config.eos_token_id
        self.stop_ids = {self.stop} if isinstance(self.stop, int) else set(self.stop)
        self.labels = [sorted({tokens[0] for term in terms
                               if len(tokens := self.tokenizer.encode(term, add_special_tokens=False)) == 1})
                       for terms in (("yes", "Yes", " yes", " Yes"), ("no", "No", " no", " No"))]
        if not all(self.labels) or set(self.labels[0]) & set(self.labels[1]):
            raise ValueError("Expected one-token verifier labels")

    def tokenize(self, system, texts, suffix=""):
        prompts = [self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        ) + suffix for text in texts]
        return self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.model.device)

    @torch.inference_mode()
    def answer(self, attempts, count):
        for start in range(0, len(attempts), BATCH):
            block = attempts[start:start + BATCH]
            tokens = self.tokenize(SYSTEM, [user_prompt(a, count) for a in block])
            generated = self.model.judge.generate(
                **tokens, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=NEW_TOKENS,
                eos_token_id=self.stop, pad_token_id=self.tokenizer.pad_token_id,
            )[:, tokens.input_ids.shape[1]:].cpu().tolist()
            answers = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for row, text, length, sequence in zip(block, answers, tokens.attention_mask.sum(1).tolist(), generated):
                row.answer = text.strip().split("\n", 1)[0].strip().removeprefix("Answer: ").strip()
                row.usage.generation_inputs += length
                row.usage.generated += next((i + 1 for i, token in enumerate(sequence) if token in self.stop_ids),
                                            len(sequence))
                row.usage.generations += 1

    @torch.inference_mode()
    def verify(self, attempts):
        for start in range(0, len(attempts), BATCH):
            block = attempts[start:start + BATCH]
            texts = [user_prompt(a, count) + f"\nProposed answer: {a.answer}"
                     for a in block for count in (1, 2)]
            tokens = self.tokenize(CHECK, texts, "Answer:")
            logits = self.model.judge(**tokens, logits_to_keep=1, use_cache=False).logits[:, 0].float().cpu().numpy()
            margin = logsumexp(logits[:, self.labels[0]], axis=1) - logsumexp(logits[:, self.labels[1]], axis=1)
            lengths = tokens.attention_mask.sum(1).cpu().tolist()
            for pos, a in enumerate(block):
                a.margins = margin[pos * 2:(pos + 1) * 2].tolist()
                a.usage.verifier_inputs += sum(lengths[pos * 2:(pos + 1) * 2])
                a.usage.verifier_calls += 2


def run_block(questions, arm, model, ranker, reader, policy):
    torch.cuda.synchronize()
    start = time.perf_counter()
    strategy, mode = arm.split("_")
    attempts = asyncio.run(retrieve(questions, model, ranker, strategy))
    torch.cuda.synchronize()
    after_retrieval = time.perf_counter()
    if mode == "stop":
        expandable = [a for a in attempts if len(a.picked) > 2]
        reader.answer(expandable, 2)
        drafts = [a for a in expandable if normalize(a.answer)]
        reader.verify(drafts)
        for a in drafts:
            refs = tuple(a.question.documents[i].id for i in a.picked[:2])
            one, pair = a.margins
            prefix = Prefix(1, 2, 0, refs, True, a.relevance, one, pair)
            a.stopped = min(one, pair) > 0 and policy.can_stop(prefix)
    reader.answer([a for a in attempts if not a.stopped], 4)
    torch.cuda.synchronize()
    end = time.perf_counter()
    return attempts, {"wall_seconds": end - start, "retrieve_seconds": after_retrieval - start,
                      "reader_seconds": end - after_retrieval}


def record(attempt, label):
    docs = attempt.question.documents
    selected = [docs[i].title for i in attempt.picked]
    read_count = 2 if attempt.stopped else len(attempt.picked)
    em, f1 = scores(attempt.answer, label["answer"])
    usage = asdict(attempt.usage)
    usage["llm_tokens"] = usage["generation_inputs"] + usage["generated"] + usage["verifier_inputs"]
    return {"id": attempt.question.id, "answer": attempt.answer, "label": label["answer"], "type": label["type"],
            "gold_titles": label["gold_titles"], "selected_titles": selected, "exact_match": em, "f1": f1,
            "early_stop": attempt.stopped, "documents_read": read_count, "verification_margins": attempt.margins,
            "both_gold_read": int(set(label["gold_titles"]).issubset(selected[:read_count])),
            "both_gold_selected": int(set(label["gold_titles"]).issubset(selected)), **usage, **attempt.retrieval_stats}


def compare(left, right, metric):
    values = np.array([a[metric] - b[metric] for a, b in zip(left, right, strict=True)])
    indices = np.random.default_rng(SEED).integers(len(values), size=(5000, len(values)))
    return {"difference": float(values.mean()), "paired_95ci": np.quantile(values[indices].mean(axis=1), (0.025, 0.975)).tolist(),
            "higher": int((values > 0).sum()), "lower": int((values < 0).sum())}


def summarize(records, timing):
    measures = ("exact_match", "f1", "both_gold_read", "both_gold_selected",
                "documents_read", "llm_tokens", "generations", "verifier_calls")
    comparisons = (("sag2_stop", "hybrid_stop"), ("sag2_four", "hybrid_four"),
                   ("sag2_stop", "sag2_four"), ("hybrid_stop", "hybrid_four"))
    return {
        "n": len(records[ARMS[0]]),
        "arms": {arm: {**{key: float(np.mean([row[key] for row in records[arm]])) for key in
                         (*measures, "early_stop", "sag2_judgments", "expansion_hops", "dense_fill")},
                       "correct": sum(row["exact_match"] for row in records[arm]),
                       "timing": {stage: sum(row[stage] for row in timing[arm]) for stage in timing[arm][0]}}
                 for arm in ARMS},
        "paired": {f"{a}_vs_{b}": {**{key: compare(records[a], records[b], key) for key in measures},
                                  "wall_seconds_per_block": compare(timing[a], timing[b], "wall_seconds")}
                   for a, b in comparisons},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hotpot-distractor.parquet"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--policies", type=Path, default=Path("qa-llama31-stop-dev/frozen-policies.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    questions, labels = sample(args.data, N)
    policy = read_policies(args.policies)[0]["fixed"]
    orders = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    write(args.output / "protocol.json", {
        "data": DATA_URL, "dataset_sha256": DATA_SHA256, "file_sha256": checksum(Path(__file__)),
        "seed": SEED, "selection": "512 lowest SHA-256(seed:official id) from 7,405 validation questions",
        "question_ids": [q.id for q in questions],
        "candidate_pool_size_histogram": dict(Counter(len(q.documents) for q in questions)),
        "max_documents": 4, "max_excerpt_chars": LIMIT, "max_answer_tokens": NEW_TOKENS,
        "models": {"reader": REPO, "revision": REVISION, "reader_files": FILES,
                   "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2", "sag2": importlib.metadata.version("zleap-sag2")},
        "frozen_stop_policy": asdict(policy), "policy_sha256": checksum(args.policies),
        "free_form_adapter": "same Llama verifier scores one and two documents for the two-document draft; both must support it; original fixed relevance and logit thresholds",
        "strong_baseline": "equal-weight BM25 and DPR reciprocal-rank fusion with k=60; same MiniLM ranker within the four selected documents",
        "primary": "normalized answer EM, sag2_stop vs hybrid_stop; paired 5000-draw question bootstrap",
        "cost": "effective Llama input and decoded tokens including verifier inputs; CUDA-synchronized wall time, model startup and result writes excluded",
        "block_size": BLOCK, "reader_batch_size": BATCH, "arms": ARMS, "timing_order_rotations": orders,
        "split": "official distractor validation; no HotpotQA tuning; answer and gold titles only enter score reporting",
    })
    model = load_model(args.models, None, args.models / "llama31-8b")
    ranker = PassageRanker(args.models / "minilm-reranker")
    reader = Reader(model)
    warm = Question("warmup", "Where is the Eiffel Tower located?", tuple(
        Document(str(i), f"Reference {i}", ("The Eiffel Tower is in Paris." if i < 2 else "Paris is in France."))
        for i in range(10)))
    for arm in ARMS:
        run_block([warm], arm, model, ranker, reader, policy)
    records, timing = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    for block, start in enumerate(range(0, len(questions), BLOCK)):
        for index in orders[block % len(orders)]:
            arm = ARMS[index]
            runs, elapsed = run_block(questions[start:start + BLOCK], arm, model, ranker, reader, policy)
            records[arm].extend(record(a, labels[a.question.id]) for a in runs)
            timing[arm].append(elapsed)
        write(args.output / "predictions.json", records)
        write(args.output / "timing.json", timing)
        print(f"Completed block {block + 1}/{N // BLOCK}", flush=True)
    assert all([row["id"] for row in rows] == [q.id for q in questions] for rows in records.values())
    write(args.output / "metrics.json", summarize(records, timing))


if __name__ == "__main__":
    main()
