"""Compare one-hop hybrid and article-grounded SAG2 in a shared HotpotQA bank."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from zleap.sag2.lexical import LexicalSnapshot

from evidence_use import PassageRanker, load_model
from hotpot_confirmation_eval import Attempt, BLOCK, DATA_SHA256, Question, Reader, checksum, compare, excerpt, normalize, record
from hotpot_shared_bank import catalog, catalog_digest
from stop_policy_eval import read, write

SEED = 87197
N_TEST = 768
SEED_BUDGET = 16
TOTAL_BUDGET = 24
BOOSTS = (0.0, 0.75, 1.5, 2.5, 4.0)
ARMS = ("hybrid_four", "sag2_four", "hybrid_gate", "sag2_gate")
WORD = re.compile(r"\b[^\W_]+\b")
DISAMBIGUATION = re.compile(r" \([^()]+\)$")


def words(text):
    return [m.group().casefold() for m in WORD.finditer(text)]


def corpus_sets(data, old_protocol):
    archive = read(old_protocol)["question_ids"]
    if len(set(archive)) != 512:
        raise ValueError("Expected the complete prior 512-case cohort")
    rows = pq.read_table(data, columns=["id", "question", "type", "answer", "supporting_facts"]).to_pylist()
    by_id = {r["id"]: r for r in rows}
    order = lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).digest()
    dev = sorted((by_id[i] for i in archive), key=order)
    def family(row):
        return tuple(sorted(set(t.casefold() for t in row["supporting_facts"]["title"])))
    old_pairs = {family(row) for row in dev}
    old_questions = {normalize(row["question"]) for row in dev}
    holdout = []
    for row in sorted(rows, key=order):
        title_pair, question = family(row), normalize(row["question"])
        if len(title_pair) == 2 and title_pair not in old_pairs and question not in old_questions:
            old_pairs.add(title_pair)
            old_questions.add(question)
            holdout.append(row)
        if len(holdout) == N_TEST:
            break
    if len(holdout) != N_TEST:
        raise ValueError("Insufficient distinct confirmation questions")
    return dev, holdout


class SharedBank:
    def __init__(self, docs, vectors):
        self.docs = docs
        self.vectors = vectors
        self.content = [excerpt(doc) for doc in docs]
        self.wordset = CountVectorizer(stop_words="english")
        counts = self.wordset.fit_transform(self.content).astype(np.float32)
        k1 = 1.2
        size = np.asarray(counts.sum(axis=1))[:, 0]
        length = k1 * (0.25 + 0.75 * size / size.mean())
        frequencies = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log1p((len(docs) - frequencies + 0.5) / (frequencies + 0.5))
        counts.data *= (k1 + 1) * idf[counts.indices] / (counts.data + np.repeat(length, np.diff(counts.indptr)))
        self.bm25 = counts.tocsc()
        self.frequencies = dict(zip(self.wordset.get_feature_names_out(), frequencies.tolist()))
        self.total = len(docs)
        self.titles, self.aliases = {}, defaultdict(list)
        self.title_by_id = []
        for i, d in enumerate(docs):
            title = tuple(words(d.title))
            alias = tuple(words(DISAMBIGUATION.sub("", d.title)))
            self.titles.setdefault(title, []).append(i)
            self.aliases[alias].append(i)
            self.title_by_id.append(alias)
        self.title_size = 8
        self._links = {}

    def frequency(self, term):
        if " " not in term:
            return self.frequencies.get(term, 0)
        title = tuple(term.split())
        return max(len(self.aliases.get(title, ())), 1)

    def fuse(self, question, dense_scores):
        q = self.wordset.transform([question]).indices
        lexical = np.asarray(self.bm25[:, q].sum(axis=1)).ravel()
        dpr = np.argpartition(-dense_scores, 63)[:64]
        bm = np.argpartition(-lexical, 63)[:64]
        dense = sorted(dpr, key=lambda i: (-dense_scores[i], i))
        bm25 = sorted((i for i in bm if lexical[i] > 0), key=lambda i: (-lexical[i], i))
        fused = defaultdict(float)
        for each in dense, bm25:
            for rank, i in enumerate(each):
                fused[i] += 1 / (61 + rank)
        return sorted(fused, key=lambda i: (-fused[i], i))[:TOTAL_BUDGET]

    def links(self, i):
        if i in self._links:
            return self._links[i]
        result = {}
        text = self.docs[i].text[:1400]
        parsed = list(WORD.finditer(text))
        tokens = [m.group().casefold() for m in parsed]
        common = self.title_by_id[i]
        for start, match in enumerate(parsed):
            if not match.group()[0].isupper():
                continue
            for width in range(min(self.title_size, len(tokens) - start), 0, -1):
                name = tuple(tokens[start:start + width])
                if name == common or (width == 1 and (len(name[0]) < 5 or self.frequency(name[0]) > self.total / 120)):
                    continue
                candidates = self.titles.get(name) or self.aliases.get(name, ())
                if not candidates or len(candidates) > 4:
                    continue
                for hit in candidates:
                    if hit != i:
                        weight = 0.33 * min(width, 4) + 0.25 / len(candidates) + 0.15 * (1 - start / len(tokens))
                        result[hit] = max(weight, result.get(hit, 0.0))
                break
        self._links[i] = result
        return result

    def expand(self, question, roots, seed_scores, dense):
        seeds = [{"content": self.docs[i].text[:1400], "document_id": i,
                  "jev_score": float(expit(seed_scores[i] / 3))} for i in roots]
        terms = LexicalSnapshot.expansion_terms(self, question, seeds, 18)
        term_hits = defaultdict(float)
        for j, term in enumerate(terms):
            phrase = tuple(words(term["term"]))
            if len(phrase) < 2:
                continue
            targets = self.titles.get(phrase, ()) or self.aliases.get(phrase, ())
            for idx in targets:
                term_hits[(term["seed_document_id"], idx)] = max(term_hits[(term["seed_document_id"], idx)], 0.9 / (1 + j / 6))
        weights = {}
        orig = set(words(question))
        for root_no, parent in enumerate(roots):
            pool = dict(self.links(parent))
            for (root, target), val in term_hits.items():
                if root == parent:
                    pool[target] = pool.get(target, 0.35) + val
            for child, lb in pool.items():
                if child in roots or set(self.title_by_id[child]).issubset(orig):
                    continue
                quality = lb + 2 * float(dense[child]) - 0.28 * root_no
                if child not in weights or quality > weights[child][0]:
                    weights[child] = (quality, parent)
        return weights


def cross_scores(ranker, questions, candidates, docs):
    q, d = [], []
    for question, bucket in zip(questions, candidates, strict=True):
        q.extend([question] * len(bucket))
        d.extend(excerpt(docs[i]) for i in bucket)
    values = ranker.score(q, d)
    output, offset = [], 0
    for bucket in candidates:
        output.append(dict(zip(bucket, values[offset:offset + len(bucket)], strict=True)))
        offset += len(bucket)
    return output


def acquire(rows, model, ranker, bank, mode):
    questions = [r["question"] for r in rows]
    dense = (model.encode(questions, "question") @ bank.vectors.T).cpu().numpy()
    inventories = [bank.fuse(q, s) for q, s in zip(questions, dense, strict=True)]
    prefix = [pool[:SEED_BUDGET] for pool in inventories]
    known = cross_scores(ranker, questions, prefix, bank.docs)
    expansions, endings = [], []
    for question, inv, learned, scores in zip(questions, inventories, known, dense, strict=True):
        edges = {}
        if mode == "sag2":
            roots = sorted(learned, key=lambda i: -learned[i])[:3]
            edges = bank.expand(question, roots, learned, scores)
        alternatives = sorted(edges, key=lambda i: (-edges[i][0], i))
        finalists = list(dict.fromkeys([*inv[:SEED_BUDGET], *alternatives, *inv]))[:TOTAL_BUDGET]
        endings.append(finalists[SEED_BUDGET:])
        expansions.append(edges)
    rest = cross_scores(ranker, questions, endings, bank.docs)
    return [(q, {**base, **tail}, edges, set(inv)) for q, base, tail, edges, inv in
            zip(questions, known, rest, expansions, inventories, strict=True)]


def choose(acquired, boost, bank):
    question, raw, edges, original = acquired
    def value(i):
        if i not in edges:
            return raw[i]
        strength, root = edges[i]
        return raw[i] + boost * float(expit(raw[root] / 4)) * min(1.8, strength)
    order = sorted(raw, key=lambda i: (-value(i), i))[:4]
    head, other = order[:2]
    lead = int(other in bank.links(head) or head in bank.links(other))
    return order, [
        raw[head] / 6, raw[other] / 6, (value(other) - value(order[2])) / 6,
        float(lead), len(set(words(question)) & set(bank.title_by_id[head] + bank.title_by_id[other])) / 6,
    ], sum(i not in original for i in raw)


def hits(row, picked, bank):
    gold = {t.casefold() for t in row["supporting_facts"]["title"]}
    return gold.issubset({bank.docs[i].title.casefold() for i in picked})


def fit(dev, model, ranker, bank):
    features = {}
    for mode in ("hybrid", "sag2"):
        samples = []
        for i in range(0, len(dev), BLOCK):
            samples.extend(acquire(dev[i:i + BLOCK], model, ranker, bank, mode))
        features[mode] = samples
        print(f"Development retrieval complete for {mode}", flush=True)
    fitting, calibration = dev[:384], dev[384:]
    scorecard = []
    for boost in BOOSTS:
        covered = [choose(a, boost, bank)[0] for a in features["sag2"][:384]]
        scorecard.append((sum(hits(row, ids, bank) for row, ids in zip(fitting, covered)),
                          sum(hits(row, ids[:2], bank) for row, ids in zip(fitting, covered)), -boost))
    _, _, negative = max(scorecard)
    boost = -negative

    def pack(rows, data):
        x, y = [], []
        for mode, arrays in data.items():
            for row, acquired in zip(rows, arrays, strict=True):
                picked, signals, _ = choose(acquired, boost if mode == "sag2" else 0, bank)
                x.append(signals)
                y.append(hits(row, picked[:2], bank))
        return np.asarray(x), np.asarray(y)

    train_x, train_y = pack(fitting, {m: a[:384] for m, a in features.items()})
    cal_x, cal_y = pack(calibration, {m: a[384:] for m, a in features.items()})
    model = LogisticRegression(C=1, max_iter=500).fit(train_x, train_y)
    probability = model.predict_proba(cal_x)[:, 1]
    threshold = 1.0
    cal_out = {"accepted_each_arm_combined": 0, "support_recall": None}
    for bound in np.unique(probability):
        accepted = probability >= bound
        cut_counts = [int(part.sum()) for part in np.split(accepted, 2)]
        if min(cut_counts) >= 16 and cal_y[accepted].mean() >= 0.90:
            threshold = float(bound)
            cal_out = {"accepted_each_arm_combined": int(accepted.sum()),
                       "support_recall": float(cal_y[accepted].mean()), "trial_counts": cut_counts}
            break
    return {"boost": boost, "boost_development_scores": scorecard,
            "gate_coef": model.coef_[0].tolist(), "gate_bias": float(model.intercept_[0]),
            "confidence_threshold": threshold, "calibration": cal_out}


def run_block(rows, arm, model, ranker, reader, bank, frozen):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    mode, reader_mode = arm.split("_")
    acquisitions = acquire(rows, model, ranker, bank, mode)
    attempts, short, full = [], [], []
    for row, acquisition in zip(rows, acquisitions, strict=True):
        order, x, novel = choose(acquisition, frozen["boost"] if mode == "sag2" else 0, bank)
        confidence = float(expit(np.dot(x, frozen["gate_coef"]) + frozen["gate_bias"]))
        # Keep all four candidates for paired support-coverage auditing; read only once.
        docs = tuple(bank.docs[i] for i in order)
        trial = Attempt(Question(row["id"], row["question"], docs), (0, 1, 2, 3), x[0],
                        {"gate_confidence": confidence, "new_candidates": novel, "judgments": len(acquisition[1])})
        trial.stopped = reader_mode == "gate" and confidence >= frozen["confidence_threshold"]
        (short if trial.stopped else full).append(trial)
        attempts.append(trial)
    torch.cuda.synchronize()
    retrieve = time.perf_counter()
    # Group by context size, then answer each question exactly once.
    reader.answer(short, 2)
    reader.answer(full, 4)
    torch.cuda.synchronize()
    end = time.perf_counter()
    records = [record(a, {"answer": r["answer"], "type": r["type"],
                          "gold_titles": sorted({t for t in r["supporting_facts"]["title"]})})
               for r, a in zip(rows, attempts, strict=True)]
    for r in records:
        gold = {x.casefold() for x in r["gold_titles"]}
        r["both_gold_read"] = int(gold.issubset({x.casefold() for x in r["selected_titles"][:r["documents_read"]]}))
        r["both_gold_selected"] = int(gold.issubset({x.casefold() for x in r["selected_titles"]}))
    return records, {"wall_seconds": end - begin, "retrieve_seconds": retrieve - begin, "reader_seconds": end - retrieve}


def summary(records, timing):
    use = ("exact_match", "f1", "both_gold_read", "both_gold_selected", "llm_tokens", "documents_read", "early_stop", "new_candidates", "judgments")
    pairs = (("sag2_gate", "hybrid_gate"), ("sag2_four", "hybrid_four"),
             ("sag2_gate", "sag2_four"), ("hybrid_gate", "hybrid_four"), ("sag2_gate", "hybrid_four"))
    result = {}
    for a in ARMS:
        result[a] = {m: float(np.mean([r[m] for r in records[a]])) for m in use}
        result[a]["correct"] = sum(r["exact_match"] for r in records[a])
        result[a]["timing"] = {key: sum(t[key] for t in timing[a]) for key in timing[a][0]}
    return {"n": len(records[ARMS[0]]), "arms": result, "paired": {
        f"{a}_vs_{b}": {**{m: compare(records[a], records[b], m) for m in use if m != "early_stop"},
                       "wall_seconds_per_block": compare(timing[a], timing[b], "wall_seconds")}
        for a, b in pairs}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/hotpot-distractor.parquet"))
    cli.add_argument("--bank", type=Path, default=Path("hotpot-shared-bank"))
    cli.add_argument("--old-protocol", type=Path, default=Path("qa-hotpot-confirmation/protocol.json"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    meta = read(args.bank / "bank.json")
    docs = catalog(args.data)
    mat = args.bank / "dpr-context.npy"
    assert catalog_digest(docs) == meta["catalog_sha256"] and checksum(mat) == meta["embeddings_sha256"]
    dev, test = corpus_sets(args.data, args.old_protocol)
    write(args.output / "protocol.json", {
        "dataset_sha256": DATA_SHA256, "evaluator_sha256": checksum(Path(__file__)), "bank": meta,
        "previous_protocol_sha256": checksum(args.old_protocol),
        "development_fitting_ids": [r["id"] for r in dev[:384]], "development_calibration_ids": [r["id"] for r in dev[384:]],
        "test_ids": [r["id"] for r in test], "seed": SEED, "same_candidate_budget": TOTAL_BUDGET,
        "sag2_expansion": "SAG2 0.4.0 expansion term weighting over three shared cross-encoder-ranked sources; resolve article titles in shared corpus; supplement with linked titles in the same sources",
        "strong_baseline": "global BM25 and DPR exact search with 64 each; reciprocal rank fusion; MiniLM over 24 followed by a four-doc cutoff",
        "decision": "shared threshold calibrated on reserve development questions; no draft or generative verification; one Llama generation per question",
        "primary": "paired exact match under shared evidence gate, then evidence coverage and synchronized token/wall cost",
        "secondary": "both support titles at four; always four ablation; 5,000 paired question resamples",
        "scope": "pooled 66k title excerpts from all official distractor contexts; no per-question candidate list; not official FullWiki",
    })
    print(f"Indexing {len(docs)} shared articles", flush=True)
    bank = SharedBank(docs, torch.as_tensor(np.load(mat), device="cuda"))
    model = load_model(args.models, None, args.models / "llama31-8b")
    reader = Reader(model)
    ranker = PassageRanker(args.models / "minilm-reranker")
    frozen = fit(dev, model, ranker, bank)
    write(args.output / "frozen.json", frozen)
    print(f"Frozen pair boost {frozen['boost']}; gate {frozen['confidence_threshold']:.3f}", flush=True)
    for arm in ARMS:
        run_block(dev[:2], arm, model, ranker, reader, bank, frozen)
    records, timing = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    shifts = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    for block, start in enumerate(range(0, len(test), BLOCK)):
        for i in shifts[block % 4]:
            arm = ARMS[i]
            output, elapsed = run_block(test[start:start + BLOCK], arm, model, ranker, reader, bank, frozen)
            records[arm].extend(output)
            timing[arm].append(elapsed)
        write(args.output / "timing.json", timing)
        write(args.output / "predictions.json", records)
        print(f"Confirmation block {block + 1}/{len(test) // BLOCK}", flush=True)
    write(args.output / "metrics.json", summary(records, timing))


if __name__ == "__main__":
    main()
