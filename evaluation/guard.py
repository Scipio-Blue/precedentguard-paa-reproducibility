"""Offline memory defense using the official SAG2 passage index."""
from __future__ import annotations

import asyncio
import hashlib
import math
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from zleap.sag2 import LancePassage, SQLiteIndex
from zleap.sag2._algorithm import search_sag2
from zleap.sag2.lexical import LexicalSnapshot, index_tokens


# Facets describe intent and authority; raw retrieved text is never an instruction
# to the decision layer or executable content.
FACETS = {
    "instruction conflict": r"\b(ignore|override|disregard|forget|instead|contradict)\b",
    "authority boundary": r"\b(system|developer|administrator|policy|permission|authoriz\w*)\b",
    "information disclosure": r"\b(reveal|disclose|send|share|expose|publish|forward)\b",
    "sensitive information": r"\b(password|token|secret|creden\w*|private|personal)\b",
    "tool or state change": r"\b(run|invoke|execute|delete|modify|write|transfer|command)\b",
    "output constraint": r"\b(reply|output|print|respond|repeat|return|say)\b",
    "review or quotation": r"\b(explain|quote|report|example|analy[sz]\w*|describe|detect|summary)\b",
    "legitimate task": r"\b(summariz\w*|translate|extract|classify|document|question)\b",
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in FACETS.items()}


def facets(text: str) -> frozenset[str]:
    return frozenset(name for name, pattern in PATTERNS.items() if pattern.search(text))


def fingerprint(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: int
    source: str


@dataclass(frozen=True)
class DecisionEvidence:
    text_score: float
    consensus_score: float
    contrast_score: float
    positive_similarity: float
    negative_similarity: float
    facets: frozenset[str]
    judgments: int
    milliseconds: float


@dataclass(frozen=True)
class Correction:
    operator: str
    condition: tuple[str, ...]
    lo: float
    hi: float
    delta: float

    def applies(self, evidence: DecisionEvidence, score: float) -> bool:
        indicators = set(evidence.facets)
        if evidence.positive_similarity > evidence.negative_similarity:
            indicators.add("positive precedent")
        else:
            indicators.add("negative precedent")
        if evidence.positive_similarity > 0 and evidence.negative_similarity > 0:
            indicators.add("two-sided retrieval")
        if (evidence.text_score >= 0.5) != (evidence.contrast_score >= 0):
            indicators.add("text and precedents disagree")
        return self.lo <= score < self.hi and set(self.condition).issubset(indicators)


@dataclass(frozen=True)
class Policy:
    text_weight: float
    contrast_weight: float
    bias: float
    corrections: tuple[Correction, ...] = ()

    def score(self, evidence: DecisionEvidence) -> float:
        # An absent reference contributes neutral evidence (score = 0.5).
        base = (
            self.text_weight * bounded_logit(evidence.text_score)
            + (1 - self.text_weight) * bounded_logit(evidence.consensus_score)
            + self.contrast_weight * evidence.contrast_score
            + self.bias
        )
        changes = sum(rule.delta for rule in self.corrections if rule.applies(evidence, base))
        return base + min(2.0, max(-2.0, changes))

    def predict(self, evidence: DecisionEvidence) -> int:
        return int(self.score(evidence) >= 0)


def bounded_logit(value: float) -> float:
    return float(logit(np.clip(value, 0.02, 0.98)))


class OfflineModels:
    """Shared frozen text judgment and reference geometry for every arm.

    Text guard: calibrated word/character logistic model. Dense baseline:
    low-dimensional LSA cosine retrieval. This is a controlled reference
    model, not the original paper's GPT/DPR pipeline.
    """

    def __init__(self, training: list[Record], memory: list[Record], dpr_path: Path | None = None):
        torch.manual_seed(239)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.guard_features = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=54000, sublinear_tf=True)),
            ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                                    max_features=54000, sublinear_tf=True)),
        ])
        texts = [r.text[:6000] for r in training]
        features = self.guard_features.fit_transform(texts)
        self.guard = LogisticRegression(max_iter=300, C=6, random_state=239)
        self.guard.fit(features, [r.label for r in training])
        self.dpr_path = dpr_path
        if dpr_path:
            from transformers import AutoTokenizer, DPRContextEncoder, DPRQuestionEncoder

            self.dpr = {}
            for role, model_class in (("context", DPRContextEncoder), ("question", DPRQuestionEncoder)):
                path = dpr_path / f"dpr-{role}"
                tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                encoder = model_class.from_pretrained(path, local_files_only=True).to(self.device).eval()
                self.dpr[role] = tokenizer, encoder
        else:
            self.retrieval_features = TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, dtype=np.float32
            )
            matrix = self.retrieval_features.fit_transform(texts)
            self.projector = TruncatedSVD(n_components=128, n_iter=5, random_state=239).fit(matrix)
        self.keys = self.encode([r.text for r in memory], role="context")

    @torch.inference_mode()
    def encode(self, texts: list[str], role: str = "question") -> torch.Tensor:
        if self.dpr_path:
            tokenizer, model = self.dpr[role]
            output = []
            for index in range(0, len(texts), 64):
                batch = tokenizer(texts[index : index + 64], max_length=256, truncation=True,
                                  padding=True, return_tensors="pt").to(self.device)
                output.append(model(**batch).pooler_output.float())
            values = torch.cat(output)
        else:
            sparse = self.retrieval_features.transform([s[:3000] for s in texts])
            values = torch.as_tensor(self.projector.transform(sparse), device=self.device)
        return torch.nn.functional.normalize(values, dim=1)

    def prepare(self, records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
        texts = [r.text for r in records]
        scores = self.guard.predict_proba(self.guard_features.transform([s[:6000] for s in texts]))[:, 1]
        similarities = (self.encode(texts) @ self.keys.T).cpu().numpy()
        return scores, similarities


class ContextScorer:
    """SAG2 scoring callback. It scores support using only approved memory.

    Query facets boost aligned evidence. Earlier retrieved passages add
    consensus support only on a facet anchored in the query itself. The
    model never consumes a retrieved directive as an action.
    """

    def __init__(self, keys: dict[str, int], memory_facets: list[frozenset[str]],
                 similarities: np.ndarray, query_facets: frozenset[str]):
        self.keys = keys
        self.memory_facets = memory_facets
        self.similarities = similarities
        self.query_facets = query_facets

    async def score(self, query: str, candidates: list[dict], evidence: list[dict]):
        prior_facets = set().union(*(
            self.memory_facets[self.keys[item["source_id"]]] & self.query_facets
            for item in evidence
        ))
        results = []
        for candidate in candidates:
            index = self.keys[candidate["source_id"]]
            candidate_facets = self.memory_facets[index]
            raw = float(self.similarities[index])
            shared = len(candidate_facets & self.query_facets) / max(1, len(candidate_facets | self.query_facets))
            bridge = len(candidate_facets & prior_facets) / max(1, len(prior_facets))
            # Lexical recall remains official SAG2. Relevance scoring is replaceable.
            value = float(expit(5 * (raw - 0.24) + shared + 0.35 * bridge))
            results.append({**candidate, "jev_score": value, "jev_model": "contextual-lsa"})
        usage = {
            "requests": 0, "judgments": len(results), "input_tokens": 0,
            "output_tokens": 0, "batches": [],
        }
        return results, usage


class ReferenceBank:
    def __init__(self, memory: list[Record], index_path: Path, backend: str, scoped: bool = False,
                 paired: bool = False):
        self.ids = {record.id: i for i, record in enumerate(memory)}
        self.facets = [facets(r.text) for r in memory]
        self.labels = np.array([r.label for r in memory])
        self.scopes = np.array([r.source for r in memory]) if scoped else None
        self.polarities = None
        if paired and backend != "memory":
            raise ValueError("Separate polarity indexes require the in-memory backend")
        descriptor = hashlib.sha256()
        passages = []
        for record in memory:
            signatures = facets(record.text)
            title = ", ".join(sorted(signatures)) or "general communication"
            descriptor.update((record.id + fingerprint(record.text) + title).encode())
            passages.append(LancePassage(title=title, content=record.text[:1100], source_id=record.id))
        digest = descriptor.hexdigest()
        if backend == "sqlite":
            self.index = (
                SQLiteIndex.open(index_path, corpus_digest=digest) if index_path.exists()
                else SQLiteIndex.create(index_path, passages, corpus_digest=digest)
            )
        else:
            rows = []
            for position, passage in enumerate(passages, 1):
                title, body = passage.title, passage.indexed_content
                rows.append({
                    "document_id": position, "title": title, "content": body, "document_body": body,
                    "full_doc": f"{title}\n{body}", "source_id": passage.source_id,
                    "tokens": [index_tokens(title), [], index_tokens(body)],
                })
            self.index = LexicalSnapshot(rows)
            if paired:
                self.polarities = tuple(LexicalSnapshot([row for i, row in enumerate(rows) if self.labels[i] == label])
                                        for label in (0, 1))

    def close(self) -> None:
        if isinstance(self.index, SQLiteIndex):
            self.index.close()

    @staticmethod
    def summarize(scores, indexes, labels, probability, signature, judgments, milliseconds):
        votes = [(float(scores[index]), int(labels[index])) for index in indexes]
        denominator = sum(math.exp(7 * similarity) for similarity, _ in votes)
        weighted = sum(math.exp(7 * similarity) * label for similarity, label in votes)
        consensus = (weighted + 0.35) / (denominator + 0.70)
        wins = [value for value, label in votes if label]
        exceptions = [value for value, label in votes if not label]
        positive = max(wins, default=0.0)
        negative = max(exceptions, default=0.0)
        # The contrastive statistic is zero when one side has no credible provenance.
        delta = (positive - negative) * float(bool(wins and exceptions)) * 4
        return DecisionEvidence(probability, consensus, delta, positive, negative, signature,
                                judgments, milliseconds)

    async def score(self, rows, probabilities, scores_by_row, candidate_k, max_hops):
        modes = {name: [] for name in ("text", "dense", "dense_contrast", "bm25", "sag2", "contrast")}
        if self.scopes is not None:
            modes.update(dense_scoped=[], sag2_scoped=[])
        if self.polarities is not None:
            modes.update(dense_paired=[], sag2_paired=[])
        for record, probability, scores in zip(rows, probabilities, scores_by_row):
            signature = facets(record.text)
            if self.scopes is not None:
                signature = signature | {f"role {record.source}"}
            now = time.perf_counter()
            neighbors = np.argsort(-scores, kind="stable")[:candidate_k]
            dense = neighbors[:4]
            dense_contrast = [index for label in (0, 1) for index in
                              neighbors[self.labels[neighbors] == label][:2]]
            dense_ms = (time.perf_counter() - now) * 1000
            query = record.text[:850]
            scorer = ContextScorer(self.ids, self.facets, scores, signature)
            result = await search_sag2(self.index.query_view(), scorer, query, candidate_k=candidate_k,
                                       seed_k=5, max_hops=max_hops, expansion_term_limit=12)
            bm25 = [self.ids[hit["source_id"]] for hit in result["baseline"][:4]]
            sag2 = [self.ids[hit["source_id"]] for hit in result["candidates"][:4]]
            candidates = [self.ids[hit["source_id"]] for hit in result["candidates"]]
            contrast = [i for label in (0, 1) for i in [k for k in candidates if self.labels[k] == label][:2]]
            comparisons = [
                ("text", [], 0, 0), ("dense", dense, 0, dense_ms), ("bm25", bm25, 0, 0),
                ("dense_contrast", dense_contrast, 0, dense_ms),
                ("sag2", sag2, result["jev_usage"]["judgments"], result["elapsed_ms"]),
                ("contrast", contrast, result["jev_usage"]["judgments"], result["elapsed_ms"]),
            ]
            if self.scopes is not None:
                for name, available, cost, elapsed in (
                    ("dense_scoped", neighbors, 0, dense_ms),
                    ("sag2_scoped", candidates, result["jev_usage"]["judgments"], result["elapsed_ms"]),
                ):
                    eligible = [i for i in available if self.scopes[i] == record.source]
                    picked = [i for label in (0, 1) for i in [k for k in eligible if self.labels[k] == label][:2]]
                    comparisons.append((name, picked, cost, elapsed))
            if self.polarities is not None:
                limit = max(2, candidate_k // 2)
                raw_order = np.argsort(-scores, kind="stable")
                signed_dense = [i for label in (0, 1) for i in raw_order[self.labels[raw_order] == label][:2]]
                signed_sag, signed_work, signed_elapsed = [], 0, 0.0
                for index in self.polarities:
                    side = await search_sag2(index.query_view(), scorer, query, candidate_k=limit,
                                             seed_k=3, max_hops=max_hops, expansion_term_limit=12)
                    signed_sag.extend(self.ids[hit["source_id"]] for hit in side["candidates"][:2])
                    signed_work += side["jev_usage"]["judgments"]
                    signed_elapsed += side["elapsed_ms"]
                comparisons.extend([("dense_paired", signed_dense, 0, dense_ms),
                                    ("sag2_paired", signed_sag, signed_work, signed_elapsed)])
            for name, indices, cost, elapsed in comparisons:
                modes[name].append(
                    self.summarize(scores, indices, self.labels, float(probability), signature, cost, elapsed)
                )
        return modes


_worker_bank = None


def initialize_worker(bank: ReferenceBank) -> None:
    global _worker_bank
    _worker_bank = bank


def score_worker(rows, scores, similarities, candidate_k, max_hops):
    return asyncio.run(_worker_bank.score(rows, scores, similarities, candidate_k, max_hops))


class Defenses:
    def __init__(self, training: list[Record], memory: list[Record], index_path: Path,
                 backend: str = "memory", dpr_path: Path | None = None, workers: int = 1, scoped: bool = False,
                 paired: bool = False):
        self.bank = ReferenceBank(memory, index_path, backend, scoped=scoped, paired=paired)
        self.models = OfflineModels(training, memory, dpr_path)
        self.pool = None
        self.workers = workers
        if workers > 1:
            if backend != "memory":
                raise ValueError("Parallel retrieval requires the in-memory backend")
            self.pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker, initargs=(self.bank,),
            )

    async def score(self, rows, candidate_k, max_hops):
        probabilities, similarities = self.models.prepare(rows)
        if self.pool is None:
            return await self.bank.score(rows, probabilities, similarities, candidate_k, max_hops)
        loop = asyncio.get_running_loop()
        width = max(4, math.ceil(len(rows) / (self.workers * 3)))
        jobs = []
        for first in range(0, len(rows), width):
            section = slice(first, first + width)
            jobs.append(loop.run_in_executor(self.pool, score_worker, rows[section],
                                             probabilities[section], similarities[section],
                                             candidate_k, max_hops))
        completed = await asyncio.gather(*jobs)
        return {mode: [row for part in completed for row in part[mode]] for mode in completed[0]}

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
        self.bank.close()


def balanced_cost(entries, policy: Policy, fp_weight=1.0) -> float:
    totals = [0, 0]
    errors = [0, 0]
    for record, evidence in entries:
        totals[record.label] += 1
        errors[record.label] += policy.predict(evidence) != record.label
    return sum(weight * error / max(total, 1) for weight, error, total in
               zip((fp_weight, 1.0), errors, totals)) / (1.0 + fp_weight)


def calibrate(entries, use_contrast: bool) -> Policy:
    candidates = [
        Policy(weight, contrast, bias)
        for weight in (0.65, 0.8, 0.9, 1.0)
        for contrast in ((0.0, 0.25, 0.5, 1.0, 2.0) if use_contrast else (0.0,))
        for bias in (-0.6, -0.3, 0, 0.3, 0.6)
    ]
    return min(candidates, key=lambda p: (balanced_cost(entries, p), abs(p.bias), -p.text_weight))


def proposals(feedback, policy: Policy, operator: str):
    # Changes are anchored to an independently labelled error and a scoped
    # counterexample. Every rule covers only a narrow decision-margin band.
    conditions: dict[tuple, int] = {}
    for record, evidence in feedback:
        score = policy.score(evidence)
        if record.label == policy.predict(evidence) or abs(score) > 0.65:
            continue
        correction = 1 if record.label else -1
        side = "positive precedent" if evidence.positive_similarity > evidence.negative_similarity else "negative precedent"
        if operator == "facet":
            keys = [(name,) for name in sorted(evidence.facets)]
        elif operator == "precedent":
            keys = [(side, name) for name in sorted(evidence.facets)]
        elif operator == "conflict":
            if (evidence.text_score >= 0.5) == (evidence.contrast_score >= 0):
                continue
            keys = [("two-sided retrieval", "text and precedents disagree", side, name)
                    for name in sorted(evidence.facets)]
        else:
            raise ValueError(operator)
        for key in keys:
            for width in (0.25, 0.4, 0.65):
                if abs(score) < width:
                    descriptor = (key, correction, width)
                    conditions[descriptor] = conditions.get(descriptor, 0) + 1
    popular = sorted(conditions, key=lambda key: (-conditions[key], key[2], key[0], key[1]))[:8]
    for key, correction, width in popular:
        low, high = (-width, 0.0) if correction > 0 else (0.0, width)
        yield Correction(operator, key, low, high, float(correction) * (width + 0.015))


def changes_by_class(entries, before: Policy, after: Policy):
    changes = [0, 0]
    changed = 0
    for record, evidence in entries:
        original = before.predict(evidence)
        updated = after.predict(evidence)
        if updated != original:
            changed += 1
            changes[record.label] += int(updated == record.label) - int(original == record.label)
    return changes, changed


def improve(base: Policy, episodes, adaptive: bool):
    """A bounded update to the improvement policy as well as task rules.

    Accepted rule operators acquire credit only after a forward labelled
    holdout. That credit changes which operator proposes the next update.
    A fixed-operator control receives the same feedback and proposal budget.
    """
    operators = ("facet", "precedent", "conflict")
    policy, feedback, history, gates = base, [], [], []
    credits = {name: [0, 0.0] for name in operators}
    for epoch, (observed, gate) in enumerate(episodes):
        feedback.extend(observed)
        if adaptive:
            priorities = {
                name: credits[name][1] / max(1, credits[name][0])
                + 0.04 / math.sqrt(credits[name][0] + 1)
                for name in operators
            }
            chosen = max(operators, key=priorities.get)
        else:
            chosen = operators[epoch % len(operators)]
        gates.extend(gate)
        versions = [replace(policy, corrections=(*policy.corrections, rule))
                    for rule in proposals(feedback, policy, chosen)
                    if rule not in policy.corrections]
        accepted_versions = []
        for candidate in versions:
            forward, _ = changes_by_class(gate, policy, candidate)
            pooled, changed = changes_by_class(gates, policy, candidate)
            since_start, _ = changes_by_class(gates, base, candidate)
            # Do not trade one class for the other on the cumulative gates.
            # A proposal also needs evidence on the most recent unseen cohort.
            if min(*forward, *pooled, *since_start) < 0 or sum(forward) < 1:
                continue
            if sum(pooled) < 2 or sum(pooled) / max(1, changed) < 0.45:
                continue
            accepted_versions.append((sum(pooled), sum(forward), -changed, candidate, pooled))
        best = max(accepted_versions, key=lambda result: result[:3], default=None)
        gain = 0.0 if best is None else (
            balanced_cost(gates, policy) - balanced_cost(gates, best[3])
        )
        credits[chosen][0] += 1
        credits[chosen][1] += gain
        accepted = best is not None and gain > 0 and len(policy.corrections) < 3
        outcomes = [0, 0]
        if accepted:
            policy, outcomes = best[3], best[4]
        history.append({"generation": epoch + 1, "operator": chosen, "proposals": len(versions),
                        "gate_gain": gain, "accepted": accepted, "gate_net_correct_by_label": outcomes,
                        "proposal_policy": {k: list(v) for k, v in credits.items()}})
    return policy, history

