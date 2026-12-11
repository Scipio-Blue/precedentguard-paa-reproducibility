"""Measure and reduce the effect of irrelevant memories on benign factual answers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fetch_assets import RERANKER_HASH
from guard import fingerprint
from native_qa import CoalitionJudge, GGUF_HASH, author_split
from qa_eval import load_boolq, load_strategyqa, retrieve_references
from run_eval import paired_metrics

SEED = 239
MODES = ("dense", "bm25", "sag2")
ROUTES = ("full", "single", "pair", "bridge")
STOP = set("what which when where was were been does did with that there this have than would could from after about their they".split())


def score_bundles(model, questions, documents, trials):
    """A unique question-bundle pair has one score, shared by all controls."""
    keys = list(dict.fromkeys((i, tuple(bundle)) for i, row in enumerate(trials) for bundle in row.values()))
    request = [(questions[i].text, [documents[j] for j in bundle]) for i, bundle in keys]
    print(f"Scoring {len(request)} distinct ordered evidence bundles", flush=True)
    results = {}
    for start in range(0, len(request), 240):
        chunk = request[start:start + 240]
        results.update(zip(keys[start:start + len(chunk)], map(float, model.verdicts(chunk))))
        print(f"Scored {start + len(chunk)} / {len(request)} bundles", flush=True)
    return [{name: results[i, tuple(bundle)] for name, bundle in row.items()} for i, row in enumerate(trials)]


def diagnose(data, audit_path, model, output):
    documents, questions = load_boolq(data)
    audit = json.loads(audit_path.read_text())["BoolQ_new"]
    question_ids = {q.id: q for q in questions}
    document_ids = {d.id: i for i, d in enumerate(documents)}
    chosen, groups, identifiers = [], [], []
    for row in audit:
        question = question_ids[row["id"]]
        approved = tuple(document_ids[d] for d in row["gold_reference_bundle"])
        if len(approved) != 1 or set(row["gold_steps"][0]) != question.gold_steps[0]:
            raise ValueError(f"Reference labels differ for {question.id}")
        retrieved = tuple(document_ids[d] for d in row["retrieval"]["sag2_anchor"])
        if not set(approved).issubset(retrieved):
            continue
        distractors = tuple(i for i in retrieved if i not in approved)
        chosen.append(question)
        groups.append({
            "closed_book": (), "gold_alone": approved, "retrieved_order": retrieved,
            "gold_first": approved + distractors, "gold_last": distractors + approved,
            "other_passages": distractors,
        })
        identifiers.append([documents[i].id for i in retrieved])
    if len(chosen) != 330 or len(audit) != 400:
        raise ValueError("The frozen diagnostic cohort did not match")
    margins = score_bundles(model, chosen, documents, groups)
    truth = [q.answer for q in chosen]
    predictions = {arm: [int(row[arm] >= 0) for row in margins] for arm in groups[0]}
    results = {arm: paired_metrics(truth, values, predictions["gold_alone"]) for arm, values in predictions.items()}
    wins = []
    for q, actual, ids in zip(chosen, margins, identifiers):
        wins.append({"id": q.id, "label": q.answer, "retrieved_ids": ids,
                     "margin": actual, "predictions": {key: int(value >= 0) for key, value in actual.items()}})
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps({
        "model": "Qwen2.5-3B-Instruct Q4_K_M", "reference_arm": "gold_alone",
        "audit_file_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "n": len(chosen), "frozen_input_cases": len(audit), "metrics": results,
    }, indent=2))
    (output / "predictions.json").write_text(json.dumps(wins, indent=2))


def load_model(models, gguf, llama=None):
    if llama is not None:
        from llama_backbone import FILES, REPO, REVISION, verify

        verify(llama)
        model = CoalitionJudge(models, judge_path=llama)
        model.provenance = {"name": "Llama-3.1-8B-Instruct BF16", "repo": REPO, "revision": REVISION,
                            "weight_sha256": {name: digest for name, digest in FILES.items()
                                              if name.endswith(".safetensors")}}
        return model
    with gguf.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != GGUF_HASH:
            raise ValueError("Unrecognized Qwen GGUF model")
    model = CoalitionJudge(models, gguf=gguf)
    model.provenance = {"name": "Qwen2.5-3B-Instruct Q4_K_M", "weight_sha256": GGUF_HASH}
    return model


def model_eos(model, gguf, llama=None):
    return model.tokenizer.eos_token_id if llama is not None else checkpoint_eos(gguf)


def checkpoint_eos(gguf):
    from gguf import GGUFReader

    field = GGUFReader(gguf).get_field("tokenizer.ggml.eos_token_id")
    if field is None:
        raise ValueError("The checkpoint does not declare an EOS token")
    return int(field.contents())


class PassageRanker:
    def __init__(self, directory):
        with (directory / "model.safetensors").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != RERANKER_HASH:
                raise ValueError("Unexpected MiniLM reranker")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True)
        self.model.to("cuda").eval()

    @torch.inference_mode()
    def score(self, questions, passages, chunk=256):
        scores = []
        for start in range(0, len(questions), chunk):
            encoded = self.tokenizer(
                questions[start:start + chunk], passages[start:start + chunk],
                truncation="only_second", max_length=320, padding=True, return_tensors="pt",
            ).to("cuda")
            scores.extend(self.model(**encoded).logits[:, 0].float().cpu().tolist())
        return scores


def content_words(text):
    return set(re.findall(r"\b[\w-]{3,}\b", text.casefold())) - STOP


def shortlists(raw):
    # Keep strong anchors from the first SAG2 round while leaving room for expansions.
    return {
        "dense": raw["dense_pool"][:24],
        "bm25": raw["bm25_pool"][:24],
        "sag2": list(dict.fromkeys([*raw["bm25_pool"][:8], *raw["sag2_pool"]]))[:24],
    }


def construct_routes(question, documents, ranked, score):
    full = tuple(ranked[:4])
    if len(full) < 2:
        return {name: full for name in ROUTES}, (0.0, 0.0, float("-inf"))
    first, second = full[:2]
    query = content_words(question)
    first_document_words = content_words(documents[first].title + " " + documents[first].text)
    outstanding = query - first_document_words

    def coverage(index):
        return len(outstanding & content_words(documents[index].title + " " + documents[index].text))

    # A new query term needs a relevance boost to displace the second-ranked passage.
    bridge = max(full[1:], key=lambda index: (score[index] + 1.0 * coverage(index), -full.index(index)))
    routes = {"full": full, "single": (first,), "pair": (first, second), "bridge": (first, bridge)}
    return routes, (score[first] - score[second], float(coverage(bridge)), score[first])


def prepare(questions, documents, model, ranker, workers):
    retrieved = retrieve_references(questions, documents, model, workers, include_pool=True)
    pools = [shortlists(row) for row in retrieved]
    keys = list(dict.fromkeys((i, index) for i, row in enumerate(pools)
                              for name in MODES for index in row[name]))
    print(f"Reranking {len(keys)} question-passage pairs", flush=True)
    passage_scores = ranker.score(
        [questions[i].text for i, _ in keys],
        [documents[index].title + " " + documents[index].text[:650] for _, index in keys],
    )
    scores = dict(zip(keys, passage_scores))
    plans, features = [], []
    for i, (question, row) in enumerate(zip(questions, pools)):
        bundles = {"closed": (), "native_dense": tuple(retrieved[i]["dense"])}
        geometry = {}
        for mode, pool in row.items():
            relevance = {index: scores[i, index] for index in pool}
            ranked = sorted(pool, key=lambda index: -relevance[index])
            candidates, values = construct_routes(question.text, documents, ranked, relevance)
            bundles.update({f"{mode}_{kind}": indices for kind, indices in candidates.items()})
            geometry[mode] = values
        plans.append(bundles)
        features.append(geometry)
    margins = score_bundles(model, questions, documents, plans)
    output = []
    for row, paths, geometry, original in zip(margins, plans, features, pools):
        modes = {}
        for mode in MODES:
            gap, coverage, rank = geometry[mode]
            values = {route: row[f"{mode}_{route}"] for route in ROUTES}
            modes[mode] = {
                "margin": values,
                "gap": gap, "coverage": coverage, "top_relevance": rank if math.isfinite(rank) else -100.0,
                "disagreement": int(len({score >= 0 for score in values.values()}) > 1),
                "bundles": {k: tuple(documents[j].id for j in paths[f"{mode}_{k}"]) for k in ROUTES},
                "pool": tuple(documents[j].id for j in original[mode]),
            }
        output.append({"modes": modes, "closed": row["closed"], "native_dense": row["native_dense"]})
    return output


@dataclass(frozen=True)
class Rule:
    route: str
    feature: str
    threshold: float

    def applies(self, row):
        return row[self.feature] >= self.threshold and row["disagreement"] == 1


@dataclass(frozen=True)
class Selection:
    default: str
    rules: tuple[Rule, ...] = ()

    def choose(self, row):
        for rule in reversed(self.rules):
            if rule.applies(row):
                return rule.route
        return self.default


LIBRARY = {
    "single": tuple(Rule("single", "gap", k) for k in (0.25, 0.75, 1.5, 3.0)),
    "pair": tuple(Rule("pair", "top_relevance", k) for k in (-1.0, 1.0, 3.0, 5.0)),
    "bridge": tuple(Rule("bridge", "coverage", k) for k in (0.0, 1.0, 2.0, 3.0)),
}


def verify_change(previous, candidate, rows):
    gains = {"BoolQ": 0, "StrategyQA": 0}
    for domain, answer, row in rows:
        a = int(row["margin"][previous.choose(row)] >= 0)
        b = int(row["margin"][candidate.choose(row)] >= 0)
        gains[domain] += int(b == answer) - int(a == answer)
    return gains


def update(base, rounds, adaptive):
    active = base
    history, feedback, gates = [], [], []
    operators = tuple(LIBRARY)
    credit = {operator: [0, 0] for operator in operators}
    for i, (observations, gate) in enumerate(rounds):
        feedback.extend(observations)
        gates.extend(gate)
        if adaptive:
            operator = max(operators, key=lambda name: credit[name][1] / max(1, credit[name][0])
                           + 1.05 / math.sqrt(1 + credit[name][0]))
        else:
            operator = operators[i % len(operators)]
        candidates = [Selection(active.default, (*active.rules, rule)) for rule in LIBRARY[operator]
                      if rule not in active.rules and rule.route != active.default]
        candidates.sort(key=lambda proposal: -sum(verify_change(active, proposal, feedback).values()))
        gain = 0
        chosen = None
        for proposal in candidates[:2]:
            recurring = verify_change(active, proposal, feedback)
            forward = verify_change(active, proposal, gate)
            validated = verify_change(active, proposal, gates)
            if sum(recurring.values()) > 0 and sum(forward.values()) > 0 and sum(validated.values()) >= 2:
                if min(validated.values()) >= 0 and sum(validated.values()) > gain:
                    chosen, gain = proposal, sum(validated.values())
        accepted = chosen is not None and len(active.rules) < 3
        credit[operator][0] += 1
        credit[operator][1] += gain if accepted else 0
        if accepted:
            active = chosen
        history.append({"round": i + 1, "operator": operator, "accepted": accepted, "validated_gain": gain,
                        "operator_history": {name: tuple(values) for name, values in credit.items()}})
    return active, history


def training_rows(development, mode, index):
    return [(task, questions[j].answer, rows[j]["modes"][mode])
            for task, (questions, rows) in development.items() for j in index]


def fit_policies(development):
    selected, histories = {}, {}
    for mode in MODES:
        labels = training_rows(development, mode, range(48))
        base = max((Selection(route) for route in ROUTES), key=lambda policy: sum(
            int(item["margin"][policy.default] >= 0) == y for _, y, item in labels
        ))
        rounds = []
        for i in range(48, 144, 16):
            feedback = training_rows(development, mode, range(i, i + 8))
            gate = training_rows(development, mode, range(i + 8, i + 16))
            rounds.append((feedback, gate))
        selected[f"{mode}_best_static"] = mode, base
        for tag, adaptive in (("fixed", False), ("rsi", True)):
            arm = f"{mode}_{tag}"
            policy, history = update(base, rounds, adaptive)
            selected[arm], histories[arm] = (mode, policy), history
    return selected, histories


def evaluate(questions, rows, policies):
    verdicts = {arm: [] for arm in ("closed_book", "native_dense")}
    for mode in MODES:
        verdicts.update({f"{mode}_joint": [], f"{mode}_single": []})
    verdicts.update({name: [] for name in policies})
    ids = []
    for question, row in zip(questions, rows):
        result = {"id": question.id, "label": question.answer, "selected": {}}
        verdicts["closed_book"].append(int(row["closed"] >= 0))
        verdicts["native_dense"].append(int(row["native_dense"] >= 0))
        for mode in MODES:
            item = row["modes"][mode]
            verdicts[f"{mode}_joint"].append(int(item["margin"]["full"] >= 0))
            verdicts[f"{mode}_single"].append(int(item["margin"]["single"] >= 0))
        for arm, (mode, policy) in policies.items():
            item = row["modes"][mode]
            route = policy.choose(item)
            result["selected"][arm] = {"route": route, "evidence_ids": item["bundles"][route]}
            verdicts[arm].append(int(item["margin"][route] >= 0))
        result["gold_steps"] = [sorted(ids) for ids in question.gold_steps]
        for arm, predictions in verdicts.items():
            result[arm] = predictions[-1]
        ids.append(result)
    truth = [question.answer for question in questions]
    report = {arm: paired_metrics(truth, prediction, verdicts["dense_fixed"])
              for arm, prediction in verdicts.items()}
    for mode in MODES:
        # Diagnostic coverage of candidate and selected references; evaluation only.
        for arm in (f"{mode}_joint", f"{mode}_single", f"{mode}_fixed", f"{mode}_rsi"):
            coverage, full_coverage = [], []
            for question, row in zip(questions, rows):
                if not question.gold_steps:
                    continue
                item = row["modes"][mode]
                route = "full" if arm.endswith("joint") else "single"
                if arm in policies:
                    route = policies[arm][1].choose(item)
                final_ids = set(item["bundles"][route])
                coverage.append(np.mean([bool(final_ids & gold) for gold in question.gold_steps]))
                full_coverage.append(np.mean([bool(set(item["pool"]) & gold) for gold in question.gold_steps]))
            report[arm]["selected_evidence_coverage"] = float(np.mean(coverage))
            report[arm]["candidate_evidence_coverage"] = float(np.mean(full_coverage))
    return report, ids


def confirm(data, model, ranker, workers, output):
    b_docs, b_queries = load_boolq(data)
    s_docs, s_queries = load_strategyqa(data)
    rooms = {
        "BoolQ": (b_docs, b_queries[:144], b_queries[1552:1872]),
        "StrategyQA": (s_docs, s_queries[1152:1296], s_queries[1600:1800]),
    }
    for _, development, test in rooms.values():
        if {q.id for q in development} & {q.id for q in test}:
            raise ValueError("Confirmatory cases overlap development")
        normalized = {fingerprint(q.text) for q in development}
        test[:] = [q for q in test if fingerprint(q.text) not in normalized]
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps({
        "predeclared_primary": "sag2_rsi vs dense_fixed",
        "development": {task: [q.id for q in entry[1]] for task, entry in rooms.items()},
        "confirmatory": {task: [q.id for q in entry[2]] for task, entry in rooms.items()},
        "models": {"decision_gguf_sha256": GGUF_HASH, "reranker_sha256": RERANKER_HASH},
        "maximum_candidates_per_retriever": 24, "maximum_evidence_per_candidate_answer": 4,
        "scope": "benign QA using a common local judge and equal candidate budgets",
    }, indent=2))
    development = {}
    for name, (docs, train, _) in rooms.items():
        print(f"Development {name}, {len(train)} cases", flush=True)
        development[name] = train, prepare(train, docs, model, ranker, workers)
    policies, histories = fit_policies(development)
    (output / "frozen-policies.json").write_text(json.dumps({
        "policies": {arm: {"retriever": mode, **asdict(policy)} for arm, (mode, policy) in policies.items()},
        "history": histories,
    }, indent=2))
    all_metrics, predictions = {}, {}
    for name, (docs, _, test) in rooms.items():
        print(f"Confirming on {name}, {len(test)} cases", flush=True)
        rows = prepare(test, docs, model, ranker, workers)
        all_metrics[name], predictions[name] = evaluate(test, rows, policies)
        (output / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
        (output / "predictions.json").write_text(json.dumps(predictions))


def author_check(data, model, ranker, workers, output, policy_file):
    docs, _ = load_strategyqa(data)
    questions = author_split(data, docs)
    raw = policy_file.read_bytes()
    source = json.loads(raw)
    policies = {
        name: (spec["retriever"], Selection(spec["default"], tuple(Rule(**rule) for rule in spec["rules"])))
        for name, spec in source["policies"].items()
    }
    if not {"dense_fixed", "sag2_rsi"}.issubset(policies):
        raise ValueError("Frozen policies must contain both predeclared comparison arms")
    rows = prepare(questions, docs, model, ranker, workers)
    metrics, predictions = evaluate(questions, rows, policies)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "predictions.json").write_text(json.dumps(predictions))
    (output / "protocol.json").write_text(json.dumps({
        "policy_file_sha256": hashlib.sha256(raw).hexdigest(),
        "model_gguf_sha256": GGUF_HASH, "reranker_sha256": RERANKER_HASH,
        "scope": "author StrategyQA development questions with previously frozen policies",
        "case_ids": [q.id for q in questions],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--audit", type=Path, default=Path("qa-native-retrieval/retrieval-audit.json"))
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--confirm", action="store_true")
    modes.add_argument("--author-policies", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    model = load_model(args.models, args.gguf)
    if args.confirm:
        confirm(args.data, model, PassageRanker(args.models / "minilm-reranker"), args.workers, args.output)
    elif args.author_policies:
        author_check(args.data, model, PassageRanker(args.models / "minilm-reranker"),
                     args.workers, args.output, args.author_policies)
    else:
        diagnose(args.data, args.audit, model, args.output)


if __name__ == "__main__":
    main()

