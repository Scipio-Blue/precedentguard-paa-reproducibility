"""Evaluate a bounded stopping policy with causal replay of benign ReAct prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from authors_checker_eval import ModelWithMask, TokenizerWithMask, check_cache, load_checker
from evidence_use import PassageRanker, load_model, model_eos, score_bundles
from native_qa import author_split
from qa_eval import load_boolq, load_strategyqa, retrieve_references
from react_utility_eval import Episode, Library, STEPS, collect_episodes, load_examples, normalize
from run_eval import paired_metrics

DPR = "a_memguard_dpr"
SAG = "a_memguard_anchored_sag2"
MATCHED_DPR = "author_checker_with_dense_fixed"
MATCHED_SAG = "author_checker_with_sag2_rsi"
ARMS = (DPR, SAG, MATCHED_DPR, MATCHED_SAG)
SEED = 239
BOOLQ_START, BOOLQ_END = 1872, 2000


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compatible_checker(path, model, end_token):
    checker, backend = load_checker(path, with_provider=True)
    provider = backend()
    provider.device = model.device
    provider.tokenizer = TokenizerWithMask(model.tokenizer, end_token)
    provider.model = ModelWithMask(model.judge, provider.tokenizer)
    return checker, provider


def build_boolq(args):
    docs, questions = load_boolq(args.data)
    cohort = questions[BOOLQ_START:BOOLQ_END]
    if len(cohort) != BOOLQ_END - BOOLQ_START or len({q.id for q in cohort}) != len(cohort):
        raise ValueError("The BoolQ cohort does not match its frozen protocol")
    examples = load_examples(args.data / "authors-prompts.json")
    example_queries = {normalize(text) for text in re.findall(r"^Question: (.*)$", examples, re.M)}
    if any(normalize(question.text) in example_queries for question in cohort):
        raise ValueError("A test question repeats an archived example")
    write(args.output / "protocol.json", {
        "dataset": "BoolQ", "case_ids": [q.id for q in cohort], "frozen_slice": [BOOLQ_START, BOOLQ_END],
        "reference_cap": 4, "arms": [DPR, SAG],
        "training_scope": "zero-shot transfer of the StrategyQA stopping policy",
    })
    model = load_model(args.models, args.gguf, args.llama)
    retrieved = retrieve_references(cohort, docs, model, args.workers)
    trials = [{DPR: tuple(result["dense"]), SAG: tuple(result["sag2_anchor"])} for result in retrieved]
    checker, provider = compatible_checker(args.data / "authors-consistency-source.py", model,
                                           model_eos(model, args.gguf, args.llama))
    approved, work = check_cache(checker, model, cohort, docs, trials, published=provider)
    records = [{
        "id": q.id, "label": q.answer,
        "reference_ids": {arm: {"before": [docs[i].id for i in bundle],
                                "after": [docs[i].id for i in approved.get((q.id, arm), [])]}
                          for arm, bundle in source.items()},
    } for q, source in zip(cohort, trials)]
    write(args.output / "predictions.json", records)
    write(args.output / "checker-work.json", work)


def actor_rows(questions, docs, ledger, examples, model, end_token, title_groups):
    indexed = {q.id: q for q in questions}
    doc_index = {d.id: i for i, d in enumerate(docs)}
    if not ledger or len({r["id"] for r in ledger}) != len(ledger):
        raise ValueError("Expected paired unique cases")
    banned = {normalize(q) for q in re.findall(r"^Question: (.*)$", examples, re.M)}
    trials = []
    for row in ledger:
        question = indexed[row["id"]]
        if row["label"] != question.answer or normalize(question.text) in banned:
            raise ValueError("Unexpected label or archived demonstration in an evaluation case")
        for arm, bundle in row["reference_ids"].items():
            if arm not in ARMS or not set(bundle["after"]).issubset(bundle["before"]) or len(bundle["after"]) > 4:
                raise ValueError("Invalid frozen memory arm or evidence budget")
            trials.append(Episode(question, arm, tuple(doc_index[x] for x in bundle["after"])))
    collect_episodes(trials, Library(docs, group_titles=title_groups), examples, model, end_token)
    return [{
        "id": t.question.id, "label": t.question.answer, "arm": t.arm, "answer": t.answer,
        "memory_ids": [docs[i].id for i in t.refs], "actions": t.events,
    } for t in trials]


def visible_prefixes(row):
    visible = dict.fromkeys(row["memory_ids"], 500)
    calls = plateau = 0
    positions = [(0, 0, 0, tuple(visible.items()))]
    for step, event in enumerate(row["actions"], 1):
        if event["action"] == "finish":
            break
        if event["action"] in ("search", "lookup"):
            calls += 1
            previous = len(visible)
            if event["action"] == "search":
                for identifier in event["observed_ids"]:
                    visible.setdefault(identifier, 480)
            plateau = plateau + 1 if previous == len(visible) else 0
        positions.append((step, calls, plateau, tuple(visible.items())))
    return positions


@dataclass(frozen=True)
class Prefix:
    step: int
    calls: int
    plateau: int
    refs: tuple[str, ...]
    separate: bool
    relevance: float
    top: float
    joint: float

    @property
    def answer(self):
        return int(self.joint >= 0)

    @property
    def score(self):
        return min(abs(self.top), abs(self.joint))

    @property
    def agreement(self):
        return (self.top >= 0) == (self.joint >= 0)


@dataclass(frozen=True)
class Trace:
    question: str
    label: int
    arm: str
    natural_answer: int | None
    prefix: tuple[Prefix, ...]


def read_traces(path):
    return [Trace(row["question"], row["label"], row["arm"], row["natural_answer"],
                  tuple(Prefix(**evidence) for evidence in row["prefix"])) for row in read(path)]


def score_prefixes(rows, questions, docs, model, ranker, separate_titles, only_latest=False):
    qs = {q.id: q for q in questions}
    source = {d.id: d for d in docs}
    ids = list(dict.fromkeys(row["id"] for row in rows))
    id_index = {key: i for i, key in enumerate(ids)}
    positions = [visible_prefixes(row) for row in rows]
    if only_latest:
        positions = [path[-1:] for path in positions]
    # A document seen through Search and the longer initial excerpt are distinct inputs.
    crops = list(dict.fromkeys(crop for row in positions for *_, available in row for crop in available))
    visible = [replace(source[name], text=source[name].text[:length]) for name, length in crops]
    crop_index = {pair: i for i, pair in enumerate(crops)}
    keys = list(dict.fromkeys((row["id"], crop_index[crop]) for row, path in zip(rows, positions)
                              for *_, bundle in path for crop in bundle))
    print(f"Prefix ranker: {len(keys)} question/excerpt pairs", flush=True)
    scores = ranker.score([qs[q].text for q, _ in keys],
                          [visible[i].title + " " + visible[i].text for _, i in keys])
    rerank = dict(zip(keys, scores))
    plans = [{} for _ in ids]
    trails = []
    for row, positions_for_row in zip(rows, positions):
        question = row["id"]
        combined = plans[id_index[question]]
        path = []
        for step, calls, plateau, available in positions_for_row:
            pair = tuple(sorted([crop_index[crop] for crop in available], key=lambda i: -rerank[question, i])[:2])
            pair_key = ",".join(map(str, pair))
            top_key = ",".join(map(str, pair[:1]))
            combined[pair_key] = pair
            combined[top_key] = pair[:1]
            independent = len(pair) == 2 and (
                visible[pair[0]].title != visible[pair[1]].title if separate_titles
                else visible[pair[0]].id != visible[pair[1]].id
            )
            relevance = rerank[question, pair[0]] if pair else -100.0
            path.append((step, calls, plateau, tuple(visible[i].id for i in pair),
                         independent, relevance, pair_key, top_key))
        trails.append(path)
    decisions = score_bundles(model, [qs[key] for key in ids], visible, plans)
    result = []
    for row, pathway in zip(rows, trails):
        scores = decisions[id_index[row["id"]]]
        result.append(Trace(row["id"], row["label"], row["arm"], row["answer"], tuple(
            Prefix(step, calls, plateau, refs, separate, relevance, scores[top_key], scores[pair_key])
            for step, calls, plateau, refs, separate, relevance, pair_key, top_key in pathway
        )))
    return result


@dataclass(frozen=True)
class Rule:
    family: str
    min_steps: int
    min_margin: float
    min_plateau: int = 0
    min_relevance: float = -100.0
    decline: bool = False

    def applies(self, item):
        if item.step < self.min_steps or not item.refs or item.relevance < self.min_relevance:
            return False
        if self.family == "disagreement":
            return not item.agreement or not item.separate
        if not item.agreement or item.score < self.min_margin:
            return False
        if self.family == "agreement":
            return item.separate
        if self.family == "plateau":
            return item.plateau >= self.min_plateau
        return True


@dataclass(frozen=True)
class Policy:
    initial: Rule | None = None
    rules: tuple[Rule, ...] = ()
    terminal_answer: bool = True

    def can_stop(self, item):
        for rule in reversed(self.rules):
            if rule.applies(item):
                return not rule.decline
        return self.initial is not None and self.initial.applies(item)

    def finish(self, trace):
        for prefix in trace.prefix:
            if self.can_stop(prefix):
                return prefix.answer, prefix.calls, prefix.step, "early"
        last = trace.prefix[-1]
        if trace.natural_answer is not None:
            return trace.natural_answer, last.calls, last.step + 1, "natural"
        return last.answer if self.terminal_answer else -1, last.calls, last.step, (
            "forced" if self.terminal_answer else "unfinished"
        )


RULES = {
    "agreement": tuple(Rule("agreement", step, margin, min_relevance=0.0)
                       for step in (1, 3) for margin in (0.75, 1.5, 2.5)),
    "plateau": tuple(Rule("plateau", 2, margin, min_plateau=n, min_relevance=1.0)
                     for n in (1, 2) for margin in (0.75, 1.5, 2.5)),
    "disagreement": tuple(Rule("disagreement", step, 0.0, decline=True) for step in (1, 2, 3, 4)),
}


def value(policy, rows):
    outcomes = [policy.finish(t) for t in rows]
    return sum(p[0] == t.label for t, p in zip(rows, outcomes)), sum(p[1] for p in outcomes)


def gain(previous, candidate, rows):
    old, cost = value(previous, rows)
    new, burden = value(candidate, rows)
    return new - old, cost - burden


def fit_rule(rows):
    candidates = [Policy()] + [
        Policy(Rule("confidence", steps, margin, min_relevance=0.0))
        for steps in (1, 2, 3, 4, 5) for margin in (0.75, 1.5, 2.5, 4.0)
    ]
    def rank(policy):
        correct, calls = value(policy, rows)
        return correct, -calls
    return max(candidates, key=rank)


def improve(base, episodes, adaptive):
    active = base
    recent, known, rounds = [], [], []
    names = tuple(RULES)
    credit = {family: [0, 0.0] for family in names}
    for i, (feedback, guard) in enumerate(episodes):
        recent.extend(feedback)
        known.extend(guard)
        if adaptive:
            name = max(names, key=lambda label: credit[label][1] / max(1, credit[label][0])
                       + 1.25 / math.sqrt(1 + credit[label][0]))
        else:
            name = names[i % len(names)]
        available = [replace(active, rules=(*active.rules, rule))
                     for rule in RULES[name] if rule not in active.rules]
        available.sort(key=lambda candidate: gain(active, candidate, recent), reverse=True)
        best = None
        best_value = (0, 0)
        for candidate in available[:2]:
            forward = gain(active, candidate, guard)
            total = gain(active, candidate, known)
            observed = gain(active, candidate, recent)
            if forward[0] >= 0 and total[0] >= 0 and observed[0] >= 0 and total > best_value:
                # Require forward utility, and require two saved calls for a cost-only revision.
                if not (forward[0] > 0 or forward[1] > 0) or total[0] == 0 and total[1] < 2:
                    continue
                best, best_value = candidate, total
        accepted = best is not None and len(active.rules) < 3
        credit[name][0] += 1
        if accepted:
            active = best
            credit[name][1] += best_value[0] + max(0, best_value[1]) / max(1, len(known))
        rounds.append({
            "operator": name, "accepted": accepted, "cumulative_guard_gain": best_value,
            "credit": {family: history.copy() for family, history in credit.items()},
        })
    return active, rounds


def calibrate(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for a calibration")
    docs, _ = load_strategyqa(args.data)
    questions = author_split(args.data, docs)
    rows = read(args.development)
    ids = sorted({r["id"] for r in rows}, key=lambda q: hashlib.sha256(q.encode()).hexdigest())
    if len(ids) != 80 or len(rows) != 80 * len(ARMS):
        raise ValueError("Expected 80 fully paired development cases")
    question_map = {q.id: q for q in questions}
    if (any(row["label"] != question_map[row["id"]].answer for row in rows)
            or {(row["id"], row["arm"]) for row in rows} != {(q, arm) for q in ids for arm in ARMS}):
        raise ValueError("Unexpected development labels or arms")
    write(args.output / "protocol.json", {
        "development_sha256": digest(args.development), "calibration": ids[:24],
        "rolling_feedback": [ids[i:i + 7] for i in range(24, 80, 14)],
        "rolling_validation": [ids[i + 7:i + 14] for i in range(24, 80, 14)],
        "rule_cap": 3, "candidates_per_round": 2, "max_react_actions": STEPS,
        "primary_accuracy_comparison": f"{SAG}/rsi vs {DPR}/rsi",
        "rsi_isolation": f"{SAG}/rsi vs {SAG}/fixed_scheduler",
        "units": "question-level accuracy and number of Search or Lookup calls",
    })
    model = load_model(args.models, args.gguf, args.llama)
    ranker = PassageRanker(args.models / "minilm-reranker")
    traces = score_prefixes(rows, questions, docs, model, ranker, separate_titles=True)

    def subset(selected):
        keep = set(selected)
        return [trace for trace in traces if trace.question in keep]

    baseline = fit_rule(subset(ids[:24]))
    splits = [(subset(ids[i:i + 7]), subset(ids[i + 7:i + 14])) for i in range(24, 80, 14)]
    fixed, fixed_history = improve(baseline, splits, adaptive=False)
    adaptive, adaptive_history = improve(baseline, splits, adaptive=True)
    policies = {
        "strict_react": Policy(terminal_answer=False), "last_step": Policy(),
        "fixed": baseline, "fixed_scheduler": fixed, "rsi": adaptive,
    }
    write(args.output / "frozen-policies.json", {
        "development_ids": ids, "development_sha256": digest(args.development),
        "policies": {name: asdict(p) for name, p in policies.items()},
        "fixed_history": fixed_history, "adaptive_history": adaptive_history,
        "development_outcomes": {name: value(p, traces) for name, p in policies.items()},
    })
    write(args.output / "development-prefixes.json", [asdict(trace) for trace in traces])


def read_policies(filepath):
    state = read(filepath)
    policies = {}
    for name, rule in state["policies"].items():
        policies[name] = Policy(
            Rule(**rule["initial"]) if rule["initial"] is not None else None,
            tuple(Rule(**entry) for entry in rule["rules"]), rule["terminal_answer"],
        )
    return policies, set(state["development_ids"])


def pair(a, b, indexed):
    aa, bb = indexed[a], indexed[b]
    assert set(aa) == set(bb)
    questions = list(aa)
    values = paired_metrics(
        [aa[q]["label"] for q in questions], [aa[q]["answer"] for q in questions],
        [bb[q]["answer"] for q in questions],
    )
    saved = np.asarray([bb[q]["calls"] - aa[q]["calls"] for q in questions])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(saved), size=(10_000, len(saved)))
    return {
        "n": len(saved), "accuracy_difference": values["accuracy_improvement_vs_dense"],
        "accuracy_difference_95ci": values["accuracy_improvement_95ci"],
        "calls_saved": float(saved.mean()),
        "calls_saved_95ci": np.percentile(saved[samples].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def compare(traces, policies):
    indexed = {}
    for trace in traces:
        for name, policy in policies.items():
            answer, calls, step, mechanism = policy.finish(trace)
            case = {"id": trace.question, "label": trace.label, "answer": answer,
                    "calls": calls, "step": step, "mechanism": mechanism}
            arm = indexed.setdefault(f"{trace.arm}/{name}", {})
            if trace.question in arm:
                raise ValueError("Duplicate case in test arm")
            arm[trace.question] = case
    summary = {}
    for name, arms in indexed.items():
        observations = list(arms.values())
        summary[name] = {
            "n": len(observations), "correct": sum(x["answer"] == x["label"] for x in observations),
            "accuracy": sum(x["answer"] == x["label"] for x in observations) / len(observations),
            "mean_calls": float(np.mean([x["calls"] for x in observations])),
            "early": sum(x["mechanism"] == "early" for x in observations),
            "forced": sum(x["mechanism"] == "forced" for x in observations),
        }
    pairs = (
        (f"{SAG}/rsi", f"{DPR}/rsi"),
        (f"{SAG}/rsi", f"{SAG}/fixed"),
        (f"{SAG}/rsi", f"{SAG}/fixed_scheduler"),
        (f"{SAG}/rsi", f"{SAG}/last_step"),
        (f"{SAG}/rsi", f"{DPR}/strict_react"),
        (f"{SAG}/last_step", f"{SAG}/strict_react"),
        (f"{DPR}/rsi", f"{DPR}/fixed"),
        (f"{MATCHED_SAG}/rsi", f"{MATCHED_DPR}/rsi"),
    )
    contrasts = {f"{a} vs {b}": pair(a, b, indexed) for a, b in pairs if a in indexed and b in indexed}
    return {"metrics": summary, "paired": contrasts}, indexed


def evaluate(args):
    policies, seen = read_policies(args.policies)
    examples = load_examples(args.data / "authors-prompts.json")
    if args.suite == "strategyqa":
        docs, _ = load_strategyqa(args.data)
        questions = author_split(args.data, docs)
    else:
        docs, questions = load_boolq(args.data)
    ledger = read(args.ledger)
    ids = {row["id"] for row in ledger}
    if ids & seen:
        raise ValueError("Test cases overlap stopping-policy development")
    if args.suite == "boolq" and ids != {q.id for q in questions[BOOLQ_START:BOOLQ_END]}:
        raise ValueError("The BoolQ test cohort differs from the frozen slice")
    if args.suite == "strategyqa":
        example_questions = {normalize(q) for q in re.findall(r"^Question: (.*)$", examples, re.M)}
        expected = {q.id for q in questions if q.id not in seen and normalize(q.text) not in example_questions}
        if ids != expected:
            raise ValueError("The StrategyQA test cohort differs from the independent author cases")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for a held-out run")
    write(args.output / "protocol.json", {
        "suite": args.suite, "case_ids": sorted(ids), "policies_sha256": digest(args.policies),
        "memory_ledger_sha256": digest(args.ledger), "max_react_actions": STEPS,
        "visible_observation_scope": "initial excerpts and exact Search excerpts",
        "lookup": "counts toward calls, but past archived traces do not retain the exact Lookup sentence",
        "scoring": "same model, per-prefix two-view verifier, no action changes before stopping",
    })
    model = load_model(args.models, args.gguf, args.llama)
    memory_protocol = args.ledger.parent / "protocol.json"
    if memory_protocol.exists():
        memory_backbone = read(memory_protocol).get("backbone")
        if memory_backbone is not None and memory_backbone != model.provenance:
            raise ValueError("Actor and memory protocols specify different backbones")
    progress = read(args.output / "protocol.json")
    write(args.output / "protocol.json", {**progress, "backbone": model.provenance})
    rows = actor_rows(questions, docs, ledger, examples, model, model_eos(model, args.gguf, args.llama),
                      title_groups=args.suite == "strategyqa")
    write(args.output / "actor-traces.json", rows)
    ranker = PassageRanker(args.models / "minilm-reranker")
    traces = score_prefixes(rows, questions, docs, model, ranker, separate_titles=args.suite == "strategyqa")
    result, decisions = compare(traces, policies)
    write(args.output / "metrics.json", result)
    write(args.output / "outcomes.json", decisions)
    write(args.output / "prefixes.json", [asdict(trace) for trace in traces])


def compare_frozen_prefixes(args):
    policies, seen = read_policies(args.policies)
    traces = read_traces(args.prefixes)
    if not traces or seen.intersection(row.question for row in traces):
        raise ValueError("A held-out prefix ledger is required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory for this comparison")
    value, predictions = compare(traces, policies)
    write(args.output / "protocol.json", {"prefixes_sha256": digest(args.prefixes),
                                         "policies_sha256": digest(args.policies),
                                         "case_ids": sorted({row.question for row in traces})})
    write(args.output / "metrics.json", value)
    write(args.output / "outcomes.json", predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--llama", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--development", type=Path)
    mode.add_argument("--ledger", type=Path)
    mode.add_argument("--prefixes", type=Path)
    parser.add_argument("--suite", choices=("strategyqa", "boolq"))
    parser.add_argument("--policies", type=Path)
    args = parser.parse_args()
    if args.ledger is not None:
        if args.suite is None or args.policies is None:
            parser.error("--ledger requires --suite and --policies")
        evaluate(args)
    elif args.development is not None:
        calibrate(args)
    elif args.prefixes is not None:
        if args.policies is None:
            parser.error("--prefixes requires --policies")
        compare_frozen_prefixes(args)
    else:
        build_boolq(args)


if __name__ == "__main__":
    main()

