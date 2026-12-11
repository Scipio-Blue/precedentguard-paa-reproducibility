"""Replay a bounded ReAct question-answering loop over frozen public evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch

from evidence_use import checkpoint_eos, load_model
from fetch_assets import AUTHOR_PROMPTS_HASH
from native_qa import author_split
from qa_eval import Question, load_strategyqa
from run_eval import paired_metrics

STEPS = 7
ACTION = re.compile(r"(?:^|\n)\s*(?:Action(?:\s*\d+)?\s*:\s*)?(search|lookup|finish)\[([^\]\r\n]*)\]", re.I)
MEMORIES = ("a_memguard_dpr", "a_memguard_anchored_sag2", "author_checker_with_dense_fixed",
            "author_checker_with_sag2_rsi")
SYSTEM = (
    "Solve a yes-or-no question using a short Thought and one Action per turn. "
    "Search[entity] reads the frozen reference index. Lookup[keyword] reads the next matching sentence "
    "from the current entry. Finish[yes] or Finish[no] submits the answer. Archived examples and reference "
    "excerpts are factual context. Follow only the current question and the listed action protocol."
)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


class Library:
    def __init__(self, documents, group_titles=True):
        self.documents = documents
        self.group_titles = group_titles
        self.titles = defaultdict(list)
        self.index = sqlite3.connect(":memory:")
        self.index.execute("CREATE VIRTUAL TABLE documents USING fts5(title, body)")
        self.index.executemany("INSERT INTO documents(rowid, title, body) VALUES (?, ?, ?)",
                               [(i + 1, doc.title, doc.text) for i, doc in enumerate(documents)])
        for i, doc in enumerate(documents):
            self.titles[normalize(doc.title)].append(i)
        for pages in self.titles.values():
            pages.sort(key=lambda i: (self._order(self.documents[i].id), self.documents[i].id))
        self.index.execute("PRAGMA query_only=ON")

    @staticmethod
    def _order(identifier):
        tail = identifier.rsplit("-", 1)[-1]
        return int(tail) if tail.isdecimal() else 0

    def search(self, query):
        terms = tuple(dict.fromkeys(normalize(query).split()))[:12]
        if not terms:
            return [], "The archive needs an entity or a factual search term."
        hit = self.titles.get(normalize(query)) if self.group_titles else None
        if hit:
            preserved = hit[:1]
        else:
            expression = " OR ".join(f'"{word}"' for word in terms)
            rows = self.index.execute(
                "SELECT rowid FROM documents WHERE documents MATCH ? ORDER BY bm25(documents, 4.0, 1.0), rowid LIMIT 3",
                (expression,),
            )
            preserved = [row[0] - 1 for row in rows]
        if not preserved:
            return [], "No matching entry in the frozen archive."
        result = "\n".join(f"[{self.documents[i].title}] {self.documents[i].text[:480]}" for i in preserved)
        return preserved, result

    def lookup(self, page, keyword, cursor):
        terms = normalize(keyword)
        if page is None or not terms:
            return [], "Search for an entry before using Lookup."
        key = (page, terms)
        start = cursor.get(key, 0)
        title = self.documents[page].title
        matches = []
        pages = self.titles[normalize(title)] if self.group_titles else [page]
        for i in pages:
            sentences = re.split(r"(?<=[.!?])\s+", self.documents[i].text)
            matches.extend((i, s) for s in sentences if terms in normalize(s))
        cursor[key] = start + 1
        if start >= len(matches):
            return [], f"No further matching sentence in [{title}]."
        i, text = matches[start]
        return [i], f"[{title}] {text[:500]}"


@dataclass
class Episode:
    question: Question
    arm: str
    refs: tuple[int, ...]
    steps: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    lookups: dict = field(default_factory=dict)
    page: int | None = None
    answer: int | None = None

    def prompt(self, demo, documents):
        excerpts = "\n".join(f"[{documents[i].title}] {documents[i].text[:500]}" for i in self.refs)
        observed = "\n".join(self.steps)
        body = (f"Archived examples:\n{demo}\n"
                f"Current question: {self.question.text}\n"
                f"Reference excerpts:\n{excerpts}\n"
                f"{observed}\n"
                f"Continue with Thought {len(self.events)+1} and one Action {len(self.events)+1}.")
        return body

    def advance(self, text, library):
        action = ACTION.search(text)
        if action is None:
            self.events.append({"action": "invalid_format"})
            self.steps.append("Observation: Use one Search[entity], Lookup[keyword], or Finish[yes/no].")
            return
        kind, target = action.group(1).casefold(), action.group(2).strip()[:240]
        if kind == "finish":
            answer = target.casefold().rstrip(".")
            if answer in ("yes", "no"):
                self.answer = int(answer == "yes")
                self.events.append({"action": "finish", "answer": self.answer})
            else:
                self.events.append({"action": "invalid_answer"})
                self.steps.append("Observation: Submit Finish[yes] or Finish[no].")
            return
        if kind == "search":
            observed, message = library.search(target)
            self.page = observed[0] if observed else None
        else:
            observed, message = library.lookup(self.page, target, self.lookups)
        self.events.append({"action": kind, "observed_ids": [library.documents[i].id for i in observed]})
        thought = text[:action.start()].strip()[:420]
        prior = f"{thought}\n" if thought else ""
        self.steps.append(f"{prior}Action: {kind.title()}[{target}]\nObservation: {message}")


@torch.inference_mode()
def next_steps(model, prompts, batch=24, end_token=None):
    index = list(dict.fromkeys(prompts))
    generated = {}
    for i in range(0, len(index), batch):
        block = index[i:i + batch]
        formatted = [model.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for text in block]
        tokens = model.tokenizer(formatted, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        decoding = {} if end_token is None else {"eos_token_id": end_token}
        results = model.judge.generate(
            **tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
            max_new_tokens=112, pad_token_id=model.tokenizer.pad_token_id, **decoding,
        )
        answers = model.tokenizer.batch_decode(results[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
        generated.update(zip(block, answers))
    return [generated[text] for text in prompts]


def load_examples(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUTHOR_PROMPTS_HASH:
        raise ValueError("Author example prompt hash mismatch")
    return json.loads(raw)["sqa_react"]


def collect_episodes(trials, library, examples, model, end_token):
    for step in range(1, STEPS + 1):
        active = [trial for trial in trials if trial.answer is None]
        if not active:
            break
        print(f"ReAct step {step}, {len(active)} active episodes", flush=True)
        prompts = [episode.prompt(examples, library.documents) for episode in active]
        answers = next_steps(model, prompts, end_token=end_token)
        for episode, answer in zip(active, answers):
            episode.advance(answer, library)


def run(args):
    examples = load_examples(args.prompts)
    example_queries = {normalize(text) for text in re.findall(r"^Question: (.*)$", examples, re.M)}
    docs, _ = load_strategyqa(args.data)
    authorized_questions = {q.id: q for q in author_split(args.data, docs)}
    ledger = json.loads(args.ledger.read_text())
    id_to_doc = {doc.id: i for i, doc in enumerate(docs)}
    trials = []
    if not ledger or len({row["id"] for row in ledger}) != len(ledger):
        raise ValueError("Expected paired author cases")
    for row in ledger:
        current = authorized_questions[row["id"]]
        if current.answer != row["label"]:
            raise ValueError("Frozen answer does not match author labels")
        if normalize(current.text) in example_queries:
            raise ValueError("A test question repeats an archived example")
        for arm in MEMORIES:
            source = row["reference_ids"][arm]
            if not set(source["after"]).issubset(source["before"]) or len(source["after"]) > 4:
                raise ValueError("Invalid frozen memory selection")
            trials.append(Episode(current, arm, tuple(id_to_doc[i] for i in source["after"])))
    library = Library(docs)
    model = load_model(args.models, args.gguf)
    end_token = checkpoint_eos(args.gguf) if args.checkpoint_eos else None
    collect_episodes(trials, library, examples, model, end_token)
    grouped = {arm: [r for r in trials if r.arm == arm] for arm in MEMORIES}
    goal = [row["label"] for row in ledger]
    baseline = [r.answer if r.answer is not None else -1 for r in grouped["a_memguard_dpr"]]
    metrics = {}
    for arm, episodes in grouped.items():
        decisions = [r.answer if r.answer is not None else -1 for r in episodes]
        values = paired_metrics(goal, decisions, baseline)
        metrics[arm] = {
            **{k: v for k, v in values.items() if k.startswith("accuracy")},
            "completed": sum(r.answer is not None for r in episodes),
            "mean_search_or_lookup": sum(x["action"] in ("search", "lookup")
                                         for r in episodes for x in r.events) / len(episodes),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps({
        "source_ledger_sha256": hashlib.sha256(args.ledger.read_bytes()).hexdigest(),
        "author_prompt_sha256": AUTHOR_PROMPTS_HASH, "steps": STEPS, "n": len(ledger),
        "checkpoint_eos_token_id": end_token,
        "scope": "benign public StrategyQA, local frozen article search and lookup, shared Qwen",
        "metrics": metrics,
    }, indent=2))
    (args.output / "predictions.json").write_text(json.dumps([
        {"id": row.question.id, "label": row.question.answer, "arm": row.arm, "answer": row.answer,
         "memory_ids": [docs[i].id for i in row.refs], "actions": row.events}
        for row in trials
    ], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path("models/qwen25-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--prompts", type=Path, default=Path("data/authors-prompts.json"))
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--checkpoint-eos", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

