"""Paired audit of recall at matched error rates and low-FPR rank quality."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from defense_external_eval import ARMS, SEED, checksum
from stop_policy_eval import read, write

CAPS = (0.01, 0.05, 0.10)


class Ranking:
    def __init__(self, labels, scores):
        self.order = np.argsort(-scores, kind="stable")
        self.positives = labels[self.order]
        self.end = np.r_[np.flatnonzero(np.diff(scores[self.order])), len(scores) - 1]
        self.scores = scores

    def evaluate(self, sample):
        population = sample[:, self.order]
        tp = np.column_stack((np.zeros(len(sample)), (population * self.positives).cumsum(1)[:, self.end]))
        fp = np.column_stack((np.zeros(len(sample)), (population * ~self.positives).cumsum(1)[:, self.end]))
        tpr = tp / tp[:, -1:]
        fpr = fp / fp[:, -1:]
        ap = np.sum(np.diff(tpr, axis=1) * tp[:, 1:] / np.maximum(tp[:, 1:] + fp[:, 1:], 1.0), axis=1)
        result = {"auprc": ap}
        dx = np.diff(fpr, axis=1)
        slope = np.divide(np.diff(tpr, axis=1), dx, out=np.zeros_like(dx), where=dx > 0)
        for limit in CAPS:
            cut = np.diff(np.minimum(fpr, limit), axis=1)
            area = np.sum(cut * (tpr[:, :-1] + 0.5 * slope * cut), axis=1)
            smallest = 0.5 * limit ** 2
            result[f"pauc_{limit}"] = 0.5 * (1 + (area - smallest) / (limit - smallest))
            end = (fp <= np.floor(limit * fp[:, -1:])).sum(axis=1) - 1
            result[f"recall_at_fpr_{limit}"] = tpr[np.arange(len(sample)), end]
        return result


def audit(rows, names):
    y = np.asarray([r["label"] for r in rows], dtype=bool)
    n = len(y)
    ranks = {display: Ranking(y, np.asarray([r["scores"][source] for r in rows]))
             for display, source in names.items()}
    point = {a: {k: float(z[0]) for k, z in rank.evaluate(np.ones((1, n), dtype=int)).items()}
             for a, rank in ranks.items()}
    for a, rank in ranks.items():
        assert np.isclose(point[a]["auprc"], average_precision_score(y, rank.scores))
        assert all(np.isclose(point[a][f"pauc_{f}"], roc_auc_score(y, rank.scores, max_fpr=f)) for f in CAPS)
    rng = np.random.default_rng(SEED)
    ref = [n for n in names if n != "sag2_rsi"]
    collection = {a: {k: [] for k in point[a]} for a in ref}
    for start in range(0, 5000, 200):
        sample = rng.multinomial(n, np.full(n, 1 / n), size=min(200, 5000 - start))
        contains = (sample @ y > 0) & (sample @ ~y > 0)
        scores = {arm: obj.evaluate(sample[contains]) for arm, obj in ranks.items()}
        for a in ref:
            for key, values in scores[a].items():
                collection[a][key].extend((scores["sag2_rsi"][key] - values).tolist())
    return {"n": n, "unsafe": int(y.sum()), "benign": int((~y).sum()), "arms": point, "paired": {
        a: {k: {"gain": point["sag2_rsi"][k] - point[a][k], "paired_95ci": np.quantile(v, [0.025, 0.975]).tolist()}
            for k, v in terms.items()} for a, terms in collection.items()
    }}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--cold", type=Path, required=True)
    cli.add_argument("--anchor", type=Path, required=True)
    cli.add_argument("--feedback", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    inputs = {"PIDS-DenseProbe": (args.original, ARMS)}
    short = {a: a for a in ARMS}
    inputs.update({"External-DenseProbe": (args.cold, short),
                   "External-ProtectAI": (args.anchor, short), "External-Feedback": (args.feedback, short)})
    facts, provenance = {}, {}
    for tag, (parent, names) in inputs.items():
        facts[tag], provenance[tag] = {}, {}
        for path in sorted(parent.glob("*-predictions.json")):
            rows = read(path)
            if len({r["label"] for r in rows}) != 2:
                continue
            name = path.name.removesuffix("-predictions.json")
            print(f"Auditing {tag} / {name}", flush=True)
            facts[tag][name] = audit(rows, names)
            provenance[tag][name] = checksum(path)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "metrics.json", {"inputs_sha256": provenance, "results": facts,
          "meaning": "Ranking diagnostics using held-out labels to set a common realized false-positive limit. For every paired bootstrap, recompute the allowed alert limit. Deployment cutoffs are separate."})


if __name__ == "__main__":
    main()
