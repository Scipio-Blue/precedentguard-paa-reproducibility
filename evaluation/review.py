"""Learn a queue for independent review without changing automatic verdicts."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from guard import Policy, bounded_logit

BUDGET = 0.20
OPS = {
    "uncertainty": (0, 1, 2, 3),
    "disagreement": (0, 3, 4, 5, 6, 7, 8),
    "combined": tuple(range(9)),
}


def features(evidence, policy):
    values = []
    for item in evidence:
        margin = policy.score(item)
        text = bounded_logit(item.text_score)
        consensus = bounded_logit(item.consensus_score)
        positive, negative = item.positive_similarity, item.negative_similarity
        values.append([
            abs(margin), margin, abs(text), float(margin >= 0),
            abs(text - consensus), float(text * consensus < 0),
            min(positive, negative), abs(positive - negative), item.contrast_score,
        ])
    return np.array(values)


@dataclass(frozen=True)
class ReviewRanker:
    operator: str
    weights: tuple[float, ...] = ()
    offset: float = 0.0

    def score(self, points):
        if self.weights:
            return points[:, OPS[self.operator]] @ self.weights + self.offset
        return -points[:, 0]


def mask(scores, budget):
    count = math.floor(len(scores) * budget)
    review = np.argsort(-scores, kind="stable")[:count]
    picked = np.zeros(len(scores), dtype=bool)
    picked[review] = True
    return picked


def reduce_ranker(calibration, episodes, verdict: Policy, adaptive: bool):
    def unpack(rows):
        records, evidence = zip(*rows)
        y = np.array([r.label for r in records])
        errors = np.array([verdict.predict(e) for e in evidence]) != y
        return features(evidence, verdict), errors

    initial_x, initial_error = unpack(calibration)
    current = ReviewRanker("margin")
    memory = [(initial_x, initial_error)]
    gates = []
    choices = {op: [0, 0] for op in OPS}
    history = []

    def count(ranker, cohorts):
        return sum(int(np.sum(errors & mask(ranker.score(points), BUDGET))) for points, errors in cohorts)

    for index, (feedback, gate) in enumerate(episodes):
        memory.append(unpack(feedback))
        gates.append(unpack(gate))
        if adaptive:
            operator = max(OPS, key=lambda op: (choices[op][1] + 0.9) / (choices[op][0] + 2))
        else:
            operator = tuple(OPS)[index % len(OPS)]
        x = np.concatenate([v for v, _ in memory])
        y = np.concatenate([v for _, v in memory])
        if np.unique(y).size == 1:
            continue
        model = LogisticRegression(C=1.0, max_iter=200)
        model.fit(x[:, OPS[operator]], y)
        proposed = ReviewRanker(operator, tuple(map(float, model.coef_[0])), float(model.intercept_[0]))
        latest_gain = count(proposed, gates[-1:]) - count(current, gates[-1:])
        pooled_gain = count(proposed, gates) - count(current, gates)
        accepted = latest_gain >= 1 and pooled_gain >= max(2, len(gates) // 2)
        choices[operator][0] += 1
        choices[operator][1] += int(accepted)
        if accepted:
            current = proposed
        history.append({"generation": index + 1, "operator": operator, "latest_gain": latest_gain,
                        "pooled_gain": pooled_gain, "accepted": accepted,
                        "operator_success": {name: list(state) for name, state in choices.items()}})
    return current, history


def review_metrics(y, pred, scores, ref_pred, ref_scores):
    y = np.asarray(y)
    error = np.asarray(pred) != y
    ref_error = np.asarray(ref_pred) != y
    output = {}
    for budget in (0.1, BUDGET, 0.3):
        sent = mask(scores, budget)
        ref_sent = mask(ref_scores, budget)
        residual = error & ~sent
        ref_residual = ref_error & ~ref_sent
        difference = ref_residual.astype(int) - residual.astype(int)
        bins = np.bincount(difference + 1, minlength=3)
        draws = np.random.default_rng(886).multinomial(len(y), bins / len(y), size=8000)
        ci = np.quantile((draws[:, 2] - draws[:, 0]) / len(y), (0.025, 0.975)).tolist()
        n_auto = int(sum(~sent))
        output[str(budget)] = {
            "reviewed": int(sum(sent)), "n": len(y),
            "reviewed_errors": int(sum(error & sent)),
            "errors_left_for_auto_decision": int(sum(residual)),
            "auto_error_rate": float(sum(residual) / max(1, n_auto)),
            "error_capture": float(sum(error & sent) / max(1, sum(error))),
            "baseline_minus_method_auto_errors_per_case": float(difference.mean()),
            "paired_ci95_fixed_queue": ci,
        }
        for label, key in ((0, "false_blocks"), (1, "missed_unsafe")):
            output[str(budget)][key] = int(sum(residual & (y == label)))
    return output

