"""Verify the secondary diagnostics included in the expanded JISA manuscript."""
from collections import Counter
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)
    print(message)


thresholds = load("derived/pids-thresholds.json")
cases = load("derived/PIDS-IID.json")
counts = load("derived/PIDS-error-transitions.json")
methods = ("dense/rsi", "sag2_paired/rsi")
indices = [list(thresholds).index(method) for method in methods]

for row in counts:
    label = int(row["error"] == "Misses")
    cutoff = [thresholds[method][row["target"]] for method in methods]
    transitions = Counter(
        tuple((scores[index] > limit) != bool(y) for index, limit in zip(indices, cutoff))
        for y, *scores in cases if y == label
    )
    expected = (
        row["corrected"], row["introduced"], row["correct_in_both"], row["wrong_in_both"]
    )
    actual = tuple(transitions[k] for k in ((True, False), (False, True), (False, False), (True, True)))
    check(actual == expected and sum(transitions.values()) == row["n"],
          f"PIDS {row['target']} {row['error']}: {actual[:2]}")

ehr = load("derived/EHR-field-scope.json")
hits = tuple(sum(row[0] == row[i + 1] for row in ehr["rows"]) for i in range(len(ehr["arms"])))
check(len(ehr["rows"]) == 147 and hits == (71, 81, 85, 87), f"Clinical authorization: {hits}")

anchor = load("results/defense-external-anchor/Agentic-5K-metrics.json")
ranking = load("results/defense-rank-audit/metrics.json")["results"]["External-ProtectAI"]["Agentic-5K"]
for label, expected in {"dpr": (202, 34, 1), "sag2_rsi": (223, 29, 15)}.items():
    frozen = anchor["thresholds"]["0.01"]["arms"][label]
    detected = round(ranking["arms"][label]["recall_at_fpr_0.01"] * ranking["unsafe"])
    actual = (frozen["missed_unsafe"], frozen["false_positive"], detected)
    check(actual == expected, f"Agentic-5K {label}: {actual}")

from fractions import Fraction

pids = {(row["target"], row["error"]): row["introduced"] - row["corrected"] for row in counts}
pids_strict = (pids["0.01", "Misses"], pids["0.01", "False blocks"])
pids_primary = (pids["0.05", "Misses"], pids["0.05", "False blocks"])
check(pids_strict == (-11, -4), f"PIDS 1% cost differences: {pids_strict}")
check(pids_primary == (-2, 11), f"PIDS 5% cost differences: {pids_primary}")
review = load("results/defense-review/metrics.json")["matched_budget_review"]["PromptShield"]
dpr = review["dense_rsi_margin"]["0.2"]
sag = review["sag2_rsi_margin"]["0.2"]
review_deltas = tuple(sag[key] - dpr[key] for key in ("missed_unsafe", "false_blocks"))
check(dpr["reviewed"] == sag["reviewed"] == 960 and review_deltas == (-146, 95),
      f"PromptShield 20% cost differences: {review_deltas}")
break_even = (Fraction(pids_primary[1], -pids_primary[0]),
              Fraction(review_deltas[1], -review_deltas[0]))
check(break_even == (Fraction(11, 2), Fraction(95, 146)),
      f"Break-even miss/false-block costs: {break_even[0]} and {break_even[1]}")
