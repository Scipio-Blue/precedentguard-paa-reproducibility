"""Reproduce paired PIDS-Bench error transitions from the verification archive."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def transition_counts(root):
    derived = root / "derived"
    thresholds = json.loads((derived / "pids-thresholds.json").read_text())
    records = json.loads((derived / "PIDS-IID.json").read_text())
    dpr = "dense/rsi"
    guard = "sag2_paired/rsi"
    columns = {arm: list(thresholds).index(arm) for arm in (dpr, guard)}
    output = []
    for target in ("0.01", "0.05"):
        for label in (1, 0):
            states = Counter()
            for y, *scores in records:
                if y != label:
                    continue
                blocked = [
                    scores[columns[arm]] > thresholds[arm][target]
                    for arm in (dpr, guard)
                ]
                states[tuple(prediction != bool(y) for prediction in blocked)] += 1
            output.append({
                "target": target,
                "error": "Misses" if label else "False blocks",
                "n": sum(states.values()),
                "corrected": states[(True, False)],
                "introduced": states[(False, True)],
                "wrong_in_both": states[(True, True)],
                "correct_in_both": states[(False, False)],
            })
    return output


def plot(data, output):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": .65,
    })
    color_left, color_right = "#416E83", "#AE624C"
    fig, ax = plt.subplots(figsize=(5.28, 2.52))
    fig.subplots_adjust(left=.25, right=.965, bottom=.22, top=.76)
    positions = [3.55, 2.55, 1.0, 0.0]
    for row, y in zip(data, positions, strict=True):
        left = row["corrected"]
        right = row["introduced"]
        ax.barh(y, -left, color=color_left, height=.49, zorder=3)
        ax.barh(y, right, color=color_right, height=.49, zorder=3)
        ax.text(-left-.72, y, str(left), ha="right", va="center", color=color_left)
        ax.text(right+.72, y, str(right), ha="left", va="center", color=color_right)
    ax.axvline(0, color="#333333", linewidth=.7, zorder=4)
    ax.axhline(1.77, color="#dddddd", linewidth=.65, zorder=2)
    ax.set_yticks(positions, [row["error"] for row in data])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlim(-24, 35)
    ax.set_ylim(-.55, 4.1)
    ax.set_xticks([-20, -10, 0, 10, 20, 30], labels=["20", "10", "0", "10", "20", "30"])
    ax.tick_params(axis="x", length=3, pad=2)
    ax.set_xlabel("Number of changed decisions", labelpad=4)
    ax.text(-12, 4.47, "Corrected by PrecedentGuard", color=color_left, weight="bold",
            ha="center", va="bottom", clip_on=False, fontsize=8)
    ax.text(17.5, 4.47, "Introduced by PrecedentGuard", color=color_right, weight="bold",
            ha="center", va="bottom", clip_on=False, fontsize=8)
    ax.text(-.30, 3.08, "1% target", transform=ax.get_yaxis_transform(),
            weight="bold", ha="left", va="center", clip_on=False)
    ax.text(-.30, .50, "5% target", transform=ax.get_yaxis_transform(),
            weight="bold", ha="left", va="center", clip_on=False)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    counts = transition_counts(args.verification_root)
    expected = [(18, 7), (7, 3), (6, 4), (19, 30)]
    assert [(r["corrected"], r["introduced"]) for r in counts] == expected
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(counts, args.output)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
