"""Render the difficult-benign comparison from the archived metrics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ARMS = (
    ("dense/rsi", "DPR"),
    ("dense_paired/rsi", "Two-sided DPR"),
    ("contrast/rsi", "Shared pool"),
    ("sag2_paired/rsi", "Split pool"),
)
TEAL, GRAY, INK = "#136A62", "#5D6974", "#172733"


def count_errors(metrics):
    return {
        target: [
            metrics[arm]["profiles"][target]["false_positive_rate"]["errors"]
            for arm, _ in ARMS
        ]
        for target in ("0.01", "0.05")
    }


def draw(errors, output, previews=None):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": .7,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    fig, ax = plt.subplots(figsize=(4.85, 2.30))
    fig.subplots_adjust(left=.35, right=.96, bottom=.23, top=.77)
    y = [3.4, 2.4, .75, -.25]
    ax.axhline(1.60, color="#D5DCE0", lw=.65, zorder=0)
    for target, shift, symbol, ink, face in (
        ("0.01", .14, "o", TEAL, TEAL),
        ("0.05", -.14, "D", GRAY, "white"),
    ):
        ax.plot(errors[target], [v + shift for v in y], linestyle="none",
                marker=symbol, markersize=5.2, color=ink, markerfacecolor=face,
                markeredgewidth=1.05, zorder=3)
    for row in (0, 2):
        n = errors["0.01"][row]
        ax.annotate(str(n), (n, y[row] + .14), xytext=(5, 0),
                    textcoords="offset points", va="center", color=TEAL)
    ax.set_xlim(0, 318)
    ax.set_ylim(-.78, 3.95)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks(y, [label for _, label in ARMS])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=2.8, pad=3)
    ax.get_yticklabels()[2].set_fontweight("bold")
    ax.text(-.50, .24, "PrecedentGuard", va="center", ha="left",
            transform=ax.get_yaxis_transform(), fontweight="bold", clip_on=False)
    ax.set_xlabel("False blocks on 808 benign inputs", labelpad=5)
    handles = [
        Line2D([], [], color=TEAL, marker="o", linestyle="none", markersize=5,
               label="1% target"),
        Line2D([], [], color=GRAY, marker="D", linestyle="none", markersize=5,
               markerfacecolor="white", label="5% target")
    ]
    fig.legend(handles=handles, title="Development false-positive target",
               loc="upper left", bbox_to_anchor=(.33, .998), borderpad=0,
               ncol=2, frameon=False, handletextpad=.25, columnspacing=1.45)
    fig.savefig(f"{output.with_suffix('')}.pdf", facecolor="white")
    if previews is not None:
        previews.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{previews / output.stem}.svg", facecolor="white")
        fig.savefig(f"{previews / output.stem}.png", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    errors = count_errors(json.loads(args.metrics.read_text()))
    assert errors["0.01"][0] == 57 and errors["0.01"][2] == 26
    draw(errors, args.output, args.previews)
    print(json.dumps(errors))


if __name__ == "__main__":
    main()
