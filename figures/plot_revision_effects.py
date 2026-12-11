"""Plot archived paired changes in detection errors after the accepted rule update."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


def plot(data, output, preview):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    })
    fig, ax = plt.subplots(figsize=(174 / 25.4, 52 / 25.4))
    fig.subplots_adjust(left=.32, right=.75, bottom=.24, top=.82)
    lines = []
    classes = [
        ("Missed injections", "less_missed_unsafe", "#25627A", "o"),
        ("False blocks", "less_false_positive", "#A24328", "s"),
    ]
    ax.axhline(1.6, color="#c9c9c9", lw=.6, zorder=0, clip_on=False)
    ax.axvline(0, color="#777777", ls=(0, (3, 2)), lw=.8, zorder=0)
    ax.text(-.72, 1.09, "Held-out dataset and error", transform=ax.transAxes, fontweight="bold")
    ax.text(1.07, 1.09, "Before / after (n)", transform=ax.transAxes, fontweight="bold")
    for name, upper_y in [("S-Labs", 3.2), ("Agentic-5K", 1.0)]:
        ax.text(-.72, upper_y-.37, name, transform=ax.get_yaxis_transform(), va="center", fontweight="bold")
        for i, (label, key, color, marker) in enumerate(classes):
            y = upper_y - i * .8
            record = data["datasets"][name]["heldout"][key]
            n, before, after = (record[field] for field in ("n", "before", "after"))
            estimate = 100 * record["gain"]
            lower, upper = [100 * value for value in record["paired_95ci"]]
            if abs(estimate - 100 * (before-after) / n) > 1e-8 or not lower <= estimate <= upper:
                raise ValueError(f"Inconsistent paired estimate for {name}: {label}")
            ax.errorbar(estimate, y, xerr=[[estimate-lower], [upper-estimate]],
                        fmt=marker, color=color, capsize=2, lw=1.2, markersize=4.7,
                        markeredgewidth=.8)
            ax.text(-.39, y, label, transform=ax.get_yaxis_transform(), va="center")
            ax.text(1.07, y, f"{before:,} / {after:,} ({n:,})", transform=ax.get_yaxis_transform(), va="center")
            lines.append((name, label, n, before, after, estimate, lower, upper))
    ax.set(xlim=(-12, 15), ylim=(-.34, 3.78), yticks=[], xticks=[-10,-5,0,5,10,15],
           xlabel="Reduction in error rate (percentage points)")
    ax.tick_params(axis="x", length=2.8, width=.65, pad=2)
    fig.savefig(output.with_suffix(".pdf"), metadata={"Title": "Held-out error changes after score adaptation"})
    if preview:
        fig.savefig(preview.with_suffix(".png"), dpi=600)
        fig.savefig(preview.with_suffix(".svg"))
        fig.savefig(preview.with_suffix(".tiff"), dpi=600)
    with output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "error", "n", "before", "after", "reduction_pp", "low95_pp", "high95_pp"])
        writer.writerows(lines)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.results.read_text()), args.output, args.preview)
