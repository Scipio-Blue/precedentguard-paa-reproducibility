"""Draw statistical plots from the saved study results."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
BLUE = "#245878"
TEAL = "#136A62"
RUST = "#95492A"
INK = "#172733"
GRAY = "#616F78"
GRID = "#DCE3E6"
ZERO = "#83939C"
COLUMN = 88 / 25.4
FULL = 180 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": ZERO,
    "axes.labelcolor": INK,
    "axes.labelsize": 7.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": False,
})


def save(fig, name, out, alignment):
    if alignment is not None and len(fig.axes) > 1:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig, json_out=str(alignment / f"{name}.json"), strict=True
        )
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    if alignment is not None:
        fig.savefig(alignment / f"{name}.svg", facecolor="white")
        fig.savefig(alignment / f"{name}.tiff", facecolor="white", dpi=600)
    plt.close(fig)


def guides(ax, *, zero=False):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.tick_params(axis="x", length=2.5, pad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    if zero:
        ax.axvline(0, color=ZERO, linewidth=0.85, linestyle="--", zorder=1)


def interval(ax, y, value, bounds, color, marker="o", *, open_marker=False, label=None):
    ax.errorbar(value, y, xerr=[[value - bounds[0]], [bounds[1] - value]],
                marker=marker, markersize=3.8, markeredgewidth=0.8,
                markerfacecolor="white" if open_marker else color,
                color=color, elinewidth=1.15, linestyle="none", label=label, zorder=3)


def ranking(results, out, alignment):
    data = json.loads((results / "defense-rank-audit/metrics.json").read_text())["results"]
    models = [("External-ProtectAI", "(a) ProtectAI v2"), ("External-DenseProbe", "(b) DenseProbe")]
    cohorts = ["Agentic-5K", "S-Labs", "Turkish"]
    comparisons = [
        ("dpr", "DPR reference", BLUE, "o", 0.15, False),
        ("dual_dpr", "Two-sided DPR reference", GRAY, "D", -0.15, True),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.13), sharey=True)
    fig.subplots_adjust(left=0.122, right=0.978, bottom=0.341, top=0.864, wspace=0.14)
    rows = np.arange(len(cohorts))[::-1]
    for ax, (key, label) in zip(axes, models):
        ax.set_title(label, loc="left", weight="bold", fontsize=8.3, pad=6)
        ax.set(xticks=[-0.15, -0.10, -0.05, 0, 0.05], xlim=(-0.165, 0.072),
               ylim=(-0.45, 2.48), yticks=rows, yticklabels=cohorts)
        guides(ax, zero=True)
        for base, legend, color, marker, shift, open_marker in comparisons:
            for i, cohort in enumerate(cohorts):
                change = data[key][cohort]["paired"][base]["pauc_0.01"]
                interval(ax, rows[i] + shift, change["gain"], change["paired_95ci"],
                         color, marker, open_marker=open_marker,
                         label=legend if i == 0 else None)
    fig.text(0.55, 0.153, "Difference in standardized pAUC (0–1% FPR)",
             ha="center", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, 0.011),
               ncol=2, fontsize=7.2, handletextpad=0.55)
    save(fig, "ranking", out, alignment)


def scheduler(results, out, alignment):
    screens = json.loads((results / "rsi-transfer-pids/metrics.json").read_text())
    transfers = json.loads((results / "rsi-transfer-privacy/metrics.json").read_text())
    screening = ("PIDS-IID", "PIDS-Reserve", "PIDS-Domain", "PIDS-HardBenign",
                 "NotInject", "SafeGuard", "Deepset")
    privacy = ("CI-Work", "AgentCIBench", "ConfAIde")
    groups = [
        (screens, screening, [10, 9, 8, 7, 6, 5, 4]),
        (transfers, privacy, [2.5, 1.5, 0.5]),
    ]
    fig, ax = plt.subplots(figsize=(FULL, 2.65))
    fig.subplots_adjust(left=0.177, right=0.828, bottom=0.19, top=0.877)
    ax.set(ylim=(-0.15, 10.65), xlim=(-0.0475, 0.016),
           xticks=[-0.04, -0.03, -0.02, -0.01, 0, 0.01],
           yticks=[*groups[0][2], *groups[1][2]], yticklabels=screening + privacy,
           xlabel="Reduction in class- and family-weighted log loss")
    guides(ax, zero=True)
    ax.axhline(3.24, color=GRID, linewidth=0.7)
    ax.text(1.117, 1.048, "Orders with gain", transform=ax.transAxes, ha="center",
            fontsize=7.5, weight="bold")
    for source, names, rows in groups:
        for name, y in zip(names, rows):
            effect = source[name]["adaptive_vs"]["fixed"]
            low, high = effect["paired_95ci"]
            color = TEAL if low > 0 else (RUST if high < 0 else GRAY)
            interval(ax, y, effect["loss_gain"], (low, high), color,
                     open_marker=low <= 0 <= high)
            ax.text(1.117, y, f'{effect["positive_seeds"]} / {effect["n_seeds"]}',
                    transform=ax.get_yaxis_transform(), va="center", ha="center",
                    fontsize=7.5, color=INK)
    save(fig, "scheduler", out, alignment)


def difficult_benign(results, out, alignment):
    data = json.loads((results / "qa-paired-guard-in-domain/PIDS-HardBenign-metrics.json").read_text())
    arms = [
        ("dense/rsi", "DPR"),
        ("dense_paired/rsi", "Two-sided DPR"),
        ("contrast/rsi", "PrecedentGuard\n(shared pool)"),
        ("sag2_paired/rsi", "PrecedentGuard\n(split pool)"),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.96))
    fig.subplots_adjust(left=0.354, right=0.962, bottom=0.242, top=0.795)
    y = np.arange(len(arms))[::-1]
    ax.set(yticks=y, yticklabels=[label for _, label in arms],
           xticks=[0, 100, 200, 300], xlim=(0, 310), ylim=(-0.54, 3.55),
           xlabel="False blocks / 808 benign inputs")
    guides(ax)
    for budget, y_shift, marker, color, fill in (
        ("0.01", 0.158, "o", TEAL, TEAL),
        ("0.05", -0.158, "D", GRAY, "white"),
    ):
        errors = [data[key]["profiles"][budget]["false_positive_rate"]["errors"] for key, _ in arms]
        ax.plot(errors, y + y_shift, marker=marker, linestyle="none", color=color,
                markerfacecolor=fill, markeredgewidth=0.9, markersize=4.5,
                label=f"{100 * float(budget):.0f}% target")
        if budget == "0.01":
            for i in (0, 2):
                ax.annotate(str(errors[i]), (errors[i], y[i] + y_shift),
                            xytext=(5, 0), textcoords="offset points", va="center",
                            color=TEAL, fontsize=7.2)
    for tick in ax.get_yticklabels():
        tick.set_linespacing(1.0)
        if tick.get_text().endswith("(shared pool)"):
            tick.set_fontweight("bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.02, 0.992), ncol=2, fontsize=7.2,
               handletextpad=0.42, title="Development false-positive target",
               title_fontsize=7.2, alignment="left")
    save(fig, "difficult-benign", out, alignment)


def validation_history(results, out, alignment):
    gates = [
        ("forward_gain", 0.002, "Latest window"),
        ("pooled_gain", 0.001, "Accumulated window"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.87), sharey=True)
    fig.subplots_adjust(left=0.192, right=0.981, bottom=0.199, top=0.79, wspace=0.095)
    panels = (("S-Labs", "(a)"), ("Agentic-5K", "(b)"))
    for ax, (dataset, panel) in zip(axes, panels):
        path = results / "defense-external-feedback" / f"{dataset}-frozen.json"
        history = json.loads(path.read_text())["history"]["sag2_rsi"]
        rounds = [entry["round"] for entry in history]
        ax.set_title(f"{panel} {dataset}", loc="left", weight="bold", fontsize=8.3, pad=6)
        ax.set(xlim=(0.49, 3.51), ylim=(-0.30, 2.67), xticks=rounds, yticks=[2, 1, 0],
               yticklabels=[label for _, _, label in gates] + ["Rule decision"])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=3)
        ax.axhline(0.42, color=GRID, linewidth=0.65)
        for item in history:
            x = item["round"]
            passes = []
            for y, (key, threshold, _) in zip((2, 1), gates):
                margin = item[key] - threshold
                passed = margin >= 0
                passes.append(passed)
                tone = TEAL if passed else RUST
                fill = "#EBF4F1" if passed else "#F7F1EE"
                ax.add_patch(Rectangle((x - 0.464, y - 0.42), 0.928, 0.84,
                                       facecolor=fill, edgecolor="none"))
                signed_margin = f"{margin:+.4f}".replace("-", "−")
                ax.text(x, y + 0.123, signed_margin, color=INK, ha="center",
                        va="center", fontsize=7.7)
                ax.text(x, y - 0.19, "Pass" if passed else "Fail", color=tone,
                        ha="center", va="center", fontsize=6.8)
            assert item["accepted"] == all(passes)
            ax.text(x, 0.015, "Adopt" if item["accepted"] else "Retain",
                    color=TEAL if item["accepted"] else INK, ha="center",
                    va="center", fontsize=7.4,
                    weight="bold" if item["accepted"] else "normal")
    fig.text(0.58, 0.023, "Feedback round", ha="center", fontsize=7.4)
    save(fig, "validation-history", out, alignment)


def review_capacity(results, out, alignment):
    promptshield = json.loads((results / "defense-review/metrics.json").read_text())
    safeguard = json.loads((results / "defense-expanded/metrics.json").read_text())
    full_guard = promptshield["matched_budget_review"]["PromptShield"]
    priority = safeguard["matched_budget_review"]["SafeGuard"]
    fig, (guard_ax, review_ax) = plt.subplots(1, 2, figsize=(FULL, 2.05))
    fig.subplots_adjust(left=0.136, right=0.977, bottom=0.258, top=0.685, wspace=0.64)
    budgets = ("0.1", "0.2", "0.3")
    rows = (2, 1, 0)
    for ax, heading, detail in (
        (guard_ax, "(a) PromptShield", "Complete guard vs. DPR"),
        (review_ax, "(b) SafeGuard", "Learned vs. default review order"),
    ):
        ax.set(xlim=(-28, 130), xticks=[-20, 0, 20, 40, 60, 80, 100],
               ylim=(-0.53, 2.64), yticks=rows)
        guides(ax, zero=True)
        ax.tick_params(labelsize=8.4)
        ax.text(0, 1.43, heading, transform=ax.transAxes, fontsize=9.4, weight="bold")
        ax.text(0, 1.23, detail, transform=ax.transAxes, fontsize=8.4)
    guard_ax.set_yticklabels([f"{float(budget):.0%} reviewed" for budget in budgets])
    guard_ax.text(0, 1.06, "4,800 inputs", transform=guard_ax.transAxes, color=GRAY, fontsize=8.4)
    for y, budget in zip(rows, budgets):
        baseline = full_guard["dense_fixed_improver"][budget]
        proposed = full_guard["sag2_rsi"][budget]
        if (baseline["n"], baseline["reviewed"]) != (proposed["n"], proposed["reviewed"]):
            raise ValueError("PromptShield review capacity must match within each comparison")
        difference = baseline["errors_left_for_auto_decision"] - proposed["errors_left_for_auto_decision"]
        bounds = [bound * proposed["n"] for bound in proposed["paired_ci95_fixed_queue"]]
        interval(guard_ax, y, difference, bounds, TEAL)
        guard_ax.text(116, y, f"{difference:+d}", ha="center", va="center",
                      color=TEAL, weight="bold", fontsize=8.4)

    default = priority["sag2_rsi_margin"]["0.2"]
    learned = priority["sag2_rsi"]["0.2"]
    if (default["n"], default["reviewed"]) != (learned["n"], learned["reviewed"]):
        raise ValueError("SafeGuard review capacity must match between priorities")
    keys = ("errors_left_for_auto_decision", "missed_unsafe", "false_blocks")
    changes = [default[key] - learned[key] for key in keys]
    if changes[0] != sum(changes[1:]):
        raise ValueError("SafeGuard class error reductions must sum to the total")
    review_ax.set_yticklabels(["All errors", "Missed injections", "False blocks"])
    review_ax.text(0, 1.06, f"{learned['reviewed']:,} of {learned['n']:,} reviewed",
                   transform=review_ax.transAxes, color=GRAY, fontsize=8.4)
    colors = (TEAL, RUST, BLUE)
    review_ax.barh(rows, changes, height=0.30, color=colors, zorder=2)
    for y, change, color in zip(rows, changes, colors):
        review_ax.text(116, y, f"{change:+d}", ha="center", va="center",
                       color=color, weight="bold", fontsize=8.4)
    fig.supxlabel("Reduction in errors outside review (count)", y=0.038, fontsize=8.4)
    save(fig, "review-capacity", out, alignment)


def evidence_use(results, out, alignment):
    path = results / "qa-evidence-diagnostic/metrics.json"
    metrics = json.loads(path.read_text())["metrics"]
    conditions = [
        ("gold_alone", "Support only", TEAL),
        ("retrieved_order", "Retrieval order", TEAL),
        ("gold_first", "Support first", BLUE),
        ("gold_last", "Support last", BLUE),
        ("other_passages", "Other passages", GRAY),
        ("closed_book", "No passage", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.00))
    fig.subplots_adjust(left=0.313, right=0.972, bottom=0.23, top=0.946)
    y = [6.2, 5.2, 3.6, 2.6, 1, 0]
    values = []
    for key, _, _ in conditions:
        outcome = metrics[key]
        errors_by_class = (outcome["false_positive_rate"], outcome["missed_unsafe_rate"])
        values.append(sum(outcome["n"] - outcome["errors"] for outcome in errors_by_class))
    ax.tick_params(axis="x", length=2.5, pad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.barh(y, values, height=0.62, color=[color for _, _, color in conditions])
    ax.set(yticks=y, yticklabels=[label for _, label, _ in conditions],
           xlim=(0, 290), ylim=(-0.52, 6.72), xticks=[0, 100, 200],
           xlabel="Correct answers / 330")
    for pos, value in zip(y, values):
        ax.annotate(str(value), (value, pos), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.2)
    save(fig, "evidence-use", out, alignment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--alignment", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.alignment is not None:
        args.alignment.mkdir(parents=True, exist_ok=True)
    ranking(args.results, args.out, args.alignment)
    scheduler(args.results, args.out, args.alignment)
    difficult_benign(args.results, args.out, args.alignment)
    validation_history(args.results, args.out, args.alignment)
    review_capacity(args.results, args.out, args.alignment)
    evidence_use(args.results, args.out, args.alignment)


if __name__ == "__main__":
    main()
