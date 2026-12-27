"""Render the Experiment 9 or dictionary learning curves with matplotlib."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


HERE = Path(__file__).resolve().parent
STYLES = {
    "9a": ("9A   No bias", "#2166A6", "o", "-"),
    "9b": ("9B   +3 green bias", "#007D65", "s", "-"),
    "9b_off": ("9B   Bias removed at evaluation", "#BE542B", "^", "--"),
}


def plot(dictionary=False):
    name = "dictionary" if dictionary else "learning"
    with (HERE.parent / f"{name}.csv").open() as source:
        rows = list(csv.DictReader(source))
    if dictionary:
        for row in rows:
            row["experiment"] = row["source"]
            row["win_rate"] = int(row["wins"]) / int(row["games"])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#CBD5DF", "xtick.color": "#475569", "ytick.color": "#475569",
        "axes.titlecolor": "#192F42", "axes.titleweight": "bold", "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.12, top=0.77, wspace=0.25, hspace=0.47)
    if dictionary:
        heading = "When does the dictionary help?"
        subtitle = "Both policies choose among 8,507 words during evaluation. Only Experiment 10 trains with that constraint."
        styles = {
            "9b": ("9B   Dictionary at evaluation", "#007D65", "s", "--"),
            "10_long": ("10   Dictionary throughout", "#2166A6", "o", "-"),
        }
        panels = [
            ("win_rate", "Win rate on 6,806 training answers", True, "training"),
            ("win_rate", "Win rate on 1,701 held-out answers", True, "held_out"),
            ("avg_reward_v8b", "Mean reward on held-out answers", False, "held_out"),
            ("repeat_rate", "Repeated guesses on held-out answers", True, "held_out"),
        ]
        note = "Greedy play, five guesses per game. Both runs use the same starting weights, +3 green bias and reward rules. One seed."
    else:
        heading = "How the green bias affects play"
        subtitle = "Experiment 9   /   1,701 held-out answers   /   Same 9B weights in both evaluations"
        styles = STYLES
        panels = [
            ("wins", "Games solved", False, None),
            ("last_board_green", "Chance of keeping a green on turn five", True, None),
            ("avg_greens", "Green positions found per game", False, None),
            ("repeat_rate", "Share of guesses repeated", True, None),
        ]
        note = "Green retention uses identical four-guess boards. Other metrics use greedy games. One training seed."
    fig.text(0.04, 0.935, heading, fontsize=19, weight="bold", color="#192F42")
    fig.text(0.04, 0.891, subtitle, fontsize=10.5, color="#475569")
    for ax, (metric, title, fraction, split) in zip(axes.flat, panels):
        for mode, (label, color, marker, style) in styles.items():
            series = [row for row in rows if row["experiment"] == mode and row.get("split") == split]
            series.sort(key=lambda row: int(row["iteration"]))
            steps = [int(row["iteration"]) for row in series]
            values = [float(row[metric]) for row in series]
            ax.plot(steps, values, color=color, linestyle=style, label=label,
                    linewidth=2.0, marker=marker, markersize=5.5, markeredgewidth=0.7,
                    markeredgecolor="white")
        ax.set_title(title, loc="left", pad=10, fontsize=11)
        ax.set_xticks(steps)
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE3EA", linewidth=0.8)
        if metric == "avg_reward_v8b":
            ax.axhline(0, color="#94A3B8", linewidth=0.8)
        else:
            ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=metric == "wins"))
        if fraction:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if metric == "last_board_green":
            ax.set_ylim(0, 1)
    if dictionary:
        axes[0, 0].sharey(axes[0, 1])
        axes[0, 0].set_ylim(0, 1.08 * max(row["win_rate"] for row in rows if row["experiment"] in styles))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", ncol=3,
               bbox_to_anchor=(0.03, 0.875), handlelength=2.7)
    fig.text(0.52, 0.05, "PPO training iterations", ha="center", color="#475569")
    fig.text(0.04, 0.009, note, color="#475569", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dictionary", action="store_true")
    plot(parser.parse_args().dictionary)
