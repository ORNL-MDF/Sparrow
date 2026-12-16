"""Plot the convergence histories written by rosenbrock_lbfgs.

Reads data/rosenbrock_history.csv and writes figures/rosenbrock_lbfgs.png: the
objective against the iteration count, in plain and in scaled variables, for
L-BFGS with the usual scalar starting matrix and with the Hessian diagonal.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = {  # starting matrix -> (label, colour)
    "scalar": ("scalar starting matrix", "#257de0"),
    "diagonal": ("Hessian diagonal as starting matrix", "#f47230"),
}
PANELS = {"plain": "Plain variables", "scaled": "Scaled variables (0.01 to 100)"}
TARGET = 1e-12


def read_histories():
    histories = defaultdict(list)
    with open(HERE / "data" / "rosenbrock_history.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            histories[(row["variables"], row["start"])].append(float(row["f"]))
    return histories


def main():
    histories = read_histories()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
    converged = [len(h) - 1 for h in histories.values() if h[-1] <= TARGET]
    x_max = 1.18 * max(converged)

    for ax, (variables, title) in zip(axes, PANELS.items()):
        for start, (label, colour) in SERIES.items():
            history = histories[(variables, start)]
            shown = history[: int(x_max) + 1]
            ax.plot(range(len(shown)), shown, color=colour, linewidth=2.0, label=label,
                    solid_capstyle="round", solid_joinstyle="round")
            if history[-1] <= TARGET:      # mark the end and say how many iterations it took
                last = len(history) - 1
                ax.plot([last], [history[-1]], "o", color=colour, markersize=6,
                        markeredgecolor="white", markeredgewidth=1.2, clip_on=False, zorder=3)
                first = last == min(converged_in(histories, variables))
                ax.annotate(f"{last}", (last, history[-1]), color=TEXT, fontsize=9,
                            xytext=(-7 if first else 7, 2), textcoords="offset points",
                            ha="right" if first else "left", va="center")
            else:                          # no progress: say so on the line
                ax.annotate(f"no progress: f = {history[-1]:.1f} after {len(history) - 1:,} iterations",
                            (0.5 * x_max, shown[-1]), color=TEXT, fontsize=9,
                            xytext=(0, 6), textcoords="offset points", ha="center", va="bottom")
        ax.set_title(title, color=TEXT)
        ax.set_yscale("log")
        ax.set_xlim(0, x_max)
        ax.set_ylim(1e-13, 1e3)
        ax.set_xlabel("iteration")
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(length=0)
    axes[0].set_ylabel("objective  f")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))

    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "rosenbrock_lbfgs.png", dpi=200)
    print(f"wrote {out / 'rosenbrock_lbfgs.png'}")


def converged_in(histories, variables):
    return [len(h) - 1 for (v, _), h in histories.items() if v == variables and h[-1] <= TARGET]


if __name__ == "__main__":
    main()
