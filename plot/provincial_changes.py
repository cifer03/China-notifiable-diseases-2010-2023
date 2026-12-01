"""Draw Figure 2 from the province counts in supplementary Table S16."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def main():
    counts = pd.read_csv(OUT.parent / "Appendix/Table_S16_summary.csv")
    directions = ["lower", "equal", "higher"]
    if (len(counts) != 17 or not counts.disease.is_unique
            or not counts[directions].sum(axis=1).eq(counts.n).all()
            or not counts.n.between(1, 31).all()):
        raise ValueError("Unexpected disease coverage or inconsistent province counts in Table S16")
    counts = counts.assign(fraction=counts.lower / counts.n).sort_values(
        ["fraction", "disease"], ascending=[False, True])
    colors = ["#247681", "#B3B9BA", "#AA582D"]
    labels = ["Lower", "Unchanged", "Higher"]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    fig.subplots_adjust(left=.32, right=.752, top=.86, bottom=.11)
    rows = np.arange(len(counts))
    left = np.zeros(len(counts))
    for column, color in zip(directions, colors):
        share = (counts[column] / counts.n).to_numpy()
        ax.barh(rows, share, left=left, color=color, height=.62)
        left += share
    ax.set_yticks(rows, counts.disease, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Proportion of provinces with complete data")
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    for x, label, column in zip([1.045, 1.19, 1.34, 1.46], labels + ["Total"], directions + ["n"]):
        ax.text(x, 1.018, label, transform=ax.transAxes, ha="center", fontsize=8, weight="bold")
        for row, number in enumerate(counts[column]):
            ax.text(x, row, str(number), transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=9)
    fig.text(.04, .959, "Provincial changes in notification rates across 17 diseases",
             fontsize=15, weight="bold")
    fig.text(.04, .917, "Mean annual rates in 2020–22 compared with 2017–19", fontsize=10)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
              loc="lower left", bbox_to_anchor=(0, 1.003), frameon=False, ncol=3, fontsize=8)
    for extension in ["pdf", "png"]:
        fig.savefig(OUT / f"Figure_2_provincial_changes.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
