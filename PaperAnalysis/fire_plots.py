import csv
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

import style



# ============================================================
# INPUTS (frozen; read only)
# ============================================================

QWEN_EVAL_DIR:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/output"

OUTPUT_DIR:str = "figures"



# ============================================================
# CONSTANTS
# ============================================================

TARGET:str = "cc"
TAU:str = "0.50"
VIEWS:Tuple[str, ...] = ("all", "train", "dev", "test")
VIEW_LABEL:Dict[str, str] = {"all": "All", "train": "Train", "dev": "Dev", "test": "Test"}

# (series key in style.SERIES, column in rae_vs_ee.csv), drawn from top to bottom within a split
COMPONENTS:Tuple[Tuple[str, str], ...] = (
    ("total", "delta_f1"),
    ("selection", "selection_effect_f1"),
    ("remaining", "remaining_f1"),
)
COMPONENT_LABEL:Dict[str, str] = {
    "total": "Total difference (RAE $-$ EE)",
    "selection": "Due to reading fewer sentences",
    "remaining": "Remaining (same sentences read)",
}
OFFSET:float = 0.24



def read_rows() -> Dict[str, Dict[str, str]]:
    with open(os.path.join(QWEN_EVAL_DIR, "rae_vs_ee.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["target"] == TARGET and r["tau"] == TAU]
    by_view:Dict[str, Dict[str, str]] = {r["view"]: r for r in rows}
    missing:List[str] = [v for v in VIEWS if v not in by_view]
    if missing or len(rows) != len(by_view):
        raise Exception(f"RAE_VS_EE ROWS: missing {missing}, rows {len(rows)}")
    return by_view


def figure_retrieval_decomposition() -> None:
    rows:Dict[str, Dict[str, str]] = read_rows()
    fig, ax = plt.subplots(figsize=style.figure_size("full", 0.42))

    for i, view in enumerate(VIEWS):
        for j, (key, column) in enumerate(COMPONENTS):
            value, low, high = style.parse_interval(rows[view][column])
            s = style.SERIES[key]
            ax.errorbar(value, i + (j - 1) * OFFSET, xerr=[[value - low], [high - value]],
                        fmt=s["marker"], color=s["color"], markersize=4.5, elinewidth=0.9, capsize=2.5,
                        label=COMPONENT_LABEL[key] if i == 0 else None)

    ref = style.SERIES["reference"]
    ax.axvline(0, color=ref["color"], linewidth=0.6, linestyle=ref["linestyle"], zorder=0)
    ax.set_yticks(range(len(VIEWS)))
    ax.set_yticklabels([f"{VIEW_LABEL[v]} ({style.count(int(rows[v]['n_samples']))})" for v in VIEWS])
    ax.set_ylim(len(VIEWS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Difference in F1 ($\\tau$ = {TAU})")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.4)

    style.save_figure(fig, os.path.join(OUTPUT_DIR, "retrieval_decomposition.pdf"))



def main() -> None:
    print(f"font: {style.apply_style()}")
    figure_retrieval_decomposition()


if __name__ == "__main__":
    main()
