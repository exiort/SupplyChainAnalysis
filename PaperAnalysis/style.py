import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.figure import Figure



# ============================================================
# NUMBERS AND STATISTICS
# ============================================================

SCORE_DECIMALS:int = 3
PERCENT_DECIMALS:int = 1

BOOTSTRAP_N:int = 10000
BOOTSTRAP_SEED:int = 20261018
CI_LEVEL:float = 0.95



# ============================================================
# FIGURES
# ============================================================

CM_PER_INCH:float = 2.54
FULL_WIDTH_CM:float = 16.0
HALF_WIDTH_CM:float = 7.8

FONT_SIZE:int = 9
TICK_SIZE:int = 8

# Times-compatible fonts in order of preference; TrueType files are preferred over
# OpenType (CFF) files because they embed cleanly in PDF with pdf.fonttype = 42.
SERIF_FONTS:Tuple[str, ...] = (
    "Times New Roman",
    "Liberation Serif",
    "TeX Gyre Termes",
    "Nimbus Roman",
    "STIXGeneral",
    "DejaVu Serif",
)

# Okabe-Ito colours; every series also has its own line style, marker and hatch,
# so that it stays distinguishable when printed in grayscale.
SERIES:Dict[str, Dict[str, str]] = {
    "EE":        {"label": "EE",              "color": "#0072B2", "linestyle": "-",  "marker": "o", "hatch": ""},
    "RAE":       {"label": "RAE",             "color": "#D55E00", "linestyle": "--", "marker": "s", "hatch": "///"},
    "SpERT":     {"label": "SpERT",           "color": "#000000", "linestyle": ":",  "marker": "^", "hatch": ".."},
    "Llama":     {"label": "Llama-2-7B",      "color": "#999999", "linestyle": "-.", "marker": "D", "hatch": "---"},
    "selection": {"label": "Selection effect", "color": "#E69F00", "linestyle": "-",  "marker": "v", "hatch": "\\\\\\"},
    "remaining": {"label": "Remaining",        "color": "#009E73", "linestyle": "-",  "marker": "P", "hatch": ""},
    "total":     {"label": "Total",            "color": "#CC79A7", "linestyle": "-",  "marker": "X", "hatch": "xxx"},
    "reference": {"label": "Reference",        "color": "#555555", "linestyle": "--", "marker": "",  "hatch": ""},
}



# ============================================================
# NUMBER FORMATTING
# ============================================================

def _minus(text:str, latex:bool) -> str:
    return text.replace("-", "$-$" if latex else "\u2212")


def score(value:Optional[float], latex:bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--" if latex else "-"
    return _minus(f"{value:.{SCORE_DECIMALS}f}", latex)


def diff(value:Optional[float], latex:bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--" if latex else "-"
    text:str = f"{value:+.{SCORE_DECIMALS}f}"
    if text.lstrip("+-").strip("0.") == "":
        text = f"{0:.{SCORE_DECIMALS}f}"
    return _minus(text, latex)


def interval(value:Optional[float], low:Optional[float], high:Optional[float], signed:bool = False, latex:bool = True) -> str:
    fmt = diff if signed else score
    if value is None or low is None or high is None:
        return fmt(value, latex)
    return f"{fmt(value, latex)} [{fmt(low, latex)}, {fmt(high, latex)}]"


def percent(fraction:Optional[float], latex:bool = True) -> str:
    if fraction is None:
        return "--" if latex else "-"
    return f"{100 * fraction:.{PERCENT_DECIMALS}f}" + ("\\%" if latex else "%")


def count(value:int) -> str:
    return f"{value:,}"


def parse_interval(text:str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """'0.755 [0.707, 0.799]' (evaluate.py output) -> (0.755, 0.707, 0.799)"""
    text = text.strip()
    if not text:
        return None, None, None
    if "[" not in text:
        return float(text), None, None
    value, rest = text.split("[", 1)
    low, high = rest.rstrip("]").split(",")
    return float(value), float(low), float(high)



# ============================================================
# LATEX TABLES
# ============================================================

LATEX_SPECIAL:Dict[str, str] = {"&": "\\&", "%": "\\%", "#": "\\#", "_": "\\_", "$": "\\$", "{": "\\{", "}": "\\}"}

Row = Sequence[str]
MIDRULE:Tuple[str, ...] = ("__midrule__",)
SECTION:str = "__section__"


def stack(*lines:str, align:str = "c") -> str:
    """A cell broken over several lines, e.g. a long column header."""
    return f"\\begin{{tabular}}[b]{{@{{}}{align}@{{}}}}" + " \\\\ ".join(lines) + "\\end{tabular}"


def section(text:str) -> Tuple[str, str]:
    """A full-width label row inside a table body, e.g. a panel title."""
    return (SECTION, text)


def escape(text:str) -> str:
    return "".join(LATEX_SPECIAL.get(c, c) for c in text)


def column_count(columns:str) -> int:
    """'lccc' -> 4, 'p{3cm}p{7cm}l' -> 3; ignores | and @{...}, >{...}, <{...}"""
    spec:str = re.sub(r"[@<>!]\{[^}]*\}", "", columns)
    spec = re.sub(r"([pmb])\{[^}]*\}", r"\1", spec)
    return sum(1 for c in spec if c in "lcrpmbX")


def tabular(columns:str, header:Sequence[Row], body:Sequence[Row]) -> str:
    """Only the tabular environment; caption, label and notes live in main.tex.
    header: one or more rows. body: rows or MIDRULE. Cells are written as given (already formatted)."""
    width:int = column_count(columns)
    lines:List[str] = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule"]

    for row in header:
        if len(row) != width:
            raise Exception(f"HEADER WIDTH {len(row)} != {width}: {row}")
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\midrule")

    for row in body:
        if tuple(row) == MIDRULE:
            lines.append("\\midrule")
            continue
        if len(row) == 2 and row[0] == SECTION:
            lines.append(f"\\multicolumn{{{width}}}{{l}}{{\\textit{{{row[1]}}}}} \\\\")
            continue
        if len(row) != width:
            raise Exception(f"ROW WIDTH {len(row)} != {width}: {row}")
        lines.append(" & ".join(row) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_table(path:str, content:str, source:str) -> None:
    if os.path.exists(path):
        raise Exception(f"OUTPUT EXISTS: {path}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"% Generated by {source} from frozen outputs. Do not edit by hand.\n")
        f.write(content)
    print(f"  table  -> {path}")



# ============================================================
# MATPLOTLIB
# ============================================================

def resolve_serif() -> str:
    fonts:Dict[str, List[str]] = {}
    for f in font_manager.fontManager.ttflist:
        fonts.setdefault(f.name, []).append(f.fname.lower())
    for name in SERIF_FONTS:
        if any(path.endswith(".ttf") for path in fonts.get(name, [])):
            return name
    for name in SERIF_FONTS:
        if name in fonts:
            return name
    raise Exception(f"NO SERIF FONT FOUND: tried {SERIF_FONTS}")


def apply_style() -> str:
    serif:str = resolve_serif()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [serif],
        "mathtext.fontset": "stix",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "legend.fontsize": TICK_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
    return serif


def figure_size(width:str = "full", aspect:float = 0.5) -> Tuple[float, float]:
    """width: 'full' (16.0 cm) or 'half' (7.8 cm); aspect = height / width"""
    if width not in ("full", "half"):
        raise Exception(f"UNKNOWN WIDTH: {width}")
    w:float = (FULL_WIDTH_CM if width == "full" else HALF_WIDTH_CM) / CM_PER_INCH
    return w, w * aspect


def save_figure(fig:Figure, path:str) -> None:
    """Vector PDF plus a grayscale PNG preview for checking print readability."""
    if not path.endswith(".pdf"):
        raise Exception(f"FIGURES ARE PDF: {path}")
    if os.path.exists(path):
        raise Exception(f"OUTPUT EXISTS: {path}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    fig.savefig(path)

    from PIL import Image
    preview:str = path[:-4] + "_grayscale.png"
    fig.savefig(preview, dpi=200)
    Image.open(preview).convert("L").save(preview)

    plt.close(fig)
    print(f"  figure -> {path}  (+ {os.path.basename(preview)})")
