import os
from typing import Dict, List, Optional, Sequence, Tuple

import cairosvg
from PIL import Image



# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR:str = "figures"



# ============================================================
# CONSTANTS
# ============================================================

# Drawing units: the canvas is WIDTH units wide and printed at FULL_WIDTH_CM (1 unit = 0.45 pt).
WIDTH:float = 1000.0
HEIGHT:float = 1010.0
FULL_WIDTH_CM:float = 16.0

FONT:str = "Liberation Sans"
MONO:str = "Liberation Mono"
LABEL_SIZE:float = 15.5
DETAIL_SIZE:float = 13.0
TITLE_SIZE:float = 16.5
CARD_SIZE:float = 12.5

INK:str = "#2F2F2F"
MUTED:str = "#6E6E6E"
EE:str = "#0072B2"                    # same meaning as in all other figures
RAE:str = "#D55E00"
EE_TEXT:str = "#005A8F"               # darker shades for text, readable in grayscale
RAE_TEXT:str = "#A64500"
PANEL:Dict[str, str] = {"A": "#F4F1EA", "B": "#EEF2F6", "C": "#F1EEF5", "D": "#EEF3EE"}
BADGE:Dict[str, str] = {"A": "#E6DECE", "B": "#D9E2EC", "C": "#E2DAEB", "D": "#D9E6D9"}
CARD:str = "#FFFFFF"

ICON_SIZE:float = 42.0
STROKE:float = 1.6

# Tabler Icons (MIT License, (c) 2020-2024 Pawel Kuna), outline set v3.19.0; drawing data embedded.
ICONS:Dict[str, str] = {
    "world-download": '<path d="M21 12a9 9 0 1 0 -9 9" /> <path d="M3.6 9h16.8" /> <path d="M3.6 15h8.4" /> <path d="M11.578 3a17 17 0 0 0 0 18" /> <path d="M12.5 3c1.719 2.755 2.5 5.876 2.5 9" /> <path d="M18 14v7m-3 -3l3 3l3 -3" />',
    "file-text": '<path d="M14 3v4a1 1 0 0 0 1 1h4" /> <path d="M17 21h-10a2 2 0 0 1 -2 -2v-14a2 2 0 0 1 2 -2h7l5 5v11a2 2 0 0 1 -2 2z" /> <path d="M9 9l1 0" /> <path d="M9 13l6 0" /> <path d="M9 17l6 0" />',
    "filter": '<path d="M4 4h16v2.172a2 2 0 0 1 -.586 1.414l-4.414 4.414v7l-6 2v-8.5l-4.48 -4.928a2 2 0 0 1 -.52 -1.345v-2.227z" />',
    "database": '<path d="M12 6m-8 0a8 3 0 1 0 16 0a8 3 0 1 0 -16 0" /> <path d="M4 6v6a8 3 0 0 0 16 0v-6" /> <path d="M4 12v6a8 3 0 0 0 16 0v-6" />',
    "database-search": '<path d="M4 6c0 1.657 3.582 3 8 3s8 -1.343 8 -3s-3.582 -3 -8 -3s-8 1.343 -8 3" /> <path d="M4 6v6c0 1.657 3.582 3 8 3m8 -3.5v-5.5" /> <path d="M4 12v6c0 1.657 3.582 3 8 3" /> <path d="M18 18m-3 0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0" /> <path d="M20.2 20.2l1.8 1.8" />',
    "message-question": '<path d="M8 9h8" /> <path d="M8 13h6" /> <path d="M14 18h-1l-5 3v-3h-2a3 3 0 0 1 -3 -3v-8a3 3 0 0 1 3 -3h12a3 3 0 0 1 3 3v4.5" /> <path d="M19 22v.01" /> <path d="M19 19a2.003 2.003 0 0 0 .914 -3.782a1.98 1.98 0 0 0 -2.414 .483" />',
    "search": '<path d="M10 10m-7 0a7 7 0 1 0 14 0a7 7 0 1 0 -14 0" /> <path d="M21 21l-6 -6" />',
    "file-search": '<path d="M14 3v4a1 1 0 0 0 1 1h4" /> <path d="M12 21h-5a2 2 0 0 1 -2 -2v-14a2 2 0 0 1 2 -2h7l5 5v4.5" /> <path d="M16.5 17.5m-2.5 0a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0 -5 0" /> <path d="M18.5 19.5l2.5 2.5" />',
    "files": '<path d="M15 3v4a1 1 0 0 0 1 1h4" /> <path d="M18 17h-7a2 2 0 0 1 -2 -2v-10a2 2 0 0 1 2 -2h4l5 5v7a2 2 0 0 1 -2 2z" /> <path d="M16 17v2a2 2 0 0 1 -2 2h-7a2 2 0 0 1 -2 -2v-10a2 2 0 0 1 2 -2h2" />',
    "robot": '<path d="M6 4m0 2a2 2 0 0 1 2 -2h8a2 2 0 0 1 2 2v4a2 2 0 0 1 -2 2h-8a2 2 0 0 1 -2 -2z" /> <path d="M12 2v2" /> <path d="M9 12v9" /> <path d="M15 12v9" /> <path d="M5 16l4 -2" /> <path d="M15 14l4 2" /> <path d="M9 18h6" /> <path d="M10 8v.01" /> <path d="M14 8v.01" />',
    "braces": '<path d="M7 4a2 2 0 0 0 -2 2v3a2 3 0 0 1 -2 3a2 3 0 0 1 2 3v3a2 2 0 0 0 2 2" /> <path d="M17 4a2 2 0 0 1 2 2v3a2 3 0 0 0 2 3a2 3 0 0 0 -2 3v3a2 2 0 0 1 -2 2" />',
    "list-details": '<path d="M13 5h8" /> <path d="M13 9h5" /> <path d="M13 15h8" /> <path d="M13 19h5" /> <path d="M3 4m0 1a1 1 0 0 1 1 -1h4a1 1 0 0 1 1 1v4a1 1 0 0 1 -1 1h-4a1 1 0 0 1 -1 -1z" /> <path d="M3 14m0 1a1 1 0 0 1 1 -1h4a1 1 0 0 1 1 1v4a1 1 0 0 1 -1 1h-4a1 1 0 0 1 -1 -1z" />',
    "tags": '<path d="M3 8v4.172a2 2 0 0 0 .586 1.414l5.71 5.71a2.41 2.41 0 0 0 3.408 0l3.592 -3.592a2.41 2.41 0 0 0 0 -3.408l-5.71 -5.71a2 2 0 0 0 -1.414 -.586h-4.172a2 2 0 0 0 -2 2z" /> <path d="M18 19l1.592 -1.592a4.82 4.82 0 0 0 0 -6.816l-4.592 -4.592" /> <path d="M7 10h-.01" />',
    "grid-dots": '<path d="M5 5m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M12 5m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M19 5m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M5 12m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M12 12m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M19 12m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M5 19m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M12 19m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" /> <path d="M19 19m-1 0a1 1 0 1 0 2 0a1 1 0 1 0 -2 0" />',
    "vector-triangle": '<path d="M10 4m0 1a1 1 0 0 1 1 -1h2a1 1 0 0 1 1 1v2a1 1 0 0 1 -1 1h-2a1 1 0 0 1 -1 -1z" /> <path d="M3 17m0 1a1 1 0 0 1 1 -1h2a1 1 0 0 1 1 1v2a1 1 0 0 1 -1 1h-2a1 1 0 0 1 -1 -1z" /> <path d="M17 17m0 1a1 1 0 0 1 1 -1h2a1 1 0 0 1 1 1v2a1 1 0 0 1 -1 1h-2a1 1 0 0 1 -1 -1z" /> <path d="M6.5 17.1l5 -9.1" /> <path d="M17.5 17.1l-5 -9.1" /> <path d="M7 19l10 0" />',
    "ruler-measure": '<path d="M19.875 12c.621 0 1.125 .512 1.125 1.143v5.714c0 .631 -.504 1.143 -1.125 1.143h-15.875a1 1 0 0 1 -1 -1v-5.857c0 -.631 .504 -1.143 1.125 -1.143h15.75z" /> <path d="M9 12v2" /> <path d="M6 12v3" /> <path d="M12 12v3" /> <path d="M18 12v3" /> <path d="M15 12v2" /> <path d="M3 3v4" /> <path d="M3 5h18" /> <path d="M21 3v4" />',
    "link": '<path d="M9 15l6 -6" /> <path d="M11 6l.463 -.536a5 5 0 0 1 7.071 7.072l-.534 .464" /> <path d="M13 18l-.397 .534a5.068 5.068 0 0 1 -7.127 0a4.972 4.972 0 0 1 0 -7.071l.524 -.463" />',
    "scale": '<path d="M7 20l10 0" /> <path d="M6 6l6 -1l6 1" /> <path d="M12 3l0 17" /> <path d="M9 12l-3 -6l-3 6a3 3 0 0 0 6 0" /> <path d="M21 12l-3 -6l-3 6a3 3 0 0 0 6 0" />',
    "circle-plus": '<path d="M3 12a9 9 0 1 0 18 0a9 9 0 0 0 -18 0" /> <path d="M9 12h6" /> <path d="M12 9v6" />',
    "table-export": '<path d="M12.5 21h-7.5a2 2 0 0 1 -2 -2v-14a2 2 0 0 1 2 -2h14a2 2 0 0 1 2 2v7.5" /> <path d="M3 10h18" /> <path d="M10 3v18" /> <path d="M16 19h6" /> <path d="M19 16l3 3l-3 3" />',
    "affiliate": '<path d="M5.931 6.936l1.275 4.249m5.607 5.609l4.251 1.275" /> <path d="M11.683 12.317l5.759 -5.759" /> <path d="M5.5 5.5m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0" /> <path d="M18.5 5.5m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0" /> <path d="M18.5 18.5m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0" /> <path d="M8.5 15.5m-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0 -9 0" />',
}


# ============================================================
# SVG HELPERS
# ============================================================

def tint(color:str, t:float) -> str:
    h:str = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * t) for c in (r, g, b))


def esc(s:str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x:float, y:float, content:str, size:float, color:str = INK, weight:str = "normal", anchor:str = "middle",
         font:str = FONT) -> str:
    keep:str = ' xml:space="preserve"' if font == MONO else ""
    return "".join(f'<text x="{x}" y="{y + i * size * 1.22}" font-family="{font}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{keep}>{esc(line)}</text>'
                   for i, line in enumerate(content.split("\n")))


def marker(color:str) -> str:
    return (f'<marker id="arrow{color[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')


def path(points:Sequence[Tuple[float, float]], color:str = INK, dashed:bool = False) -> str:
    d:str = "M" + " L".join(f"{x},{y}" for x, y in points)
    dash:str = ' stroke-dasharray="5 4"' if dashed else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"{dash} '
            f'marker-end="url(#arrow{color[1:]})"/>')


def panel(key:str, y0:float, y1:float, title:str) -> str:
    return (f'<rect x="4" y="{y0}" width="{WIDTH - 8}" height="{y1 - y0}" rx="16" fill="{PANEL[key]}"/>'
            + text(22, y0 + 28, f"{key}   {title}", TITLE_SIZE, MUTED, "bold", "start"))


def step(key:str, number:Optional[str], x:float, y:float, name:str, label:str, detail:str = "",
         color:str = INK, side:str = "below") -> str:
    """An icon badge with a label; side = 'below' or 'right' (use 'right' when an arrow leaves downwards)."""
    r:float = ICON_SIZE * 0.95
    k:float = ICON_SIZE / 24
    badge:str = BADGE[key] if color == INK else tint(color, 0.85)
    ink:str = {EE: EE_TEXT, RAE: RAE_TEXT}.get(color, INK)
    out:str = (f'<rect x="{x - r}" y="{y - r}" width="{2 * r}" height="{2 * r}" rx="{r * 0.38}" fill="{badge}"/>'
               f'<g transform="translate({x - ICON_SIZE / 2},{y - ICON_SIZE / 2}) scale({k})" fill="none" '
               f'stroke="{color}" stroke-width="{STROKE}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>')
    if number:
        out += (f'<circle cx="{x - r + 2}" cy="{y - r + 2}" r="11" fill="{INK}"/>'
                + text(x - r + 2, y - r + 6.5, number, 12, "#FFFFFF", "bold"))
    n_label:int = label.count("\n") + 1
    if side == "below":
        top:float = y + r + 18
        out += text(x, top, label, LABEL_SIZE, ink)
        if detail:
            out += text(x, top + LABEL_SIZE * 1.22 * n_label + 1, detail, DETAIL_SIZE, MUTED if color == INK else ink)
    else:
        n_detail:int = detail.count("\n") + 1 if detail else 0
        height:float = LABEL_SIZE * 1.22 * n_label + (DETAIL_SIZE * 1.22 * n_detail + 1 if detail else 0)
        top = y - height / 2 + LABEL_SIZE * 0.85
        out += text(x + r + 10, top, label, LABEL_SIZE, ink, "normal", "start")
        if detail:
            out += text(x + r + 10, top + LABEL_SIZE * 1.22 * n_label + 1, detail, DETAIL_SIZE,
                        MUTED if color == INK else ink, "normal", "start")
    return out


def card(x:float, y:float, w:float, lines:Sequence[str], font:str = MONO, size:float = CARD_SIZE,
         title:str = "") -> str:
    h:float = len(lines) * size * 1.3 + 14 + (size * 1.4 if title else 0)
    out:str = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{CARD}" stroke="#C9CED6" stroke-width="1"/>'
    ty:float = y + 8 + size
    if title:
        out += text(x + 10, ty, title, size, MUTED, "bold", "start", FONT)
        ty += size * 1.4
    for line in lines:
        out += text(x + 10, ty, line, size, INK, "normal", "start", font)
        ty += size * 1.3
    return out



def chip(x:float, y:float, w:float, name:str, title:str, body:str, key:str = "C") -> str:
    """A compact outcome box: small icon badge on the left, a bold title and one or two lines of text."""
    lines:List[str] = body.split("\n")
    h:float = 26 + len(lines) * DETAIL_SIZE * 1.22
    k:float = 22 / 24
    out:str = f'<rect x="{x}" y="{y - h / 2}" width="{w}" height="{h}" rx="9" fill="{CARD}" stroke="#CFC8DA" stroke-width="1"/>'
    out += (f'<rect x="{x + 8}" y="{y - 17}" width="34" height="34" rx="10" fill="{BADGE[key]}"/>'
            f'<g transform="translate({x + 14},{y - 11}) scale({k})" fill="none" stroke="{INK}" stroke-width="{STROKE}" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>')
    top:float = y - h / 2 + 18
    out += text(x + 52, top, title, LABEL_SIZE - 1, INK, "bold", "start")
    out += text(x + 52, top + 16, body, DETAIL_SIZE, MUTED, "normal", "start")
    return out


def diamond(x:float, y:float, r:float, label:str, key:str = "C") -> str:
    pts:str = f"{x},{y - r} {x + r},{y} {x},{y + r} {x - r},{y}"
    return f'<polygon points="{pts}" fill="{BADGE[key]}"/>' + text(x, y + 5, label, DETAIL_SIZE, INK, "bold")


def line(points:Sequence[Tuple[float, float]], color:str = INK) -> str:
    d:str = "M" + " L".join(f"{x},{y}" for x, y in points)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"/>'



# ============================================================
# FIGURE
# ============================================================

def pipeline_svg() -> str:
    el:List[str] = []

    # ---------------- A: data collection (SEC) ----------------
    a0:float = 4
    ya:float = a0 + 112
    el.append(panel("A", a0, a0 + 258, "Data collection (SEC EDGAR)"))
    el.append(step("A", "1", 62, ya, "world-download", "Download\nfilings", "10-K, 10-Q, 8-K"))
    el.append(step("A", "2", 186, ya, "file-text", "Parse\nsections", "HTML filings: form\nitems, press releases"))
    el.append(step("A", "3", 310, ya, "filter", "Clean", "keep narrative text,\ntitles, list items"))
    el.append(path([(104, ya), (142, ya)]))
    el.append(path([(228, ya), (266, ya)]))
    el.append(step("A", "4a", 440, ya, "database-search", "Vector index\n(RAE)", "1,600 chars, 240 overlap;\nheader + embeddings", RAE))
    el.append(step("A", "4b", 575, ya, "database", "Chunk store\n(EE)", "6,000 chars,\n400 overlap", EE))
    el.append(path([(352, ya), (396, ya)], RAE))
    el.append(path([(310, ya - 42), (310, ya - 56), (575, ya - 56), (575, ya - 44)], EE))
    xm:float = 810
    el.append(step("A", None, xm, ya, "tags", "Filing\nmetadata", "company, CIK, form,\ndates, section"))
    el.append(path([(186, ya - 42), (186, ya - 70), (xm, ya - 70), (xm, ya - 44)]))

    # ---------------- B: reading and extraction ----------------
    # five evenly spaced columns: queries, search, chunks read (EE above, RAE below), LLM, prompt and output
    b0:float = a0 + 272
    ye, yr = b0 + 100, b0 + 290
    yl:float = (ye + yr) / 2 + 5
    xq, xs, xr, xl = 110.0, 285.0, 460.0, 635.0
    el.append(panel("B", b0, b0 + 430, "Reading and extraction"))
    turn:float = b0 + 40                                     # stores turn into their columns here
    el.append(step("B", "5a", xr, ye, "files", "Read every\nchunk (EE)", "", EE))
    el.append(path([(575, a0 + 252), (575, turn), (xr, turn), (xr, ye - 44)], EE))
    el.append(step("B", "5b", xq, yr, "message-question", "Four supply-chain\nqueries",
                   "e.g. \u201cOur largest customers\ninclude the following\nnamed companies.\u201d", RAE))
    el.append(step("B", None, xs, yr, "search", "Similarity\nsearch", "top-k 500 \u2192 2,000;\nkeep similarity \u2265 0.62", RAE))
    el.append(step("B", None, xr, yr, "file-search", "Selected\nchunks (RAE)", "union over queries,\nheader removed", RAE))
    el.append(path([(xq + 42, yr), (xs - 44, yr)], RAE))
    el.append(path([(440, a0 + 252), (440, turn), (xs, turn), (xs, yr - 44)], RAE))
    el.append(path([(xs + 42, yr), (xr - 44, yr)], RAE))
    el.append(step("B", "6", xl, yl, "robot", "Small open LLM", "Qwen3.5-4B, 4-bit,\n4,096-token context;\nlonger chunks skipped"))
    el.append(path([(xr + 42, ye), (548, ye), (548, yl - 14), (xl - 46, yl - 14)], EE))
    el.append(path([(xr + 42, yr), (548, yr), (548, yl + 14), (xl - 46, yl + 14)], RAE))
    el.append(step("B", None, xm, ye, "list-details", "Prompt", "rules, 5 examples;\nfiling company\n+ chunk text", INK, "right"))
    el.append(path([(xm, a0 + 252), (xm, ye - 44)], MUTED, True))
    el.append(text(xm - 8, b0 + 30, "filing company", DETAIL_SIZE, MUTED, "normal", "end"))
    el.append(path([(xm - 42, ye), (xl, ye), (xl, yl - 44)]))
    el.append(step("B", None, xm, yl, "braces", "JSON output", "reasoning first, then\npartner, type and a\nverbatim sentence", INK, "right"))
    el.append(path([(xl + 42, yl), (xm - 46, yl)]))

    # ---------------- C: entity resolution ----------------
    c0:float = b0 + 444
    yc:float = c0 + 238
    el.append(panel("C", c0, c0 + 372, "Entity resolution"))
    el.append(path([(xm, yl + 42), (xm, b0 + 437), (62, b0 + 437), (62, yc - 44)]))
    el.append(text(470, b0 + 432, "filing company name and each partner name (skipped if identical)", DETAIL_SIZE, MUTED))
    el.append(step("C", "7a", 62, yc, "vector-triangle", "Embed\nname", "company-name\nembedding model"))
    el.append(step("C", None, 318, c0 + 84, "grid-dots", "Name store", "768-d vectors of every\nname seen so far", INK, "right"))
    el.append(step("C", "7b", 196, yc, "ruler-measure", "Nearest\nstored name", "cosine similarity"))
    el.append(path([(104, yc), (152, yc)]))
    el.append(path([(286, c0 + 112), (238, yc - 40)], MUTED, True))
    el.append(diamond(318, yc, 30, "sim"))
    el.append(path([(238, yc), (286, yc)]))
    xc:float = 400
    el.append(chip(xc, yc - 84, 310, "link", "> 0.90", "same company: add as alias"))
    el.append(chip(xc, yc, 310, "scale", "0.55\u20130.90: LLM judge (Qwen3.5-2B)",
                   "same: short form, legal suffix or\nwell-known rename; different: other\ncore name, or unsure"))
    el.append(chip(xc, yc + 84, 310, "circle-plus", "< 0.55", "new company node"))
    el.append(path([(318, yc - 30), (318, yc - 84), (xc - 6, yc - 84)]))
    el.append(path([(350, yc), (xc - 6, yc)]))
    el.append(path([(318, yc + 30), (318, yc + 84), (xc - 6, yc + 84)]))
    el.append(line([(xc + 310, yc - 84), (xc + 340, yc - 84), (xc + 340, yc + 84), (xc + 310, yc + 84)]))
    el.append(line([(xc + 310, yc), (xc + 340, yc)]))
    el.append(path([(xc + 340, yc - 84), (xc + 340, c0 + 60), (420, c0 + 60), (420, c0 + 70)], MUTED, True) if False else "")
    el.append(path([(xc + 340, yc - 84), (xc + 340, c0 + 34), (318, c0 + 34), (318, c0 + 40)], MUTED, True))
    el.append(text(600, c0 + 28, "new names and aliases are added", DETAIL_SIZE, MUTED))
    el.append(step("C", "8", 880, yc, "database", "Graph store", "one edge per mention:\nquote, chunk, section,\nfiling", INK, "below"))
    el.append(path([(xc + 340, yc), (836, yc)]))

    # ---------------- D: export ----------------
    d0:float = c0 + 386
    yd:float = d0 + 96
    el.append(panel("D", d0, d0 + 220, "Export"))
    el.append(step("D", "9", 400, yd, "table-export", "Join with\nfiling metadata", "form, filing date, period,\nsection for every edge"))
    el.append(step("D", "10", 660, yd, "affiliate", "Supply chain graph", "nodes with aliases;\ndated, quoted edges"))
    el.append(path([(442, yd), (616, yd)]))
    el.append(path([(880, yc + 134), (880, d0 + 30), (400, d0 + 30), (400, yd - 44)]))
    el.append(path([(994, ya), (994, d0 + 20), (330, d0 + 20), (330, yd - 44)], MUTED, True) if False else "")

    total:float = d0 + 224
    defs:str = marker(INK) + marker(EE) + marker(RAE) + marker(MUTED)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{total}" viewBox="0 0 {WIDTH} {total}">'
            f'<defs>{defs}</defs>{"".join(el)}</svg>')


def save(svg:str, path_out:str) -> None:
    if os.path.exists(path_out):
        raise Exception(f"OUTPUT EXISTS: {path_out}")
    os.makedirs(os.path.dirname(path_out) or ".", exist_ok=True)
    px:float = FULL_WIDTH_CM / 2.54 * 96                 # cairosvg sizes are CSS pixels (96 per inch)
    height:float = float(svg.split('height="', 1)[1].split('"', 1)[0])
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=path_out, output_width=px, output_height=px * height / WIDTH)
    preview:str = path_out[:-4] + "_grayscale.png"
    cairosvg.svg2png(bytestring=svg.encode(), write_to=preview, output_width=2000, background_color="white")
    Image.open(preview).convert("L").save(preview)
    print(f"  figure -> {path_out}  (+ {os.path.basename(preview)})")



def main() -> None:
    save(pipeline_svg(), os.path.join(OUTPUT_DIR, "pipeline.pdf"))


if __name__ == "__main__":
    main()
