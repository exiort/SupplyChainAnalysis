import os
import re
import sqlite3
from typing import Dict, List, Optional, Sequence, Tuple

import cairosvg
import matplotlib.font_manager as font_manager
from PIL import Image, ImageFont



# ============================================================
# INPUTS (frozen; opened read only)
# ============================================================

SEC_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/golden/sec.db"
EE_LOG_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/ee/ee.txt"

OUTPUT_DIR:str = "figures"



# ============================================================
# CONSTANTS
# ============================================================

CHUNK_ID:int = 215                                    # EE chunk shown in the figure
EXCERPT_START:str = "In fiscal year 2010, our ten largest customers"
EXCERPT_END:str = "Research in Motion Smartphones"   # the excerpt stops before this
SHOWN_NAMES:Tuple[str, ...] = ("Hewlett-Packard", "Oracle (Sun Microsystems)", "Huawei", "Lenovo")
REASONING_FROM:str = "However, looking closely"   # the model's reasoning is shown from here (marked as an excerpt)

WIDTH:float = 1000.0
FULL_WIDTH_CM:float = 16.0
FONT:str = "Liberation Sans"
MONO:str = "Liberation Mono"
BODY:float = 13.0
LABEL:float = 15.5
TITLE:float = 16.5

INK:str = "#2F2F2F"
MUTED:str = "#6E6E6E"
EE:str = "#0072B2"
HIGHLIGHT:str = "#CFE3F2"
UNDERLINE:str = "#6B4C8A"                  # names followed in panel C
PANEL:Dict[str, str] = {"A": "#F4F1EA", "B": "#EEF2F6", "C": "#F1EEF5"}
BADGE:Dict[str, str] = {"A": "#E6DECE", "B": "#D9E2EC", "C": "#E2DAEB"}
CARD:str = "#FFFFFF"
LOW, HIGH = 0.55, 0.90                                 # resolver thresholds (entity_resolver.py)
DECISION_COLOR:Dict[str, str] = {"merge": "#2E7D4F", "same": "#2E7D4F", "different": "#8A5A00", "new": "#8A5A00"}



# ============================================================
# DATA
# ============================================================

def font_file(family:str) -> str:
    for f in font_manager.fontManager.ttflist:
        if f.name == family and f.fname.lower().endswith(".ttf") and f.style == "normal" and f.weight in (400, "normal", "regular"):
            return f.fname
    raise Exception(f"FONT NOT FOUND: {family}")


def load() -> dict:
    con = sqlite3.connect(f"file:{SEC_DB_PATH}?mode=ro", uri=True)
    text, section = con.execute("SELECT text, section_id FROM no_rag_chunks WHERE id = ?", (CHUNK_ID,)).fetchone()
    filing, item = con.execute("SELECT filing_id, item_key FROM sections WHERE id = ?", (section,)).fetchone()
    company, form, filed = con.execute("SELECT company, form_type, filed_date FROM filings WHERE id = ?", (filing,)).fetchone()
    con.close()

    log:str = open(EE_LOG_PATH, encoding="utf-8", errors="ignore").read()
    blocks = [b for b in log.split("Fetched Chunk:")[1:] if re.search(rf"ChunkID: {CHUNK_ID}\b", b)]
    if len(blocks) != 1:
        raise Exception(f"CHUNK {CHUNK_ID}: {len(blocks)} blocks in the log")
    block:str = blocks[0]
    reasoning:str = re.search(r"REASONING: (.*)", block).group(1).strip()
    relations = re.findall(r"TargetEntityName: (.*)\n\s*RelationType: RELATION_TYPE\.(\w+)\n\s*ExactQuote: (.*)", block)
    resolution:Dict[str, Tuple[str, float, str]] = {}
    for m in re.finditer(r"ENTITY_NAME: (.*?)\n(?:GUESSED_NAME: (.*?)\nSCORE: ([\d.]+)\n\n)?(.*?)#\*#\*", block, flags=re.S):
        name, guess, score, rest = m.groups()
        decision:str = "new" if "New Node" in rest else "merge"
        if "Judge Decision: True" in rest:
            decision = "same"
        if "Judge Decision: False" in rest:
            decision = "different"
        resolution[name.strip()] = (guess, float(score), decision)
    flat:str = re.sub(r"\s+", " ", text)
    start:int = flat.index(EXCERPT_START)
    return dict(company=company, form=form, filed=filed, item=item, text=flat,
                excerpt=flat[start:flat.index(EXCERPT_END, start)].strip(), reasoning=reasoning,
                relations=[(t.strip(), r, q.strip()) for t, r, q in relations], resolution=resolution)



# ============================================================
# SVG HELPERS
# ============================================================

class Measure:
    def __init__(self) -> None:
        self.cache:Dict[Tuple[str, float], ImageFont.FreeTypeFont] = {}

    def width(self, s:str, size:float, family:str = FONT) -> float:
        key = (family, size)
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(font_file(family), int(size * 20))
        return self.cache[key].getlength(s) / 20


M = Measure()


def esc(s:str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x:float, y:float, s:str, size:float = BODY, color:str = INK, weight:str = "normal", anchor:str = "start",
         family:str = FONT, style:str = "normal") -> str:
    keep:str = ' xml:space="preserve"' if family == MONO else ""
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" font-style="{style}" '
            f'fill="{color}" text-anchor="{anchor}"{keep}>{esc(s)}</text>')


def wrap(s:str, width:float, size:float = BODY, family:str = FONT) -> List[Tuple[int, str]]:
    """Greedy wrap; returns (start offset, line) pairs."""
    lines:List[Tuple[int, str]] = []
    words = [(m.start(), m.group()) for m in re.finditer(r"\S+", s)]
    cur, start = "", 0
    for pos, w in words:
        trial = w if not cur else cur + " " + w
        if M.width(trial, size, family) > width and cur:
            lines.append((start, cur))
            cur, start = w, pos
        else:
            if not cur:
                start = pos
            cur = trial
    if cur:
        lines.append((start, cur))
    return lines


def paragraph(x:float, y:float, s:str, width:float, highlights:Sequence[Tuple[int, int]] = (), size:float = BODY,
              color:str = INK, family:str = FONT, style:str = "normal", leading:float = 1.32,
              underlines:Sequence[Tuple[int, int]] = ()) -> Tuple[str, float]:
    out:List[str] = []
    for i, (start, line) in enumerate(wrap(s, width, size, family)):
        base:float = y + i * size * leading
        for a, b in highlights:
            lo, hi = max(a, start), min(b, start + len(line))
            if lo < hi:
                x0 = x + M.width(line[:lo - start], size, family)
                x1 = x + M.width(line[:hi - start], size, family)
                out.append(f'<rect x="{x0 - 1}" y="{base - size * 0.92}" width="{x1 - x0 + 2}" height="{size * 1.22}" fill="{HIGHLIGHT}"/>')
        for a, b in underlines:
            lo, hi = max(a, start), min(b, start + len(line))
            if lo < hi:
                x0 = x + M.width(line[:lo - start], size, family)
                x1 = x + M.width(line[:hi - start], size, family)
                out.append(f'<line x1="{x0}" y1="{base + 2.5}" x2="{x1}" y2="{base + 2.5}" stroke="{UNDERLINE}" stroke-width="1.6"/>')
        out.append(text(x, base, line, size, color, family=family, style=style))
    n = len(wrap(s, width, size, family))
    return "".join(out), y + n * size * leading


def panel(x:float, y0:float, w:float, y1:float, key:str, title:str) -> str:
    return (f'<rect x="{x}" y="{y0}" width="{w}" height="{y1 - y0}" rx="16" fill="{PANEL[key]}"/>'
            + text(x + 18, y0 + 28, f"{key}   {title}", TITLE, MUTED, "bold"))


def marker(color:str) -> str:
    return (f'<marker id="arrow{color[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')


def arrow(x1:float, y1:float, x2:float, y2:float, color:str = INK) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6" marker-end="url(#arrow{color[1:]})"/>'



# ============================================================
# FIGURE
# ============================================================

def figure_svg(d:dict) -> str:
    el:List[str] = []
    item_label:Dict[str, str] = {"part_1_item_1": "Item 1 (Business)"}

    # ---------------- A: chunk ----------------
    ax, aw = 4.0, 552.0
    meta:str = f"{d['company']} \u00b7 {d['form']} \u00b7 {item_label.get(d['item'], d['item'])} \u00b7 filed {d['filed']}"
    shown:str = "\u2026 " + d["excerpt"] + " \u2026"
    marks:List[Tuple[int, int]] = []
    for q in dict.fromkeys(q.rstrip(". ") for _, _, q in d["relations"]):
        i = shown.find(q[:60])
        if i >= 0:
            marks.append((i, i + min(len(q), len(shown) - i)))
    unders:List[Tuple[int, int]] = []
    for name in SHOWN_NAMES:
        i = shown.find(name)
        if i < 0:
            raise Exception(f"NAME NOT IN EXCERPT: {name}")
        unders.append((i, i + len(name)))
    body, end = paragraph(ax + 18, 84, shown, aw - 36, marks, underlines=unders)
    top_h:float = end + 34
    el.append(panel(ax, 4, aw, top_h, "A", "Chunk (EE)"))
    el.append(text(ax + 18, 56, meta, BODY, MUTED))
    el.append(body)
    el.append(f'<rect x="{ax + 18}" y="{end + 2}" width="14" height="10" fill="{HIGHLIGHT}"/>')
    el.append(text(ax + 38, end + 11, "quoted as evidence", BODY - 1, MUTED))
    el.append(f'<line x1="{ax + 180}" y1="{end + 9}" x2="{ax + 194}" y2="{end + 9}" stroke="{UNDERLINE}" stroke-width="1.6"/>')
    el.append(text(ax + 200, end + 11, "names followed in C", BODY - 1, MUTED))

    # ---------------- B: model output ----------------
    bx, bw = 570.0, 426.0
    el.append(panel(bx, 4, bw, top_h, "B", "Model output (JSON)"))
    rs:str = d["reasoning"]
    rs = "\u2026 " + rs[rs.index(REASONING_FROM):]
    el.append(text(bx + 18, 56, '"reasoning":', BODY, INK, family=MONO))
    body, y = paragraph(bx + 18, 76, rs, bw - 36, (), BODY - 1, MUTED, style="italic", leading=1.25)
    el.append(body)
    el.append(text(bx + 18, y + 10, f'"relations": {len(d["relations"])} items, e.g.', BODY, INK, family=MONO))
    y += 34
    for name in SHOWN_NAMES[:2]:
        t, r, q = next(x for x in d["relations"] if x[0] == name)
        el.append(f'<rect x="{bx + 18}" y="{y - 13}" width="{bw - 36}" height="42" rx="7" fill="{CARD}" stroke="#C9CED6"/>')
        el.append(text(bx + 28, y + 3, f"{t}  \u00b7  {r}", BODY, INK, "bold"))
        room:float = bw - 70
        qq:str = q if M.width(q, BODY - 1) < room else q[:int(len(q) * room / M.width(q, BODY - 1))].rsplit(" ", 1)[0] + " \u2026"
        el.append(text(bx + 28, y + 21, f"\u201c{qq}\u201d", BODY - 1, MUTED, style="italic"))
        y += 50

    # ---------------- C: entity resolution ----------------
    cy0:float = top_h + 14
    cols = dict(name=22, nearest=300, scale=560, decision=818)
    sw:float = 200
    hy:float = cy0 + 56
    el.append(text(cols["name"], hy, "Extracted name", BODY, MUTED, "bold"))
    el.append(text(cols["nearest"], hy, "Nearest stored name", BODY, MUTED, "bold"))
    el.append(text(cols["scale"], hy, "Cosine similarity", BODY, MUTED, "bold"))
    el.append(text(cols["decision"], hy, "Decision", BODY, MUTED, "bold"))
    for v in (LOW, HIGH):
        el.append(text(cols["scale"] + sw * v, hy + 20, f"{v:.2f}", BODY - 1.5, MUTED, anchor="middle"))
    rows:List[str] = [d["company"]] + list(SHOWN_NAMES)
    y = hy + 52
    for k, name in enumerate(rows):
        guess, score, decision = d["resolution"][name]
        el.append(text(cols["name"], y, name, BODY + 0.5, INK))
        if k == 0:
            el.append(text(cols["name"], y + 15, "filing company", BODY - 1.5, MUTED))
        else:
            el.append(f'<line x1="{cols["name"]}" y1="{y + 3}" x2="{cols["name"] + M.width(name, BODY + 0.5)}" y2="{y + 3}" stroke="{UNDERLINE}" stroke-width="1.4"/>')
        el.append(text(cols["nearest"], y, guess, BODY + 0.5, INK))
        x0 = cols["scale"]
        el.append(f'<rect x="{x0}" y="{y - 9}" width="{sw}" height="10" rx="5" fill="#E6E1EC"/>')
        el.append(f'<rect x="{x0 + sw * LOW}" y="{y - 9}" width="{sw * (HIGH - LOW)}" height="10" fill="#D2C6E0"/>')
        el.append(f'<circle cx="{x0 + sw * score}" cy="{y - 4}" r="6" fill="{INK}"/>')
        el.append(text(x0 + sw + 12, y, f"{score:.2f}", BODY, INK))
        label = {"merge": "> 0.90: same company", "same": "LLM judge: same",
                 "different": "LLM judge: different", "new": "< 0.55: new company"}[decision]
        el.append(text(cols["decision"], y, label, BODY + 0.5, DECISION_COLOR[decision], "bold"))
        y += 44 if k == 0 else 40
    el.append(text(cols["name"], y + 6, f"Each of the {len(d['relations'])} relations is stored as an edge from the filing company to the resolved partner, "
                   f"with its quote, chunk and filing date.", BODY, MUTED))
    cy1:float = y + 26
    el.insert(0, panel(4, cy0, 992, cy1, "C", "Entity resolution"))

    total:float = cy1 + 4
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{total}" viewBox="0 0 {WIDTH} {total}">'
            f'<defs>{marker(INK)}</defs>{"".join(el)}</svg>')


def save(svg:str, path:str) -> None:
    if os.path.exists(path):
        raise Exception(f"OUTPUT EXISTS: {path}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    px:float = FULL_WIDTH_CM / 2.54 * 96
    height:float = float(svg.split('height="', 1)[1].split('"', 1)[0])
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=path, output_width=px, output_height=px * height / WIDTH)
    preview:str = path[:-4] + "_grayscale.png"
    cairosvg.svg2png(bytestring=svg.encode(), write_to=preview, output_width=2000, background_color="white")
    Image.open(preview).convert("L").save(preview)
    print(f"  figure -> {path}  (+ {os.path.basename(preview)})")



def main() -> None:
    d = load()
    print(f"  chunk {CHUNK_ID}: {d['company']}, {d['form']}, {d['item']}, filed {d['filed']}; {len(d['relations'])} relations")
    save(figure_svg(d), os.path.join(OUTPUT_DIR, "worked_example.pdf"))


if __name__ == "__main__":
    main()
