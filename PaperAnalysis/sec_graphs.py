import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

import style



# ============================================================
# INPUTS (frozen; opened read only)
# ============================================================

SEC_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/golden/sec-filings.db"
EE_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/ee/ee.db"
RAE_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/rae/rae.db"

OUTPUT_DIR:str = "figures"



# ============================================================
# CONSTANTS
# ============================================================

METHODS:Tuple[str, ...] = ("EE", "RAE")
FLEX:str = "0000866374"
JABIL:str = "0000898293"
FOCAL:Dict[str, str] = {FLEX: "Flex", JABIL: "Jabil"}

# Colours: one per category; each panel colours a partner by its own relations.
COLOR:Dict[object, str] = {
    ("flex", "CUSTOMER"): "#2B5C9E",
    ("flex", "SUPPLIER"): "#4DA9A1",
    ("jabil", "CUSTOMER"): "#D9711F",
    ("jabil", "SUPPLIER"): "#C7457A",
    "both": "#5C1449",
}
LEGEND:Dict[object, str] = {
    ("flex", "CUSTOMER"): "Customers of Flex",
    ("flex", "SUPPLIER"): "Suppliers of Flex",
    ("jabil", "CUSTOMER"): "Customers of Jabil",
    ("jabil", "SUPPLIER"): "Suppliers of Jabil",
    "both": "Partners of both",
}
BACKGROUND:str = "#F2EBDD"
EDGE_COLOR:str = "#B9B2A5"
GHOST_COLOR:str = "#DCD4C4"
FOCAL_COLOR:str = "#3A3A3A"
LABEL_DARKEN:float = 0.62

# The network figure uses a sans-serif face (an exception to the serif rule of style.py).
SANS_FONTS:Tuple[str, ...] = ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans")

# Layout: firms fixed; partners of one firm pulled equally; shared partners pulled by relation strength.
HUB_X:float = 1.35
SPRING_K:float = 0.3
SPRING_ITERATIONS:int = 2000
SPRING_SEED:int = 11
SHARED_PULL:float = 0.16

# Room around the network for labels, as a share of its extent
MARGIN_X:float = 0.10
MARGIN_Y:float = 0.06

# Figure layout (inches)
PANEL_GAP:float = 0.12
LEGEND_HEIGHT:float = 0.42

# Node and edge sizes (points^2 for nodes, points for edges)
NODE_MIN:float = 14
NODE_SPAN:float = 140
GHOST_SIZE:float = 12
FOCAL_SIZE:float = 280
EDGE_MIN:float = 0.3
EDGE_SPAN:float = 0.9

# Labels: candidates are partners found in at least this many filings by the panel's method.
LABEL_MIN_FILINGS:Dict[str, int] = {"EE": 4, "RAE": 1}
LABEL_SIZE:float = 5.6
LABEL_MAX_CHARS:int = 22
LABEL_PAD:float = 1.5                                # px around each label's ink box (PDF text is taller than ink)
PRIORITY:int = 10                                    # most important labels placed first, at any distance
TOUCH:float = 3.0                                    # px; a label this close to its node is never ambiguous
TURNS:List[int] = [0] + [s * a for a in range(15, 180, 15) for s in (1, -1)] + [180]
NEAR:Tuple[float, ...] = (2.0,)
FAR:Tuple[float, ...] = (6.0, 11.0, 16.0)
PRIORITY_DISTANCES:Tuple[float, ...] = (2.0, 6.0, 11.0, 16.0, 22.0, 28.0)

Partner = int
Relation = Tuple[str, Partner, str]  # (focal cik, partner, type)



# ============================================================
# READING
# ============================================================

def connect(path:str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def normalize(name:str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Method:
    def __init__(self, path:str, cik_of_filing:Dict[int, str]) -> None:
        db = connect(path)
        self.names:Dict[str, List[str]] = defaultdict(list)
        for node, name in db.execute("SELECT node_uuid, name FROM node_aliases ORDER BY id"):
            self.names[node].append(str(name))
        self.relations:Dict[Tuple[str, str, str], Set[int]] = defaultdict(set)
        for s, t, r, f in db.execute("SELECT source_entity_uuid, target_entity_uuid, relation_type, filing_id FROM edges"):
            if s != t:
                self.relations[(cik_of_filing[f], t, r)].add(f)
        db.close()

    def aliases(self, node:str) -> Set[str]:
        return {normalize(n) for n in self.names[node]}

    def display(self, node:str) -> str:
        counts:Counter = Counter(self.names[node])
        return max(counts, key=lambda n: (counts[n], -self.names[node].index(n)))


def unify(ee:Method, rae:Method) -> Tuple[Dict[Tuple[str, str, str], Partner], Dict[Partner, str]]:
    """Partner ids shared by both methods. EE nodes define the partners. Each RAE relation is mapped to the EE node
    that shares a name with it, preferring a node that has the same relation with the same firm in EE, then the same
    display name, then the higher name overlap (Jaccard), then the stronger EE relation. RAE nodes with no shared name
    become new partners."""
    ids:Dict[Tuple[str, str, str], Partner] = {}
    names:Dict[Partner, str] = {}
    ee_nodes:List[str] = sorted({rel[1] for rel in ee.relations})
    ee_id:Dict[str, Partner] = {}
    for k, node in enumerate(ee_nodes):
        ee_id[node] = k
        names[k] = ee.display(node)
    for rel in ee.relations:
        ids[("EE", rel[0], rel[1], rel[2])] = ee_id[rel[1]]

    next_id:int = len(ee_nodes)
    new_nodes:Dict[str, Partner] = {}
    for cik, node, r in sorted(rae.relations):
        mine:Set[str] = rae.aliases(node)
        candidates:List[Tuple[int, int, float, int, str]] = []
        for e in ee_nodes:
            shared:Set[str] = mine & ee.aliases(e)
            if shared:
                same_relation:int = int((cik, e, r) in ee.relations)
                same_name:int = int(normalize(rae.display(node)) == normalize(ee.display(e)))
                strength:int = len(ee.relations.get((cik, e, r), ()))
                candidates.append((same_relation, same_name, len(shared) / len(mine | ee.aliases(e)), strength, e))
        candidates.sort(key=lambda c: (-c[0], -c[1], -c[2], -c[3], c[4]))
        if candidates:
            if len(candidates) > 1:
                print(f"  note: RAE relation {FOCAL[cik]} -> '{rae.display(node)}' matches {len(candidates)} EE nodes; "
                      f"mapped to '{ee.display(candidates[0][4])}'")
            ids[("RAE", cik, node, r)] = ee_id[candidates[0][4]]
        else:
            if node not in new_nodes:
                new_nodes[node] = next_id
                names[next_id] = rae.display(node)
                next_id += 1
            ids[("RAE", cik, node, r)] = new_nodes[node]
    return ids, names


class Network:
    def __init__(self) -> None:
        db = connect(SEC_DB_PATH)
        cik_of_filing:Dict[int, str] = {i: c for i, c in db.execute("SELECT id, cik FROM filings")}
        db.close()
        self.methods:Dict[str, Method] = {m: Method(p, cik_of_filing) for m, p in (("EE", EE_DB_PATH), ("RAE", RAE_DB_PATH))}
        ids, self.names = unify(self.methods["EE"], self.methods["RAE"])

        self.weight:Dict[str, Dict[Relation, int]] = {m: {} for m in METHODS}
        for m, method in self.methods.items():
            for (cik, node, r), filings in method.relations.items():
                key:Relation = (cik, ids[(m, cik, node, r)], r)
                self.weight[m][key] = self.weight[m].get(key, 0) + len(filings)

        self.partners:Set[Partner] = {rel[1] for m in METHODS for rel in self.weight[m]}
        self.firms:Dict[Partner, Set[str]] = defaultdict(set)
        for m in METHODS:
            for (cik, p, r) in self.weight[m]:
                self.firms[p].add(cik)
        self.max_weight:int = max(sum(w for (c, q, r), w in self.weight[m].items() if q == p)
                                  for m in METHODS for p in self.partners
                                  if any(q == p for (c, q, r) in self.weight[m]))


# ============================================================
# LAYOUT AND CATEGORIES
# ============================================================

def layout(net:Network) -> Dict[object, np.ndarray]:
    G = nx.Graph()
    strength:Dict[Tuple[str, Partner], int] = {}
    for m in METHODS:
        for (cik, p, _), w in net.weight[m].items():
            strength[(cik, p)] = max(strength.get((cik, p), 0), w)
    own:List[float] = [math.sqrt(w) for (cik, p), w in strength.items() if len(net.firms[p]) == 1]
    flat:float = sum(own) / len(own)
    for (cik, p), w in strength.items():
        G.add_edge(cik, p, pull=SHARED_PULL * math.sqrt(w) if len(net.firms[p]) == 2 else flat)
    init = {FLEX: (-HUB_X, 0.0), JABIL: (HUB_X, 0.0)}
    pos = nx.spring_layout(G, pos=init, fixed=[FLEX, JABIL], k=SPRING_K, iterations=SPRING_ITERATIONS,
                           seed=SPRING_SEED, weight="pull")
    return {k: np.array(v) for k, v in pos.items()}


def category(net:Network, p:Partner, m:str) -> object:
    rels:List[Tuple[str, str]] = [(c, r) for (c, q, r) in net.weight[m] if q == p]
    firms:Set[str] = {c for c, _ in rels}
    if len(firms) == 2:
        return "both"
    firm:str = "flex" if FLEX in firms else "jabil"
    return (firm, "SUPPLIER" if {r for _, r in rels} == {"SUPPLIER"} else "CUSTOMER")


def filings(net:Network, m:str) -> Dict[Partner, int]:
    per:Dict[Partner, int] = {}
    for (c, p, r), w in net.weight[m].items():
        per[p] = per.get(p, 0) + w
    return per



# ============================================================
# NAMES AND LABELS
# ============================================================

def display(name:str) -> str:
    name = re.sub(r",?\s+(Inc\.?|Incorporated|Corporation|Corp\.?|Company|Co\.?|Ltd\.?|LLC|S\.A\.|AB|plc|N\.V\.)$", "", name)
    name = name.replace("International Business Machines", "IBM")
    name = re.sub(r"\s*\([^)]*\)", "", name).strip()
    return name if len(name) <= LABEL_MAX_CHARS else " ".join(name.split()[:2])


def darker(hexcolor:str) -> str:
    h:str = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % (int(r * LABEL_DARKEN), int(g * LABEL_DARKEN), int(b * LABEL_DARKEN))


def node_size(w:float, wmax:float) -> float:
    return NODE_MIN + NODE_SPAN * math.sqrt(w / wmax)


def place_labels(ax:Axes, net:Network, pos:Dict[object, np.ndarray], m:str, per:Dict[Partner, int], sans:str) -> int:
    """Greedy placement: candidates in order of importance; a label is written only where it overlaps no other
    label or node and is closer to its own node than to any other (unless it touches its node)."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    pt:float = fig.dpi / 72
    radius = lambda p: math.sqrt(node_size(per[p], net.max_weight)) / 2 * pt
    ghost_r:float = math.sqrt(GHOST_SIZE) / 2 * pt
    focal_r:float = math.sqrt(FOCAL_SIZE) / 2 * pt

    nodes:List[Tuple[np.ndarray, float]] = (
        [(to_px(pos[p]), radius(p)) for p in per] +
        [(to_px(pos[p]), ghost_r) for p in net.partners if p not in per] +
        [(to_px(pos[c]), focal_r) for c in FOCAL])
    centre:np.ndarray = (pos[FLEX] + pos[JABIL]) / 2
    order:List[Partner] = sorted((p for p in per if per[p] >= LABEL_MIN_FILINGS[m]),
                                 key=lambda q: (-per[q], net.names[q].lower()))
    placed:list = []
    frame = ax.get_window_extent(renderer)

    def attempt(p:Partner, distances:Sequence[float]) -> bool:
        origin:np.ndarray = centre if len(net.firms[p]) == 2 else pos[FLEX if FLEX in net.firms[p] else JABIL]
        d0:np.ndarray = pos[p] - origin
        base:float = math.atan2(d0[1], d0[0])
        own:np.ndarray = to_px(pos[p])
        r_own:float = radius(p)
        for gap in distances:
            for turn in TURNS:
                a:float = base + math.radians(turn)
                d:np.ndarray = np.array([math.cos(a), math.sin(a)])
                t = ax.text(*to_data(own + (r_own + gap) * d), display(net.names[p]), fontsize=LABEL_SIZE, family=sans,
                            color=darker(COLOR[category(net, p, m)]), zorder=7,
                            ha="left" if d[0] >= 0.2 else ("right" if d[0] <= -0.2 else "center"),
                            va="bottom" if d[1] >= 0.35 else ("top" if d[1] <= -0.35 else "center"))
                ink = t.get_window_extent(renderer)
                bb = Bbox.from_extents(ink.x0 - LABEL_PAD, ink.y0 - LABEL_PAD, ink.x1 + LABEL_PAD, ink.y1 + LABEL_PAD)
                gap_to = lambda c: math.hypot(max(bb.x0 - c[0], 0, c[0] - bb.x1), max(bb.y0 - c[1], 0, c[1] - bb.y1))
                own_gap:float = gap_to(own) - r_own
                others = [(c, r) for c, r in nodes if np.hypot(*(c - own)) > 1e-6]
                ambiguous:bool = own_gap > TOUCH and any(gap_to(c) - r < own_gap for c, r in others)
                overlap:bool = any(bb.overlaps(q) for q in placed) or any(
                    c[0] + r + 0.6 > bb.x0 and c[0] - r - 0.6 < bb.x1 and c[1] + r + 0.6 > bb.y0 and c[1] - r - 0.6 < bb.y1
                    for c, r in others)
                outside:bool = bb.x0 < frame.x0 or bb.x1 > frame.x1 or bb.y0 < frame.y0 or bb.y1 > frame.y1
                if ambiguous or overlap or outside:
                    t.remove()
                    continue
                placed.append(bb)
                return True
        return False

    for p in order[:PRIORITY]:
        attempt(p, PRIORITY_DISTANCES)
    skipped:List[Partner] = [p for p in order[PRIORITY:] if not attempt(p, NEAR)]
    for p in skipped:
        attempt(p, FAR)
    return len(placed)



# ============================================================
# DRAWING
# ============================================================

def resolve_sans() -> str:
    fonts:Dict[str, List[str]] = {}
    for f in font_manager.fontManager.ttflist:
        fonts.setdefault(f.name, []).append(f.fname.lower())
    for name in SANS_FONTS:
        if any(path.endswith(".ttf") for path in fonts.get(name, [])):
            return name
    for name in SANS_FONTS:
        if name in fonts:
            return name
    raise Exception(f"NO SANS FONT FOUND: tried {SANS_FONTS}")


def limits(pos:Dict[object, np.ndarray]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xs:List[float] = [v[0] for v in pos.values()]
    ys:List[float] = [v[1] for v in pos.values()]
    dx, dy = max(xs) - min(xs), max(ys) - min(ys)
    return (min(xs) - MARGIN_X * dx, max(xs) + MARGIN_X * dx), (min(ys) - MARGIN_Y * dy, max(ys) + MARGIN_Y * dy)


def draw_panel(ax:Axes, net:Network, pos:Dict[object, np.ndarray], m:str, sans:str) -> Tuple[int, int]:
    ax.set_facecolor(BACKGROUND)
    per:Dict[Partner, int] = filings(net, m)
    for (cik, p, r), w in net.weight[m].items():
        (x0, y0), (x1, y1) = pos[cik], pos[p]
        ax.plot([x0, x1], [y0, y1], color=EDGE_COLOR, lw=EDGE_MIN + EDGE_SPAN * math.sqrt(w / net.max_weight),
                alpha=0.8, zorder=1)
    ghosts:List[Partner] = [p for p in net.partners if p not in per]
    ax.scatter([pos[p][0] for p in ghosts], [pos[p][1] for p in ghosts], s=GHOST_SIZE, color=GHOST_COLOR, lw=0, zorder=2)
    for p in sorted(per, key=lambda q: per[q]):
        ax.scatter(*pos[p], s=node_size(per[p], net.max_weight), color=COLOR[category(net, p, m)], lw=0, zorder=8)
    for cik, name in FOCAL.items():
        ax.scatter(*pos[cik], s=FOCAL_SIZE, color=FOCAL_COLOR, lw=0, zorder=9)
        ax.text(*pos[cik], name, color="white", fontsize=7, family=sans, fontweight="bold", ha="center", va="center", zorder=10)
    xlim, ylim = limits(pos)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    n:int = place_labels(ax, net, pos, m, per, sans)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0.01, 0.97, m, transform=ax.transAxes, fontsize=9, family=sans, fontweight="bold", va="top")
    return n, sum(1 for p in per if per[p] >= LABEL_MIN_FILINGS[m])


def figure_network(net:Network, sans:str) -> None:
    pos = layout(net)
    w, _ = style.figure_size("full")
    (x0, x1), (y0, y1) = limits(pos)
    panel_h:float = w * (y1 - y0) / (x1 - x0)          # panels exactly as tall as the network needs
    height:float = 2 * panel_h + PANEL_GAP + LEGEND_HEIGHT
    fig = plt.figure(figsize=(w, height))
    fig.patch.set_facecolor(BACKGROUND)
    axes = [fig.add_axes((0.0, (LEGEND_HEIGHT + PANEL_GAP + panel_h) / height, 1.0, panel_h / height)),
            fig.add_axes((0.0, LEGEND_HEIGHT / height, 1.0, panel_h / height))]
    for ax, m in zip(axes, METHODS):
        written, candidates = draw_panel(ax, net, pos, m, sans)
        print(f"  {m}: {written} of {candidates} candidate labels placed")
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=c, markeredgewidth=0, markersize=6,
                      label=LEGEND[k]) for k, c in COLOR.items()]
    handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor=GHOST_COLOR, markeredgewidth=0,
                          markersize=5, label="Found only by the other method"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, prop={"family": sans, "size": 7},
               handletextpad=0.3, columnspacing=1.4)
    style.save_figure(fig, os.path.join(OUTPUT_DIR, "sec_network.pdf"))



def main() -> None:
    print(f"font: {style.apply_style()}")
    sans:str = resolve_sans()
    print(f"network font: {sans}")
    net = Network()
    print(f"  partners: {len(net.partners)} | relations EE {len(net.weight['EE'])}, RAE {len(net.weight['RAE'])}")
    figure_network(net, sans)


if __name__ == "__main__":
    main()
