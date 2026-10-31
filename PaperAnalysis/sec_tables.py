import os
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import style



# ============================================================
# INPUTS (frozen; opened read only)
# ============================================================

SEC_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/golden/sec-filings.db"
EE_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/ee/ee.db"
RAE_DB_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/rae/rae.db"
RAE_CHROMA_SQLITE_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/golden/sec-chroma-db/chroma.sqlite3"
EE_LOG_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/ee/norag.txt"
RAE_LOG_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/sec/rae/rag.txt"

OUTPUT_DIR:str = "tables"



# ============================================================
# CONSTANTS
# ============================================================

SOURCE:str = "sec_tables.py"
METHODS:Tuple[str, ...] = ("EE", "RAE")
FOCAL:Dict[str, str] = {"0000866374": "Flex", "0000898293": "Jabil"}
RELATION_LABEL:Dict[str, str] = {"CUSTOMER": "Customer", "SUPPLIER": "Supplier"}

SECTION_LABEL:Dict[Tuple[str, str], str] = {
    ("10-K", "part_1_item_1"): "10-K Item 1 (Business)",
    ("10-K", "part_1_item_1a"): "10-K Item 1A (Risk Factors)",
    ("10-K", "part_2_item_7"): "10-K Item 7 (MD\\&A)",
    ("10-K", "part_2_item_9b"): "10-K Item 9B (Other Information)",
    ("10-Q", "part_1_item_2"): "10-Q Item 2 (MD\\&A)",
    ("10-Q", "part_2_item_1a"): "10-Q Item 1A (Risk Factors)",
    ("10-Q", "part_2_item_5"): "10-Q Item 5 (Other Information)",
}
EXHIBIT_LABEL:str = "Exhibit 99 (press releases)"

PERSISTENT_YEARS:int = 5
PERSISTENCE_BINS:Tuple[Tuple[str, int, int], ...] = (("1 year", 1, 1), ("2--4 years", 2, 4),
                                                       ("5--9 years", 5, 9), ("10 or more years", 10, 10**6))
TOP_PARTNERS:int = 8
ER_EXAMPLES:int = 5
ER_MAX_NAMES:int = 8

Relation = Tuple[str, str, str]  # (focal cik, partner node, relation type)



# ============================================================
# READING
# ============================================================

def connect(path:str, immutable:bool = False) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro" + ("&immutable=1" if immutable else ""), uri=True)


def quote_key(text:str) -> str:
    """Quote check: case, whitespace and punctuation are ignored; words must appear in the same order."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def normalize(name:str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def section_label(form:str, item:str) -> str:
    if item.startswith("EX-99"):
        return EXHIBIT_LABEL
    if (form, item) not in SECTION_LABEL:
        raise Exception(f"UNMAPPED SECTION: {form} {item}")
    return SECTION_LABEL[(form, item)]


class Corpus:
    def __init__(self) -> None:
        db = connect(SEC_DB_PATH)
        self.filings:Dict[int, Tuple[str, str, int]] = {
            i: (cik, form, int(date[:4])) for i, cik, form, date in db.execute("SELECT id, cik, form_type, filed_date FROM filings")}
        unknown:Set[str] = {cik for cik, _, _ in self.filings.values()} - set(FOCAL)
        if unknown:
            raise Exception(f"UNKNOWN FILERS: {unknown}")
        self.sections:Dict[int, Tuple[int, str]] = {i: (f, k) for i, f, k in db.execute("SELECT id, filing_id, item_key FROM sections")}
        self.ee_chunks:Dict[int, Tuple[int, str]] = {i: (s, t) for i, s, t in db.execute("SELECT id, section_id, text FROM no_rag_chunks")}
        db.close()

        chroma = connect(RAE_CHROMA_SQLITE_PATH, immutable=True)
        self.rae_chunks:Dict[str, Tuple[int, str]] = {}
        query:str = """
            SELECT e.embedding_id, s.int_value, d.string_value
            FROM embeddings e
            JOIN embedding_metadata s ON s.id = e.id AND s.key = 'section_id'
            JOIN embedding_metadata d ON d.id = e.id AND d.key = 'chroma:document'
        """
        for eid, section, text in chroma.execute(query):
            self.rae_chunks[eid] = (int(section), text)
        chroma.close()

    def label_of_section(self, section_id:int) -> str:
        filing, item = self.sections[section_id]
        return section_label(self.filings[filing][1], item)


class Inference:
    def __init__(self, path:str, corpus:Corpus) -> None:
        db = connect(path)
        self.names:Dict[str, List[str]] = defaultdict(list)
        for node, name in db.execute("SELECT node_uuid, name FROM node_aliases ORDER BY id"):
            self.names[node].append(str(name))
        self.edges:List[Tuple[str, str, str, str, int, int, int]] = [
            (s, t, r, q, c, sec, f) for s, t, r, q, c, sec, f in db.execute(
                "SELECT source_entity_uuid, target_entity_uuid, relation_type, exact_quote, chunk_id, section_id, filing_id FROM edges")]
        db.close()

        self.relations:Dict[Relation, Set[int]] = defaultdict(set)  # relation -> filings
        self.self_loops:int = 0
        for s, t, r, _, _, _, f in self.edges:
            if s == t:
                self.self_loops += 1
                continue
            if r not in RELATION_LABEL:
                raise Exception(f"UNKNOWN RELATION TYPE: {r}")
            self.relations[(corpus.filings[f][0], t, r)].add(f)

    def display(self, node:str) -> str:
        counts:Counter = Counter(self.names[node])
        return max(counts, key=lambda n: (counts[n], -self.names[node].index(n)))

    def aliases(self, node:str) -> Set[str]:
        return {normalize(n) for n in self.names[node]}

    def years(self, relation:Relation, corpus:Corpus) -> Set[int]:
        return {corpus.filings[f][2] for f in self.relations[relation]}


def read_log(path:str) -> Tuple[List[Tuple[int, int]], int]:
    """(section id, chunk id) of every processed chunk, and the number skipped (context overflow)."""
    processed:List[Tuple[int, int]] = []
    skipped:int = 0
    section:Optional[int] = None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s:str = line.strip()
            if s.startswith("SectionID:"):
                section = int(s.split(":", 1)[1])
            elif s.startswith("ChunkID:") and section is not None:
                processed.append((section, int(s.split(":", 1)[1])))
            elif line.startswith("Model Infering:") and "NOT SUCCEED" in line:
                skipped += 1
    return processed, skipped


def match(ee:Inference, rae:Inference) -> Tuple[Set[Relation], Set[Relation]]:
    """EE and RAE relations found by both methods: same focal firm, same type, a shared partner name."""
    index:Dict[Tuple[str, str], List[Relation]] = defaultdict(list)
    for rel in rae.relations:
        index[(rel[0], rel[2])].append(rel)
    ee_both:Set[Relation] = set()
    rae_both:Set[Relation] = set()
    for rel in ee.relations:
        for other in index[(rel[0], rel[2])]:
            if ee.aliases(rel[1]) & rae.aliases(other[1]):
                ee_both.add(rel)
                rae_both.add(other)
    return ee_both, rae_both



# ============================================================
# TABLES
# ============================================================

def table_corpus(corpus:Corpus) -> None:
    body:List[Sequence[str]] = []
    for cik in list(FOCAL) + ["all"]:
        filings = [f for f, (c, _, _) in corpus.filings.items() if cik == "all" or c == cik]
        forms:Counter = Counter(corpus.filings[f][1] for f in filings)
        years:List[int] = [corpus.filings[f][2] for f in filings]
        fset:Set[int] = set(filings)
        sections:Set[int] = {s for s, (f, _) in corpus.sections.items() if f in fset}
        used:Set[int] = {corpus.sections[s][0] for s in sections}
        with_sections:int = len(used)
        used_years:List[int] = [corpus.filings[f][2] for f in used]
        ee:int = sum(1 for s, _ in corpus.ee_chunks.values() if s in sections)
        rae:int = sum(1 for s, _ in corpus.rae_chunks.values() if s in sections)
        if cik == "all":
            body.append(style.MIDRULE)
        body.append(["All" if cik == "all" else FOCAL[cik], style.count(forms["10-K"]), style.count(forms["10-Q"]),
                     style.count(forms["8-K"]), f"{min(years)}--{max(years)}", style.count(with_sections),
                     f"{min(used_years)}--{max(used_years)}",
                     style.count(len(sections)), style.count(ee), style.count(rae)])
    header = [["Company", "10-K", "10-Q", "8-K", "Filed", style.stack("Filings with", "used sections"),
               style.stack("Their", "years"), "Sections", style.stack("EE", "chunks"), style.stack("RAE", "chunks")]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_corpus.tex"), style.tabular("lrrrcrcrrr", header, body), SOURCE)


def table_output(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    ee_log, _ = read_log(EE_LOG_PATH)
    rae_log, _ = read_log(RAE_LOG_PATH)

    ee_read:List[str] = [corpus.ee_chunks[c][1] for _, c in ee_log]
    rae_read:List[str] = [corpus.rae_chunks[f"{s}_{c}"][1] for s, c in rae_log]
    if len(ee_log) != len(corpus.ee_chunks):
        raise Exception(f"EE LOG HAS {len(ee_log)} CHUNKS, CORPUS {len(corpus.ee_chunks)}")
    ee_total:int = sum(len(t) for _, t in corpus.ee_chunks.values())
    rae_total:int = sum(len(t) for _, t in corpus.rae_chunks.values())

    def grounded(method:str) -> float:
        ok:int = 0
        edges = inf[method].edges
        for _, _, _, quote, c, sec, _ in edges:
            text:str = corpus.ee_chunks[c][1] if method == "EE" else corpus.rae_chunks[f"{sec}_{c}"][1]
            key:str = quote_key(quote)
            ok += int(bool(key) and key in quote_key(text))
        return ok / len(edges)

    ee_both, rae_both = match(inf["EE"], inf["RAE"])
    rows:List[Tuple[str, str, str]] = [
        ("Chunks read", f"{style.count(len(ee_log))} of {style.count(len(corpus.ee_chunks))}",
         f"{style.count(len(rae_log))} of {style.count(len(corpus.rae_chunks))}"),
        ("Characters read (millions)", f"{sum(map(len, ee_read)) / 1e6:.1f} ({style.percent(sum(map(len, ee_read)) / ee_total)})",
         f"{sum(map(len, rae_read)) / 1e6:.1f} ({style.percent(sum(map(len, rae_read)) / rae_total)})"),
    ]
    body:List[Sequence[str]] = [style.section("Reading"), *[list(r) for r in rows], style.MIDRULE, style.section("Extraction")]

    for label, fn in (
        ("Extracted edges", lambda m: len(inf[m].edges)),
        ("\\quad Flex", lambda m: sum(1 for e in inf[m].edges if corpus.filings[e[6]][0] == "0000866374")),
        ("\\quad Jabil", lambda m: sum(1 for e in inf[m].edges if corpus.filings[e[6]][0] == "0000898293")),
        ("Unique relations (firm, partner, type)", lambda m: len(inf[m].relations)),
        ("\\quad Customer", lambda m: sum(1 for r in inf[m].relations if r[2] == "CUSTOMER")),
        ("\\quad Supplier", lambda m: sum(1 for r in inf[m].relations if r[2] == "SUPPLIER")),
        ("Partner companies", lambda m: len({r[1] for r in inf[m].relations})),
    ):
        body.append([label, style.count(fn("EE")), style.count(fn("RAE"))])

    body += [style.MIDRULE, style.section("Entity resolution and evidence")]
    for label, fn in (
        ("Distinct names", lambda m: len({n for ns in inf[m].names.values() for n in ns})),
        ("Nodes after merging", lambda m: len(inf[m].names)),
    ):
        body.append([label, style.count(fn("EE")), style.count(fn("RAE"))])
    body.append(["Quote found in source chunk", style.percent(grounded("EE")), style.percent(grounded("RAE"))])
    body.append(["Relations also found by RAE", f"{style.count(len(ee_both))} of {style.count(len(inf['EE'].relations))}", "--"])
    body.append(["Relations also found by EE", "--", f"{style.count(len(rae_both))} of {style.count(len(inf['RAE'].relations))}"])

    header = [["", "EE", "RAE"]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_output.tex"), style.tabular("lrr", header, body), SOURCE)


def table_portfolio(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    def cells(method:str, cik:str) -> List[int]:
        rels = inf[method].relations
        mine = {r for r in rels if r[0] == cik}
        others = {r[1] for r in rels if r[0] != cik and r[2] == "CUSTOMER"}
        customers = {r[1] for r in mine if r[2] == "CUSTOMER"}
        return [len(customers), len({r[1] for r in mine if r[2] == "SUPPLIER"}), len(customers & others),
                sum(1 for r in mine if r[2] == "CUSTOMER" and len(inf[method].years(r, corpus)) >= PERSISTENT_YEARS)]

    labels:Tuple[str, ...] = ("Customers", "Suppliers", "Customers shared with the other firm",
                              f"Customers reported in {PERSISTENT_YEARS} or more years")
    columns:Dict[Tuple[str, str], List[int]] = {(c, m): cells(m, c) for c in FOCAL for m in METHODS}
    body:List[Sequence[str]] = [[label] + [style.count(columns[(c, m)][i]) for c in FOCAL for m in METHODS]
                                for i, label in enumerate(labels)]
    header = [[""] + [style.stack(FOCAL[c], m) for c in FOCAL for m in METHODS]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_portfolio.tex"), style.tabular("lrrrr", header, body), SOURCE)


def table_top_partners(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    ee, rae = inf["EE"], inf["RAE"]
    ee_both, _ = match(ee, rae)
    rae_filings:Dict[Relation, int] = {}
    for rel in ee.relations:
        n:int = 0
        for other in rae.relations:
            if other[0] == rel[0] and other[2] == rel[2] and ee.aliases(rel[1]) & rae.aliases(other[1]):
                n += len(rae.relations[other])
        rae_filings[rel] = n

    body:List[Sequence[str]] = []
    for cik in FOCAL:
        if body:
            body.append(style.MIDRULE)
        body.append(style.section(FOCAL[cik]))
        rels = sorted((r for r in ee.relations if r[0] == cik),
                      key=lambda r: (-len(ee.relations[r]), -len(ee.years(r, corpus)), ee.display(r[1])))[:TOP_PARTNERS]
        for r in rels:
            years:List[int] = sorted(ee.years(r, corpus))
            body.append([style.escape(ee.display(r[1])), RELATION_LABEL[r[2]], style.count(len(ee.relations[r])),
                         style.count(len(years)), f"{years[0]}--{years[-1]}",
                         style.count(rae_filings[r]) if r in ee_both else "--"])
    header = [["Partner", "Relation", style.stack("Filings", "(EE)"), style.stack("Years", "(EE)"), "Reported",
               style.stack("Filings", "(RAE)")]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_top_partners.tex"), style.tabular("llrrcr", header, body), SOURCE)


def table_sections(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    rae_log, _ = read_log(RAE_LOG_PATH)
    rae_read:Set[str] = {f"{s}_{c}" for s, c in rae_log}
    labels:List[str] = list(SECTION_LABEL.values()) + [EXHIBIT_LABEL]

    ee_chunks:Counter = Counter(corpus.label_of_section(s) for s, _ in corpus.ee_chunks.values())
    ee_chars:Counter = Counter()
    for s_id, text in corpus.ee_chunks.values():
        ee_chars[corpus.label_of_section(s_id)] += len(text)
    rae_chunks:Counter = Counter(corpus.label_of_section(s) for s, _ in corpus.rae_chunks.values())
    rae_selected:Counter = Counter()
    rae_chars:Counter = Counter()
    for k in rae_read:
        s_id, text = corpus.rae_chunks[k]
        rae_selected[corpus.label_of_section(s_id)] += 1
        rae_chars[corpus.label_of_section(s_id)] += len(text)
    edges:Dict[str, Counter] = {m: Counter(corpus.label_of_section(e[5]) for e in inf[m].edges) for m in METHODS}

    rate = lambda e, c: f"{1e5 * e / c:.1f}" if c else "--"
    body:List[Sequence[str]] = []
    for label in labels + ["All"]:
        pick = (lambda c: c[label]) if label != "All" else (lambda c: sum(c.values()))
        if label == "All":
            body.append(style.MIDRULE)
        share:str = style.percent(pick(rae_selected) / pick(rae_chunks)) if pick(rae_chunks) else "--"
        body.append([label, style.count(pick(ee_chunks)), style.count(pick(edges["EE"])), rate(pick(edges["EE"]), pick(ee_chars)),
                     style.count(pick(rae_chunks)), share, style.count(pick(edges["RAE"])), rate(pick(edges["RAE"]), pick(rae_chars))])
    header = [["Section", style.stack("EE", "chunks"), style.stack("EE", "edges"), style.stack("EE edges", "per 100k chars"),
               style.stack("RAE", "chunks"), style.stack("RAE", "selected"), style.stack("RAE", "edges"),
               style.stack("RAE edges per", "100k chars read")]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_sections.tex"), style.tabular("lrrrrrrr", header, body), SOURCE)


def table_persistence(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    body:List[Sequence[str]] = []
    for label, low, high in PERSISTENCE_BINS:
        cells:List[str] = [label]
        for m in METHODS:
            n:int = sum(1 for r in inf[m].relations if low <= len(inf[m].years(r, corpus)) <= high)
            cells.append(style.count(n))
        body.append(cells)
    body.append(style.MIDRULE)
    body.append(["All relations"] + [style.count(len(inf[m].relations)) for m in METHODS])
    header = [["Years in which a relation is reported", "EE", "RAE"]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_persistence.tex"), style.tabular("lrr", header, body), SOURCE)


def table_dynamics(corpus:Corpus, inf:Dict[str, Inference]) -> None:
    ee = inf["EE"]
    first:Dict[Relation, int] = {r: min(ee.years(r, corpus)) for r in ee.relations}
    last:Dict[Relation, int] = {r: max(ee.years(r, corpus)) for r in ee.relations}
    filings_per_year:Counter = Counter(y for _, _, y in corpus.filings.values())
    body:List[Sequence[str]] = []
    for year in sorted(filings_per_year):
        reported:int = sum(1 for r in ee.relations if year in ee.years(r, corpus))
        body.append([str(year), style.count(filings_per_year[year]), style.count(reported),
                     style.count(sum(1 for v in first.values() if v == year)),
                     style.count(sum(1 for v in last.values() if v == year))])
    header = [["Year filed", "Filings", style.stack("Relations", "reported"), style.stack("First", "reported"),
               style.stack("Last", "reported")]]
    style.write_table(os.path.join(OUTPUT_DIR, "sec_dynamics.tex"), style.tabular("lrrrr", header, body), SOURCE)


def table_er_examples(inf:Dict[str, Inference]) -> None:
    ee = inf["EE"]
    clusters:List[Tuple[str, List[str]]] = []
    for node, names in ee.names.items():
        distinct:List[str] = list(dict.fromkeys(names))
        if len(distinct) > 1:
            clusters.append((node, distinct))
    clusters.sort(key=lambda c: (-len(c[1]), ee.display(c[0])))
    body:List[Sequence[str]] = []
    for node, names in clusters[:ER_EXAMPLES]:
        shown:str = "; ".join(style.escape(n) for n in names[:ER_MAX_NAMES])
        if len(names) > ER_MAX_NAMES:
            shown += f"; \\ldots{{}} ({len(names) - ER_MAX_NAMES} more)"
        body.append([style.count(len(names)), shown])
    header = [[style.stack("Distinct", "names"), "Names merged into one node (EE)"]]
    ragged:str = ">{\\raggedright\\arraybackslash}"
    style.write_table(os.path.join(OUTPUT_DIR, "sec_er_examples.tex"),
                      style.tabular(f"r{ragged}p{{13.4cm}}", header, body), SOURCE)
    print(f"  merged nodes (EE): {len(clusters)} of {len(ee.names)}")



def main() -> None:
    corpus = Corpus()
    inf:Dict[str, Inference] = {"EE": Inference(EE_DB_PATH, corpus), "RAE": Inference(RAE_DB_PATH, corpus)}

    print("Main text")
    table_corpus(corpus)
    table_output(corpus, inf)
    table_portfolio(corpus, inf)
    table_sections(corpus, inf)

    print("Appendix")
    table_top_partners(corpus, inf)
    table_persistence(corpus, inf)
    table_dynamics(corpus, inf)
    table_er_examples(inf)


if __name__ == "__main__":
    main()
