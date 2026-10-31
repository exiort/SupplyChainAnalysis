import csv
import json
import os
import re
import statistics
import unicodedata
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import style



# ============================================================
# INPUTS (frozen; read only)
# ============================================================

QWEN_EVAL_DIR:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/output"
LLAMA_EVAL_DIR:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/llama/output"
SPERT_EVAL_DIR:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/spert/output"

PROMPTS_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/FIRE/ModelInference/utilities/builders/llm/prompts.py"

SPERT_PREDICTIONS_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/spert/ee/test_predictions.json"
SPERT_F1_TEST_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/spert/ee/F1_test.csv"

# Inference logs in chronological order; a later log overrides an earlier one for the same instance.
QWEN_LOGS:Dict[str, List[str]] = {
    "EE": ["/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/ee/norag.txt",
           "/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/ee/norag_continue.txt"],
    "RAE": ["/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/rae/rag.txt"],
}
LLAMA_LOGS:Dict[str, List[str]] = {
    "EE": ["/home/exiort/Works/SupplyChainAnalysis/Results/fire/llama/ee/norag.txt",
           "/home/exiort/Works/SupplyChainAnalysis/Results/fire/llama/ee/norag_continue.txt"],
    "RAE": ["/home/exiort/Works/SupplyChainAnalysis/Results/fire/llama/rae/rag.txt"],
}

OUTPUT_DIR:str = "tables"



# ============================================================
# CONSTANTS
# ============================================================

SOURCE:str = "fire_tables.py"
TARGET:str = "cc"
TAUS:Tuple[str, ...] = ("0.50", "1.00")
VIEWS:Tuple[str, ...] = ("train", "dev", "test", "all")
TARGET_RELATIONS:Tuple[str, ...] = ("ActionBuy", "ActionSell")
GROUPS:Tuple[str, ...] = ("0", "1", "2", "3-4", "5+")

EXPECTED_INSTANCES:Dict[str, int] = {"EE": 3025, "RAE": 809}

# (parameters, labelled examples used)
# (parameters, labelled examples: training sentences for SpERT, in-prompt examples for the LLMs)
MODEL_INFO:Dict[str, Tuple[str, str]] = {
    "SpERT": ("110M", "2,117"),
    "Llama": ("7B", "6"),
    "Qwen":  ("4B", "6"),
}
SYSTEM_LABEL:Dict[str, str] = {
    "SpERT": "SpERT",
    "Llama": "Llama-2-7B",
    "Qwen":  "EGSM",
}
ARM_LABEL:Dict[str, str] = {"EE": "EE", "RAE": "RAE", "EE_on_RAE": "EE (RAE texts)"}

SPERT_PAPER_REL_PLUS:Tuple[float, float] = (67.41, 0.92)

FP_TYPES:Tuple[str, ...] = ("unmatched", "other_relation", "unlabeled", "wrong_endpoint_type",
                            "reversed", "role_swap", "buyer_seller", "duplicate")
FN_TYPES:Tuple[str, ...] = ("empty_sample", "partial_match", "near_miss", "not_selected", "other")
TYPE_LABEL:Dict[str, str] = {
    "unmatched": "Name matches no annotated entity",
    "other_relation": "Pair has another relation in the gold",
    "unlabeled": "Pair has no relation in the gold",
    "wrong_endpoint_type": "Endpoint is not a company",
    "reversed": "Direction reversed",
    "role_swap": "Buyer and seller swapped",
    "buyer_seller": "Buyer linked to seller of another deal",
    "duplicate": "Duplicate of a correct prediction",
    "all_correctable": "Direction or role swapped",
    "empty_sample": "No relation produced for the sentence",
    "partial_match": "Only one endpoint matched",
    "near_miss": "Found with direction or role swapped",
    "not_selected": "Sentence not selected by retrieval",
    "other": "Other",
}

PLACEHOLDER_PATTERN:re.Pattern = re.compile(r"^(\.{2,}|\u2026|n/?a|none|unknown|company|company [a-z0-9])$", re.IGNORECASE)
GENERIC_REFERENCES:Set[str] = {"we", "us", "our", "our company", "the company", "the registrant", "the bank",
                               "the partnership", "the trust", "the firm"}
MIN_COPIED_NAME_LENGTH:int = 4



# ============================================================
# READING
# ============================================================

def read_csv(path:str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Eval:
    def __init__(self, directory:str) -> None:
        self.metrics:List[Dict[str, str]] = read_csv(os.path.join(directory, "metrics.csv"))
        self.errors:List[Dict[str, str]] = read_csv(os.path.join(directory, "errors.csv"))
        self.rae_vs_ee:List[Dict[str, str]] = read_csv(os.path.join(directory, "rae_vs_ee.csv"))
        self.samples:Dict[str, Dict[int, Dict[str, str]]] = {
            arm: {int(r["sample_id"]): r for r in read_csv(os.path.join(directory, f"samples_{arm.lower()}.csv"))}
            for arm in ("EE", "RAE")
        }
        self.gold:Dict[str, List[Dict[str, str]]] = {
            arm: read_csv(os.path.join(directory, f"gold_{arm.lower()}.csv")) for arm in ("EE", "RAE")
        }

    def metric(self, arm:str, view:str, tau:str = "0.50", relation:str = "ALL",
               breakdown:str = "none", value:str = "ALL") -> Dict[str, str]:
        rows = [r for r in self.metrics if r["arm"] == arm and r["view"] == view and r["tau"] == tau
                and r["target"] == TARGET and r["relation"] == relation
                and r["breakdown"] == breakdown and r["breakdown_value"] == value]
        if len(rows) != 1:
            raise Exception(f"METRIC ROWS {len(rows)}: {arm} {view} {tau} {relation} {breakdown} {value}")
        return rows[0]

    def error(self, arm:str, kind:str, type_:str, view:str = "all", tau:str = "0.50") -> Optional[Dict[str, str]]:
        rows = [r for r in self.errors if r["arm"] == arm and r["view"] == view and r["tau"] == tau
                and r["target"] == TARGET and r["kind"] == kind and r["type"] == type_]
        if len(rows) > 1:
            raise Exception(f"ERROR ROWS {len(rows)}: {arm} {kind} {type_}")
        return rows[0] if rows else None

    def retrieval(self, view:str, tau:str) -> Dict[str, str]:
        rows = [r for r in self.rae_vs_ee if r["view"] == view and r["tau"] == tau and r["target"] == TARGET]
        if len(rows) != 1:
            raise Exception(f"RAE_VS_EE ROWS {len(rows)}: {view} {tau}")
        return rows[0]


def first_only(label:str, previous:List[str]) -> str:
    """Show a group label only on the first row of its group."""
    if previous and previous[-1] == label:
        return ""
    previous.append(label)
    return label


def detokenize(text:str) -> str:
    """Display only: FIRE text is tokenised with spaces around punctuation."""
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[$])\s+", r"\1", text)
    text = re.sub(r"\s+('s|n't|'re|'ve|'ll|'d)\b", r"\1", text)
    text = re.sub(r"(\w) - (\w)", r"\1-\2", text)
    return text


def cell(row:Dict[str, str], key:str, signed:bool = False) -> str:
    return style.interval(*style.parse_interval(row[key]), signed=signed)


def point(row:Dict[str, str], key:str) -> str:
    return style.score(style.parse_interval(row[key])[0])



# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

def counts(samples:Dict[int, Dict[str, str]], ids:List[int], restrict_to_selection:bool = False) -> np.ndarray:
    rows:List[List[float]] = []
    for i in ids:
        r = samples[i]
        tp, fp, fn = (float(r[f"{k}.{TARGET}.t050"]) for k in ("tp", "fp", "fn"))
        if restrict_to_selection and r["rae_selected"] != "1":
            tp, fp, fn = 0.0, 0.0, fn + tp
        rows.append([tp, fp, fn])
    return np.array(rows)


def f1(c:np.ndarray) -> np.ndarray:
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)


def paired_difference(ours:np.ndarray, baseline:np.ndarray) -> Tuple[float, float, float]:
    """F1(ours) - F1(baseline) on the same sentences, with a paired sample-level bootstrap interval."""
    n:int = len(ours)
    rng = np.random.default_rng(style.BOOTSTRAP_SEED)
    draws:np.ndarray = np.empty(style.BOOTSTRAP_N)
    for b in range(style.BOOTSTRAP_N):
        w:np.ndarray = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        draws[b] = f1(w @ ours) - f1(w @ baseline)
    alpha:float = (1 - style.CI_LEVEL) / 2
    low, high = np.nanpercentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return float(f1(ours.sum(0)) - f1(baseline.sum(0))), float(low), float(high)




# ============================================================
# ERROR SCENARIOS (one bootstrap for all scenarios of an arm)
# ============================================================

CORRECTABLE:Tuple[str, ...] = ("reversed", "role_swap")


class Scenarios:
    """F1 if an error type were absent: FP types removed, direction/role errors corrected, FN types found.
    Computed from per-sentence counts of the frozen evaluation; FP point values are checked against errors.csv."""

    def __init__(self, ev:Eval, arm:str) -> None:
        ids:List[int] = sorted(ev.samples[arm])
        index:Dict[int, int] = {i: k for k, i in enumerate(ids)}
        n:int = len(ids)
        base:np.ndarray = counts(ev.samples[arm], ids)
        fp_type:Dict[str, np.ndarray] = {t: np.zeros(n) for t in FP_TYPES}
        fn_type:Dict[str, np.ndarray] = {t: np.zeros(n) for t in FN_TYPES}
        correctable:np.ndarray = np.zeros(n)
        for r in ev.gold[arm]:
            k:int = index[int(r["sample_id"])]
            types:List[str] = [t for t in r[f"types.{TARGET}.t050"].split(";") if t]
            if r["item_kind"] == "pred" and r[f"outcome.{TARGET}.t050"] == "FP":
                for t in types:
                    fp_type[t][k] += 1
                correctable[k] += int(any(t in CORRECTABLE for t in types))
            elif r["item_kind"] == "gold" and r[f"outcome.{TARGET}.t050"] == "FN" and r[f"in_target.{TARGET}"] == "1":
                for t in types:
                    fn_type[t][k] += 1

        shift = lambda dtp, dfp, dfn: base + np.stack([dtp, dfp, dfn], axis=1)
        zero:np.ndarray = np.zeros(n)
        self.count:Dict[Tuple[str, str], int] = {}
        matrices:Dict[Tuple[str, str], np.ndarray] = {("", "current"): base}
        for t in FP_TYPES:
            self.count[("FP", t)] = int(fp_type[t].sum())
            matrices[("FP", t)] = shift(zero, -fp_type[t], zero)
        self.count[("FP", "all_correctable")] = int(correctable.sum())
        matrices[("FP", "all_correctable")] = shift(fn_type["near_miss"], -correctable, -fn_type["near_miss"])
        for t in FN_TYPES:
            self.count[("FN", t)] = int(fn_type[t].sum())
            matrices[("FN", t)] = shift(fn_type[t], zero, -fn_type[t])
        self.total:Dict[str, int] = {"FP": int(base[:, 1].sum()), "FN": int(base[:, 2].sum())}

        keys:List[Tuple[str, str]] = list(matrices)
        stacked:np.ndarray = np.stack([matrices[k] for k in keys])            # scenarios x sentences x 3
        flat:np.ndarray = stacked.transpose(1, 0, 2).reshape(n, -1)           # sentences x (scenarios * 3)
        rng = np.random.default_rng(style.BOOTSTRAP_SEED)
        draws:List[np.ndarray] = []
        for start in range(0, style.BOOTSTRAP_N, 500):
            size:int = min(500, style.BOOTSTRAP_N - start)
            w:np.ndarray = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(size)]).astype(float)
            draws.append(f1((w @ flat).reshape(size, len(keys), 3)))
        sampled:np.ndarray = np.concatenate(draws)                            # draws x scenarios
        alpha:float = (1 - style.CI_LEVEL) / 2
        self.f1:Dict[Tuple[str, str], Tuple[float, float, float]] = {}
        for j, key in enumerate(keys):
            low, high = np.nanpercentile(sampled[:, j], [100 * alpha, 100 * (1 - alpha)])
            self.f1[key] = (float(f1(stacked[j].sum(0))), float(low), float(high))

        for t in FP_TYPES + ("all_correctable",):
            e = ev.error(arm, "FP", t)
            if e is None or e["count"] in ("", "0"):
                continue
            column:str = "if_corrected_f1" if t == "all_correctable" else "if_removed_f1"
            frozen:float = style.parse_interval(e[column])[0]
            if abs(frozen - self.f1[("FP", t)][0]) > 5e-4 or int(e["count"]) != self.count[("FP", t)]:
                raise Exception(f"SCENARIO MISMATCH {arm} {t}: {self.f1[('FP', t)][0]:.4f} vs errors.csv {frozen:.4f}")

    def cell(self, kind:str, t:str) -> str:
        return style.interval(*self.f1[(kind, t)])

# ============================================================
# MAIN-TEXT TABLES
# ============================================================

def table_fire_data(qwen:Eval) -> None:
    gold_by_split:Dict[str, Dict[str, int]] = {v: {r: 0 for r in TARGET_RELATIONS} for v in VIEWS}
    for r in qwen.gold["EE"]:
        if r["item_kind"] == "gold" and r[f"in_target.{TARGET}"] == "1":
            for v in (r["split"], "all"):
                gold_by_split[v][r["relation"]] += 1

    body:List[Sequence[str]] = []
    for v in VIEWS:
        samples = [s for s in qwen.samples["EE"].values() if v == "all" or s["split"] == v]
        positive:int = sum(1 for s in samples if int(s[f"n_gold.{TARGET}"]) > 0)
        g:Dict[str, int] = gold_by_split[v]
        if v == "all":
            body.append(style.MIDRULE)
        body.append([v.capitalize() if v != "all" else "All", style.count(len(samples)),
                     f"{style.count(positive)} ({style.percent(positive / len(samples))})",
                     style.count(g["ActionBuy"]), style.count(g["ActionSell"]), style.count(sum(g.values()))])

    header = [["Split", "Sentences", style.stack("With a target", "relation"), "ActionBuy", "ActionSell",
               style.stack("Target", "relations")]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_data.tex"), style.tabular("lrrrrr", header, body), SOURCE)


def table_fire_comparison(qwen:Eval, llama:Eval, spert:Eval) -> None:
    test_ids:List[int] = sorted(i for i, r in qwen.samples["EE"].items() if r["split"] == "test")
    header = [["System", "Params", style.stack("Labelled", "examples"), "P", "R", "F1",
               style.stack("F1", "($\\tau$ = 1.00)"), style.stack("$\\Delta$F1", "(EGSM $-$ system)")]]
    body:List[Sequence[str]] = []

    def row(system:str, ev:Eval, arm:str, view:str, diff:Optional[Tuple[float, float, float]]) -> List[str]:
        m = ev.metric(arm, view)
        params, data = MODEL_INFO[system]
        label:str = f"EGSM-{arm}" if system == "Qwen" else SYSTEM_LABEL[system]
        return [label, params, data,
                point(m, "precision"), point(m, "recall"), cell(m, "f1"), point(ev.metric(arm, view, "1.00"), "f1"),
                style.interval(*diff, signed=True) if diff else "--"]

    ours_ee:np.ndarray = counts(qwen.samples["EE"], test_ids)
    ours_rae:np.ndarray = counts(qwen.samples["RAE"], test_ids)

    body.append(style.section("A. All test sentences (EE setting)"))
    body.append(row("SpERT", spert, "EE", "test", paired_difference(ours_ee, counts(spert.samples["EE"], test_ids))))
    body.append(row("Llama", llama, "EE", "test", paired_difference(ours_ee, counts(llama.samples["EE"], test_ids))))
    body.append(row("Qwen", qwen, "EE", "test", None))

    body.append(style.MIDRULE)
    body.append(style.section("B. Test sentences selected by retrieval (RAE setting)"))
    spert_selected:np.ndarray = counts(spert.samples["EE"], test_ids, restrict_to_selection=True)
    body.append(row("SpERT", spert, "EE_on_RAE", "test", paired_difference(ours_rae, spert_selected)))
    body.append(row("Llama", llama, "RAE", "test", paired_difference(ours_rae, counts(llama.samples["RAE"], test_ids))))
    body.append(row("Qwen", qwen, "RAE", "test", None))

    body.append(style.MIDRULE)
    body.append(style.section("C. All FIRE sentences"))
    body.append(row("Qwen", qwen, "EE", "all", None))
    body.append(row("Qwen", qwen, "RAE", "all", None))

    style.write_table(os.path.join(OUTPUT_DIR, "fire_comparison.tex"), style.tabular("lllccccc", header, body), SOURCE)


def table_fire_errors(qwen:Eval) -> None:
    sc = Scenarios(qwen, "EE")
    body:List[Sequence[str]] = [["All predictions", "--", "--", sc.cell("", "current")], style.MIDRULE,
                                style.section("False positives")]
    for t in ("unmatched", "other_relation", "unlabeled", "wrong_endpoint_type", "all_correctable"):
        n:int = sc.count[("FP", t)]
        if n:
            body.append([TYPE_LABEL[t], style.count(n), style.percent(n / sc.total["FP"]), sc.cell("FP", t)])
    body.append(style.MIDRULE)
    body.append(style.section("False negatives"))
    for t in ("empty_sample", "partial_match", "near_miss", "other"):
        n = sc.count[("FN", t)]
        if n:
            body.append([TYPE_LABEL[t], style.count(n), style.percent(n / sc.total["FN"]), sc.cell("FN", t)])
    header = [["Error type", "Count", "Share", "F1 if fixed"]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_errors.tex"), style.tabular("lrrc", header, body), SOURCE)



# ============================================================
# APPENDIX TABLES
# ============================================================

def table_splits(ev:Eval, name:str) -> None:
    for tau in TAUS:
        body:List[Sequence[str]] = []
        seen:List[str] = []
        for v in VIEWS:
            if body:
                body.append(style.MIDRULE)
            for arm in ("EE", "RAE", "EE_on_RAE"):
                m = ev.metric(arm, v, tau)
                body.append([first_only(v.capitalize() if v != "all" else "All", seen), ARM_LABEL[arm], style.count(int(m["n_gold"])),
                             style.count(int(m["n_pred"])), cell(m, "precision"), cell(m, "recall"), cell(m, "f1")])
        header = [["Split", "Arm", "Gold", "Predicted", "Precision", "Recall", "F1"]]
        path:str = os.path.join(OUTPUT_DIR, f"{name}_t{tau.replace('.', '')}.tex")
        style.write_table(path, style.tabular("llrrccc", header, body), SOURCE)


def table_relations(qwen:Eval) -> None:
    body:List[Sequence[str]] = []
    seen:List[str] = []
    for rel in TARGET_RELATIONS:
        for arm in ("EE", "RAE"):
            m = qwen.metric(arm, "all", relation=rel)
            body.append([first_only(rel, seen), arm, style.count(int(m["n_gold"])), cell(m, "precision"), cell(m, "recall"), cell(m, "f1")])
    header = [["Relation", "Arm", "Gold", "Precision", "Recall", "F1"]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_egsm_relations.tex"), style.tabular("llrccc", header, body), SOURCE)


def table_groups(qwen:Eval) -> None:
    body:List[Sequence[str]] = []
    seen:List[str] = []
    for g in GROUPS:
        for arm in ("EE", "RAE"):
            m = qwen.metric(arm, "all", breakdown="group", value=g)
            recall:str = cell(m, "recall") if int(m["n_gold"]) > 0 else "--"
            body.append([first_only(g.replace("-", "--"), seen), arm, style.count(int(m["n_samples"])), style.count(int(m["n_gold"])), recall,
                         style.count(int(m["fp"]))])
    header = [[style.stack("Target relations", "in sentence", align="l"), "Arm", "Sentences", "Gold", "Recall",
               style.stack("False", "positives")]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_egsm_groups.tex"), style.tabular("llrrcr", header, body), SOURCE)


def table_retrieval(qwen:Eval) -> None:
    body:List[Sequence[str]] = []
    seen:List[str] = []
    for v in VIEWS:
        for tau in TAUS:
            r = qwen.retrieval(v, tau)
            body.append([first_only(v.capitalize() if v != "all" else "All", seen), tau, style.percent(float(r["selection_rate"])),
                         style.percent(float(r["gold_in_selected"])), cell(r, "delta_f1", signed=True),
                         cell(r, "selection_effect_f1", signed=True), cell(r, "remaining_f1", signed=True)])
    header = [["Split", "$\\tau$", "Read", "Reachable", style.stack("$\\Delta$F1", "(RAE $-$ EE)"),
               style.stack("Selection", "effect"), "Remaining"]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_retrieval_splits.tex"), style.tabular("llrrccc", header, body), SOURCE)


def table_errors_full(qwen:Eval) -> None:
    sc:Dict[str, Scenarios] = {arm: Scenarios(qwen, arm) for arm in ("EE", "RAE")}
    body:List[Sequence[str]] = []
    for kind, types in (("FP", FP_TYPES + ("all_correctable",)), ("FN", FN_TYPES)):
        body.append(style.section("False positives" if kind == "FP" else "False negatives"))
        for t in types:
            cells:List[str] = [TYPE_LABEL[t]]
            for arm in ("EE", "RAE"):
                if arm == "EE" and t == "not_selected":
                    cells += ["--", "--"]
                    continue
                n:int = sc[arm].count[(kind, t)]
                cells += [style.count(n), sc[arm].cell(kind, t) if n else "--"]
            body.append(cells)
        if kind == "FP":
            body.append(style.MIDRULE)
    header = [["Error type", "EE count", "EE F1 if fixed", "RAE count", "RAE F1 if fixed"]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_egsm_errors_full.tex"), style.tabular("lrcrc", header, body), SOURCE)


def table_spert_reproduction(spert:Eval) -> None:
    with open(SPERT_F1_TEST_PATH, encoding="utf-8") as f:
        lines:List[str] = [l.strip() for l in f if l.strip()]
    names:List[str] = [x.strip() for x in lines[0].split(";")]
    values:List[float] = [float(x) for x in lines[1].split(";")]
    scores:Dict[str, float] = dict(zip(names, values))

    with open(SPERT_PREDICTIONS_PATH, encoding="utf-8") as f:
        predictions = json.load(f)
    total = other_type = other_entity = self_loop = kept = 0
    for p in predictions:
        for r in p["relations"]:
            total += 1
            head, tail = p["entities"][r["head"]], p["entities"][r["tail"]]
            if r["type"] not in TARGET_RELATIONS:
                other_type += 1
            elif head["type"] != "Company" or tail["type"] != "Company":
                other_entity += 1
            elif p["tokens"][head["start"]:head["end"]] == p["tokens"][tail["start"]:tail["end"]]:
                self_loop += 1
            else:
                kept += 1
    evaluated:int = int(spert.metric("EE", "test")["n_pred"])
    if kept != evaluated:
        raise Exception(f"CONVERSION COUNT {kept} != EVALUATED PREDICTIONS {evaluated}")

    paper, std = SPERT_PAPER_REL_PLUS
    body:List[Sequence[str]] = [
        style.section("A. FIRE test split, all 18 relation types, FIRE evaluation (F1, \\%)"),
        ["Entity recognition", f"{scores['NER_Micro_F1']:.2f}", "--"],
        ["Relations, boundaries only", f"{scores['Rel_Micro_F1']:.2f}", "--"],
        ["Relations, boundaries and types (paper metric)", f"{scores['Rel+_Micro_F1']:.2f}", f"{paper:.2f} $\\pm$ {std:.2f}"],
        style.MIDRULE,
        style.section("B. Conversion of test predictions to the target relations"),
        ["Predicted relations", style.count(total), ""],
        ["Not ActionBuy or ActionSell", style.count(other_type), ""],
        ["Endpoint not predicted as a company", style.count(other_entity), ""],
        ["Head and tail with the same name", style.count(self_loop), ""],
        ["Kept and evaluated", style.count(kept), ""],
    ]
    header = [["", "This run (seed 42)", "Hamad et al. (2024)"]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_spert_reproduction.tex"), style.tabular("lcc", header, body), SOURCE)


def parse_log(path:str) -> Tuple[Dict[int, Tuple[str, str]], List[float], str]:
    """instance -> (split, status); per-instance durations; context window"""
    statuses:Dict[int, Tuple[str, str]] = {}
    elapsed:List[float] = []
    context:str = ""
    current:Optional[int] = None
    split:str = ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s:str = line.strip()
            if s.startswith("N_CTX:") and not context:
                context = s.split(":", 1)[1].strip()
            elif s.startswith("Elapsed Time:"):
                elapsed.append(seconds(s.split(":", 1)[1].strip()))
            elif s.startswith("InstanceId:"):
                current = int(s.split(":", 1)[1])
            elif s.startswith("Split:"):
                split = s.split(":", 1)[1].strip()
            elif line.startswith("Model Infering:") and current is not None:
                status:str = line.split(":", 1)[1].strip()
                if status:
                    statuses[current] = (split, status)
    durations:List[float] = [b - a for a, b in zip(elapsed, elapsed[1:]) if b >= a]
    return statuses, durations, context


def seconds(text:str) -> float:
    days:int = 0
    if "day" in text:
        days, text = int(text.split(" day")[0]), text.split(", ")[1]
    h, m, s = text.split(":")
    return days * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


def table_inference_runs() -> None:
    body:List[Sequence[str]] = []
    for model, logs in (("EGSM (Qwen3.5-4B)", QWEN_LOGS), ("Llama-2-7B", LLAMA_LOGS)):
        for arm in ("EE", "RAE"):
            statuses:Dict[int, Tuple[str, str]] = {}
            durations:List[float] = []
            context:str = ""
            for path in logs[arm]:
                s, d, c = parse_log(path)
                statuses.update(s)
                durations += d
                context = context or c
            if len(statuses) != EXPECTED_INSTANCES[arm]:
                raise Exception(f"{model} {arm}: {len(statuses)} instances in logs, expected {EXPECTED_INSTANCES[arm]}")
            skipped = [(i, sp) for i, (sp, st) in statuses.items() if st != "DONE"]
            in_test:int = sum(1 for _, sp in skipped if sp == "test")
            body.append([model, arm, style.count(int(context)), style.count(len(statuses)), style.count(len(skipped)),
                         style.count(in_test), f"{statistics.median(durations):.1f}"])
            print(f"  {model} {arm}: skipped {sorted(skipped)}")
    header = [["Model", "Arm", style.stack("Context", "window"), "Sentences", style.stack("Skipped (context", "overflow)"),
               style.stack("Skipped", "in test"), style.stack("Median seconds", "per sentence")]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_inference_runs.tex"), style.tabular("llrrrrr", header, body), SOURCE)


def squash(text:str) -> str:
    return re.sub(r"\s+", "", text).lower()


def quote_key(text:str) -> str:
    """Quote check: case, whitespace and punctuation are ignored; words must appear in the same order."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def table_llm_output_quality(qwen:Eval, llama:Eval) -> None:
    with open(PROMPTS_PATH, encoding="utf-8") as f:
        prompt_text:str = f.read()

    body:List[Sequence[str]] = []
    for model, ev in (("EGSM (Qwen3.5-4B)", qwen), ("Llama-2-7B", llama)):
        predictions = [r for r in ev.gold["EE"] if r["item_kind"] == "pred"]
        n:int = len(predictions)
        grounded = placeholder = generic = copied = 0
        for r in predictions:
            sentence:str = squash(r["text"])
            names:List[str] = [x.strip() for side in ("head_names", "tail_names") for x in r[side].split("|")]
            quote:str = quote_key(r["exact_quote"])
            grounded += int(bool(quote) and quote in quote_key(r["text"]))
            placeholder += int(any(PLACEHOLDER_PATTERN.match(x) for x in names))
            generic += int(any(x.lower() in GENERIC_REFERENCES for x in names))
            copied += int(any(len(x) >= MIN_COPIED_NAME_LENGTH and x in prompt_text and squash(x) not in sentence
                              for x in names))
        share = lambda k: f"{style.count(k)} ({style.percent(k / n)})"
        body.append([model, style.count(n), share(grounded), share(placeholder), share(generic), share(copied)])
    header = [[style.stack("Model", "(EE, all FIRE)", align="l"), "Predictions", style.stack("Quote found", "in sentence"),
               style.stack("Placeholder", "name"), style.stack("Generic", "reference"),
               style.stack("Name copied from", "prompt examples")]]
    style.write_table(os.path.join(OUTPUT_DIR, "fire_llm_output_quality.tex"), style.tabular("lrrrrr", header, body), SOURCE)


def table_error_examples(qwen:Eval) -> None:
    rows:List[Dict[str, str]] = qwen.gold["EE"]
    body:List[Sequence[str]] = []
    used:Set[str] = set()
    for kind, item_kind, outcome, types in (("FP", "pred", "FP", FP_TYPES), ("FN", "gold", "FN", FN_TYPES)):
        body.append(style.section("False positives (prediction)" if kind == "FP" else "False negatives (gold relation)"))
        for t in types:
            candidates = [r for r in rows if r["item_kind"] == item_kind and r[f"outcome.{TARGET}.t050"] == outcome
                          and t in r[f"types.{TARGET}.t050"].split(";")
                          and (item_kind == "pred" or r[f"in_target.{TARGET}"] == "1")]
            candidates = [r for r in candidates if r["text"] not in used] or candidates
            if not candidates:
                continue
            r = min(candidates, key=lambda x: (len(x["text"]), x["item_id"]))
            used.add(r["text"])
            relation:str = f"{style.escape(r['head_names'])} $\\rightarrow$ {style.escape(r['tail_names'])} ({r['relation']})"
            body.append([TYPE_LABEL[t], style.escape(detokenize(r["text"])), relation])
        if kind == "FP":
            body.append(style.MIDRULE)
    header = [["Error type", "Sentence", "Relation"]]
    ragged:str = ">{\\raggedright\\arraybackslash}"
    columns:str = f"{ragged}p{{3.0cm}}{ragged}p{{7.2cm}}{ragged}p{{4.2cm}}"
    style.write_table(os.path.join(OUTPUT_DIR, "fire_error_examples.tex"), style.tabular(columns, header, body), SOURCE)


def main() -> None:
    qwen = Eval(QWEN_EVAL_DIR)
    llama = Eval(LLAMA_EVAL_DIR)
    spert = Eval(SPERT_EVAL_DIR)

    print("Main text")
    table_fire_data(qwen)
    table_fire_comparison(qwen, llama, spert)
    table_fire_errors(qwen)

    print("Appendix")
    table_splits(qwen, "fire_egsm_splits")
    table_relations(qwen)
    table_groups(qwen)
    table_retrieval(qwen)
    table_errors_full(qwen)
    table_spert_reproduction(spert)
    table_inference_runs()
    table_llm_output_quality(qwen, llama)
    table_error_examples(qwen)
    table_splits(llama, "fire_llama_splits")


if __name__ == "__main__":
    main()
