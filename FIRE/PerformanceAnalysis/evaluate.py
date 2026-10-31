import csv
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np



DATASET_PATH:str = ""      #"golden/fire.db"
EE_PATH:str = ""           #"fire_tests/llama/ee.db"
RAE_PATH:str = ""          #"fire_tests/llama/rae.db"
CHROMA_PATH:str = ""       #"golden/fire-chroma-db"
COLLECTION_NAME:str = ""   #"rag_instances"
OUTPUT_DIR:str = ""        #"output"

EMBEDDING_MODEL:str = "BAAI/bge-large-en-v1.5"

MEASUREMENTS:Tuple[str, ...] = ("fire",)
SAMPLE_COLUMN:str = "instance_id"

QUERY_THRESHOLD:float = 0.56363
N_RESULTS:int = 500
RESULTS_STEP_SIZE:int = 250
MAX_N_RESULTS:int = 2000
QUERIES:Tuple[str, ...] = (
    "the company completed the acquisition of another company",
    "company to buy rival company for billions of dollars",
    "the company sold its subsidiary to another company",
    "acquired the business from its parent company",
    "the company was acquired by another company",
)

TARGETS:Tuple[Tuple[str, Tuple[Tuple[str, Optional[str], Optional[str]], ...]], ...] = (
    ("cc", (
        ("ActionBuy", "Company", "Company"),
        ("ActionSell", "Company", "Company"),
    )),
)
TAUS:Tuple[float, ...] = (0.5, 1.0)
VIEWS:Tuple[Tuple[str, Optional[str]], ...] = (
    ("all", None),
    ("train", "train"),
    ("dev", "dev"),
    ("test", "test"),
)
GROUPS:Tuple[str, ...] = ("0", "1", "2", "3-4", "5+")

ROLE_SWAP:Tuple[Tuple[str, str], ...] = (("ActionBuy", "ActionSell"), ("ActionSell", "ActionBuy"))
BUYER_SELLER:Tuple[str, ...] = ("ActionBuy", "ActionSell")

BOOTSTRAP_N:int = 10000
BOOTSTRAP_SEED:int = 20261018
BOOTSTRAP_CHUNK:int = 500
CI_LEVEL:float = 0.95

FP_TYPES:Tuple[str, ...] = (
    "duplicate", "reversed", "role_swap", "buyer_seller",
    "wrong_endpoint_type", "other_relation", "unlabeled", "unmatched"
)
CORRECTABLE_TYPES:Tuple[str, ...] = ("reversed", "role_swap")
FN_TYPES:Tuple[str, ...] = ("not_selected", "empty_sample", "near_miss", "partial_match", "name_boundary", "other")

ARMS:Tuple[str, ...] = ("EE", "RAE", "EE_on_RAE")
OUTPUT_ARMS:Tuple[str, ...] = ("EE", "RAE")

Names = Tuple[str, ...]



# ============================================================
# COMMON CORE
# ============================================================

def normalize(name:Any) -> str:
    text:str = str(name).lower().strip()
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+([,.])", r"\1", text)
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def levenshtein_ratio(a:str, b:str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    previous:List[int] = list(range(len(b) + 1))

    for i in range(1, len(a) + 1):
        current:List[int] = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            current[j] = min(previous[j] + 1,
                             current[j - 1] + 1,
                             previous[j - 1] + (a[i - 1] != b[j - 1]))
        previous = current

    return 1.0 - previous[len(b)] / max(len(a), len(b))


SIMILARITY_CACHE:Dict[Tuple[Names, Names], float] = {}


def similarity(a:Names, b:Names) -> float:
    key:Tuple[Names, Names] = (a, b)
    if key not in SIMILARITY_CACHE:
        SIMILARITY_CACHE[key] = max(levenshtein_ratio(normalize(x), normalize(y)) for x in a for y in b)

    return SIMILARITY_CACHE[key]


def hungarian(cost:List[List[float]]) -> List[int]:
    n:int = len(cost)
    m:int = len(cost[0])
    inf:float = float("inf")
    u:List[float] = [0.0] * (n + 1)
    v:List[float] = [0.0] * (m + 1)
    p:List[int] = [0] * (m + 1)
    way:List[int] = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0:int = 0
        minv:List[float] = [inf] * (m + 1)
        used:List[bool] = [False] * (m + 1)
        while True:
            used[j0] = True
            i0:int = p[j0]
            delta:float = inf
            j1:int = 0
            for j in range(1, m + 1):
                if not used[j]:
                    current:float = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < minv[j]:
                        minv[j] = current
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment:List[int] = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1

    return assignment


def match_sample(preds:List[Dict[str, Any]], golds:List[Dict[str, Any]], tau:float) -> Dict[int, int]:
    """pred index -> gold index; en cok cift, sonra en yuksek skor toplami."""
    candidates:Dict[Tuple[int, int], float] = {}

    for i, pred in enumerate(preds):
        for j, gold in enumerate(golds):
            if pred["relation"] != gold["relation"]:
                continue
            head:float = similarity(pred["head"], gold["head"])
            tail:float = similarity(pred["tail"], gold["tail"])
            if head >= tau and tail >= tau:
                candidates[(i, j)] = head + tail

    if not candidates:
        return {}

    rows:List[int] = sorted({i for i, _ in candidates})
    cols:List[int] = sorted({j for _, j in candidates})
    big:float = 10.0 * (len(rows) + len(cols) + 1)

    transpose:bool = len(rows) > len(cols)
    a:List[int] = cols if transpose else rows
    b:List[int] = rows if transpose else cols

    weight:List[List[float]] = [
        [(big + candidates[(y, x)] if (y, x) in candidates else 0.0) if transpose
         else (big + candidates[(x, y)] if (x, y) in candidates else 0.0)
         for y in b]
        for x in a
    ]
    top:float = max(max(row) for row in weight)
    assignment:List[int] = hungarian([[top - w for w in row] for row in weight])

    result:Dict[int, int] = {}
    for ai, bi in enumerate(assignment):
        if bi < 0 or weight[ai][bi] == 0.0:
            continue
        if transpose:
            result[b[bi]] = a[ai]
        else:
            result[a[ai]] = b[bi]

    return result


def is_target(targets:Tuple[Tuple[str, Optional[str], Optional[str]], ...], relation:str, head_type:str, tail_type:str) -> bool:
    return any(
        relation == code and (h is None or h == head_type) and (t is None or t == tail_type)
        for code, h, t in targets
    )


def group_of(n:int) -> str:
    if n <= 2:
        return str(n)
    if n <= 4:
        return "3-4"
    return "5+"


def tau_name(tau:float) -> str:
    return f"t{int(round(tau * 100)):03d}"


def sha256(path:str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def load_predictions(path:str) -> Dict[int, List[Dict[str, Any]]]:
    connection:sqlite3.Connection = sqlite3.connect(path)

    aliases:Dict[str, List[str]] = {}
    for node_uuid, name in connection.execute("SELECT node_uuid, name FROM node_aliases ORDER BY id;"):
        aliases.setdefault(str(node_uuid), []).append(str(name))

    predictions:Dict[int, List[Dict[str, Any]]] = {}
    seen:Set[Tuple[int, str, str, str]] = set()

    for edge_id, source, target, relation, quote, sample_id in connection.execute(f"""
        SELECT id, source_entity_uuid, target_entity_uuid, relation_type, exact_quote, {SAMPLE_COLUMN}
        FROM edges
        ORDER BY id;
    """):
        key:Tuple[int, str, str, str] = (int(sample_id), str(source), str(target), str(relation))
        if key in seen:
            continue
        seen.add(key)
        predictions.setdefault(int(sample_id), []).append({
            "item_id": f"p{edge_id}",
            "head": tuple(aliases[str(source)]),
            "tail": tuple(aliases[str(target)]),
            "relation": str(relation),
            "quote": str(quote)
        })
    connection.close()

    return predictions


def rae_selection() -> List[int]:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    collection = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(
        name=COLLECTION_NAME,
        embedding_function=SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL, device="cpu") #type:ignore
    )

    queries:List[Any] = []
    for query_text in QUERIES:
        is_done:bool = False
        n_results:int = N_RESULTS
        while not is_done:
            result = collection.query(
                query_texts=[query_text],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            dists = result["distances"]
            if dists is None:
                raise Exception("Query, Returned No Distances")
            worst_dist:float = dists[0][-1]
            if (1-worst_dist) < QUERY_THRESHOLD:
                queries.append(result)
                is_done = True
            elif n_results >= MAX_N_RESULTS:
                queries.append(result)
                is_done = True
            else:
                n_results += RESULTS_STEP_SIZE

    chosen:Dict[str, None] = {}
    for result in queries:
        for q_id, dist in zip(result["ids"][0], result["distances"][0]):
            if 1 - dist >= QUERY_THRESHOLD:
                chosen[q_id] = None

    return [int(q_id) for q_id in chosen]


def classify_sample(
    preds:List[Dict[str, Any]],
    golds:List[Dict[str, Any]],
    relations:List[Dict[str, Any]],
    entities:List[Names],
    tau:float,
    processed:bool,
    target_flags:List[bool]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    target_golds:List[int] = [j for j, flag in enumerate(target_flags) if flag]
    matching:Dict[int, int] = match_sample(preds, [golds[j] for j in target_golds], tau)
    matched_pred:Dict[int, int] = {i: target_golds[j] for i, j in matching.items()}
    matched_gold:Dict[int, int] = {j: i for i, j in matched_pred.items()}

    def same(names:Names, other:Names) -> bool:
        return similarity(names, other) >= tau

    pred_out:List[Dict[str, Any]] = []
    for i, pred in enumerate(preds):
        if i in matched_pred:
            pred_out.append({"outcome": "TP", "matched": golds[matched_pred[i]]["item_id"], "types": [], "corrects": ""})
            continue

        types:List[str] = []
        corrects:List[int] = []

        for j in target_golds:
            gold:Dict[str, Any] = golds[j]
            forward:bool = same(pred["head"], gold["head"]) and same(pred["tail"], gold["tail"])
            backward:bool = same(pred["head"], gold["tail"]) and same(pred["tail"], gold["head"])
            if forward and gold["relation"] == pred["relation"] and j in matched_gold:
                types.append("duplicate")
            for kind, correct in dataset_fp_checks(pred, gold, forward, backward):
                types.append(kind)
                if correct:
                    corrects.append(j)

        for kind in dataset_fp_group_checks(pred, golds, target_golds, same):
            types.append(kind)

        connected:bool = False
        for relation in relations:
            forward = same(pred["head"], relation["head"]) and same(pred["tail"], relation["tail"])
            backward = same(pred["head"], relation["tail"]) and same(pred["tail"], relation["head"])
            if not (forward or backward):
                continue
            connected = True
            if not relation["is_target"]:
                if forward and relation["relation"] == pred["relation"]:
                    types.append("wrong_endpoint_type")
                types.append("other_relation")

        types = [t for t in FP_TYPES if t in types]
        if not types and connected:
            types = ["other_relation"]
        if not types:
            head_ok:bool = any(same(pred["head"], e) for e in entities)
            tail_ok:bool = any(same(pred["tail"], e) for e in entities)
            types = ["unlabeled"] if head_ok and tail_ok else ["unmatched"]

        fn_first:List[int] = [j for j in corrects if j not in matched_gold] + [j for j in corrects if j in matched_gold]
        pred_out.append({
            "outcome": "FP",
            "matched": "",
            "types": types,
            "corrects": golds[fn_first[0]]["item_id"] if fn_first else ""
        })

    gold_out:List[Dict[str, Any]] = []
    for j, gold in enumerate(golds):
        if not target_flags[j]:
            gold_out.append({"outcome": "out_of_target", "matched": "", "types": [], "corrects": ""})
            continue
        if j in matched_gold:
            gold_out.append({"outcome": "TP", "matched": preds[matched_gold[j]]["item_id"], "types": [], "corrects": ""})
            continue

        types = []
        if not processed:
            types.append("not_selected")
        elif not preds:
            types.append("empty_sample")
        if any(out["corrects"] == gold["item_id"] for out in pred_out):
            types.append("near_miss")
        for i, pred in enumerate(preds):
            if pred_out[i]["outcome"] != "FP" or pred["relation"] != gold["relation"]:
                continue
            if same(pred["head"], gold["head"]) != same(pred["tail"], gold["tail"]):
                types.append("partial_match")
                break
        if tau > min(TAUS):
            loose:float = min(TAUS)
            if any(pred["relation"] == gold["relation"]
                   and similarity(pred["head"], gold["head"]) >= loose
                   and similarity(pred["tail"], gold["tail"]) >= loose for pred in preds):
                types.append("name_boundary")
        types += dataset_fn_checks(gold)
        types = [t for t in FN_TYPES + DATASET_FN_TYPES if t in types]
        gold_out.append({"outcome": "FN", "matched": "", "types": types or ["other"], "corrects": ""})

    return pred_out, gold_out


def safe_ratio(a:float, b:float) -> Optional[float]:
    return a / b if b > 0 else None


def prf(tp:float, fp:float, fn:float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    p:Optional[float] = safe_ratio(tp, tp + fp)
    r:Optional[float] = safe_ratio(tp, tp + fn)
    if p is None or r is None:
        return p, r, None
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def prf_array(tp:np.ndarray, fp:np.ndarray, fn:np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        p:np.ndarray = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        r:np.ndarray = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f:np.ndarray = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
        f = np.where(np.isnan(p) | np.isnan(r), np.nan, f)

    return p, r, f


def interval(values:np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return None, None
    alpha:float = (1 - CI_LEVEL) / 2 * 100

    return float(np.percentile(values, alpha)), float(np.percentile(values, 100 - alpha))


def bootstrap_sums(columns:np.ndarray, view_index:int) -> np.ndarray:
    """columns: (n_samples, k) -> (BOOTSTRAP_N, k) yeniden orneklenmis toplamlar"""
    n:int = columns.shape[0]
    rng = np.random.default_rng(BOOTSTRAP_SEED + view_index)
    out:np.ndarray = np.zeros((BOOTSTRAP_N, columns.shape[1]), dtype=np.float64)
    data:np.ndarray = columns.astype(np.float32)

    for start in range(0, BOOTSTRAP_N, BOOTSTRAP_CHUNK):
        size:int = min(BOOTSTRAP_CHUNK, BOOTSTRAP_N - start)
        weights:np.ndarray = rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(np.float32)
        out[start:start + size] = weights @ data

    return out


# ============================================================
# DATASET: FIRE
# ============================================================

DATASET_FN_TYPES:Tuple[str, ...] = ()
GOLD_LEVEL_BREAKDOWNS:Tuple[str, ...] = ()


def dataset_fp_checks(pred:Dict[str, Any], gold:Dict[str, Any], forward:bool, backward:bool) -> List[Tuple[str, bool]]:
    found:List[Tuple[str, bool]] = []
    if backward and gold["relation"] == pred["relation"]:
        found.append(("reversed", True))
    if forward and (pred["relation"], gold["relation"]) in ROLE_SWAP:
        found.append(("role_swap", True))

    return found


def dataset_fp_group_checks(pred:Dict[str, Any], golds:List[Dict[str, Any]], target_golds:List[int], same:Any) -> List[str]:
    parties:Dict[int, List[Names]] = {}
    for j in target_golds:
        if golds[j]["relation"] in BUYER_SELLER:
            parties.setdefault(golds[j]["tail_entity"], []).append(golds[j]["head"])

    for heads in parties.values():
        for a in heads:
            for b in heads:
                if a is not b and same(pred["head"], a) and same(pred["tail"], b):
                    return ["buyer_seller"]

    return []


def dataset_fn_checks(gold:Dict[str, Any]) -> List[str]:
    return []


def dataset_breakdown_cells() -> List[Tuple[str, str]]:
    return []


def dataset_in_breakdown(breakdown:str, value:str, gold:Optional[Dict[str, Any]]) -> bool:
    return False


def load_dataset(measurement:str) -> Dict[str, Any]:
    connection:sqlite3.Connection = sqlite3.connect(DATASET_PATH)

    samples:List[Dict[str, Any]] = [
        {"sample_id": int(i), "split": str(s), "text": str(t)}
        for i, s, t in connection.execute("SELECT id, split, text FROM instances ORDER BY id;")
    ]

    entities:Dict[int, Dict[str, Any]] = {}
    sample_entities:Dict[int, List[Names]] = {}
    for entity_id, sample_id, name, entity_type in connection.execute("""
        SELECT e.id, e.instance_id, e.name, et.code
        FROM entities e
        JOIN entity_types et ON et.id = e.entity_type_id
        ORDER BY e.instance_id, e.entity_idx;
    """):
        entities[entity_id] = {"sample_id": int(sample_id), "names": (str(name),), "type": str(entity_type)}
        sample_entities.setdefault(int(sample_id), []).append((str(name),))

    relations:Dict[int, List[Dict[str, Any]]] = {}
    for relation_id, head_id, tail_id, code in connection.execute("""
        SELECT r.id, r.head_id, r.tail_id, rt.code
        FROM relations r
        JOIN relation_types rt ON rt.id = r.relation_type_id
        ORDER BY r.id;
    """):
        head:Dict[str, Any] = entities[head_id]
        tail:Dict[str, Any] = entities[tail_id]
        relations.setdefault(head["sample_id"], []).append({
            "item_id": f"g{relation_id}",
            "head": head["names"],
            "tail": tail["names"],
            "head_type": head["type"],
            "tail_type": tail["type"],
            "head_entity": head_id,
            "tail_entity": tail_id,
            "relation": str(code),
            "extra": {}
        })
    connection.close()

    return {"samples": samples, "entities": sample_entities, "relations": relations, "extra_columns": ()}


# ============================================================
# EVALUATION
# ============================================================

def evaluate_measurement(
    measurement:str,
    data:Dict[str, Any],
    predictions:Dict[str, Dict[int, List[Dict[str, Any]]]],
    selected:List[int]
) -> Dict[str, Any]:
    selected_set:Set[int] = set(selected)
    rank:Dict[int, int] = {sample_id: k + 1 for k, sample_id in enumerate(selected)}
    variants:List[Tuple[str, Any, float]] = [(name, targets, tau) for name, targets in TARGETS for tau in TAUS]

    golds_by_sample:Dict[int, List[Dict[str, Any]]] = {}
    target_flags:Dict[Tuple[str, int], List[bool]] = {}
    for sample in data["samples"]:
        sample_id:int = sample["sample_id"]
        relations:List[Dict[str, Any]] = data["relations"].get(sample_id, [])
        golds:List[Dict[str, Any]] = [
            r for r in relations
            if any(is_target(targets, r["relation"], r["head_type"], r["tail_type"]) for _, targets in TARGETS)
        ]
        golds_by_sample[sample_id] = golds
        for name, targets in TARGETS:
            target_flags[(name, sample_id)] = [
                is_target(targets, g["relation"], g["head_type"], g["tail_type"]) for g in golds
            ]

    arm_preds:Dict[str, Dict[int, List[Dict[str, Any]]]] = {
        "EE": predictions["EE"],
        "RAE": predictions["RAE"],
        "EE_on_RAE": {s: p for s, p in predictions["EE"].items() if s in selected_set}
    }

    results:Dict[Tuple[str, str, float, int], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for arm in ARMS:
        for name, targets, tau in variants:
            for sample in data["samples"]:
                sample_id = sample["sample_id"]
                processed:bool = arm == "EE" or sample_id in selected_set
                relations = data["relations"].get(sample_id, [])
                flags:List[bool] = target_flags[(name, sample_id)]
                rel_flags:List[Dict[str, Any]] = [
                    dict(r, is_target=is_target(targets, r["relation"], r["head_type"], r["tail_type"]))
                    for r in relations
                ]
                results[(arm, name, tau, sample_id)] = classify_sample(
                    arm_preds[arm].get(sample_id, []),
                    golds_by_sample[sample_id],
                    rel_flags,
                    data["entities"].get(sample_id, []),
                    tau,
                    processed,
                    flags
                )

    return {
        "variants": variants,
        "golds": golds_by_sample,
        "target_flags": target_flags,
        "arm_preds": arm_preds,
        "results": results,
        "selected": selected_set,
        "rank": rank
    }


def sample_vectors(
    data:Dict[str, Any],
    evaluation:Dict[str, Any],
    sample_ids:List[int]
) -> Tuple[List[str], np.ndarray]:
    names:List[str] = []
    columns:List[List[float]] = []

    relation_codes:List[str] = sorted({code for _, targets in TARGETS for code, _, _ in targets})

    for arm in ARMS:
        for name, _, tau in evaluation["variants"]:
            for relation in ("ALL",) + tuple(relation_codes):
                for breakdown, value in breakdown_cells(name):
                    prefix:str = f"{arm}|{name}|{tau}|{relation}|{breakdown}|{value}"
                    rows:Dict[str, List[float]] = {}
                    for sample_id in sample_ids:
                        counts:Dict[str, float] = cell_counts(data, evaluation, arm, name, tau, relation, breakdown, value, sample_id)
                        for key, count in counts.items():
                            rows.setdefault(key, []).append(count)
                    for key, values in rows.items():
                        names.append(f"{prefix}|{key}")
                        columns.append(values)

    return names, np.array(columns, dtype=np.float64).T if columns else np.zeros((len(sample_ids), 0))


def breakdown_cells(target_name:str) -> List[Tuple[str, str]]:
    cells:List[Tuple[str, str]] = [("none", "ALL")]
    cells += [("group", g) for g in GROUPS]
    cells += [("rae_selection", "selected"), ("rae_selection", "not_selected")]
    cells += dataset_breakdown_cells()

    return cells


def in_breakdown(
    data:Dict[str, Any],
    evaluation:Dict[str, Any],
    target_name:str,
    breakdown:str,
    value:str,
    sample_id:int,
    gold:Optional[Dict[str, Any]]
) -> bool:
    if breakdown == "none":
        return True
    if breakdown == "group":
        flags:List[bool] = evaluation["target_flags"][(target_name, sample_id)]
        return group_of(sum(flags)) == value
    if breakdown == "rae_selection":
        return (sample_id in evaluation["selected"]) == (value == "selected")

    return dataset_in_breakdown(breakdown, value, gold)


def cell_counts(
    data:Dict[str, Any],
    evaluation:Dict[str, Any],
    arm:str,
    target_name:str,
    tau:float,
    relation:str,
    breakdown:str,
    value:str,
    sample_id:int
) -> Dict[str, float]:
    pred_out, gold_out = evaluation["results"][(arm, target_name, tau, sample_id)]
    preds:List[Dict[str, Any]] = evaluation["arm_preds"][arm].get(sample_id, [])
    golds:List[Dict[str, Any]] = evaluation["golds"][sample_id]
    gold_only:bool = breakdown in GOLD_LEVEL_BREAKDOWNS

    counts:Dict[str, float] = {"tp": 0, "fp": 0, "fn": 0, "n_gold": 0, "n_pred": 0}
    for t in FP_TYPES:
        counts[f"fp_type:{t}"] = 0
    for t in FN_TYPES + DATASET_FN_TYPES:
        counts[f"fn_type:{t}"] = 0
    for t in FP_TYPES:
        counts[f"cfr:{t}"] = 0
    for t in CORRECTABLE_TYPES + ("all",):
        counts[f"cfc_fp:{t}"] = 0
        counts[f"cfc_gain:{t}"] = 0
    counts["pair_ee"] = 0

    fn_ids:Dict[str, int] = {}
    for j, gold in enumerate(golds):
        out:Dict[str, Any] = gold_out[j]
        if out["outcome"] == "out_of_target":
            continue
        if relation != "ALL" and gold["relation"] != relation:
            continue
        if not in_breakdown(data, evaluation, target_name, breakdown, value, sample_id, gold):
            continue
        counts["n_gold"] += 1
        if out["outcome"] == "TP":
            counts["tp"] += 1
        else:
            counts["fn"] += 1
            fn_ids[gold["item_id"]] = 1
            for t in out["types"]:
                counts[f"fn_type:{t}"] += 1

    if not gold_only:
        gained:Dict[str, Set[str]] = {t: set() for t in CORRECTABLE_TYPES + ("all",)}
        for i, pred in enumerate(preds):
            out = pred_out[i]
            if relation != "ALL" and pred["relation"] != relation:
                continue
            if not in_breakdown(data, evaluation, target_name, breakdown, value, sample_id, None):
                continue
            counts["n_pred"] += 1
            if out["outcome"] == "TP":
                continue
            counts["fp"] += 1
            for t in out["types"]:
                counts[f"fp_type:{t}"] += 1
                counts[f"cfr:{t}"] += 1
            correctable:List[str] = [t for t in out["types"] if t in CORRECTABLE_TYPES]
            for t in correctable + (["all"] if correctable else []):
                counts[f"cfc_fp:{t}"] += 1
                if out["corrects"] and out["corrects"] in fn_ids:
                    gained[t].add(out["corrects"])
        for t, ids in gained.items():
            counts[f"cfc_gain:{t}"] = len(ids)

    return counts


BOOTSTRAP_KEYS:Tuple[str, ...] = ("tp", "fp", "fn", "cfr", "cfc_fp", "cfc_gain")


def compute_metrics(
    measurement:str,
    data:Dict[str, Any],
    evaluation:Dict[str, Any]
) -> List[Dict[str, Any]]:
    rows:List[Dict[str, Any]] = []
    relation_codes:List[str] = sorted({code for _, targets in TARGETS for code, _, _ in targets})

    def emit(arm:str, view:str, target:str, tau:Optional[float], relation:str, breakdown:str, value:str,
             metric:str, number:Optional[float], ci:Tuple[Optional[float], Optional[float]] = (None, None)) -> None:
        rows.append({
            "measurement": measurement, "arm": arm, "view": view, "target": target,
            "tau": f"{tau:.2f}" if tau is not None else "",
            "relation": relation, "breakdown": breakdown, "breakdown_value": value,
            "metric": metric, "value": number, "ci_low": ci[0], "ci_high": ci[1]
        })

    for view_index, (view, split) in enumerate(VIEWS):
        sample_ids:List[int] = [s["sample_id"] for s in data["samples"] if split is None or s["split"] == split]
        names, columns = sample_vectors(data, evaluation, sample_ids)
        index:Dict[str, int] = {n: k for k, n in enumerate(names)}
        totals:np.ndarray = columns.sum(axis=0)
        boot_keys:List[int] = [k for k, n in enumerate(names) if n.split("|")[-1].split(":")[0] in BOOTSTRAP_KEYS]
        boot_index:Dict[str, int] = {names[k]: c for c, k in enumerate(boot_keys)}
        boot:np.ndarray = bootstrap_sums(columns[:, boot_keys], view_index)

        def total(key:str) -> float:
            return float(totals[index[key]])

        def sampled(key:str) -> np.ndarray:
            return boot[:, boot_index[key]]

        for name, _, tau in evaluation["variants"]:
            for relation in ("ALL",) + tuple(relation_codes):
                for breakdown, value in breakdown_cells(name):
                    gold_only:bool = breakdown in GOLD_LEVEL_BREAKDOWNS
                    point:Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]] = {}
                    draws:Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

                    for arm in ARMS:
                        key:str = f"{arm}|{name}|{tau}|{relation}|{breakdown}|{value}"
                        tp, fp, fn = total(f"{key}|tp"), total(f"{key}|fp"), total(f"{key}|fn")
                        p, r, f = prf(tp, fp, fn)
                        bp, br, bf = prf_array(sampled(f"{key}|tp"), sampled(f"{key}|fp"), sampled(f"{key}|fn"))
                        point[arm] = (p, r, f)
                        draws[arm] = (bp, br, bf)

                        n_samples:int = sum(
                            1 for s in sample_ids
                            if in_breakdown(data, evaluation, name, breakdown, value, s, None) or gold_only
                        )
                        n_positive:int = sum(
                            1 for s in sample_ids
                            if any(evaluation["target_flags"][(name, s)])
                            and (in_breakdown(data, evaluation, name, breakdown, value, s, None) or gold_only)
                        )
                        if not gold_only:
                            emit(arm, view, name, tau, relation, breakdown, value, "n_samples", n_samples)
                            emit(arm, view, name, tau, relation, breakdown, value, "n_positive", n_positive)
                        emit(arm, view, name, tau, relation, breakdown, value, "n_gold", total(f"{key}|n_gold"))
                        emit(arm, view, name, tau, relation, breakdown, value, "tp", tp)
                        emit(arm, view, name, tau, relation, breakdown, value, "fn", fn)
                        emit(arm, view, name, tau, relation, breakdown, value, "recall", r, interval(br))
                        if gold_only:
                            for t in FN_TYPES + DATASET_FN_TYPES:
                                emit(arm, view, name, tau, relation, breakdown, value, f"fn_type:{t}", total(f"{key}|fn_type:{t}"))
                            continue
                        emit(arm, view, name, tau, relation, breakdown, value, "n_pred", total(f"{key}|n_pred"))
                        emit(arm, view, name, tau, relation, breakdown, value, "fp", fp)
                        emit(arm, view, name, tau, relation, breakdown, value, "precision", p, interval(bp))
                        emit(arm, view, name, tau, relation, breakdown, value, "f1", f, interval(bf))
                        for t in FP_TYPES:
                            emit(arm, view, name, tau, relation, breakdown, value, f"fp_type:{t}", total(f"{key}|fp_type:{t}"))
                        for t in FN_TYPES + DATASET_FN_TYPES:
                            emit(arm, view, name, tau, relation, breakdown, value, f"fn_type:{t}", total(f"{key}|fn_type:{t}"))

                        for t in FP_TYPES:
                            cp, cr, cf = prf(tp, fp - total(f"{key}|cfr:{t}"), fn)
                            bcp, bcr, bcf = prf_array(sampled(f"{key}|tp"), sampled(f"{key}|fp") - sampled(f"{key}|cfr:{t}"), sampled(f"{key}|fn"))
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_remove:{t}:precision", cp, interval(bcp))
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_remove:{t}:recall", cr, interval(bcr))
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_remove:{t}:f1", cf, interval(bcf))
                        emit(arm, view, name, tau, relation, breakdown, value, "fp_type:all_correctable", total(f"{key}|cfc_fp:all"))
                        for t in CORRECTABLE_TYPES + ("all",):
                            gain:float = total(f"{key}|cfc_gain:{t}")
                            cp, cr, cf = prf(tp + gain, fp - total(f"{key}|cfc_fp:{t}"), fn - gain)
                            sg:np.ndarray = sampled(f"{key}|cfc_gain:{t}")
                            bcp, bcr, bcf = prf_array(sampled(f"{key}|tp") + sg, sampled(f"{key}|fp") - sampled(f"{key}|cfc_fp:{t}"), sampled(f"{key}|fn") - sg)
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_correct:{t}:precision", cp, interval(bcp))
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_correct:{t}:recall", cr, interval(bcr))
                            emit(arm, view, name, tau, relation, breakdown, value, f"cf_correct:{t}:f1", cf, interval(bcf))

                    for k, metric in enumerate(("precision", "recall", "f1")):
                        if gold_only and metric != "recall":
                            continue
                        a:Optional[float] = point["RAE"][k]
                        b:Optional[float] = point["EE"][k]
                        delta:Optional[float] = a - b if a is not None and b is not None else None
                        emit("EE_vs_RAE", view, name, tau, relation, breakdown, value, f"delta_{metric}",
                             delta, interval(draws["RAE"][k] - draws["EE"][k]))

                    if not gold_only:
                        for metric, a_arm, b_arm in (("selection_effect_f1", "EE_on_RAE", "EE"), ("remaining_f1", "RAE", "EE_on_RAE")):
                            a = point[a_arm][2]
                            b = point[b_arm][2]
                            emit("EE_vs_RAE", view, name, tau, relation, breakdown, value, metric,
                                 a - b if a is not None and b is not None else None,
                                 interval(draws[a_arm][2] - draws[b_arm][2]))

                    pairs:Dict[str, int] = {"pair_both": 0, "pair_only_ee": 0, "pair_only_rae": 0, "pair_neither": 0}
                    for s in sample_ids:
                        golds:List[Dict[str, Any]] = evaluation["golds"][s]
                        ee:List[Dict[str, Any]] = evaluation["results"][("EE", name, tau, s)][1]
                        rae:List[Dict[str, Any]] = evaluation["results"][("RAE", name, tau, s)][1]
                        for j, gold in enumerate(golds):
                            if ee[j]["outcome"] == "out_of_target":
                                continue
                            if relation != "ALL" and gold["relation"] != relation:
                                continue
                            if not in_breakdown(data, evaluation, name, breakdown, value, s, gold):
                                continue
                            e:bool = ee[j]["outcome"] == "TP"
                            r_:bool = rae[j]["outcome"] == "TP"
                            pairs["pair_both" if e and r_ else "pair_only_ee" if e else "pair_only_rae" if r_ else "pair_neither"] += 1
                    for metric, number in pairs.items():
                        emit("EE_vs_RAE", view, name, tau, relation, breakdown, value, metric, number)

        for arm in ARMS:
            processed:List[int] = [s for s in sample_ids if arm == "EE" or s in evaluation["selected"]]
            emit(arm, view, "ALL", None, "ALL", "none", "ALL", "n_selected", len(processed))
            emit(arm, view, "ALL", None, "ALL", "none", "ALL", "selection_rate", safe_ratio(len(processed), len(sample_ids)))
        for name, _, _ in evaluation["variants"][::len(TAUS)]:
            n_all:int = sum(sum(evaluation["target_flags"][(name, s)]) for s in sample_ids)
            n_sel:int = sum(sum(evaluation["target_flags"][(name, s)]) for s in sample_ids if s in evaluation["selected"])
            emit("RAE", view, name, None, "ALL", "none", "ALL", "gold_in_selected", safe_ratio(n_sel, n_all))

    return rows


# ============================================================
# OUTPUT
# ============================================================

def variant_suffix(name:str, tau:float) -> str:
    return f"{name}.{tau_name(tau)}"


def write_csv(path:str, header:List[str], rows:List[List[Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def fmt(value:Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def write_outputs(
    measurement:str,
    data:Dict[str, Any],
    evaluation:Dict[str, Any],
    metrics:List[Dict[str, Any]],
    config:List[Tuple[str, str]]
) -> None:
    directory:str = os.path.join(OUTPUT_DIR, measurement)
    os.makedirs(directory, exist_ok=True)
    variants:List[Tuple[str, Any, float]] = evaluation["variants"]
    target_names:List[str] = [name for name, _ in TARGETS]
    extra_columns:Tuple[str, ...] = data["extra_columns"]

    write_csv(os.path.join(directory, "config.csv"), ["key", "value"], [list(c) for c in config])

    metric_header:List[str] = ["measurement", "arm", "view", "target", "tau", "relation",
                               "breakdown", "breakdown_value", "metric", "value", "ci_low", "ci_high"]
    write_readable(directory, metrics)

    entity_counts:Dict[int, int] = {s: len(e) for s, e in data["entities"].items()}

    for arm in OUTPUT_ARMS:
        header:List[str] = ["sample_id", "split", "text", "rae_selected", "rae_rank", "n_entities", "n_pred"]
        header += [f"n_gold.{n}" for n in target_names] + [f"group.{n}" for n in target_names]
        for name, _, tau in variants:
            header += [f"tp.{variant_suffix(name, tau)}", f"fp.{variant_suffix(name, tau)}", f"fn.{variant_suffix(name, tau)}"]
        rows:List[List[Any]] = []
        for sample in data["samples"]:
            s:int = sample["sample_id"]
            row:List[Any] = [s, sample["split"], sample["text"], int(s in evaluation["selected"]),
                             evaluation["rank"].get(s, ""), entity_counts.get(s, 0),
                             len(evaluation["arm_preds"][arm].get(s, []))]
            row += [sum(evaluation["target_flags"][(n, s)]) for n in target_names]
            row += [group_of(sum(evaluation["target_flags"][(n, s)])) for n in target_names]
            for name, _, tau in variants:
                pred_out, gold_out = evaluation["results"][(arm, name, tau, s)]
                row += [sum(o["outcome"] == "TP" for o in gold_out),
                        sum(o["outcome"] == "FP" for o in pred_out),
                        sum(o["outcome"] == "FN" for o in gold_out)]
            rows.append(row)
        write_csv(os.path.join(directory, f"samples_{arm.lower()}.csv"), header, rows)

        header = ["item_id", "item_kind", "sample_id", "split", "text", "rae_selected"]
        header += [f"group.{n}" for n in target_names]
        header += ["head_names", "tail_names", "head_type", "tail_type", "relation", "exact_quote"]
        header += [f"in_target.{n}" for n in target_names] + list(extra_columns)
        for name, _, tau in variants:
            v:str = variant_suffix(name, tau)
            header += [f"outcome.{v}", f"matched.{v}", f"types.{v}", f"corrects.{v}"]
        rows = []
        for sample in data["samples"]:
            s = sample["sample_id"]
            base:List[Any] = [s, sample["split"], sample["text"], int(s in evaluation["selected"])]
            base += [group_of(sum(evaluation["target_flags"][(n, s)])) for n in target_names]
            for j, gold in enumerate(evaluation["golds"][s]):
                row = [gold["item_id"], "gold"] + base
                row += [" | ".join(gold["head"]), " | ".join(gold["tail"]), gold["head_type"], gold["tail_type"], gold["relation"], ""]
                row += [int(evaluation["target_flags"][(n, s)][j]) for n in target_names]
                row += [gold["extra"].get(c, "") for c in extra_columns]
                for name, _, tau in variants:
                    out:Dict[str, Any] = evaluation["results"][(arm, name, tau, s)][1][j]
                    row += [out["outcome"], out["matched"], ";".join(out["types"]), out["corrects"]]
                rows.append(row)
            for i, pred in enumerate(evaluation["arm_preds"][arm].get(s, [])):
                row = [pred["item_id"], "pred"] + base
                row += [" | ".join(pred["head"]), " | ".join(pred["tail"]), "", "", pred["relation"], pred["quote"]]
                row += ["" for _ in target_names] + ["" for _ in extra_columns]
                for name, _, tau in variants:
                    out = evaluation["results"][(arm, name, tau, s)][0][i]
                    row += [out["outcome"], out["matched"], ";".join(out["types"]), out["corrects"]]
                rows.append(row)
        write_csv(os.path.join(directory, f"gold_{arm.lower()}.csv"), header, rows)

    database:str = os.path.join(directory, "results.sqlite")
    if os.path.exists(database):
        os.remove(database)
    connection:sqlite3.Connection = sqlite3.connect(database)
    connection.executescript("""
        CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE samples (sample_id INTEGER PRIMARY KEY, split TEXT, text TEXT, rae_selected INTEGER, rae_rank INTEGER, n_entities INTEGER);
        CREATE TABLE sample_targets (sample_id INTEGER, target TEXT, n_gold INTEGER, sample_group TEXT);
        CREATE TABLE sample_arms (sample_id INTEGER, arm TEXT, target TEXT, tau REAL, n_pred INTEGER, tp INTEGER, fp INTEGER, fn INTEGER);
        CREATE TABLE items (arm TEXT, item_id TEXT, item_kind TEXT, sample_id INTEGER, head_names TEXT, tail_names TEXT,
                            head_type TEXT, tail_type TEXT, relation TEXT, exact_quote TEXT, extra TEXT);
        CREATE TABLE item_targets (item_id TEXT, target TEXT, in_target INTEGER);
        CREATE TABLE outcomes (arm TEXT, item_id TEXT, target TEXT, tau REAL, outcome TEXT, matched TEXT, types TEXT, corrects TEXT);
        CREATE TABLE metrics (measurement TEXT, arm TEXT, view TEXT, target TEXT, tau TEXT, relation TEXT,
                              breakdown TEXT, breakdown_value TEXT, metric TEXT, value REAL, ci_low REAL, ci_high REAL);
    """)
    connection.executemany("INSERT INTO config VALUES (?, ?);", config)
    for sample in data["samples"]:
        s = sample["sample_id"]
        connection.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?);",
                           (s, sample["split"], sample["text"], int(s in evaluation["selected"]),
                            evaluation["rank"].get(s), entity_counts.get(s, 0)))
        for n in target_names:
            k:int = sum(evaluation["target_flags"][(n, s)])
            connection.execute("INSERT INTO sample_targets VALUES (?, ?, ?, ?);", (s, n, k, group_of(k)))
        for j, gold in enumerate(evaluation["golds"][s]):
            connection.execute("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                               (None, gold["item_id"], "gold", s, " | ".join(gold["head"]), " | ".join(gold["tail"]),
                                gold["head_type"], gold["tail_type"], gold["relation"], None, json.dumps(gold["extra"])))
            for n in target_names:
                connection.execute("INSERT INTO item_targets VALUES (?, ?, ?);",
                                   (gold["item_id"], n, int(evaluation["target_flags"][(n, s)][j])))
        for arm in ARMS:
            for pred in evaluation["arm_preds"][arm].get(s, []) if arm in OUTPUT_ARMS else []:
                connection.execute("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                                   (arm, pred["item_id"], "pred", s, " | ".join(pred["head"]), " | ".join(pred["tail"]),
                                    None, None, pred["relation"], pred["quote"], None))
            for name, _, tau in variants:
                pred_out, gold_out = evaluation["results"][(arm, name, tau, s)]
                connection.execute("INSERT INTO sample_arms VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                                   (s, arm, name, tau, len(evaluation["arm_preds"][arm].get(s, [])),
                                    sum(o["outcome"] == "TP" for o in gold_out),
                                    sum(o["outcome"] == "FP" for o in pred_out),
                                    sum(o["outcome"] == "FN" for o in gold_out)))
                rows_out:List[Tuple[Any, ...]] = [
                    (arm, g["item_id"], name, tau, o["outcome"], o["matched"], ";".join(o["types"]), o["corrects"])
                    for g, o in zip(evaluation["golds"][s], gold_out)
                ] + [
                    (arm, p["item_id"], name, tau, o["outcome"], o["matched"], ";".join(o["types"]), o["corrects"])
                    for p, o in zip(evaluation["arm_preds"][arm].get(s, []), pred_out)
                ]
                connection.executemany("INSERT INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?);", rows_out)
    connection.executemany("INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                           [tuple(row[h] for h in metric_header) for row in metrics])
    connection.commit()
    connection.close()


def cell(value:Optional[float], low:Optional[float] = None, high:Optional[float] = None) -> str:
    if value is None:
        return ""
    if low is None or high is None:
        return f"{value:.3f}"
    return f"{value:.3f} [{low:.3f}, {high:.3f}]"


def count(value:Optional[float]) -> Any:
    return "" if value is None else int(round(value))


def write_readable(directory:str, metrics:List[Dict[str, Any]]) -> None:
    index:Dict[Tuple[str, ...], Dict[str, Any]] = {}
    cells:Dict[Tuple[str, ...], None] = {}
    for row in metrics:
        coords:Tuple[str, ...] = (row["arm"], row["view"], row["target"], row["tau"],
                                  row["relation"], row["breakdown"], row["breakdown_value"])
        index[coords + (row["metric"],)] = row
        if row["arm"] in ARMS and row["metric"] == "tp":
            cells[coords] = None

    def get(coords:Tuple[str, ...], metric:str) -> Optional[Dict[str, Any]]:
        return index.get(coords + (metric,))

    def number(coords:Tuple[str, ...], metric:str) -> Any:
        row:Optional[Dict[str, Any]] = get(coords, metric)
        return count(row["value"]) if row else ""

    def ratio(coords:Tuple[str, ...], metric:str) -> str:
        row:Optional[Dict[str, Any]] = get(coords, metric)
        return cell(row["value"], row["ci_low"], row["ci_high"]) if row else ""

    rows:List[List[Any]] = []
    for coords in cells:
        rows.append(list(coords) + [
            number(coords, "n_samples"), number(coords, "n_positive"), number(coords, "n_gold"),
            number(coords, "n_pred"), number(coords, "tp"), number(coords, "fp"), number(coords, "fn"),
            ratio(coords, "precision"), ratio(coords, "recall"), ratio(coords, "f1")
        ])
    write_csv(os.path.join(directory, "metrics.csv"),
              ["arm", "view", "target", "tau", "relation", "breakdown", "breakdown_value",
               "n_samples", "n_positive", "n_gold", "n_pred", "tp", "fp", "fn", "precision", "recall", "f1"],
              rows)

    rows = []
    for coords in cells:
        if coords[4] != "ALL" or coords[5] != "none":
            continue
        fp_total:Any = number(coords, "fp")
        fn_total:Any = number(coords, "fn")
        for t in FP_TYPES + ("all_correctable",):
            corrected:bool = t in CORRECTABLE_TYPES or t == "all_correctable"
            scenario:str = "all" if t == "all_correctable" else t
            rows.append(list(coords[:4]) + ["FP", t, number(coords, f"fp_type:{t}"), fp_total] + [
                ratio(coords, f"cf_remove:{t}:{m}") if t != "all_correctable" else "" for m in ("precision", "recall", "f1")
            ] + [
                ratio(coords, f"cf_correct:{scenario}:{m}") if corrected else "" for m in ("precision", "recall", "f1")
            ])
        for t in FN_TYPES + DATASET_FN_TYPES:
            rows.append(list(coords[:4]) + ["FN", t, number(coords, f"fn_type:{t}"), fn_total] + [""] * 6)
    write_csv(os.path.join(directory, "errors.csv"),
              ["arm", "view", "target", "tau", "kind", "type", "count", "total",
               "if_removed_precision", "if_removed_recall", "if_removed_f1",
               "if_corrected_precision", "if_corrected_recall", "if_corrected_f1"],
              rows)

    rows = []
    for coords in cells:
        arm, view, target, tau, relation, breakdown, _ = coords
        if arm != "EE" or relation != "ALL" or breakdown != "none":
            continue
        pair:Tuple[str, ...] = ("EE_vs_RAE", view, target, tau, "ALL", "none", "ALL")
        base:Tuple[str, ...] = ("RAE", view, "ALL", "", "ALL", "none", "ALL")
        ceiling:Tuple[str, ...] = ("RAE", view, target, "", "ALL", "none", "ALL")
        ee_sel:Tuple[str, ...] = ("EE", view, target, tau, "ALL", "rae_selection", "selected")
        ee_not:Tuple[str, ...] = ("EE", view, target, tau, "ALL", "rae_selection", "not_selected")
        selection_rate:Optional[Dict[str, Any]] = get(base, "selection_rate")
        gold_in_selected:Optional[Dict[str, Any]] = get(ceiling, "gold_in_selected")
        rows.append([view, target, tau, number(coords, "n_samples"), number(base, "n_selected"),
                     cell(selection_rate["value"]) if selection_rate else "",
                     cell(gold_in_selected["value"]) if gold_in_selected else "",
                     number(ee_sel, "fp"), number(ee_not, "fp"),
                     ratio(pair, "delta_precision"), ratio(pair, "delta_recall"), ratio(pair, "delta_f1"),
                     ratio(pair, "selection_effect_f1"), ratio(pair, "remaining_f1"),
                     number(pair, "pair_both"), number(pair, "pair_only_ee"),
                     number(pair, "pair_only_rae"), number(pair, "pair_neither")])
    write_csv(os.path.join(directory, "rae_vs_ee.csv"),
              ["view", "target", "tau", "n_samples", "rae_selected", "selection_rate", "gold_in_selected",
               "ee_fp_selected", "ee_fp_not_selected", "delta_precision", "delta_recall", "delta_f1",
               "selection_effect_f1", "remaining_f1", "pair_both", "pair_only_ee", "pair_only_rae", "pair_neither"],
              rows)


def build_config(measurement:str) -> List[Tuple[str, str]]:
    config:List[Tuple[str, str]] = [
        ("measurement", measurement),
        ("generated_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        ("script_sha256", sha256(os.path.abspath(__file__))),
    ]
    for key, path in (("dataset", DATASET_PATH), ("ee", EE_PATH), ("rae", RAE_PATH)):
        config += [(f"{key}_path", path), (f"{key}_sha256", sha256(path))]
    config += [
        ("chroma_path", CHROMA_PATH),
        ("chroma_sqlite_sha256", sha256(os.path.join(CHROMA_PATH, "chroma.sqlite3"))),
        ("collection_name", COLLECTION_NAME),
        ("embedding_model", EMBEDDING_MODEL),
        ("query_threshold", str(QUERY_THRESHOLD)),
        ("n_results", str(N_RESULTS)),
        ("results_step_size", str(RESULTS_STEP_SIZE)),
        ("max_n_results", str(MAX_N_RESULTS)),
        ("queries", json.dumps(QUERIES)),
        ("targets", json.dumps(TARGETS)),
        ("taus", json.dumps(TAUS)),
        ("views", json.dumps(VIEWS)),
        ("groups", json.dumps(GROUPS)),
        ("excluded_samples", json.dumps([])),
        ("bootstrap_n", str(BOOTSTRAP_N)),
        ("bootstrap_seed", str(BOOTSTRAP_SEED)),
        ("ci_level", str(CI_LEVEL)),
        ("ci_method", "percentile, sample-level resampling"),
    ]

    return config


def main() -> None:
    predictions:Dict[str, Dict[int, List[Dict[str, Any]]]] = {
        "EE": load_predictions(EE_PATH),
        "RAE": load_predictions(RAE_PATH),
    }
    selected:List[int] = rae_selection()

    outside:List[int] = sorted(s for s in predictions["RAE"] if s not in set(selected))
    if outside:
        raise Exception(f"RAE PREDICTIONS OUTSIDE SELECTION: {outside[:10]}")

    for measurement in MEASUREMENTS:
        data:Dict[str, Any] = load_dataset(measurement)
        evaluation:Dict[str, Any] = evaluate_measurement(measurement, data, predictions, selected)
        metrics:List[Dict[str, Any]] = compute_metrics(measurement, data, evaluation)
        write_outputs(measurement, data, evaluation, metrics, build_config(measurement))

        for row in metrics:
            if (row["view"] == "all" and row["relation"] == "ALL" and row["breakdown"] == "none"
                    and row["metric"] in ("precision", "recall", "f1") and row["arm"] in OUTPUT_ARMS):
                print(f"{measurement:<9} {row['arm']:<4} {row['target']:<8} tau={row['tau']} "
                      f"{row['metric']:<9} {fmt(row['value'])}  [{fmt(row['ci_low'])} - {fmt(row['ci_high'])}]")


if __name__ == "__main__":
    main()
