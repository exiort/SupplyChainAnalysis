import csv
import os
import shutil
import tempfile
from typing import Any, Dict, List, Set, Tuple

import matplotlib.pyplot as plt

import style



# ============================================================
# INPUTS (frozen; read only)
# ============================================================

CHROMA_PATH:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/golden/fire-chroma-db"
QWEN_EVAL_DIR:str = "/home/exiort/Works/SupplyChainAnalysis/Results/fire/main/output"

OUTPUT_DIR:str = "figures"



# ============================================================
# RETRIEVAL SETTINGS (identical to evaluate.py and the RAE run)
# ============================================================

COLLECTION_NAME:str = "rag_instances"
EMBEDDING_MODEL:str = "BAAI/bge-large-en-v1.5"
QUERY_THRESHOLD:float = 0.56363
QUERIES:Tuple[str, ...] = (
    "the company completed the acquisition of another company",
    "company to buy rival company for billions of dollars",
    "the company sold its subsidiary to another company",
    "acquired the business from its parent company",
    "the company was acquired by another company",
)

TARGET:str = "cc"
REACH_LEVELS:Tuple[float, ...] = (0.80, 0.90, 0.95, 1.00)



def read_frozen() -> Tuple[Dict[int, int], Set[int]]:
    """gold target relations per sentence; sentences selected by the frozen RAE run"""
    with open(os.path.join(QWEN_EVAL_DIR, "samples_ee.csv"), encoding="utf-8") as f:
        gold:Dict[int, int] = {int(r["sample_id"]): int(r[f"n_gold.{TARGET}"]) for r in csv.DictReader(f)}
    with open(os.path.join(QWEN_EVAL_DIR, "samples_rae.csv"), encoding="utf-8") as f:
        selected:Set[int] = {int(r["sample_id"]) for r in csv.DictReader(f) if r["rae_selected"] == "1"}
    return gold, selected


def open_collection(path:str) -> Any:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return chromadb.PersistentClient(path=path).get_collection(
        name=COLLECTION_NAME,
        embedding_function=SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL, device="cpu") #type:ignore
    )


def similarities(collection:Any) -> Dict[int, float]:
    """Highest similarity of every sentence to any query, as RAE computes it (1 - distance)."""
    n:int = collection.count()
    best:Dict[int, float] = {}
    for query_text in QUERIES:
        result = collection.query(query_texts=[query_text], n_results=n, include=["distances"])
        ids:List[str] = result["ids"][0]
        dists:List[float] = result["distances"][0]
        if len(ids) != n:
            raise Exception(f"QUERY RETURNED {len(ids)} OF {n} SENTENCES: {query_text}")
        for q_id, dist in zip(ids, dists):
            i:int = int(q_id)
            best[i] = max(best.get(i, float("-inf")), 1 - dist)
    return best


def frozen_similarities() -> Dict[int, float]:
    """Chroma writes to its database even when only querying, so a temporary copy is opened."""
    with tempfile.TemporaryDirectory() as tmp:
        copy:str = os.path.join(tmp, "chroma")
        shutil.copytree(CHROMA_PATH, copy)
        return similarities(open_collection(copy))


def check_selection(sim:Dict[int, float], frozen:Set[int]) -> None:
    recomputed:Set[int] = {i for i, s in sim.items() if s >= QUERY_THRESHOLD}
    if recomputed != frozen:
        raise Exception(f"SELECTION MISMATCH: recomputed {len(recomputed)}, frozen {len(frozen)}, "
                        f"only recomputed {sorted(recomputed - frozen)[:10]}, only frozen {sorted(frozen - recomputed)[:10]}")
    print(f"  check: threshold {QUERY_THRESHOLD} selects the same {len(frozen)} sentences as the frozen RAE run")


def curve(sim:Dict[int, float], gold:Dict[int, int]) -> Tuple[List[float], List[float]]:
    if set(sim) != set(gold):
        raise Exception(f"SENTENCE SETS DIFFER: chroma {len(sim)}, evaluation {len(gold)}")
    order:List[int] = sorted(sim, key=lambda i: (-sim[i], i))
    total:int = sum(gold.values())
    x:List[float] = [0.0]
    y:List[float] = [0.0]
    reached:int = 0
    for k, i in enumerate(order, 1):
        reached += gold[i]
        x.append(k / len(order))
        y.append(reached / total)
    return x, y


def report(x:List[float], y:List[float], frozen:Set[int]) -> Tuple[float, float]:
    k:int = len(frozen)
    for level in REACH_LEVELS:
        read:float = next(xi for xi, yi in zip(x, y) if yi >= level - 1e-12)
        print(f"  {style.percent(level, latex=False):>6} of target relations reachable after reading {style.percent(read, latex=False)}")
    print(f"  at the RAE threshold: {style.percent(x[k], latex=False)} read, {style.percent(y[k], latex=False)} reachable")
    return x[k], y[k]


def figure_curve(x:List[float], y:List[float], at:Tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=style.figure_size("half", 0.9))
    rae, ref = style.SERIES["RAE"], style.SERIES["reference"]

    ax.plot([0, 100], [0, 100], color=ref["color"], linestyle=ref["linestyle"], linewidth=0.6, label="Random order")
    ax.plot([100 * v for v in x], [100 * v for v in y], color=rae["color"], linestyle=rae["linestyle"], linewidth=1.1,
            label="Retrieval order")
    ax.plot(100 * at[0], 100 * at[1], marker=rae["marker"], color=rae["color"], markersize=5, linestyle="none")
    ax.annotate(f"RAE threshold\n{100 * at[0]:.1f}% read, {100 * at[1]:.1f}% reachable",
                xy=(100 * at[0], 100 * at[1]), xytext=(52, 32),
                fontsize=style.TICK_SIZE, arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": "#333333"})

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Sentences read (%)")
    ax.set_ylabel("Target relations reachable (%)")
    ax.legend(loc="lower right")

    style.save_figure(fig, os.path.join(OUTPUT_DIR, "retrieval_curve.pdf"))



def main() -> None:
    print(f"font: {style.apply_style()}")
    gold, frozen = read_frozen()
    sim:Dict[int, float] = frozen_similarities()
    check_selection(sim, frozen)
    x, y = curve(sim, gold)
    at:Tuple[float, float] = report(x, y, frozen)
    figure_curve(x, y, at)


if __name__ == "__main__":
    main()
