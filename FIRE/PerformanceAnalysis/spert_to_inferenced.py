import json
import os
import sqlite3
import uuid
from typing import Any, Dict, List, Tuple



PREDICTIONS_PATH:str = ""   #"fire_tests/spert/test_predictions.json"
FIRE_DB_PATH:str = ""       #"golden/fire.db"
SPLIT:str = ""              #"test"
OUTPUT_PATH:str = ""        #"fire_tests/spert/fire_spert.db"

TARGET_RELATIONS:Tuple[str, ...] = ("ActionBuy", "ActionSell")
TARGET_ENTITY_TYPE:str = "Company"

NODE_NAMESPACE:uuid.UUID = uuid.NAMESPACE_URL

Edge = Tuple[int, str, str, str]



def load_instances() -> List[Tuple[int, str]]:
    connection:sqlite3.Connection = sqlite3.connect(f"file:{FIRE_DB_PATH}?mode=ro", uri=True)
    rows:List[Tuple[int, str]] = connection.execute(
        "SELECT id, text FROM instances WHERE split = ? ORDER BY id;", (SPLIT,)
    ).fetchall()
    connection.close()

    return rows


def span_name(tokens:List[str], entity:Dict[str, Any]) -> str:
    return " ".join(tokens[entity["start"]:entity["end"]])


def collect_edges(predictions:List[Dict[str, Any]], instances:List[Tuple[int, str]]) -> Tuple[List[Edge], Dict[str, int]]:
    if len(predictions) != len(instances):
        raise Exception(f"COUNT MISMATCH: predictions {len(predictions)} | {SPLIT} instances {len(instances)}")

    edges:List[Edge] = []
    counts:Dict[str, int] = {"relations": 0, "other_relation_type": 0, "other_entity_type": 0, "self_loop": 0}

    for prediction, (instance_id, text) in zip(predictions, instances):
        tokens:List[str] = prediction["tokens"]
        if " ".join(tokens) != text:
            raise Exception(f"TEXT MISMATCH: instance {instance_id}")

        entities:List[Dict[str, Any]] = prediction["entities"]
        for relation in prediction["relations"]:
            counts["relations"] += 1
            head:Dict[str, Any] = entities[relation["head"]]
            tail:Dict[str, Any] = entities[relation["tail"]]

            if relation["type"] not in TARGET_RELATIONS:
                counts["other_relation_type"] += 1
                continue
            if head["type"] != TARGET_ENTITY_TYPE or tail["type"] != TARGET_ENTITY_TYPE:
                counts["other_entity_type"] += 1
                continue

            head_name:str = span_name(tokens, head)
            tail_name:str = span_name(tokens, tail)
            if head_name == tail_name:
                counts["self_loop"] += 1
                continue

            edges.append((instance_id, head_name, tail_name, relation["type"]))

    return edges, counts


def node_uuid(instance_id:int, name:str) -> str:
    return str(uuid.uuid5(NODE_NAMESPACE, f"{instance_id}:{name}"))


def write_database(edges:List[Edge]) -> None:
    if os.path.exists(OUTPUT_PATH):
        raise Exception(f"OUTPUT EXISTS: {OUTPUT_PATH}")

    connection:sqlite3.Connection = sqlite3.connect(OUTPUT_PATH)
    cursor:sqlite3.Cursor = connection.cursor()

    cursor.executescript("""
        CREATE TABLE nodes (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            node_uuid           STRING NOT NULL
        );

        CREATE TABLE node_aliases (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            node_uuid           STRING NOT NULL,
            name                STRING NOT NULL,
            vector              BYTES NOT NULL
        );

        CREATE TABLE edges (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            source_entity_uuid  STRING NOT NULL,
            target_entity_uuid  STRING NOT NULL,
            relation_type       STRING NOT NULL,
            exact_quote         STRING NOT NULL,
            instance_id         INTEGER NOT NULL
        );
    """)

    written:Dict[str, None] = {}
    for instance_id, head_name, tail_name, _ in edges:
        for name in (head_name, tail_name):
            uid:str = node_uuid(instance_id, name)
            if uid in written:
                continue
            written[uid] = None
            cursor.execute("INSERT INTO nodes (node_uuid) VALUES (?);", (uid,))
            cursor.execute("INSERT INTO node_aliases (node_uuid, name, vector) VALUES (?, ?, ?);", (uid, name, b""))

    cursor.executemany("""
        INSERT INTO edges (
            source_entity_uuid,
            target_entity_uuid,
            relation_type,
            exact_quote,
            instance_id
        )
        VALUES (?, ?, ?, ?, ?);
    """,
        [(node_uuid(i, h), node_uuid(i, t), r, "", i) for i, h, t, r in edges]
    )

    cursor.close()
    connection.commit()
    connection.close()


def read_back() -> List[Edge]:
    connection:sqlite3.Connection = sqlite3.connect(OUTPUT_PATH)
    names:Dict[str, str] = {str(u): str(n) for u, n in connection.execute("SELECT node_uuid, name FROM node_aliases;")}
    rows:List[Edge] = [
        (int(i), names[str(s)], names[str(t)], str(r))
        for s, t, r, i in connection.execute(
            "SELECT source_entity_uuid, target_entity_uuid, relation_type, instance_id FROM edges ORDER BY id;"
        )
    ]
    connection.close()

    return rows


def main() -> None:
    with open(PREDICTIONS_PATH, encoding="utf-8") as json_file:
        predictions:List[Dict[str, Any]] = json.load(json_file)

    instances:List[Tuple[int, str]] = load_instances()
    edges, counts = collect_edges(predictions, instances)

    write_database(edges)

    if read_back() != edges:
        raise Exception("READ BACK MISMATCH")

    print(f"{SPLIT} instances:             {len(instances)}")
    print(f"predicted relations:        {counts['relations']}")
    print(f"  other relation type:      {counts['other_relation_type']}")
    print(f"  not {TARGET_ENTITY_TYPE}-{TARGET_ENTITY_TYPE}:       {counts['other_entity_type']}")
    print(f"  self loop:                {counts['self_loop']}")
    print(f"  written as edges:         {len(edges)}")
    print(f"instances with an edge:     {len({e[0] for e in edges})}")


if __name__ == "__main__":
    main()
