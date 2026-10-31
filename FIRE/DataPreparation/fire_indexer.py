import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
import sqlite3
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from chromadb.types import Metadata



SQLITE_PATH:str = ""            #"fire.db"
TYPES_PATH:str = ""             #"data/fire/data/fire_types.json"
JSON_PATHS:Tuple[str, ...] = (
                                #"data/fire/data/fire_train.json",
                                #"data/fire/data/fire_dev.json",
                                #"data/fire/data/fire_test.json",
)

CHROMA_PATH:str = ""            #"fire-chroma-db"
RAG_COLLECTION:str = ""         #"rag_instances"
EMBEDDING_MODEL:str = ""        #"BAAI/bge-large-en-v1.5"


SQLITE_CONNECTION:sqlite3.Connection = sqlite3.connect(SQLITE_PATH)
CHROMADB_COLLECTION:chromadb.Collection = chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(
    name = RAG_COLLECTION,
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL, device="cuda"), #type: ignore[reportArgumentType]
    metadata = {"hnsw:space" : "cosine"}
)



def sqlite_preparation() -> None:
    SQLITE_CONNECTION.execute("PRAGMA foreign_keys = ON;")

    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()


    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS instances (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,

            orig_id             INTEGER NOT NULL UNIQUE,
            split               TEXT NOT NULL,
            text                TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS entity_types (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,

            code                TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS relation_types (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,

            code                TEXT NOT NULL UNIQUE,
            symmetric           INTEGER NOT NULL CHECK (symmetric IN (0, 1))
        );

        CREATE TABLE IF NOT EXISTS entities (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            instance_id         INTEGER NOT NULL REFERENCES instances(id),
            entity_type_id      INTEGER NOT NULL REFERENCES entity_types(id),

            entity_idx          INTEGER NOT NULL,
            name                TEXT NOT NULL,

            UNIQUE (instance_id, entity_idx)
        );

        CREATE TABLE IF NOT EXISTS relations (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            head_id             INTEGER NOT NULL REFERENCES entities(id),
            tail_id             INTEGER NOT NULL REFERENCES entities(id),
            relation_type_id    INTEGER NOT NULL REFERENCES relation_types(id),

            UNIQUE (head_id, tail_id, relation_type_id)
        );
    """)

    cursor.close()
    SQLITE_CONNECTION.commit()


def insert_types() -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()

    with open(TYPES_PATH, encoding="utf-8") as json_file:
        types:Dict[str, Dict[str, Dict[str, Any]]] = json.load(json_file)

    entity_type_rows:List[Tuple[str]] = [(code,) for code in types["entities"]]
    relation_type_rows:List[Tuple[str, int]] = [
        (code, int(info["symmetric"])) for code, info in types["relations"].items()
    ]

    cursor.executemany("""
        INSERT INTO entity_types (
            code
        )
        VALUES (?);
    """,
        entity_type_rows
    )

    cursor.executemany("""
        INSERT INTO relation_types (
            code,
            symmetric
        )
        VALUES (?, ?);
    """,
        relation_type_rows
    )

    cursor.close()
    SQLITE_CONNECTION.commit()


def load_type_ids(table:str) -> Dict[str, int]:
    return {code: type_id for type_id, code in SQLITE_CONNECTION.execute(f"SELECT id, code FROM {table};")}


def insert_instance(
    instance:Dict[str, Any],
    split:str,
    entity_type_ids:Dict[str, int],
    relation_type_ids:Dict[str, int]
) -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()

    orig_id:int = instance["orig_id"]
    text:str = " ".join(instance["tokens"])

    #INSTANCE
    instance_row:Tuple[int, str, str] = (
        orig_id,
        split,
        text
    )

    cursor.execute("""
        INSERT INTO instances (
            orig_id,
            split,
            text
        )
        VALUES (?, ?, ?);
    """,
        instance_row
    )

    if not isinstance(cursor.lastrowid, int):
        raise Exception("DB ERROR")

    instance_id:int = cursor.lastrowid

    #ENTITIES
    entity_ids:List[int] = []

    for entity_idx, entity in enumerate(instance["entities"]):
        cursor.execute("""
            INSERT INTO entities (
                instance_id,
                entity_type_id,
                entity_idx,
                name
            )
            VALUES (?, ?, ?, ?);
        """,
            (instance_id, entity_type_ids[entity["type"]], entity_idx, entity["text"])
        )

        if not isinstance(cursor.lastrowid, int):
            raise Exception("DB ERROR")

        entity_ids.append(cursor.lastrowid)

    #RELATIONS
    relation_rows:List[Tuple[int, int, int]] = [
        (entity_ids[relation["head"]], entity_ids[relation["tail"]], relation_type_ids[relation["type"]])
        for relation in instance["relations"]
    ]

    cursor.executemany("""
        INSERT INTO relations (
            head_id,
            tail_id,
            relation_type_id
        )
        VALUES (?, ?, ?);
    """,
        relation_rows
    )

    #CHROMA
    metadata:Metadata = {
        "orig_id": orig_id,
        "split": split
    }

    CHROMADB_COLLECTION.upsert(
        ids = [str(instance_id)],
        documents = [text],
        metadatas = metadata
    )

    #Commit
    cursor.close()
    SQLITE_CONNECTION.commit()


def process_jsons() -> None:
    entity_type_ids:Dict[str, int] = load_type_ids("entity_types")
    relation_type_ids:Dict[str, int] = load_type_ids("relation_types")

    for json_path in JSON_PATHS:
        split:str = Path(json_path).stem.removeprefix("fire_")

        with open(json_path, encoding="utf-8") as json_file:
            instances:List[Dict[str, Any]] = json.load(json_file)

        for instance in instances:
            insert_instance(instance, split, entity_type_ids, relation_type_ids)


def main() -> None:
    sqlite_preparation()
    insert_types()
    process_jsons()


if __name__ == "__main__":
    main()
