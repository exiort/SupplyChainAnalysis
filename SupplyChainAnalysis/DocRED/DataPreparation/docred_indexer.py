import json
from typing import Any, Dict, List, Set, Tuple

import chromadb
import sqlite3
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from chromadb.types import Metadata



SQLITE_PATH:str = "docred.db"
JSON_PATHS:List[str] = [
    "dev.json",
    "train_annotated.json"
]

CHOSEN_RELS:Set[str] = {
    "P176", #manufacturer
    "P1056" #product or material produced
}

 
CHROMA_PATH:str = "chroma-db"
RAG_COLLECTION:str = "rag_documents"
EMBEDDING_MODEL:str = "BAAI/bge-large-en-v1.5"

SQLITE_CONNECTION:sqlite3.Connection = sqlite3.connect(SQLITE_PATH)
CHROMADB_COLLECTION:chromadb.Collection = chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(
    name = RAG_COLLECTION,
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL, device="cuda"), #type: ignore[reportArgumentType]
    metadata = {"hnsw:space" : "cosine"}
)



def sqlite_preparation() -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()


    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,

            title    TEXT NOT NULL UNIQUE,
            split    TEXT NOT NULL,
            text     TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chosen_labels (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id   INTEGER NOT NULL REFERENCES documents(id),
            h_idx         INTEGER NOT NULL,
            t_idx         INTEGER NOT NULL,
            h_names       TEXT NOT NULL,
            t_names       TEXT NOT NULL,
            h_type        TEXT NOT NULL,
            t_type        TEXT NOT NULL,
            relation      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS unchosen_labels (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id   INTEGER NOT NULL REFERENCES documents(id),
            h_idx         INTEGER NOT NULL,
            t_idx         INTEGER NOT NULL,
            h_names       TEXT NOT NULL,
            t_names       TEXT NOT NULL,
            h_type        TEXT NOT NULL,
            t_type        TEXT NOT NULL,
            relation      TEXT NOT NULL
        );
    """)

    cursor.close()
    SQLITE_CONNECTION.commit()


def insert_document(document:Dict[str, Any], split:str) -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()

    title:str = document["title"]
    sents:List[List[str]] = document["sents"]
    text:str = " ".join(" ".join(s) for s in sents) 

    #SQLITE
    document_row:Tuple[str, str, str] = (
        title,
        split,
        text
    )

    cursor.execute("""
        INSERT INTO documents (
            title,
            split,
            text
        )
        VALUES (?, ?, ?);
    """,
        document_row
    )

    if not isinstance(cursor.lastrowid, int):
        raise Exception("DB ERROR")

    document_id:int = cursor.lastrowid

    vertex_set:List[List[Dict[str, Any]]] = document["vertexSet"]

    chosen_rows:List[Tuple[int, int, int, str, str, str, str, str]] = []
    unchosen_rows:List[Tuple[int, int, int, str, str, str, str, str]] = []

    for label in document["labels"]:
        h_idx:int = label["h"]
        t_idx:int = label["t"]
        relation:str = label["r"]

        h_names:str = json.dumps(sorted({m["name"] for m in vertex_set[h_idx]}))
        t_names:str = json.dumps(sorted({m["name"] for m in vertex_set[t_idx]}))

        h_type:str = vertex_set[h_idx][0]["type"]
        t_type:str = vertex_set[t_idx][0]["type"]

        label_row:Tuple[int, int, int, str, str, str, str, str] = (
            document_id,
            h_idx,
            t_idx,
            h_names,
            t_names,
            h_type,
            t_type,
            relation
        )

        if relation in CHOSEN_RELS:
            chosen_rows.append(label_row)
        else:
            unchosen_rows.append(label_row)

    cursor.executemany("""
        INSERT INTO chosen_labels (
            document_id,
            h_idx,
            t_idx,
            h_names,
            t_names,
            h_type,
            t_type,
            relation
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """,
        chosen_rows
    )

    cursor.executemany("""
        INSERT INTO unchosen_labels (
            document_id,
            h_idx,
            t_idx,
            h_names,
            t_names,
            h_type,
            t_type,
            relation
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """,
        unchosen_rows
    )

    #CHROMA
    metadata:Metadata = {"split": split}

    CHROMADB_COLLECTION.upsert(
        ids = [str(document_id)],
        documents = [text],
        metadatas=metadata
    )
    
    #Commit
    cursor.close()
    SQLITE_CONNECTION.commit()   


def process_jsons() -> None:
    for json_path in JSON_PATHS:
        split:str = json_path.removesuffix(".json")

        with open(json_path, encoding="utf-8") as json_file:
            documents:List[Dict[str, Any]] = json.load(json_file)

        for document in documents:
            insert_document(document, split)


def main() -> None:
    sqlite_preparation()
    process_jsons()


if __name__ == "__main__":
    main()

