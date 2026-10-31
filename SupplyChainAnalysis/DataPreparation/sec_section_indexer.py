import time
from datetime import timedelta
from typing import Any, Tuple, List, Dict

from unstructured.partition.text import partition_text
from unstructured.documents.elements import Element, NarrativeText, Title, ListItem 
from unstructured.cleaners.core import replace_unicode_quotes, clean_ligatures

import chromadb
import sqlite3
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from chromadb.types import Metadata



CHROMA_PATH:str = ""      #"sec-chroma-db"
RAG_COLLECTION:str = ""   #"rag_chunks"
EMBEDDING_MODEL:str = "BAAI/bge-large-en-v1.5"
RAG_CHUNK_SIZE:int = 1600
RAG_CHUNK_OVERLAP:int = 240

SQLITE_PATH:str = ""      #"sec.db"
NO_RAG_CHUNK_SIZE:int = 6000
NO_RAG_OVERLAP:int = 400



SQLITE_CONNECTION:sqlite3.Connection = sqlite3.connect(SQLITE_PATH)
SQLITE_CONNECTION.execute("PRAGMA journal_mode=WAL;")

CHROMADB_COLLECTION:chromadb.Collection = chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(
    name = RAG_COLLECTION,
    embedding_function = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL, device="cuda"), #type: ignore[reportArgumentType]
    metadata = {"hnsw:space" : "cosine"}
    
)

NO_RAG_SPLITTER:RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
    chunk_size = NO_RAG_CHUNK_SIZE,
    chunk_overlap = NO_RAG_OVERLAP,
    separators = ["\n\n", "\n", " ", ""]
)
   
RAG_SPLITTER:RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
    chunk_size = RAG_CHUNK_SIZE,
    chunk_overlap = RAG_CHUNK_OVERLAP,
    separators = ["\n\n", "\n", " ", ""]
)


def verify_sqlite() -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()
    
    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table' AND name=?
    """,
    ("sections",))

    if cursor.fetchone() is None:
        raise Exception("Provided Path Does Not Contain The Table 'sections'")

    cursor.execute("PRAGMA table_info(sections)")

    columns:List[Any] = cursor.fetchall()

    missing_cols:List[str] = [col for col in ["id", "filing_id", "item_key", "text"] if col not in [row[1] for row in columns]]

    if missing_cols:
        raise Exception(f"Table 'sections' exist, but missing columns: {', '.join(missing_cols)}")

    cursor.close()


def prepare_sqlite() -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS cleaned_sections (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            section_id   INTEGER NOT NULL,

            text         TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS no_rag_chunks (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            section_id   INTEGER NOT NULL,

            chunk_id     INTEGER,
            text         TEXT NOT NULL
        )
    """)

    cursor.close()
    SQLITE_CONNECTION.commit()


def clean_sec_section(raw_text:str) -> str:
    elements:List[Element] = partition_text(text=raw_text)
    allowed_types:Tuple[type[Element], ...] = (NarrativeText, Title, ListItem)

    cleaned_chunks:List["str"] = []

    for element in elements:
        if not isinstance(element, allowed_types):
            continue
        text:str = str(element)
        text = replace_unicode_quotes(text)
        text = clean_ligatures(text)
        cleaned_chunks.append(text)


    return "\n\n".join(cleaned_chunks)


def no_rag_chunking(text:str, section_id:int) -> None:
    chunks:List[str] = NO_RAG_SPLITTER.split_text(text)
    print(f"    Indexed {len(chunks)} No RAG Chunk(s)")

    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()

    for chunk_id, chunk in enumerate(chunks):
        cursor.execute("""
            INSERT INTO no_rag_chunks (
                section_id,
                chunk_id,
                text
            )
            VALUES (?, ?, ?);
        """,
            (
                section_id,
                chunk_id,
                chunk
            )
        )

    cursor.close()
    SQLITE_CONNECTION.commit()

    print("        Chunks inserted into SQLite")


def rag_chunking(text:str, metadata:Dict[str, str|int]) -> None:
    chunks:List[str] = RAG_SPLITTER.split_text(text)
    
    print(f"    Indexed {len(chunks)} RAG Chunk(s)")

    documents:List[str] = [] 
    metadatas:List[Metadata] = [] 
    ids:List[str] = []
   
    for chunk_id, chunk in enumerate(chunks):
        grounded:str = (
            f"[Company: {metadata["company"]} | CIK: {metadata["cik"]} | "
            f"{metadata["form_type"]} {metadata["filed_date"]} | {metadata["item_key"]}]\n\n"
            f"{chunk}"
        )

        documents.append(grounded)
        metadatas.append({
            **metadata,
            "chunk_index" : chunk_id,
            "total_chunks" : len(chunks) 
        })
        ids.append(f"{metadata["section_id"]}_{chunk_id}")

    CHROMADB_COLLECTION.upsert(documents=documents, metadatas=metadatas, ids=ids)
    print("        Chunks inserted into ChromaDB")


def preprocess() -> None:
    sections_cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()
    filings_cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor() 
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()
    
    sections_cursor.execute("SELECT * FROM sections")
    last_filing:Tuple[str|int, ...] = (-1, "", "", "", "", "", "", "", "", "", "")
    
    cursor.execute("SELECT COUNT(*) FROM sections")
    number_of_sections:int = cursor.fetchone()[0]
    
    print(f"Found {number_of_sections} Section(s)")
    print()

    for idx, section in enumerate(sections_cursor):
        print(f"Section {idx + 1}/{number_of_sections}")

        cleaned_section:str = clean_sec_section(section[3])
        if len(cleaned_section) == 0:
            raise Exception()

        print("    Section Cleaned")

        cursor.execute("""
            INSERT INTO cleaned_sections (
                section_id,
                text
            )
            VALUES (?, ?);
        """,
            (
                section[0],
                cleaned_section
            )
        )
  
        if last_filing[0] != section[1]:
            filings_cursor.execute("SELECT * FROM filings WHERE id=?", (section[1],))
            last_filing = filings_cursor.fetchone()



        no_rag_chunking(cleaned_section, section[0])
        
        rag_metadata = {
            "filing_id" : last_filing[0],
            "cik" : last_filing[1],
            "company" : last_filing[3],
            "form_type" : last_filing[5],
            "filed_date" : last_filing[6],
            "period" : last_filing[7],
            "section_id" : section[0],
            "item_key" : section[2]
        }

        rag_chunking(cleaned_section, rag_metadata)
    
        print()

    filings_cursor.close()
    sections_cursor.close()
    cursor.close()
    SQLITE_CONNECTION.close()


def main():
    start:float = time.time()

    print("################################################################")
    print("SEC Section Indexer".center(64))
    print("################################################################")
    print()

    print("Started with Configurations:")
    print(f"    CHROMA_PATH: {CHROMA_PATH}")
    print(f"    RAG_COLLECTION: {RAG_COLLECTION}")
    print(f"    EMBEDDING_MODEL: {EMBEDDING_MODEL}")
    print(f"    RAG_CHUNK_SIZE: {RAG_CHUNK_SIZE}")
    print(f"    RAG_CHUNK_OVERLAP: {RAG_CHUNK_OVERLAP}")
    print(f"    SQLITE_PATH: {SQLITE_PATH}")
    print(f"    NO_RAG_CHUNK_SIZE: {NO_RAG_CHUNK_SIZE}")
    print(f"    NO_RAG_OVERLAP: {NO_RAG_OVERLAP}")
    print()

    verify_sqlite()
    prepare_sqlite()
    preprocess()
    
    end:float = time.time()
    elapsed = timedelta(seconds=end-start)

    print("################################################################")
    print("SEC Section Indexer COMPLETED".center(64))
    print(f"Time Elapsed: {elapsed}".center(64))
    print("################################################################")


if __name__ == "__main__":
    main()

