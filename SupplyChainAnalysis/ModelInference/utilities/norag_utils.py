import sqlite3
import os
from typing import List, Optional, Tuple, Any
import uuid
import torch
import numpy as np

from utilities.graph import Graph, Node



INPUT_SQLITE_PATH:str = "sec-filings.db"
OUTPUT_SQLITE_PATH:str = "inferenced.db"
SAVE_LOCK_PATH:str = ".norag.lock"


class NORAG:
    _input_connection:sqlite3.Connection
    _output_connection:sqlite3.Connection

    _chunk_cursor:sqlite3.Cursor

    _save_lock_path:str

    _is_initialized:bool 

    _crr_chunk_idx:int
    _last_section:Any
    _last_filing:Any
        
    _chunk_count:int
    _section_count:int
    _filing_count:int



    def __init__(self) -> None:
        self._input_connection = sqlite3.connect(INPUT_SQLITE_PATH)
        self._output_connection = sqlite3.connect(OUTPUT_SQLITE_PATH)
        
        self._save_lock_path = SAVE_LOCK_PATH

        self._chunk_cursor = self._input_connection.cursor()
        
        self._is_initialized = False


    def __del__(self) -> None:
        self._input_connection.close()
        self._output_connection.close()

        self._chunk_cursor.close()


    def _fetch_input_db_status(self) -> None:
        cursor:sqlite3.Cursor = self._input_connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM no_rag_chunks;")
        chunks_count:int = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM sections;")
        sections_count:int = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM filings;")
        filings_count:int = cursor.fetchone()[0]
        
        cursor.close()

        if (chunks_count < 1 or
            sections_count < 1 or
            filings_count < 1):
            raise Exception(
                "There must be positive number of chunk,section,filing!\n"
                f"Found: {chunks_count}, {sections_count}, {filings_count}"
            )

        self._chunk_count = chunks_count
        self._section_count = sections_count
        self._filing_count = filings_count

   
    def _fresh_initialize(self) -> None:
        #Input
        self._crr_chunk_idx = 1
       
        #Output
        cursor:sqlite3.Cursor = self._output_connection.cursor()    
        
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS edges (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,

                source_entity_uuid   STRING NOT NULL,
                target_entity_uuid   STRING NOT NULL,
                relation_type        STRING NOT NULL,
                exact_quote          STRING NOT NULL,
            
                chunk_id             INTEGER NOT NULL,
                section_id           INTEGER NOT NULL,
                filing_id            INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nodes (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,

                node_uuid       STRING NOT NULL
            );


            CREATE TABLE IF NOT EXISTS node_aliases (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,

                node_uuid       STRING NOT NULL,
                name            STRING NOT NULL,
                vector          BYTES NOT NULL
            );
        """)
 
        cursor.close()
        self._output_connection.commit()


    def _recovered_initialize(self) -> Graph:
        with open(self._save_lock_path, "r", encoding="utf-8") as file:
            try:
                parts:List[str] = file.readline().split(",")
                rem_chunk_idx:int = int(parts[0])
                chunks_count:int = int(parts[1])
                section_count:int = int(parts[2])
                filings_count:int = int(parts[3])

                if (rem_chunk_idx < 1 or
                    chunks_count != self._chunk_count or
                    section_count != self._section_count or
                    filings_count != self._filing_count):
                        raise Exception()

                self._crr_chunk_idx = rem_chunk_idx
            
            except Exception:
                raise Exception(
                    "Initialize found an inconsistant lock. Aborting...\n"
                    f"Expected: [LastChunkIdx],{self._chunk_count},{self._section_count},{self._filing_count}"
                )
 
        recovered_graph:Graph = Graph()

        cursor:sqlite3.Cursor = self._output_connection.cursor()
        cursor.execute("SELECT * FROM nodes;")
        
        for node_row in cursor:
            node_uuid:uuid.UUID = uuid.UUID(node_row[1])
            recovered_graph.saved_nodes[node_uuid] = Node(node_uuid=node_uuid, is_node_saved=True)
        
        cursor.execute("SELECT * FROM node_aliases;")

        for node_aliases_row in cursor:
            node_uuid:uuid.UUID = uuid.UUID(node_aliases_row[1])
            recovered_graph.saved_nodes[node_uuid].saved_aliases.append(
                (node_aliases_row[2], node_aliases_row[3])
            )
        
        vector_manager_uuids:List[uuid.UUID] = []
        vector_manager_names:List[str] = []
        vector_manager_vectors:List[torch.Tensor] = []
        
        for node_uuid, node in recovered_graph.saved_nodes.items():
            for alias in node.saved_aliases:
                np_arr:np.ndarray = np.frombuffer(alias[1], dtype=np.float32).copy()
                vector:torch.Tensor = torch.tensor(np_arr, dtype=torch.float32)
                 
                vector_manager_uuids.append(node_uuid)
                vector_manager_names.append(alias[0])
                vector_manager_vectors.append(vector)
        
        if vector_manager_uuids:
            recovered_graph.vector_manager.uuids = vector_manager_uuids
            recovered_graph.vector_manager.names = vector_manager_names
            recovered_graph.vector_manager.matrix = torch.stack(vector_manager_vectors)

        return recovered_graph 
           

    def initialize(self) -> Optional[Graph]:
        self._fetch_input_db_status()
        recovered_graph:Optional[Graph] = None
        
        if os.path.exists(self._save_lock_path):
            recovered_graph = self._recovered_initialize()
        else:
            self._fresh_initialize()
        
        self._last_section = None
        self._last_filing = None

        self._chunk_cursor.execute(
            "SELECT * FROM no_rag_chunks WHERE id >= ? ORDER BY id ASC;",
            (self._crr_chunk_idx,)
        )
        
        self._is_initialized = True

        return recovered_graph

    ##INPUT
    def input_db_status(self) -> Tuple[int, int, int, int]:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use 'initialized()' method before any function call.")

        return self._crr_chunk_idx, self._chunk_count, self._section_count, self._filing_count
     
            
    def fetch_chunk(self) -> Optional[Tuple[Any, Any, Any]]:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use 'initialized()' method before any function call.")
        
        if self._crr_chunk_idx > self._chunk_count:
            return None

        chunk:Any = self._chunk_cursor.fetchone()
        self._crr_chunk_idx += 1
    
        if chunk is None:
            raise Exception(
                "Chunk should not be None. Further Analysis Required\n"
                f"Values: {self._crr_chunk_idx}, {self._chunk_count}, {self._section_count}, {self._filing_count}"
            )
        
        cursor:sqlite3.Cursor = self._input_connection.cursor()

        if self._last_section is None or chunk[1] != self._last_section[0]:
            cursor.execute(
                "SELECT * FROM sections WHERE id=?;",
                (chunk[1],)
            )

            self._last_section = cursor.fetchone()

            if self._last_section is None:
                raise Exception(f"Chunk with id: {chunk[0]} is Orphan! No section found with section_id: {chunk[1]}")

        if self._last_filing is None or self._last_section[1] != self._last_filing[0]:
            cursor.execute(
                "SELECT * FROM filings WHERE id=?;",
                (self._last_section[1],)
            )
            
            self._last_filing = cursor.fetchone()

            if self._last_filing is None:
                raise Exception(f"Section with id: {self._last_section[0]} is Orphan! No Filing found with filing_id: {self._last_section[1]}")

        return chunk, self._last_section, self._last_filing
    

    ##OUTPUT 
    def flush_graph(
        self,
        graph:Graph
    ) -> None:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use 'initialized()' method before any function call.")
        
        cursor:sqlite3.Cursor = self._output_connection.cursor()

        for edge in graph.edges:
            cursor.execute("""
                INSERT INTO edges (
                    source_entity_uuid,
                    target_entity_uuid,
                    relation_type,
                    exact_quote,
                    chunk_id,
                    section_id,
                    filing_id
                )
                VALUES(?, ?, ?, ?, ?, ?, ?);
            """,
                (
                    str(edge.source_entity_uuid),
                    str(edge.target_entity_uuid),
                    edge.relation_type.name,
                    edge.exact_quote,
                    edge.chunk_id,
                    edge.section_id,
                    edge.filing_id,
                )
            )

        for node_uuid, node in graph.unsaved_nodes.items():
            if not node.is_node_saved:
                cursor.execute("""
                    INSERT INTO nodes (
                        node_uuid
                    )
                    VALUES(?);
                """,
                    (
                        str(node.node_uuid),
                    )
                )
                
                node.is_node_saved = True

            for alias in node.unsaved_aliases:
                cursor.execute("""
                    INSERT INTO node_aliases (
                        node_uuid,
                        name,
                        vector
                    )
                    VALUES(?, ?, ?);
                """,
                    (
                        str(node_uuid),
                        alias[0],
                        alias[1]
                    )
                )
            
            node.saved_aliases.extend(node.unsaved_aliases)
            node.unsaved_aliases.clear()


        graph.edges.clear()
        graph.saved_nodes.update(graph.unsaved_nodes)
        graph.unsaved_nodes.clear()


        cursor.close()
        self._output_connection.commit()


        with open(self._save_lock_path, "w", encoding="utf-8") as file:
            file.write(f"{self._crr_chunk_idx},{self._chunk_count},{self._section_count},{self._filing_count}")


    def remove_lock(self) -> None:
        if os.path.exists(self._save_lock_path):
            os.remove(self._save_lock_path)

