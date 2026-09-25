import sqlite3

from typing import Optional, Tuple, Any



INPUT_SQLITE_PATH:str = "sec-filings.db"


class NORAGUtils:
    _connection:sqlite3.Connection

    _chunk_cursor:sqlite3.Cursor

    _is_initialized:bool 

    _crr_chunk_idx:int
    _last_section:Any
    _last_filing:Any
        
    _chunk_count:int
    _section_count:int
    _filing_count:int



    def __init__(self) -> None:
        self._connection = sqlite3.connect(INPUT_SQLITE_PATH)
        self._chunk_cursor = self._connection.cursor()
        
        self._is_initialized = False


    def __del__(self) -> None:
        if hasattr(self, "_chunk_cursor"):
            self._chunk_cursor.close()
        if hasattr(self, "_connection"):
            self._connection.close()


    def _fetch_input_db_status(self) -> None:
        cursor:sqlite3.Cursor = self._connection.cursor()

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

       
    def initialize(self) -> None:
        self._fetch_input_db_status()
        self._crr_chunk_idx = 1    
            
        self._last_section = None
        self._last_filing = None

        self._chunk_cursor.execute(
            "SELECT * FROM no_rag_chunks WHERE id >= ? ORDER BY id ASC;",
            (self._crr_chunk_idx,)
        )
        
        self._is_initialized = True


    def provider_status(self) -> Tuple[int, int, int, int]:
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
        
        cursor:sqlite3.Cursor = self._connection.cursor()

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
    
