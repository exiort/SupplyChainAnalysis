import sqlite3

from typing import Optional, Tuple, Any



INPUT_SQLITE_PATH:str = "docred_dev200.db"


class NORAGUtils:
    _connection:sqlite3.Connection

    _cursor:sqlite3.Cursor

    _is_initialized:bool 

    _crr_document_idx:int
        
    _document_count:int


    def __init__(self) -> None:
        self._connection = sqlite3.connect(INPUT_SQLITE_PATH)
        self._cursor = self._connection.cursor()
        
        self._is_initialized = False


    def __del__(self) -> None:
        if hasattr(self, "_cursor"):
            self._cursor.close()
        if hasattr(self, "_connection"):
            self._connection.close()


    def _fetch_input_db_status(self) -> None:
        cursor:sqlite3.Cursor = self._connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM documents;")
        document_count:int = cursor.fetchone()[0]

        cursor.close()

        if document_count < 1:
            raise Exception(
                "There must be positive number of document!\n"
                f"Found: {document_count}"
            )

        self._document_count = document_count

       
    def initialize(self) -> None:
        self._fetch_input_db_status()
        self._crr_document_idx = 1

        self._cursor.execute(
            "SELECT * FROM documents WHERE id >= ? ORDER BY id ASC;",
            (self._crr_document_idx,)
        )
        
        self._is_initialized = True


    def provider_status(self) -> Tuple[int, int]:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use 'initialized()' method before any function call.")

        return self._crr_document_idx, self._document_count
     
            
    def fetch_document(self) -> Optional[Any]:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use 'initialized()' method before any function call.")
        
        if self._crr_document_idx > self._document_count:
            return None

        document:Any = self._cursor.fetchone()
        self._crr_document_idx += 1
    
        if document is None:
            raise Exception(
                "Document should not be None. Further Analysis Required\n"
                f"Values: {self._crr_document_idx}, {self._document_count}"
            )
        
        return document 
    
