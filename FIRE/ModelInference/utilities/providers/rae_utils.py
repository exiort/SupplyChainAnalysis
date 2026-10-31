import chromadb
from chromadb.api import ClientAPI
from chromadb.api.types import Document, Metadata
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from typing import Optional, Dict, Tuple, List



CHROMA_PATH:str = "fire-chroma-db"
COLLECTION_NAME:str = "rag_instances"
EMBEDDING_MODEL:str = "BAAI/bge-large-en-v1.5"

QUERY_THRESHOLD:float = 0.56363
N_RESULTS:int = 500
RESULTS_STEP_SIZE:int = 250
MAX_N_RESULTS:int = 2000
QUERIES:List[str] = [
    "the company completed the acquisition of another company",
    "company to buy rival company for billions of dollars",
    "the company sold its subsidiary to another company",
    "acquired the business from its parent company",
    "the company was acquired by another company"
] 


class RAEUtils:
    _client:ClientAPI
    _collection:chromadb.Collection

    _chosen_instances:Dict[str, Tuple[Metadata, Document]]
    _chosen_keys:List[str]
    _crr_instance_idx:int

    _is_initialized:bool


    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=CHROMA_PATH)

        embedding_func:SentenceTransformerEmbeddingFunction = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
            device="cpu"
        )    
        
        self._collection = self._client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_func #type:ignore
        )

        self._chosen_instances = {}
        self._chosen_keys = []
        self._crr_instance_idx = 0

        self._is_initialized = False
        

    def _query(self) -> List[chromadb.QueryResult]:
        queries:List[chromadb.QueryResult] = []

        for query_text in QUERIES:
            is_done:bool = False
            n_results:int = N_RESULTS
            while not is_done:
                query:chromadb.QueryResult = self._collection.query(
                    query_texts=[query_text],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"]
                )

                dists:Optional[List[List[float]]] = query["distances"]

                if dists is None:
                    raise Exception("Query, Returned No Distances")

                worst_dist:float = dists[0][-1]

                if (1-worst_dist) < QUERY_THRESHOLD:
                    queries.append(query)
                    is_done = True
                elif n_results >= MAX_N_RESULTS:
                    queries.append(query)
                    is_done = True
                else:
                    n_results += RESULTS_STEP_SIZE

        return queries 

    
    def _choose_instances(
        self,
        queries:List[chromadb.QueryResult]
    ) -> None:
        for query in queries:
            ids:chromadb.IDs = query["ids"][0]
            _docs:Optional[List[List[Document]]] = query["documents"]
            _metas:Optional[List[List[Metadata]]] = query["metadatas"]
            _dists:Optional[List[List[float]]] = query["distances"]
            
            if (_docs is None or
                _metas is None or
                _dists is None):
                raise Exception("Query returned None docs/metas/dists")

            docs:List[Document] = _docs[0]
            metas:List[Metadata] = _metas[0]
            dists:List[float] = _dists[0]

            for q_id, doc, meta, dist in zip(ids, docs, metas, dists):
                sim:float = 1 - dist
                if sim >= QUERY_THRESHOLD:
                    self._chosen_instances[q_id] = (meta, doc)
        
        self._chosen_keys = list(self._chosen_instances.keys())


    def initialize(self) -> None:
        queries:List[chromadb.QueryResult] = self._query()
        self._choose_instances(queries)

        self._is_initialized = True


    def provider_status(self) -> Tuple[int, int]:
        if not self._is_initialized:    
            raise Exception("Class is not Initialized. Use initialize() method before any function call")
        
        return self._crr_instance_idx, len(self._chosen_keys)
        

    def fetch_instance(self) -> Optional[Tuple[str, Metadata, Document]]:
        if not self._is_initialized:
            raise Exception("Class is not Initialized. Use initialize() method before any function call")

        if self._crr_instance_idx >= len(self._chosen_keys):
            return None
    
        key:str = self._chosen_keys[self._crr_instance_idx]
        instance:Tuple[Metadata, Document] = self._chosen_instances[key]

        self._crr_instance_idx += 1

        return key, *instance
        
