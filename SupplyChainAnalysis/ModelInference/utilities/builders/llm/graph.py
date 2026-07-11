import uuid
import torch
import numpy as np
import sqlite3

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

from utilities.entity_resolver.entity_resolver import EntityResolver 
from .schemas import RELATION_TYPE



OUTPUT_SQLITE_PATH:str = "inferenced.db"


@dataclass
class Edge:
    source_entity_uuid: uuid.UUID 
    target_entity_uuid: uuid.UUID
    relation_type: RELATION_TYPE
    exact_quote: str
  
    chunk_id: int
    section_id: int
    filing_id: int
    

@dataclass
class Node:
    node_uuid: uuid.UUID
    saved_aliases: List[Tuple[str, bytes]] = field(default_factory=list)
    unsaved_aliases: List[Tuple[str, bytes]] = field(default_factory=list)
    
    is_node_saved:bool = field(default=False)


    def add_alias(
        self,
        name:str,
        vector:torch.Tensor
    ) -> None:
        np_arr:np.ndarray = vector.cpu().numpy().astype(np.float32)
        self.unsaved_aliases.append((name, np_arr.tobytes()))


@dataclass
class Graph:
    edges:List[Edge] = field(default_factory=list)
    
    saved_nodes:Dict[uuid.UUID, Node] = field(default_factory=dict)
    unsaved_nodes:Dict[uuid.UUID, Node] = field(default_factory=dict)

 
class GraphManager:
    _graph:Graph
    _entity_resolver:EntityResolver    
    
    _connection:sqlite3.Connection

    def __init__(self) -> None:
        self._graph = Graph()
        self._entity_resolver = EntityResolver()
        
        self._connection = sqlite3.connect(OUTPUT_SQLITE_PATH)
        self._prepare_db()


    def __del__(self) -> None:
        if hasattr(self, "_connection"):
            self._connection.close()
    

    def _prepare_db(self) -> None:
        cursor:sqlite3.Cursor = self._connection.cursor()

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
        self._connection.commit()


    def _create_node(
        self,
        entity_name:str,
        entity_vector:torch.Tensor
    ) -> uuid.UUID:
        entity_uuid:uuid.UUID = uuid.uuid5(uuid.NAMESPACE_DNS, entity_name)
        
        node:Node = Node(entity_uuid)
        node.add_alias(entity_name, entity_vector)

        self._graph.unsaved_nodes[entity_uuid] = node

        self._entity_resolver.add_alias(
            entity_uuid,
            entity_name,
            entity_vector
        )

        return entity_uuid

        
    def _create_alias(
        self,
        entity_uuid:uuid.UUID,
        entity_name:str,
        entity_vector:torch.Tensor
    ) -> None:
        if entity_uuid in self._graph.saved_nodes:
            self._graph.unsaved_nodes[entity_uuid] = self._graph.saved_nodes[entity_uuid]
            del self._graph.saved_nodes[entity_uuid]

        self._graph.unsaved_nodes[entity_uuid].add_alias(entity_name, entity_vector)
        
        self._entity_resolver.add_alias(
            entity_uuid,
            entity_name,
            entity_vector
        )


    def _create_edge(
        self,
        source_entity_uuid:uuid.UUID,
        target_entity_uuid:uuid.UUID,
        relation_type:RELATION_TYPE,
        exact_quote:str,
        chunk_id:int,
        section_id:int,
        filing_id:int
    ) -> None:
        self._graph.edges.append(
            Edge(
                source_entity_uuid=source_entity_uuid,
                target_entity_uuid=target_entity_uuid,
                relation_type=relation_type,
                exact_quote=exact_quote,
                chunk_id=chunk_id,
                section_id=section_id,
                filing_id=filing_id
            )
        )
        

    def add_entity(
        self,
        source_entity_name:str,
        target_entity_name:str,
        relation_type:RELATION_TYPE,
        exact_quote:str,
        chunk_id:int,
        section_id:int,
        filing_id:int
    ) -> None:
        if source_entity_name == target_entity_name:
            return

        source_entity_vector, resolved_entity = self._entity_resolver.resolve_entity(
           entity_name=source_entity_name 
        )

        if resolved_entity is None:
            source_entity_uuid:uuid.UUID = self._create_node(
                source_entity_name,
                source_entity_vector
            )
        else:
            source_entity_uuid, resolved_name = resolved_entity
            if source_entity_name != resolved_name:
                self._create_alias(
                    source_entity_uuid,
                    source_entity_name,
                    source_entity_vector
                )


        target_entity_vector, resolved_entity = self._entity_resolver.resolve_entity(
            entity_name=target_entity_name
        )

        if resolved_entity is None:
            target_entity_uuid:uuid.UUID = self._create_node(
                target_entity_name,
                target_entity_vector
            )
        else:
            target_entity_uuid, resolved_name = resolved_entity
            if target_entity_name != resolved_name:
                self._create_alias(
                    target_entity_uuid,
                    target_entity_name,
                    target_entity_vector
                )


        self._create_edge(
            source_entity_uuid,
            target_entity_uuid,
            relation_type,
            exact_quote,
            chunk_id,
            section_id,
            filing_id
        )
    

    def flush(self) -> None:
        cursor:sqlite3.Cursor = self._connection.cursor()

        for edge in self._graph.edges:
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


        for node_uuid, node in self._graph.unsaved_nodes.items():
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

        self._graph.edges.clear()
        self._graph.saved_nodes.update(self._graph.unsaved_nodes)
        self._graph.unsaved_nodes.clear()
        
        cursor.close()
        self._connection.commit()

