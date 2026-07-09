from dataclasses import dataclass, field
import uuid
from llama_cpp import CreateChatCompletionResponse, Llama
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import json
from typing import Optional, List, Dict, Tuple, cast

from .schemas import JudgeResult, RELATION_TYPE
from .prompts import GRAPH_SYSTEM_PROMPT, GRAPH_USER_PROMPT_TEMPLATE



GRAPH_EMBEDDING_MODEL:str = "dell-research-harvard/lt-wikidata-comp-en"
GRAPH_COSINE_SIM_THRESHOLD_HIGH:float = 0.90
GRAPH_COSINE_SIM_THRESHOLD_LOW:float = 0.55

GRAPH_REPO_ID:str = "unsloth/Qwen3.5-2B-GGUF"
GRAPH_FILENAME:str = "Qwen3.5-2B-Q4_K_M.gguf" 
GRAPH_N_CTX:int = 1024
GRAPH_N_GPU_LAYERS:int = 0
GRAPH_OFFLOAD_KQV:bool = False
GRAPH_OP_OFFLOAD:bool = False
GRAPH_USE_MMAP:bool = True 
GRAPH_TEMPERATURE:float = 0.7
GRAPH_PRESENCE_PENALTY:float = 1.5
GRAPH_VERBOSE:bool = False 

GRAPH_MAX_ALIASES_SHOWN:int = 5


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
class AliasVectorManager:
    uuids: List[uuid.UUID] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    matrix: torch.Tensor = field(default_factory=lambda: torch.empty((0, 768)))


    def add_alias(
        self,
        node_uuid:uuid.UUID,
        node_name:str,
        vector:torch.Tensor
    ) -> None:
        self.uuids.append(node_uuid)
        self.names.append(node_name)
        self.matrix = torch.cat((self.matrix, vector.unsqueeze(0)), dim=0)


    def search_similar(
        self,
        vector:torch.Tensor
    ) -> Optional[Tuple[float, uuid.UUID, str]]:
        if self.matrix.shape[0] == 0:
            return None

        search_vec = vector.unsqueeze(0)

        scores:torch.Tensor = torch.nn.functional.cosine_similarity(search_vec, self.matrix)
        idx:int = int(scores.argmax().item())
        score:float = float(scores[idx].item()) 
        
        return score, self.uuids[idx], self.names[idx]


@dataclass
class Graph:
    edges:List[Edge] = field(default_factory=list)
    
    saved_nodes:Dict[uuid.UUID, Node] = field(default_factory=dict)
    unsaved_nodes:Dict[uuid.UUID, Node] = field(default_factory=dict)

    vector_manager:AliasVectorManager = field(default_factory=AliasVectorManager)

 
class GraphManager:
    _graph:Graph
    
    _embedder:SentenceTransformer
    _llama:Llama

    def __init__(
        self,
        recovery:Graph|None
    ) -> None:
        if recovery is None:
            self._graph = Graph()

        else:
            self._graph = recovery
        
        self._embedder = SentenceTransformer(GRAPH_EMBEDDING_MODEL, device="cpu")

        self._llama:Llama = Llama.from_pretrained(
            repo_id=GRAPH_REPO_ID,
            filename=GRAPH_FILENAME,
            n_ctx=GRAPH_N_CTX,
            n_gpu_layers=GRAPH_N_GPU_LAYERS,
            offload_kqv=GRAPH_OFFLOAD_KQV,
            op_offload=GRAPH_OP_OFFLOAD,
            use_mmap=GRAPH_USE_MMAP,
            verbose=GRAPH_VERBOSE    
        ) 
   
 
    def _create_node(
        self,
        entity_name:str,
        entity_vector:torch.Tensor
    ) -> uuid.UUID:
        entity_uuid:uuid.UUID = uuid.uuid5(uuid.NAMESPACE_DNS, entity_name)
        
        node:Node = Node(entity_uuid)
        node.add_alias(entity_name, entity_vector)

        self._graph.unsaved_nodes[entity_uuid] = node
        self._graph.vector_manager.add_alias(entity_uuid, entity_name, entity_vector)
        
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
        self._graph.vector_manager.add_alias(entity_uuid, entity_name, entity_vector)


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
        
    
    def _llm_as_judge(
        self,
        entity_name:str,
        most_similar_node:Node
    ) -> bool:
        try:
            all_aliases:List[str] = [
                alias[0] for alias in (*most_similar_node.saved_aliases, *most_similar_node.unsaved_aliases)
            ]
 
            if len(all_aliases) <= GRAPH_MAX_ALIASES_SHOWN:
                shown_aliases:List[str] = all_aliases
            else:
                by_length = sorted(all_aliases, key=len)
                guaranteed = {by_length[0], by_length[-1]}
                shown_aliases = list(guaranteed)
                for alias in all_aliases:
                    if len(shown_aliases) >= GRAPH_MAX_ALIASES_SHOWN:
                        break
                    if alias not in guaranteed:
                        shown_aliases.append(alias)
 
            guessed_aliases:str = ", ".join(shown_aliases)


            raw_response:CreateChatCompletionResponse = cast(CreateChatCompletionResponse, self._llama.create_chat_completion(
                messages = [
                    {"role": "system", "content": GRAPH_SYSTEM_PROMPT},
                    {"role": "user", "content": GRAPH_USER_PROMPT_TEMPLATE.format(entity_name=entity_name, guessed_aliases=guessed_aliases)}
                ],
                response_format={
                    "type": "json_object",
                    "schema": JudgeResult.model_json_schema()
                },
                temperature=GRAPH_TEMPERATURE,
                presence_penalty=GRAPH_PRESENCE_PENALTY
            ))

            message_content = raw_response["choices"][0]["message"]["content"]
            if message_content is None:
                raise ValueError("Judge LLM returned empty content (message.content is None).")

            response_json = json.loads(message_content)
            response:JudgeResult = JudgeResult.model_validate(response_json)
            
            print(f"Judge Reasoning: {response.reasoning}")
            print(f"Judge Decision: {response.is_same}")

            return response.is_same

        except Exception as e:
            print(e)
    
            return False


    def _find_or_create_node(
        self,
        entity_name:str,
        entity_vector:torch.Tensor
    ) -> uuid.UUID:
        ret:Optional[Tuple[float, uuid.UUID, str]] = self._graph.vector_manager.search_similar(entity_vector)
        
        if ret is None:
            print(f"ENTITY_NAME: {entity_name}. No Node exists. New Node Created")
            return self._create_node(entity_name, entity_vector)

        score, guessed_uuid, guessed_name = ret
        
        print(
            f"ENTITY_NAME: {entity_name}\n"
            f"GUESSED_NAME: {guessed_name}\n"
            f"SCORE: {score}\n"
        )

        if score > GRAPH_COSINE_SIM_THRESHOLD_HIGH:
            print(f"SCORE > HIGH_THRESHOLD, {score} > {GRAPH_COSINE_SIM_THRESHOLD_HIGH}")
            print("Alias Added")
            if guessed_name != entity_name:
                self._create_alias(guessed_uuid, entity_name, entity_vector)        
            return guessed_uuid
        

        elif score > GRAPH_COSINE_SIM_THRESHOLD_LOW:
            print(f"LOW_THRESHOLD < SCORE < HIGH_THRESHOLD, {GRAPH_COSINE_SIM_THRESHOLD_LOW} < {score} < {GRAPH_COSINE_SIM_THRESHOLD_HIGH}")
            print("Judge Opinion Required")
            print()

            guessed_node:Node = self._graph.unsaved_nodes[guessed_uuid] if guessed_uuid in self._graph.unsaved_nodes else self._graph.saved_nodes[guessed_uuid]

            if self._llm_as_judge(entity_name, guessed_node):
                self._create_alias(guessed_uuid, entity_name, entity_vector)

                return guessed_uuid
            
            else:
                return self._create_node(entity_name, entity_vector)

        else:
            print(f"SCORE < LOW_THRESHOLD, {score} < {GRAPH_COSINE_SIM_THRESHOLD_LOW}")
            print("New Node Created")
            return self._create_node(entity_name, entity_vector)


    def get_graph(self) -> Graph:
        return self._graph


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

        source_entity_vector:torch.Tensor = self._embedder.encode(source_entity_name, convert_to_tensor=True)
        target_entity_vector:torch.Tensor = self._embedder.encode(target_entity_name, convert_to_tensor=True)

        print("#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*")
        source_entity_uuid:uuid.UUID = self._find_or_create_node(source_entity_name, source_entity_vector)     
        print("#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*")
        target_entity_uuid:uuid.UUID = self._find_or_create_node(target_entity_name, target_entity_vector)
        print("#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*")

        self._create_edge(
            source_entity_uuid,
            target_entity_uuid,
            relation_type,
            exact_quote,
            chunk_id,
            section_id,
            filing_id
        )

