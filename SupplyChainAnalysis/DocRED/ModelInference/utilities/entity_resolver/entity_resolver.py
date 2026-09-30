from llama_cpp import CreateChatCompletionResponse, Llama
from sentence_transformers import SentenceTransformer
import torch
import uuid
import json

from pydantic import BaseModel, Field
from dataclasses import dataclass, field
from typing import cast, Optional, Tuple, List

from .prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_PROMPT_TEMPLATE
 


RESOLVER_EMBEDDING_MODEL:str = "dell-research-harvard/lt-wikidata-comp-en"
RESOLVER_COSINE_SIM_THRESHOLD_HIGH:float = 0.90
RESOLVER_COSINE_SIM_THRESHOLD_LOW:float = 0.55

REVOLVER_JUDGE_REPO_ID:str = "unsloth/Qwen3.5-2B-GGUF"
RESOLVER_JUDGE_FILENAME:str = "Qwen3.5-2B-Q4_K_M.gguf" 
RESOLVER_JUDGE_N_CTX:int = 1024
RESOLVER_JUDGE_N_GPU_LAYERS:int = 0
RESOLVER_JUDGE_OFFLOAD_KQV:bool = False
RESOLVER_JUDGE_OP_OFFLOAD:bool = False
RESOLVER_JUDGE_USE_MMAP:bool = True 
RESOLVER_JUDGE_TEMPERATURE:float = 0.7
RESOLVER_JUDGE_PRESENCE_PENALTY:float = 1.5
RESOLVER_JUDGE_VERBOSE:bool = False 


class JudgeResult(BaseModel):
    reasoning: str = Field(min_length=2)
    is_same: bool = Field()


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


    def reset(self) -> None:
        self.uuids.clear()
        self.names.clear()
        self.matrix = torch.empty((0, 768))


class EntityResolver:
    _alias_vector_manager:AliasVectorManager

    _embedder:SentenceTransformer
    _llama:Llama


    def __init__(self) -> None:
        self._alias_vector_manager = AliasVectorManager()
        
        self._embedder = SentenceTransformer(RESOLVER_EMBEDDING_MODEL, device="cpu")

        self._llama = Llama.from_pretrained(
            repo_id=REVOLVER_JUDGE_REPO_ID,
            filename=RESOLVER_JUDGE_FILENAME,
            n_ctx=RESOLVER_JUDGE_N_CTX,
            n_gpu_layers=RESOLVER_JUDGE_N_GPU_LAYERS,
            offload_kqv=RESOLVER_JUDGE_OFFLOAD_KQV,
            op_offload=RESOLVER_JUDGE_OP_OFFLOAD,
            use_mmap=RESOLVER_JUDGE_USE_MMAP,
            verbose=RESOLVER_JUDGE_VERBOSE
        )

    
    def _llm_as_judge(
        self,
        entity_name:str,
        most_sim_name:str
    ) -> bool:
        raw_response:Optional[CreateChatCompletionResponse] = None

        try:
            self._llama.reset()

            raw_response = cast(CreateChatCompletionResponse, self._llama.create_chat_completion(
                messages = [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": JUDGE_USER_PROMPT_TEMPLATE.format(entity_name=entity_name, most_sim_name=most_sim_name)}
                ],
                response_format={
                    "type": "json_object",
                    "schema": JudgeResult.model_json_schema()
                },
                temperature=RESOLVER_JUDGE_TEMPERATURE,
                presence_penalty=RESOLVER_JUDGE_PRESENCE_PENALTY
            ))
            
            message_content:Optional[str] = raw_response["choices"][0]["message"]["content"]
            if message_content is None:
                raise ValueError("Judge LLM returned empty content (message.content is None).")

            response_json = json.loads(message_content)
            response:JudgeResult = JudgeResult.model_validate(response_json) 
            
            print(f"Judge Reasoning: {response.reasoning}")
            print(f"Judge Decision: {response.is_same}")

            return response.is_same

        except Exception as e:
            print(e)
            print(raw_response)
            return False
        

    def add_alias(
        self,
        entity_uuid:uuid.UUID,
        entity_name:str,
        entity_vector:torch.Tensor
    ) -> None:
        self._alias_vector_manager.add_alias(
            entity_uuid,
            entity_name,
            entity_vector
        )


    def resolve_entity(
        self,
        entity_name:str
    ) -> Tuple[torch.Tensor, Optional[Tuple[uuid.UUID, str]]]:
        entity_vector:torch.Tensor = self._embedder.encode(
            entity_name,
            convert_to_tensor=True
        )

        ret:Optional[Tuple[float, uuid.UUID, str]] = self._alias_vector_manager.search_similar(entity_vector)
        

        if ret is None:
            return entity_vector, None

        score, most_sim_uuid, most_sim_name = ret 
        
        print(f"Score: {score}, MostSimName: {most_sim_name}")

        if score > RESOLVER_COSINE_SIM_THRESHOLD_HIGH:
            print(f"> ThresholdHigh ({RESOLVER_COSINE_SIM_THRESHOLD_HIGH})")
            return entity_vector, (most_sim_uuid, most_sim_name)

        elif score > RESOLVER_COSINE_SIM_THRESHOLD_LOW:
            print(f"< ThresholdHigh ({RESOLVER_COSINE_SIM_THRESHOLD_HIGH}), >ThresholdLow ({RESOLVER_COSINE_SIM_THRESHOLD_LOW})")
            if self._llm_as_judge(entity_name, most_sim_name):
                return entity_vector, (most_sim_uuid, most_sim_name)

            return entity_vector, None

        else:
            print(f"< ThresholdLow ({RESOLVER_COSINE_SIM_THRESHOLD_LOW})")
            return entity_vector, None
        

    def reset(self) -> None: 
        self._alias_vector_manager.reset()


