from llama_cpp import  CreateChatCompletionResponse, Llama
from typing import Optional, Dict, Tuple, cast
import time
from datetime import timedelta
import json
from chromadb.api.types import Document, Metadata

from utilities.providers.rae_utils import RAEUtils
from utilities.builders.llm.prompts import LLM_SYSTEM_PROMPT, LLM_USER_PROMPT_TEMPLATE
from utilities.builders.llm.schemas import Relations
from utilities.builders.llm.graph import GraphManager


start:float = time.time()
print("################################################################")
print("RAE LLM Inferance Model".center(64))
print("################################################################")
print("")

REPO_ID:str = "unsloth/Qwen3.5-4B-GGUF"    #"TheBloke/Llama-2-7B-Chat-GGUF"
FILENAME:str = "Qwen3.5-4B-Q4_K_M.gguf"    #"llama-2-7b-chat.Q4_K_M.gguf"
N_CTX:int = 4096
N_GPU_LAYERS:int = -1
TEMPERATURE:float = 0.7
PRESENCE_PENALTY:float = 1.5
VERBOSE:bool = False

FLUSH_COUNT:int = 50


llm:Llama = Llama.from_pretrained(
    repo_id=REPO_ID,
    filename=FILENAME,
    n_ctx=N_CTX,
    n_gpu_layers=N_GPU_LAYERS,
    verbose=VERBOSE
)



print("----------------------------------------------------------------")
print("Model Preferances:")
print(f"    REPO ID: {REPO_ID}")
print(f"    FILENAME: {FILENAME}")
print(f"    N_CTX: {N_CTX}")
print(f"    N_GPU_LAYERS: {N_GPU_LAYERS}")
print(f"    TEMPERATURE: {TEMPERATURE}")
print(f"    PRESENCE_PENALTY: {PRESENCE_PENALTY}")
print(f"    VERBOSE: {VERBOSE}")
print("----------------------------------------------------------------")
print()

print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
rae_utils:RAEUtils = RAEUtils()
rae_utils.initialize()

graph_manager:GraphManager = GraphManager()

instance_idx, instance_count = rae_utils.provider_status()
instance_idx += 1


print()
print("Initialization Parameters:")
print(f"    Instance Index: {instance_idx}")
print(f"    Number of Instances: {instance_count}")
print(f"    Flush Batch Size: {FLUSH_COUNT}")

print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
print()


flush_idx:int = 1

while True:
    instance_idx, instance_count = rae_utils.provider_status()
    instance_idx += 1

    instance:Optional[Tuple[str, Metadata, Document]] = rae_utils.fetch_instance()

    if instance is None:
        break

    checkpoint:float = time.time()
    elapsed:timedelta = timedelta(seconds = checkpoint - start)
    print("----------------------------------------------------------------")
    print(f"{instance_idx}/{instance_count} - {flush_idx}/{FLUSH_COUNT}".center(64))
    print(f"Elapsed Time: {elapsed}".center(64))
    print()
  
    rag_id, meta, doc = instance
        
    if not isinstance(meta["split"], str):
        raise Exception("Invalid Metadata")

    instance_id:int = int(rag_id)

    data:Dict[str, str] = {
        "text": doc 
    }
    
    print("Fetched Chunk:")
    print(f"    Split: {meta["split"]}")
    print(f"    InstanceId: {instance_id}")
    print(f"    Text: {doc[:150]}...")
    print("-  --  --  --  --  --  --  --  --  --  --  --  --  --  --  --  -")
    print()


    raw_response:Optional[CreateChatCompletionResponse] = None
    try:
        print("Model Infering: ", end="")
        
        llm.reset()
        raw_response = cast(CreateChatCompletionResponse, llm.create_chat_completion(
            messages = [
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": LLM_USER_PROMPT_TEMPLATE.format(**data)}
            ],
            response_format = {
                "type": "json_object",
                "schema": Relations.model_json_schema()
            },
            temperature = TEMPERATURE,
            presence_penalty = PRESENCE_PENALTY
        ))

        message_content:Optional[str] = raw_response["choices"][0]["message"]["content"]
        if message_content is None:
            raise ValueError("Inference LLM returned empty content (message.content is None)")

        response_json = json.loads(message_content)
        response:Relations = Relations.model_validate(response_json)
        print("DONE")
        print()
        
        relation_count:int = len(response.extracted_relations)
        
        print(f"{relation_count} Relation(s) Found.")
        print()

        print(f"REASONING: {response.reasoning}")
        print()       


        for idx, relation in enumerate(response.extracted_relations):
            print("****************************************************************")
            print(f"Relation {idx+1}/{relation_count}:")
            print(f"    SourceEntityName: {relation.source_entity_name}")
            print(f"    TargetEntityName: {relation.target_entity_name}")
            print(f"    RelationType: {relation.relation_type}")
            print(f"    ExactQuote: {relation.exact_quote}")
            print()

            graph_manager.add_entity(
                source_entity_name=relation.source_entity_name,
                target_entity_name=relation.target_entity_name,
                relation_type=relation.relation_type,
                exact_quote=relation.exact_quote,
                instance_id=instance_id,
            )
            print("****************************************************************")
            print()
        
    except Exception as e: 
            print("MODEL COULD NOT SUCCEED!")
            print(e)
            print(raw_response)
            print("Skipping....")
            print()
    print("-  --  --  --  --  --  --  --  --  --  --  --  --  --  --  --  -")


    if flush_idx == FLUSH_COUNT:
        graph_manager.flush()
        flush_idx = 0

    flush_idx += 1

    graph_manager.reset()

graph_manager.flush()

print("----------------------------------------------------------------")

end:float = time.time()
elapsed:timedelta = timedelta(seconds=end-start)

print("################################################################")
print("RAE LLM Inferance Model COMPLETED".center(64))
print(f"Time Elapsed: {elapsed}".center(64))
print("################################################################")
  
