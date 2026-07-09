from llama_cpp import  CreateChatCompletionResponse, Llama
from typing import Optional, Dict, Tuple, Any, cast
import time
from datetime import timedelta
import json

from utilities.norag_utils import NORAG
from utilities.prompts import NORAG_SYSTEM_PROMPT, NORAG_USER_PROMPT_TEMPLATE
from utilities.schemas import Relations
from utilities.graph import GraphManager, Graph


start:float = time.time()
print("################################################################")
print("NO RAG Inferance Model".center(64))
print("################################################################")
print("")

REPO_ID:str = "unsloth/Qwen3.5-4B-GGUF"
FILENAME:str = "Qwen3.5-4B-Q4_K_M.gguf"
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
norag_utils:NORAG = NORAG()
possible_recovery:Optional[Graph] = norag_utils.initialize()

if possible_recovery is None:
    print("Model Starting with Fresh Setup")

else:
    print("Model Starting from a Recovery")

graph_manager:GraphManager = GraphManager(possible_recovery)

chunk_idx, chunk_count, section_count, filing_count = norag_utils.input_db_status()

print()
print("Initialization Parameters:")
print(f"    Chunk Index: {chunk_idx}")
print(f"    Number of Chunks: {chunk_count}")
print(f"    Number of Sections: {section_count}")
print(f"    Number of Filings: {filing_count}")
print(f"    Flush Batch Size: {FLUSH_COUNT}")

print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
print()


flush_idx:int = 1

while True:
    chunk_idx, chunk_count, section_count, filing_count = norag_utils.input_db_status()

    fetched_documents:Optional[Tuple[Any, Any, Any]] = norag_utils.fetch_chunk()

    if fetched_documents is None:
        break

    print("----------------------------------------------------------------")
    print(f"{chunk_idx}/{chunk_count} - {flush_idx}/{FLUSH_COUNT} - {section_count} - {filing_count}".center(64))
    print()

    chunk, section, filing = fetched_documents

    data:Dict[str, str|int] = {
        "company": filing[3],
        "form_type": filing[5],
        "item_key": section[2],
        "section_id":section[0],
        "chunk_id": chunk[0],
        "text": chunk[3]
    }
    
    print("Fetched Chunk:")
    print(f"    Company: {filing[3]}")
    print(f"    FormType: {filing[5]}")
    print(f"    ItemKey: {section[2]}")
    print(f"    FilingID: {filing[0]}")
    print(f"    SectionID: {section[0]}")
    print(f"    ChunkID: {chunk[0]}")
    print(f"    Text: {chunk[3][:150]}...")
    print("-  --  --  --  --  --  --  --  --  --  --  --  --  --  --  --  -")
    print()

    raw_response:Optional[CreateChatCompletionResponse] = None
    try:
        print("Model Infering: ", end="")
        
        raw_response = cast(CreateChatCompletionResponse, llm.create_chat_completion(
            messages = [
                {"role": "system", "content": NORAG_SYSTEM_PROMPT},
                {"role": "user", "content": NORAG_USER_PROMPT_TEMPLATE.format(company=data["company"], text=data["text"])}
            ],
            response_format={
                "type": "json_object",
                "schema": Relations.model_json_schema(),
            },
            temperature=TEMPERATURE,
            presence_penalty=PRESENCE_PENALTY
        ))

        message_content:Optional[str] = raw_response["choices"][0]["message"]["content"]
        if message_content is None:
            raise ValueError("Inference LLM returned empty content (message.content is None).")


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
            print(f"    SourceEntityName: {filing[3]}")
            print(f"    TargetEntityName: {relation.target_entity_name}")
            print(f"    RelationType: {relation.relation_type}")
            print(f"    ExactQuote: {relation.exact_quote}")
            print()

            graph_manager.add_entity(
                source_entity_name=filing[3],
                target_entity_name=relation.target_entity_name,
                relation_type=relation.relation_type,
                exact_quote=relation.exact_quote,
                chunk_id=chunk[0],
                section_id=section[0],
                filing_id=filing[0]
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
        norag_utils.flush_graph(graph_manager.get_graph())
        flush_idx = 0

    flush_idx += 1


norag_utils.flush_graph(graph_manager.get_graph())
norag_utils.remove_lock()

print("----------------------------------------------------------------")


end:float = time.time()
elapsed:timedelta = timedelta(seconds=end-start)

print("################################################################")
print("NO RAG Inferance Model COMPLETED".center(64))
print(f"Time Elapsed: {elapsed}".center(64))
print("################################################################")

