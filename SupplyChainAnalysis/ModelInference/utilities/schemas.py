from typing import List
from pydantic import BaseModel, Field
from enum import Enum


class RELATION_TYPE(str, Enum):
    SUPPLIER = "SUPPLIER"
    CUSTOMER = "CUSTOMER"


class Relation(BaseModel):
    exact_quote:str = Field(min_length=2)  
    target_entity_name:str = Field(min_length=2) 
    relation_type:RELATION_TYPE = Field()
  

class Relations(BaseModel):
    reasoning:str = Field(min_length=2)
    extracted_relations: List[Relation] = Field()



class JudgeResult(BaseModel):
    reasoning: str = Field(min_length=2)
    is_same: bool = Field()

