from enum import Enum
from pydantic import BaseModel, Field
from typing import List



class RELATION_TYPE(str, Enum):
    P176 = "ProductMadeBy"
    P1056 = "CompanyMakes"


class Relation(BaseModel):
    exact_quote:str = Field(min_length=2)
    source_entity_name:str = Field(min_length=2)
    target_entity_name:str = Field(min_length=2) 
    relation_type:RELATION_TYPE = Field()
  

class Relations(BaseModel):
    reasoning:str = Field(min_length=2)
    extracted_relations: List[Relation] = Field()

