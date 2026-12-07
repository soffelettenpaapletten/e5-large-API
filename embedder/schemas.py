from pydantic import BaseModel, ConfigDict, Field

class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    
    text: str = Field(min_length=1)



class EmbeddingResponse(BaseModel):
    embedding: list[float] = Field(
        min_length=1024,
        max_length=1024
    )