"""Request and response schemas for the embedding API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from embedder.config import EMBEDDING_DIMENSION, MAX_INPUT_LENGTH


class EmbeddingRequest(BaseModel):
    """Input schema for embedding generation."""
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )
    
    text: str = Field(
        min_length=1,
        max_length=MAX_INPUT_LENGTH,
        description="Input text to be embedded"
    )

    input_type: Literal["query", "passage"] = "query"


class EmbeddingResponse(BaseModel):
    """Output schema containing a validated embedding vector."""
    embedding: list[FiniteFloat] = Field(
        min_length=EMBEDDING_DIMENSION,
        max_length=EMBEDDING_DIMENSION,
        description=f"{EMBEDDING_DIMENSION}-dimensional embedding vector"
    )