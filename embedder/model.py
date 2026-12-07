"""Model initialization and multilingual embedding generation."""

import logging
from time import perf_counter
from typing import Literal

from sentence_transformers import SentenceTransformer

from embedder.config import MODEL_NAME

logger = logging.getLogger(__name__)

# Model initialization
try:
    logger.info("Loading embedding model")

    start = perf_counter()

    model = SentenceTransformer(
        MODEL_NAME
    )

    duration_ms = (perf_counter() - start) * 1000

    logger.info(
        "Embedding model loaded successfully",
        extra={
            "duration_ms": round(duration_ms, 2)
        }
    )

except Exception:
    logger.exception("Failed to load embedding model")
    raise


# Custom exception for token limit exceedance
class TokenLimitExceededError(ValueError):
    """Raised when input exceeds the model's token limit."""
    pass


# Embedding generation function
def generate_embedding(
    text: str,
    input_type: Literal["query", "passage"] = "query"
) -> list[float]:
    """Generate a normalized embedding using the E5 model.

    Apply the required input prefix and reject inputs
    exceeding the model's token limit to avoid silent truncation.
    """

    prefixed_text = f"{input_type}: {text}"

    tokens = model.tokenizer(
        prefixed_text,
        truncation=False,
        add_special_tokens=True
    )["input_ids"]

    if len(tokens) > model.max_seq_length:
        raise TokenLimitExceededError(
            f"Input exceeds {model.max_seq_length} tokens"
        )

    return model.encode(
        prefixed_text,
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()