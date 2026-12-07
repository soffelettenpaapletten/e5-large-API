import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

logger.info("Loading model...")
model = SentenceTransformer("intfloat/multilingual-e5-large")
logger.info("Model loaded successfully")


def generate_embedding(text: str) -> list[float]:
    prefixed_text = "query: " + text

    tokens = model.tokenizer(
        prefixed_text,
        truncation=False,
        add_special_tokens=True
    )["input_ids"]

    if len(tokens) > model.max_seq_length:
        raise ValueError(
            f"Input exceeds {model.max_seq_length} tokens"
        )

    return model.encode(
        prefixed_text,
        normalize_embeddings=True
    ).tolist()