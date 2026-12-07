from fastapi import FastAPI, HTTPException
from embedder.model import generate_embedding
from embedder.schemas import EmbeddingRequest, EmbeddingResponse
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI()

@app.get("/")
def root():
    return {"message": "API is running"}

@app.post("/embed", response_model=EmbeddingResponse)
def embed(request: EmbeddingRequest):
    try:
        embedding = generate_embedding(request.text)
        return {"embedding": embedding}

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e

    except Exception as e:
        logger.exception("Embedding generation failed")
        raise HTTPException(
            status_code=500,
            detail="Embedding generation failed"
        ) from e