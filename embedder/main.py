"""FastAPI application, endpoints and error handling."""

import logging
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from embedder.model import generate_embedding, TokenLimitExceededError
from embedder.schemas import EmbeddingRequest, EmbeddingResponse

# Application setup
logger = logging.getLogger(__name__)

app = FastAPI()


# Request validation error handler to prevent exposing raw input in logs or responses
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
) -> JSONResponse:
    """Handle request validation errors without exposing raw input."""
    errors = [
        {
            "loc": error["loc"],
            "msg": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    logger.warning("Request validation failed")

    return JSONResponse(
        status_code=422,
        content={"detail": errors}
    )


# API health status and endpoints
@app.get("/")
def root() -> dict[str, str]:
    """Return the basic status of the API."""
    return {"message": "API is running"}


@app.get("/health/live")
def liveness() -> dict[str, str]:
    """Check whether the API is running and responsive."""
    return {"status": "alive"}


# Embedding endpoint
@app.post("/embed", response_model=EmbeddingResponse)
def embed(request: EmbeddingRequest) -> EmbeddingResponse: 
    """Generate a normalized 1024-dimensional embedding.

    Supports query and passage input types for multilingual
    semantic search.

    Raises:
        HTTPException: 422 if the input exceeds the model's token limit.
        HTTPException: 500 if embedding generation fails.
    """
    try:
        start = perf_counter()

        embedding = generate_embedding(
            request.text,
            request.input_type
        )

        duration_ms = (perf_counter() - start) * 1000

        response = EmbeddingResponse(embedding=embedding)

        logger.info(
            "Embedding generated successfully",
            extra={
                "duration_ms": round(duration_ms, 2),
                "input_type": request.input_type
            }
        )

        return response

    except TokenLimitExceededError as e:
        logger.warning("Token limit exceeded")
        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e

    except Exception as e:
        logger.error(
            "Embedding generation failed",
            extra={
                "error_type": type(e).__name__
            }
        )

        raise HTTPException(
            status_code=500,
            detail="Embedding generation failed"
        ) from e