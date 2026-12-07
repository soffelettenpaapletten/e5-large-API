import math

from pydantic import ValidationError
import pytest

from fastapi.testclient import TestClient

from embedder.main import app
from embedder.schemas import EmbeddingResponse

client = TestClient(app)


def test_embed_valid_input():
    response = client.post(
        "/embed",
        json={
            "text": "Hvordan fungerer min pensionsopsparing?",
            "input_type": "query"
        }
    )

    assert response.status_code == 200

    embedding = response.json()["embedding"]

    assert len(embedding) == 1024
    assert all(math.isfinite(value) for value in embedding)
    assert math.sqrt(sum(value**2 for value in embedding)) == pytest.approx(
        1.0, abs=1e-5
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   "},
        {},
        {"text": 123},
        {"text": None},
        {"text": "Valid text", "input_type": "invalid"},
        {"text": "Valid text", "unknown_field": True},
        {"text": "a" * 10_001},
    ]
)


def test_embed_invalid_input(payload: dict):
    response = client.post("/embed", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()


def test_embed_token_limit_exceeded():
    response = client.post(
        "/embed",
        json={
            "text": "hello " * 600,
            "input_type": "query"
        }
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Input exceeds token limit"


def test_embed_passage():
    response = client.post(
        "/embed",
        json={
            "text": "Pensionsopsparing sikrer din økonomiske fremtid.",
            "input_type": "passage"
        }
    )

    assert response.status_code == 200
    assert len(response.json()["embedding"]) == 1024


def test_embed_default_input_type():
    text = "Hvordan fungerer pension?"

    default_response = client.post(
        "/embed",
        json={"text": text}
    )

    query_response = client.post(
        "/embed",
        json={"text": text, "input_type": "query"}
    )

    assert default_response.status_code == 200
    assert query_response.status_code == 200

    assert default_response.json()["embedding"] == pytest.approx(
        query_response.json()["embedding"], abs=1e-5
    )


def test_liveness():
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "API is running"}


def test_embed_internal_error(monkeypatch, caplog):
    def failing_embedding(*args, **kwargs):
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(
        "embedder.main.generate_embedding",
        failing_embedding
    )

    response = client.post(
        "/embed",
        json={"text": "Valid text"}
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Embedding generation failed"
    }

    assert any(
        record.levelname == "ERROR"
        and record.message == "Embedding generation failed"
        for record in caplog.records
    )


def test_validation_error_does_not_expose_input(caplog):
    sensitive_text = "Confidential user input"

    response = client.post(
        "/embed",
        json={
            "text": sensitive_text,
            "input_type": "invalid"
        }
    )

    assert response.status_code == 422
    assert sensitive_text not in response.text
    assert sensitive_text not in caplog.text


@pytest.mark.parametrize("dimension", [0, 1023, 1025])
def test_embedding_invalid_dimension(dimension: int):
    with pytest.raises(ValidationError):
        EmbeddingResponse(embedding=[0.0] * dimension)


@pytest.mark.parametrize("value", [
    float("inf"),
    float("-inf"),
    float("nan")
])
def test_embedding_non_finite_value(value: float):
    embedding = [0.0] * 1024
    embedding[0] = value

    with pytest.raises(ValidationError):
        EmbeddingResponse(embedding=embedding)