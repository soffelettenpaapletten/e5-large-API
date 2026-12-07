# E5-large Embedding API
[![CI](https://github.com/soffelettenpaapletten/e5-large-API/actions/workflows/ci.yml/badge.svg)](https://github.com/soffelettenpaapletten/e5-large-API/actions/workflows/ci.yml)

An API built with FastAPI for generating multilingual text embeddings using the `intfloat/multilingual-e5-large` model.

The API takes a text string as input and returns a normalized, 1024-dimensional embedding vector.

## Prerequisites

- Python 3.12 (tested with Python 3.12.10)
- pip
- Internet connection for the initial model download

## Installation

Clone the repository and navigate to the project directory:
```bash
git clone https://github.com/soffelettenpaapletten/e5-large-API.git
cd e5-large-API
```


Create a virtual environment:

```bash
python3.12 -m venv .venv
```

Activate the virtual environment:

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Continuous Integration

GitHub Actions automatically runs the test suite on
pushes and pull requests targeting the main branch.
The tests run in a Linux environment using Python 3.12.

## Running the API

From the project root, run:

```bash
uvicorn embedder.main:app --log-config logging.json
```

The model is downloaded automatically on the first run and cached locally. Initial startup may therefore take a few minutes.

Once the server has started, the API is available at:

http://127.0.0.1:8000

## Testing the API

Open the interactive API documentation (Swagger UI):

http://127.0.0.1:8000/docs

1. Expand the `POST /embed` endpoint.
2. Click **Try it out**.
3. Enter a text string in the request body.

For search queries, use the `query` input type:

```json
{
  "text": "Hvordan fungerer min pensionsopsparing?",
  "input_type": "query"
}
```

For documents or passages to be retrieved through semantic search,
use the `passage` input type:

```json
{
  "text": "Pensionsopsparing sikrer din økonomiske fremtid.",
  "input_type": "passage"
}
```

If `input_type` is omitted, the API defaults to `query`.

4. Click **Execute**.

A successful request returns HTTP status code `200` and a JSON object containing a 1024-dimensional embedding vector.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check whether the API is running |
| GET | `/health/live` | Liveness check |
| POST | `/embed` | Generate a text embedding |
| GET | `/docs` | Interactive API documentation via Swagger UI |
| GET | `/openapi.json` | OpenAPI specification |


## Input Validation

The API validates incoming requests using Pydantic.

- Text must be non-empty after whitespace stripping.
- Maximum input length: 10,000 characters.
- Maximum sequence length: 512 tokens, including the
  model prefix and special tokens.
- Unknown request fields are rejected.
- Input type must be `query` or `passage`.

The default input type is `query`. The appropriate E5
prefix is applied automatically.

Inputs exceeding the token limit are rejected rather
than silently truncated.

## Output Validation

The embedding response is validated using Pydantic.

- Exactly 1024 dimensions.
- All values must be finite (`FiniteFloat`).
- Infinity, negative infinity and NaN are rejected.

Embeddings are L2-normalized by the model.
Normalization is verified through automated tests.

## Error Handling

| Status code | Description |
|---|---|
| 200 | Successful request |
| 422 | Invalid input or token limit exceeded |
| 500 | Internal embedding generation failure |

Internal exception details are not exposed to clients.

## Logging

The API uses structured JSON logging to standard output.

Logged events include:

- Model initialization and loading duration in milliseconds.
- Successful embedding generation and duration in milliseconds.
- Input validation failures.
- Token limit violations.
- Internal embedding generation errors.
- HTTP access logs.

Application logs do not explicitly include input text
or embedding vectors.

## Automated Tests

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the test suite from the project root:

```bash
python -m pytest -v
```

The tests cover:

- Successful embedding generation.
- Embedding dimensions, finite values and normalization.
- Input validation.
- Model token limits.
- Query and passage input types.
- Default input type.
- Root and liveness endpoints.
- Internal error handling and error logging.
- Rejection of incorrectly sized embedding vectors.
- Rejection of non-finite embedding values.

Integration tests use the actual embedding model.
Mocking is used to simulate an internal failure.

The API server does not need to be running during testing.


## Stopping the API

Press `Ctrl+C` in the terminal running the server.