# E5-large Embedding API

An API built with FastAPI for generating multilingual text embeddings using the `intfloat/multilingual-e5-large` model.

The API takes a text string as input and returns a normalized, 1024-dimensional embedding vector.

## Prerequisites

- Python 3
- pip
- Internet connection for the initial model download

## Installation

Clone the repository and navigate to the project directory.

Create a virtual environment:

```bash
python3 -m venv .venv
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

## Running the API

From the project root, run:

```bash
uvicorn embedder.main:app --reload
```

The model is downloaded automatically on the first run and cached locally. Initial startup may therefore take a few minutes.

Once the server has started, the API is available at:

http://127.0.0.1:8000

## Testing the API

Open the interactive API documentation (Swagger UI):

http://127.0.0.1:8000/docs

1. Expand the `POST /embed` endpoint.
2. Click **Try it out**.
3. Enter a text string in the request body:

```json
{
  "text": "Jeg elsker katte."
}
```

4. Click **Execute**.

A successful request returns HTTP status code `200` and a JSON object containing a 1024-dimensional embedding vector.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check whether the API is running |
| POST | `/embed` | Generate a text embedding |
| GET | `/docs` | Interactive API documentation via Swagger UI |
| GET | `/openapi.json` | OpenAPI specification |

## Stopping the API

Press `Ctrl+C` in the terminal running the server.