# Local RAG API

FastAPI + Chroma RAG service using public Hugging Face models locally. No model API key is required. The first run downloads model files and needs internet access.

## Requirements

- Python 3.12 (matches the Docker image; Python 3.15 may not have compatible Chroma/ONNX Runtime wheels)
- macOS/Linux, or Docker

## Create an environment and install

From the project directory:

```bash
python3.12 --version
python3.12 -m venv .venv312
./.venv312/bin/python -m pip install --upgrade pip
./.venv312/bin/python -m pip install -r requirements.txt
```

Use the environment's interpreter explicitly. This avoids accidentally running a system Python that does not have the dependencies installed.

## Run locally

Use a separate Chroma directory for the smoke test so its sample documents do not mix with other local data:

```bash
CHROMA_PATH=./chroma-smoke-data ./.venv312/bin/python -m uvicorn app:app --reload
```

Wait for the first-run model downloads and startup to finish, then open <http://127.0.0.1:8000/docs>.

The local default Chroma path is `./chroma-data`. Set `CHROMA_PATH` to choose another writable directory.

## Smoke test the API

In another terminal:

```bash
curl -sS -X POST http://127.0.0.1:8000/documents \
  -H 'content-type: application/json' \
  -d '{"text":"Canberra is the capital city of Australia."}'

curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is Australia'\''s capital?"}'
```

The `/ask` response includes `answer`, retrieved `sources`, and `metrics` (`latency_ms`, prompt/completion token counts, and retrieved chunk count). An unrelated question should return “I don't know based on the available documents.” without calling the generator.

Direct-answer mode skips retrieval:

```bash
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is two plus two?","mode":"direct"}'
```

## Run automated smoke tests and benchmark

Stop any manually started server first. This command launches an isolated Uvicorn process, uses a temporary Chroma directory, and shuts the process down when finished. It checks known-answer retrieval at `k=1` and `k=3`, direct mode, unrelated-query rejection, chunking, and blank-document validation; then it prints mean latency and prompt tokens.

```bash
./.venv312/bin/python smoke_test.py
```

The benchmark uses a small synthetic dataset; it is not a substitute for evaluating against your own documents and questions. Retrieval thresholds and useful `k` values depend on the corpus. `MAX_L2_DISTANCE` defaults to `1.2`; adjust it after checking the returned sources. `k` is configurable per request (1–10).

## Configure models and limits

Set environment variables before starting Uvicorn:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Local text-generation model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Chroma embedding model |
| `CHROMA_PATH` | `./chroma-data` | Persistent local vector database directory |
| `MAX_L2_DISTANCE` | `1.2` | Reject retrieved chunks farther than this Chroma L2 distance |
| `MAX_OUTPUT_TOKENS` | `96` | Maximum generated tokens |

## Run with Docker Compose

Docker uses Python 3.12 and persistent volumes for Chroma and downloaded models:

```bash
docker compose up --build
```

Open <http://127.0.0.1:8000/docs>. Stop the service with `Ctrl+C`; run `docker compose down` to stop and remove its container/network while keeping named volumes.
# ai-core
