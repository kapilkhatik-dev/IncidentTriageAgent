# IncidentTriageAgent

**Runbook-grounded incident triage for infrastructure alerts.**

IncidentTriageAgent accepts an alert or incident description, finds relevant runbooks, and returns a structured plan for an engineer to review. It is a Python/FastAPI project for studying retrieval quality and the trade-off between search relevance and latency.

## What it does

1. A LangGraph classification step identifies incident families and infrastructure signals from the alert.
2. The retriever searches section-level runbook chunks with dense embeddings and BM25. Reciprocal Rank Fusion (RRF) combines the ranked lists; classification can add a family-filtered dense search.
3. Results are grouped by runbook, then the top runbooks are supplied as context to the generation step.
4. The LLM returns a Pydantic-validated `TriagePlan` containing severity, likely cause, diagnostic and resolution steps, escalation criteria, confidence, and referenced runbooks.

```text
Alert → classify → dense/BM25 retrieval → RRF → runbook context → triage plan
```

The API also returns retrieved runbook names and rankings, classification output, and end-to-end request latency. It generates guidance for a human responder; it does not execute remediation commands.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/runbooks/` | 28 sample Markdown runbooks across compute, storage, network, data, inference, deployment, and API incidents |
| `data/team-directory.md` | Fictional escalation contacts referenced by the sample runbooks |
| `data/test-cases.yaml` | 24 sample labeled retrieval cases |
| `src/ingestion/` | Section-based chunking and idempotent ChromaDB indexing |
| `src/retrieval/` | Dense search, BM25, runbook deduplication, and RRF |
| `src/agent/` | LangGraph classify → retrieve → generate flow and output schema |
| `src/api/` | FastAPI service |
| `src/evaluation/` | Retrieval evaluation and latency reporting |
| `tests/` | Unit and integration tests |
| `demo/` | Optional Streamlit demo |

The included team directory and escalation channels are **illustrative placeholders**. Replace them with verified local ownership data before using the runbooks in an organization.

## Run the API

### Docker Compose

Install Docker, copy `.env.example` to `.env`, and configure an embedding provider and an LLM provider. The default example uses OpenAI for both.

```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
# Edit .env and set the provider credentials or local model settings.
docker compose up api
```

Compose runs the one-time ingestion service before the API. Open `http://localhost:8000/docs` for the endpoint schema.

### Local Python

Requires Python 3.10 or newer. Install the provider extras that match your `.env` settings; this example uses OpenAI.

```bash
python -m venv .venv
# Activate .venv for your shell.
python -m pip install -e ".[dev,openai]"
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
# Edit .env.
python -m src.ingestion.loader
uvicorn src.api.main:app --port 8000
```

For a local model, select Ollama in `.env` and install `.[dev,ollama]`. Anthropic generation needs a separate embedding provider such as OpenAI, Ollama, or Hugging Face. See `.env.example` for the supported settings.

## API

| Endpoint | Result |
| --- | --- |
| `POST /triage` | Structured plan, retrieval details, classification, and request latency |
| `GET /runbooks` | Available sample runbook files and their tags |
| `GET /health` | Service status and configured providers |

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"query":"[CRITICAL] KubePodCrashLooping pod=api-server namespace=prod restartCount=8"}'
```

The `/triage` response includes `plan`, `retrieval`, `classification`, and `latency_ms`. `X-Request-Id` and `X-Latency-Ms` are also returned as headers. The `/health` runbook count is based on files in the configured runbook directory.

## Measure retrieval quality

Run the same labeled cases through semantic and hybrid retrieval to compare relevance and retrieval latency:

```bash
python -m src.evaluation.eval --mode semantic --output results/semantic.json
python -m src.evaluation.eval --mode hybrid --output results/hybrid.json
```

The report includes primary-runbook Recall@k, MRR, all-expected-runbooks recall, per-case results, and mean/p50/p95 **retrieval-only** latency (p95 uses the nearest-rank method). These timings exclude classification and generation. The API's `latency_ms` measures the full triage request.

To evaluate your own labeled alerts against your indexed runbooks:

```bash
python -m src.evaluation.eval --cases data/my-test-cases.yaml --mode hybrid
```

The YAML must follow the structure of `data/test-cases.yaml`. Use the same corpus, embedding model, hardware, and test cases when comparing retrieval modes. The included cases are based on the sample runbooks, so use an independent holdout set before making generalization claims. Publish measured results from your own runs before claiming quality, latency, or cost improvements.

## Current limits

- Retrieval evaluation measures which runbook was found. It does not grade the generated plan's factual accuracy or whether each individual step is supported by its source.
- The sample runbooks and contacts are illustrative. An operational deployment needs organization-specific documents, access controls, and an independently labeled test set.
- `/health` reports configured providers and runbook file count; it is not an end-to-end dependency probe.

## License

MIT. See [LICENSE](LICENSE).
