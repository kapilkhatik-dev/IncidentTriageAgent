# IncidentTriageAgent

[![CI](https://github.com/kapilkhatik-dev/IncidentTriageAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/kapilkhatik-dev/IncidentTriageAgent/actions/workflows/ci.yml)

**Runbook-grounded incident triage for infrastructure alerts.**

IncidentTriageAgent accepts an alert or incident description, finds relevant runbooks, and returns a structured plan for an engineer to review. It is a Python/FastAPI project for studying retrieval quality and the trade-off between search relevance and latency.

## What it does

1. A LangGraph classification step identifies incident families and infrastructure signals from the alert.
2. The retriever searches section-level runbook chunks with dense embeddings and BM25. Reciprocal Rank Fusion (RRF) combines the ranked lists; classification can add a family-filtered dense search.
3. Results are grouped by runbook, then relevant sections are selected within a 12,000-character context budget. Each section receives a stable evidence ID.
4. The LLM returns a Pydantic-validated `TriagePlan` with per-step evidence IDs. Invalid citations are removed and uncited steps are flagged for human review. If no evidence is available, the agent abstains from suggesting resolution commands.

```text
Alert → classify → dense/BM25 retrieval → RRF → bounded sections → cited triage plan
```

The API returns retrieved runbook names, section evidence, classification output, and end-to-end request latency. It generates guidance for a human responder; it does not execute remediation commands. Citation validation checks IDs and coverage, not whether a cited passage truly supports the step.

## Current state

- **Implemented:** Markdown ingestion and stale-chunk cleanup in ChromaDB, BM25 and hybrid retrieval, evidence-aware LangGraph plan generation, protected FastAPI endpoints, an Alertmanager webhook with SQLite retry deduplication, an optional local Streamlit demo, and a retrieval evaluation CLI.
- **Included data:** 28 example runbooks and 24 labeled sample alerts. Escalation contacts and channels are fictional placeholders.
- **Verified:** 127 automated tests pass locally. GitHub Actions passes the tests, BM25 baseline gate, Python compilation, and backend Docker image build. The credential-free BM25 baseline has a reproducible report in `benchmarks/bm25-sample.json`.
- **Still to validate:** Provider-backed semantic and hybrid benchmarks, factual support for generated steps, an independent holdout set, and a live provider-backed deployment. Docker is unavailable in this development environment; the image build was verified in GitHub Actions.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/runbooks/` | 28 sample Markdown runbooks across compute, storage, network, data, inference, deployment, and API incidents |
| `data/team-directory.md` | Fictional escalation contacts referenced by the sample runbooks |
| `data/test-cases.yaml` | 24 sample labeled retrieval cases |
| `src/ingestion/` | Section-based chunking, stale-chunk cleanup, and index manifest |
| `src/retrieval/` | Dense search, BM25, runbook deduplication, and RRF |
| `src/agent/` | LangGraph classify → retrieve → generate flow, evidence selection, and output schema |
| `src/api/` | FastAPI service and Alertmanager webhook adapter |
| `src/evaluation/` | Retrieval evaluation and latency reporting |
| `benchmarks/` | Saved sample evaluation report |
| `tests/` | Unit and integration tests; CI also runs the BM25 baseline |
| `demo/` | Optional Streamlit demo |

The included team directory and escalation channels are **illustrative placeholders**. Replace them with verified local ownership data before using the runbooks in an organization.

## Setup

### Docker Compose

Install Docker, copy `.env.example` to `.env`, and configure an embedding provider and an LLM provider. The default example uses OpenAI for both.

```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
# Edit .env and set the provider credentials or local model settings.
docker compose up api
```

Compose runs the one-time ingestion service before the backend API. Open `http://localhost:8000/docs` for the endpoint schema. The image installs only the OpenAI provider extra by default; set Docker build argument `PROVIDER_EXTRAS` to values such as `--extra ollama` or `--extra openai --extra anthropic` for another provider combination. Run ingestion again after changing runbooks or the embedding model.

```bash
# Example for a fully local Ollama setup:
docker compose build --build-arg PROVIDER_EXTRAS="--extra ollama" ingest api
docker compose up api
```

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
| `POST /webhooks/alertmanager` | Triage up to five firing alerts; repeated deliveries return cached plans |
| `GET /runbooks` | Available sample runbook files and their tags |
| `GET /health` | Liveness and configured providers |
| `GET /ready` | Checks the index manifest, current corpus and embedding model, and stored chunk count |

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"query":"[CRITICAL] KubePodCrashLooping pod=api-server namespace=prod restartCount=8"}'
```

The `/triage` response includes `plan`, `retrieval`, `evidence`, `classification`, and `latency_ms`. `plan.step_citations` uses the IDs in `evidence`; `plan.needs_review` is true if any step lacks a valid citation. `X-Request-Id` and `X-Latency-Ms` are also returned as headers. `/health` counts files, while `/ready` checks the indexed chunks. `/triage` rejects alerts over 4,000 characters; requests time out after 60 seconds by default, with a 25-second provider timeout and at most one provider retry.

### Alertmanager integration

Configure an Alertmanager webhook receiver for `/webhooks/alertmanager`:

```yaml
receivers:
  - name: incident-triage
    webhook_configs:
      - url: https://triage.example.com/webhooks/alertmanager
        http_config:
          http_headers:
            X-API-Key:
              files: [/etc/alertmanager/secrets/triage-api-key]
```

The endpoint accepts Alertmanager's `alerts`, `labels`, `annotations`, `fingerprint`, and `startsAt` fields. It ignores resolved alerts, deduplicates repeated deliveries by fingerprint and start time, and stores completed plans for 24 hours in `INCIDENT_DB_PATH`. It returns the plan for each new or cached firing alert. Keep the SQLite volume private because it contains generated plans. The current endpoint accepts at most five alerts per notification; route alerts into small groups before using it. Alertmanager's `max_alerts` setting truncates excess alerts, so it is not a safe way to split large groups. See the [official webhook and HTTP header configuration](https://prometheus.io/docs/alerting/latest/configuration/).

For a deployment, set `PRODUCTION_MODE=true` and a strong `API_KEY` before starting the service. Send `X-API-Key` to `/triage`, `/runbooks`, and the webhook endpoint; configure the header in Alertmanager's webhook HTTP client. Use a reverse proxy or private network for TLS and network-level rate limits. The Compose file binds port 8000 to localhost for local use. Disable LangSmith tracing for sensitive alerts unless your tracing policy permits sending prompts to that service.

## Retrieval eval results

The baseline below was measured on 30 November 2026 with Python 3.13.17 on Windows, using the 24 included sample alerts and 28 included runbooks. It is a **BM25-only** keyword baseline with no embedding or LLM calls. The [full JSON report](benchmarks/bm25-sample.json) includes every case.

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | All expected @5 | p50 retrieval | p95 retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.833 | 1.000 | 1.000 | 0.910 | 0.833 | 4.2 ms | 5.6 ms |

These are single-run, retrieval-only measurements on sample cases written for this corpus. They are useful as a reproducible starting point, not as evidence of production accuracy or a hybrid-search improvement. Semantic and hybrid results have not been measured in this repository yet because they require a configured embedding provider and an indexed ChromaDB collection.

Reproduce the BM25 baseline without credentials:

```bash
python -m pip install -e ".[dev]"
python -m src.evaluation.eval --mode bm25 --output results/bm25.json
```

After configuring an embedding provider in `.env` and running ingestion, compare semantic and hybrid retrieval on the same cases:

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

- Retrieval evaluation measures which runbook was found. Citation validation checks IDs and step coverage, but does not grade the generated plan's factual accuracy or semantic support. The current evaluation does not report LLM token cost or full-request p95 latency.
- The sample runbooks and contacts are illustrative. An operational deployment needs organization-specific documents, access controls, and an independently labeled test set.
- `/ready` checks index consistency, but does not call a remote embedding or LLM provider. The webhook cache is a single-host SQLite store; a distributed deployment needs shared persistence and ingress-level throttling.

## License

MIT. See [LICENSE](LICENSE).
