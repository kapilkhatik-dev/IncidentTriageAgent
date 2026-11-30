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
- **Verified:** Automated tests and GitHub Actions cover the BM25 baseline, Python compilation, and backend Docker image build. A separate 100-case synthetic stress set has reproducible BM25, local dense, and hybrid retrieval results below. A 10-case OpenRouter pilot reports model-backed latency, token use, and billed cost.
- **Still to validate:** Factual support for generated steps, an independently sourced operational holdout set, HTTP request latency, and a deployed service. Docker is unavailable in this development environment; the image build was verified in GitHub Actions.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/runbooks/` | 28 sample Markdown runbooks across compute, storage, network, data, inference, deployment, and API incidents |
| `data/team-directory.md` | Fictional escalation contacts referenced by the sample runbooks |
| `data/test-cases.yaml` | 24 original sample labeled retrieval cases |
| `data/synthetic-holdout.yaml` | 100 separately authored synthetic cases, including 16 no-match alerts |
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

Compose runs the one-time ingestion service before the backend API. Open `http://localhost:8000/docs` for the endpoint schema. The image installs only the OpenAI provider extra by default; set Docker build argument `PROVIDER_EXTRAS` to values such as `--extra ollama`, `--extra openrouter`, or `--extra openai --extra anthropic` for another provider combination. Run ingestion again after changing runbooks or the embedding model.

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

For a local model, select Ollama in `.env` and install `.[dev,ollama]`. Anthropic and OpenRouter generation need a separate embedding provider such as OpenAI, Ollama, Hugging Face, or Chroma ONNX. See `.env.example` for the supported settings.

To use OpenRouter for classification and plan generation with local embeddings, install `.[dev,openrouter]` and set these values in the ignored `.env` file:

```dotenv
EMBEDDING_PROVIDER=chroma_onnx
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your-key-here
OPENROUTER_MODEL=google/gemini-2.5-flash
```

Then run `python -m src.ingestion.loader` and `python -m scripts.run_plan_pilot --limit 10`. OpenRouter model availability and pricing vary; check the [model page](https://openrouter.ai/google/gemini-2.5-flash) before supplying prices for a cost estimate. The pilot's human review fields must be completed before claiming factual support or actionability.

For credential-free local dense retrieval, set `EMBEDDING_PROVIDER=chroma_onnx`. Chroma downloads its ONNX all-MiniLM-L6-v2 model on first use; `chromadb` already includes the required local runtime. Re-run ingestion after changing embedding models. [Chroma's embedding documentation](https://cookbook.chromadb.dev/core/collections/) describes the default ONNX model.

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

These are single-run, retrieval-only measurements on sample cases written for this corpus. They are useful as a reproducible starting point, not as evidence of production accuracy or a hybrid-search improvement. The separate synthetic comparison below uses a local embedding model.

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

### Synthetic retrieval stress set

The public [100-case synthetic set](data/synthetic-holdout.yaml) contains three hand-authored alert phrasings for each of the 28 runbooks (84 positive cases), plus 16 unrelated no-match alerts. It was written separately from the original 24 cases, but its labels and topics come from this project's runbooks. It is **not** a sample of operational incidents or an independent production holdout. The [scenario source](scripts/build_synthetic_holdout.py), [runner](scripts/run_retrieval_holdout.py), [summary](benchmarks/synthetic-holdout/summary.json), and per-case JSON reports are included for review.

Measured on 30 November 2026 with Chroma's local ONNX all-MiniLM-L6-v2 model, Python 3.13.17, ChromaDB 1.5.8, and Windows 11. Each mode ran three times on the same 100 cases. Recall and MRR use the 84 positive cases; latency figures are medians of the three per-run retrieval-only values.

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | No-match false suggestion | p50 retrieval | p95 retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.702 | 0.893 | 0.952 | 0.803 | 16/16 | 0.7 ms | 1.5 ms |
| Dense | 0.798 | 0.917 | 0.952 | 0.860 | 16/16 | 26.8 ms | 28.0 ms |
| Hybrid | 0.833 | 0.929 | 0.976 | 0.888 | 16/16 | 28.1 ms | 30.0 ms |

Hybrid scored **3.6 percentage points higher** than BM25 at Recall@3 in this set, but the paired bootstrap 95% interval is **−3.6 to +11.9 points** (7 cases gained, 4 lost). That interval includes zero, so this is an observed difference on synthetic cases, not a conclusive general improvement. All modes returned at least one runbook for every no-match case; the ranking system needs a calibrated rejection rule before it can claim out-of-domain safety. These timings exclude indexing, classification, and plan generation.

Reproduce the set and benchmark without API credentials:

```bash
python -m pip install -e ".[dev]"
python -m scripts.build_synthetic_holdout
python -m scripts.run_retrieval_holdout --runs 3
```

The local ONNX model downloads once on first use. Results vary by hardware and package versions; compare against the saved dataset/corpus hashes and environment in the JSON summary.

### OpenRouter plan pilot

A seeded sample of 10 **positive synthetic alerts** ran through the full classification, retrieval, and plan-generation graph on 30 November 2026. The LLM was `google/gemini-2.5-flash` through OpenRouter, with Chroma's local ONNX MiniLM embeddings. The [summary](benchmarks/openrouter-plan-pilot/summary.json) records dataset/corpus hashes and the Windows 11/Python 3.13.17 environment; [per-case metrics](benchmarks/openrouter-plan-pilot/case-metrics.json) show the measurements behind the totals.

| Cases | p50 full graph | p95 full graph | Input / output tokens | OpenRouter billed cost |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 7.49 s | 8.57 s | 38,335 / 14,595 | $0.039244 total ($0.003924 per case) |

All 20 model calls returned usage and billed-cost metadata. All 10 plans had structurally valid step citations and no `needs_review` flag, but the 115 generated diagnostic and resolution steps have **not** been independently reviewed for factual support or actionability. The saved cost is the provider-reported charge for this one run, not a future price guarantee. Timing covers the LangGraph invocation and excludes HTTP transport and ingestion. This small synthetic pilot cannot establish production latency, accuracy, or cost. Reproduce it with `python -m scripts.run_plan_pilot --limit 10 --seed 42` after the OpenRouter setup above; output stays in ignored `results/`. See the [evaluation protocol](docs/EVALUATION.md) for human review criteria.

## Current limits

- Retrieval evaluation measures which runbook was found. Citation validation checks IDs and step coverage, but does not grade the generated plan's factual accuracy or semantic support. The OpenRouter pilot reports a small sample of token cost and full-graph latency; it does not measure full HTTP request latency.
- The sample runbooks and contacts are illustrative. An operational deployment needs organization-specific documents, access controls, and an independently labeled test set.
- `/ready` checks index consistency, but does not call a remote embedding or LLM provider. The webhook cache is a single-host SQLite store; a distributed deployment needs shared persistence and ingress-level throttling.

## License

MIT. See [LICENSE](LICENSE).
