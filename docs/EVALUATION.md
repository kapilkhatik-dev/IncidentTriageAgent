# Evaluation protocol

## Retrieval results that can be claimed

Run `python -m scripts.run_retrieval_holdout --runs 3`. The script saves per-case results for BM25, dense, and hybrid retrieval, plus corpus/dataset hashes and environment details. Recall and MRR use the 84 positive synthetic cases. The 16 no-match cases measure the fraction that still receive a runbook suggestion. Timings measure retrieval only and exclude ingestion, classification, generation, and HTTP transport.

The synthetic set was authored with knowledge of this project's runbook topics. It is separate from the original 24 examples, but it is not a blind operational holdout. Do not use it to claim production accuracy. Avoid tuning retrieval parameters on this set and then reporting the same set as an unbiased test.

## Plan-quality pilot

With an accessible LLM provider configured, index the runbooks and run:

```bash
python -m scripts.run_plan_pilot --limit 10 --seed 42
```

The saved [OpenRouter pilot summary](../benchmarks/openrouter-plan-pilot/summary.json) and [per-case metrics](../benchmarks/openrouter-plan-pilot/case-metrics.json) document one 10-case run. The human step review remains pending; its unfilled template is generated locally in the ignored `results/` directory. A fresh run may differ because model routing, provider load, and generated output vary.

For OpenRouter, set `EMBEDDING_PROVIDER=chroma_onnx`, `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, and a fixed `OPENROUTER_MODEL` in the ignored `.env` file; install `.[dev,openrouter]`. The pilot writes `results/plan-pilot/plans.json`, `summary.json`, and `human-review.csv`. `results/` is Git-ignored because real alerts and retrieved runbooks may contain sensitive data. The summary records the configured model, full-graph p50/p95 latency, token counts, and provider-reported billed cost when every model call includes it. A separate token-based cost estimate is available when current input/output prices are supplied through `--input-price-per-million` and `--output-price-per-million`; it is left blank if model usage metadata is incomplete. Estimates may differ from OpenRouter billing because of routing, caching, and model-specific charges. Full-graph timing is not HTTP request timing.

Have two engineers independently fill `supported_yes_no_partial`, `actionable_yes_no`, and `reviewer_notes` in the CSV. A step is **supported** only if its cited text justifies the specific action or command. Mark **partial** when the cited text supports the general idea but not the specific claim. Resolve disagreements and report the number of reviewed steps, fully supported-step rate, actionable-step rate, and cases containing unsupported commands. Evaluate no-match alerts separately for abstention. Structural citation coverage and valid IDs alone are not evidence of factual support.

For a production-impact claim, use a separately sourced, redacted incident set with correct outcomes and a live deployment. Report the review period, request volume, configuration, failure rate, p50/p95 end-to-end latency, token usage, cost, and uncertainty. This repository currently has no such data.
