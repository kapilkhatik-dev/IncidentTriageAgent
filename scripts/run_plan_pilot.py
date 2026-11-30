"""Generate reviewable plans and full-graph latency/token measurements.

Outputs go to the ignored results/ directory because real alert text and
runbook content may be sensitive. A human must review factual support.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from src.agent.triage_agent import build_graph, run_triage_full
from src.config.settings import get_settings
from src.evaluation.eval import load_test_cases
from src.ingestion.loader import corpus_digest, index_status


class UsageCollector(BaseCallbackHandler):
    """Collect normalized token counts from LangChain model messages."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.model_calls = 0
        self.calls_with_usage = 0
        self.billed_cost_usd = 0.0
        self.calls_with_billed_cost = 0

    def on_llm_end(self, response, **kwargs) -> None:
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                if message is None:
                    continue
                self.model_calls += 1
                usage = getattr(message, "usage_metadata", None) or {}
                if usage:
                    self.input_tokens += int(usage.get("input_tokens", 0))
                    self.output_tokens += int(usage.get("output_tokens", 0))
                    self.calls_with_usage += 1
                response_metadata = getattr(message, "response_metadata", None) or {}
                billed_cost = (response_metadata.get("token_usage") or {}).get("cost")
                if billed_cost is not None:
                    self.billed_cost_usd += float(billed_cost)
                    self.calls_with_billed_cost += 1


def pilot_summary(
    rows: list[dict], input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> dict:
    latencies = sorted(row["latency_ms"] for row in rows)
    summary = {
        "cases": len(rows),
        "p50_full_graph_ms": round(statistics.median(latencies), 1),
        "p95_full_graph_ms": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 1),
        "total_input_tokens": sum(row["usage"]["input_tokens"] for row in rows),
        "total_output_tokens": sum(row["usage"]["output_tokens"] for row in rows),
        "generated_steps": sum(
            len(row["plan"].get("diagnostic_steps", []))
            + len(row["plan"].get("resolution_steps", []))
            for row in rows
        ),
        "plans_needing_review": sum(row["plan"]["needs_review"] for row in rows),
        "token_usage_complete": all(
            row["usage"]["model_calls"] >= 2
            and row["usage"]["model_calls_with_usage"] == row["usage"]["model_calls"]
            for row in rows
        ),
        "billed_cost_usd": (
            round(sum(row["usage"]["billed_cost_usd"] for row in rows), 6)
            if all(
                row["usage"]["model_calls"] >= 2
                and row["usage"]["model_calls_with_billed_cost"] == row["usage"]["model_calls"]
                for row in rows
            ) else None
        ),
        "scope": "Synthetic cases; full LangGraph invocation, excluding HTTP transport. Factual support requires human review.",
    }
    if input_price_per_million is not None and output_price_per_million is not None:
        summary["pricing_usd_per_million_tokens"] = {
            "input": input_price_per_million, "output": output_price_per_million,
        }
        summary["estimated_cost_usd"] = (
            round((summary["total_input_tokens"] * input_price_per_million
                   + summary["total_output_tokens"] * output_price_per_million) / 1_000_000, 4)
            if summary["token_usage_complete"] else None
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="data/synthetic-holdout.yaml")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/plan-pilot")
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if (args.input_price_per_million is None) != (args.output_price_per_million is None):
        parser.error("Provide both input and output token prices, or neither")

    settings = get_settings()
    ready, reason, _ = index_status(settings)
    if not ready:
        parser.error(f"Index not ready: {reason}; run python -m src.ingestion.loader")
    cases = [case for case in load_test_cases(args.cases) if case["primary_runbook"] is not None]
    selected = random.Random(args.seed).sample(cases, min(args.limit, len(cases)))
    if not selected:
        parser.error("No positive cases found")
    graph = build_graph(settings)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    review_rows = []
    for case in selected:
        usage = UsageCollector()
        started = time.perf_counter()
        state = run_triage_full(
            case["alert_description"], graph=graph,
            run_config={"callbacks": [usage], "tags": ["plan-pilot"]},
        )
        plan = state["triage_plan"]
        evidence = state.get("evidence", [])
        by_id = {item.id: item for item in evidence}
        rows.append({
            "case_id": case["id"],
            "primary_runbook": case["primary_runbook"],
            "alert": case["alert_description"],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "model_calls": usage.model_calls,
                "model_calls_with_usage": usage.calls_with_usage,
                "billed_cost_usd": round(usage.billed_cost_usd, 8),
                "model_calls_with_billed_cost": usage.calls_with_billed_cost,
            },
            "retrieved_runbooks": [match.runbook for match in state["runbook_matches"]],
            "evidence": [item.model_dump() for item in evidence],
            "plan": plan.model_dump(mode="json"),
        })
        citations = {(c.step_type, c.step_index): c.evidence_ids for c in plan.step_citations}
        for step_type, steps in (("diagnostic", plan.diagnostic_steps), ("resolution", plan.resolution_steps)):
            for index, step in enumerate(steps):
                ids = citations.get((step_type, index), [])
                review_rows.append({
                    "case_id": case["id"], "step_type": step_type, "step_index": index,
                    "step": step, "evidence_ids": "; ".join(ids),
                    "cited_text": "\n---\n".join(by_id[item].text for item in ids if item in by_id),
                    "supported_yes_no_partial": "", "actionable_yes_no": "", "reviewer_notes": "",
                })
        print(f"{case['id']}: {rows[-1]['latency_ms']:.0f}ms, review={plan.needs_review}")

    (output / "plans.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = pilot_summary(rows, args.input_price_per_million, args.output_price_per_million)
    summary.update({
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(args.cases).as_posix()),
        "dataset_sha256": hashlib.sha256(Path(args.cases).read_bytes()).hexdigest(),
        "corpus_sha256": corpus_digest(settings.runbooks_dir),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.active_llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.active_embedding_model,
        "sample_seed": args.seed,
        "environment": {
            "os": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "chromadb": version("chromadb"),
            "langchain-openai": version("langchain-openai") if settings.llm_provider == "openrouter" else None,
        },
    })
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "case-metrics.json").write_text(json.dumps([
        {
            "case_id": row["case_id"],
            "primary_runbook": row["primary_runbook"],
            "retrieved_runbooks": row["retrieved_runbooks"],
            "latency_ms": row["latency_ms"],
            "usage": row["usage"],
            "plan_needs_review_flag": row["plan"]["needs_review"],
        }
        for row in rows
    ], indent=2), encoding="utf-8")
    with (output / "human-review.csv").open("w", encoding="utf-8", newline="") as review_file:
        writer = csv.DictWriter(review_file, fieldnames=list(review_rows[0]) if review_rows else [
            "case_id", "step_type", "step_index", "step", "evidence_ids", "cited_text",
            "supported_yes_no_partial", "actionable_yes_no", "reviewer_notes",
        ])
        writer.writeheader()
        writer.writerows(review_rows)
    print(f"Saved pilot and human-review template to {output}")


if __name__ == "__main__":
    main()
