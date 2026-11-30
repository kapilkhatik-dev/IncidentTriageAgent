"""Reproduce BM25, dense, and hybrid retrieval on the synthetic stress set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from src.config.settings import Settings
from src.evaluation.eval import run_eval
from src.ingestion.loader import corpus_digest, index_status, ingest_runbooks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output-dir", default="benchmarks/synthetic-holdout")
    parser.add_argument("--chroma-dir", default="data/chroma_db/onnx_benchmark")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    dataset = root / "data" / "synthetic-holdout.yaml"
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        embedding_provider="chroma_onnx",
        llm_provider="ollama",  # No LLM calls are made by this retrieval-only script.
        chroma_persist_dir=str(root / args.chroma_dir),
        runbooks_dir=str(root / "data" / "runbooks"),
        langchain_tracing_v2=False,
    )
    ready, _, _ = index_status(settings)
    if not ready:
        print("Indexing runbooks with the local ONNX MiniLM model...")
        ingest_runbooks(settings)

    summary = {
        "dataset": dataset.relative_to(root).as_posix(),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "corpus_sha256": corpus_digest(settings.runbooks_dir),
        "embedding_model": settings.active_embedding_model,
        "runs_per_mode": args.runs,
        "environment": {
            "os": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "chromadb": version("chromadb"),
            "langchain-chroma": version("langchain-chroma"),
        },
        "modes": {},
        "scope": "Synthetic retrieval-only stress set; timings exclude indexing, classification, and generation.",
    }
    reports_by_mode = {}
    for mode in ("bm25", "semantic", "hybrid"):
        reports = []
        for run_number in range(1, args.runs + 1):
            report = run_eval(
                settings=settings if mode != "bm25" else None,
                test_cases_path=str(dataset),
                retrieval_mode=mode,
            )
            reports.append(report)
            if run_number == 1:
                (output / f"{mode}-run-1.json").write_text(
                    json.dumps(asdict(report), indent=2), encoding="utf-8"
                )
            print(f"{mode} run {run_number}: recall@3={report.recall_at_k[3]:.3f}, "
                  f"MRR={report.mrr:.3f}, p95={report.p95_latency_ms:.1f}ms")

        first = reports[0]
        reports_by_mode[mode] = first
        summary["modes"][mode] = {
            "positive_cases": first.positive_cases,
            "negative_cases": first.negative_cases,
            "recall_at_k": first.recall_at_k,
            "mrr": first.mrr,
            "false_match_rate": first.false_match_rate,
            "median_p50_latency_ms": round(statistics.median(r.p50_latency_ms for r in reports), 1),
            "median_p95_latency_ms": round(statistics.median(r.p95_latency_ms for r in reports), 1),
            "p95_latency_by_run_ms": [r.p95_latency_ms for r in reports],
        }

    baseline = reports_by_mode["bm25"]
    candidate = reports_by_mode["hybrid"]
    paired = [
        (int(new.primary_rank is not None and new.primary_rank <= 3)
         - int(old.primary_rank is not None and old.primary_rank <= 3))
        for old, new in zip(baseline.cases, candidate.cases, strict=True)
        if not old.is_no_match
    ]
    rng = random.Random(42)
    bootstrap = sorted(
        sum(rng.choice(paired) for _ in paired) / len(paired)
        for _ in range(10000)
    )
    summary["paired_bm25_vs_hybrid_recall_at_3"] = {
        "observed_delta": round(sum(paired) / len(paired), 4),
        "gained_cases": sum(value > 0 for value in paired),
        "lost_cases": sum(value < 0 for value in paired),
        "bootstrap_95_percent_interval": [
            round(bootstrap[249], 4), round(bootstrap[9749], 4)
        ],
        "bootstrap_seed": 42,
        "bootstrap_resamples": 10000,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved reports to {output}")


if __name__ == "__main__":
    main()
