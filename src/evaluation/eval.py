# Copyright (c) 2026 Nick Persing
# Licensed under the MIT License. See LICENSE for details.

"""
Retrieval quality evaluation harness.

Measures how well the retriever surfaces the correct runbooks for a labeled
set of incident descriptions. These metrics — Recall@k and MRR — are the
standard way to evaluate RAG retrieval quality and are what a production
team would track on every change to the embedding model or chunking strategy.

Metrics:
    Recall@k  — fraction of test cases where the primary expected runbook
                appears anywhere in the top-k results. The most intuitive
                measure: "did we find the right runbook?"

    MRR       — Mean Reciprocal Rank. For each case, take 1/rank of the
                first correct result, then average across all cases.
                Penalizes cases where the right answer is buried at rank 5
                vs. rank 1. A perfect retriever has MRR=1.0.

Both metrics are computed against primary_runbook only (the single most
relevant runbook per test case), which gives a clean signal. The
expected_runbooks list is used for a supplementary multi-runbook recall
metric that measures whether ALL expected runbooks were retrieved.

Usage:
    # From the project root:
    python -m src.evaluation.eval

    # Local keyword baseline (no embedding provider needed):
    python -m src.evaluation.eval --mode bm25

    # With custom k values:
    python -m src.evaluation.eval --k 1 3 5

    # Save results to JSON:
    python -m src.evaluation.eval --output results/eval_$(date +%Y%m%d).json
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from src.config.settings import Settings, get_settings
from src.config.tracing import build_run_config
from src.retrieval.bm25_index import BM25Index
from src.retrieval.retriever import FETCH_K, RunbookRetriever

logger = logging.getLogger(__name__)

DEFAULT_K_VALUES = [1, 3, 5]
TEST_CASES_PATH = "data/test-cases.yaml"


@dataclass(frozen=True)
class _BM25EvalSettings:
    """Only the runbook path and report labels are needed for keyword search."""

    runbooks_dir: str
    embedding_provider: str = "none"
    active_embedding_model: str = "BM25"


# ── Result data structures ───────────────────────────────────────────────────


@dataclass
class CaseResult:
    """Result for a single test case."""

    id: str
    query_preview: str          # first 80 chars of the alert
    primary_runbook: str | None  # None means no runbook should match
    expected_runbooks: list[str]
    retrieved_runbooks: list[str]  # ordered, best first
    primary_rank: int | None    # rank of primary_runbook in results (1-indexed), None if not found
    all_expected_found: bool    # were ALL expected_runbooks retrieved?
    latency_ms: float
    difficulty: str
    category: str
    is_no_match: bool = False


@dataclass
class EvalReport:
    """Aggregated evaluation results across all test cases."""

    timestamp: str
    embedding_provider: str
    embedding_model: str
    retrieval_mode: str
    fetch_k: int
    return_k: int
    total_cases: int
    positive_cases: int
    negative_cases: int
    false_match_rate: float | None
    recall_at_k: dict[int, float]        # {1: 0.75, 3: 0.87, 5: 0.91}
    mrr: float
    multi_recall_at_k: dict[int, float]  # recall counting all expected runbooks
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    by_difficulty: dict[str, dict]       # recall at return_k by difficulty
    by_category: dict[str, dict]         # recall at return_k by category
    cases: list[CaseResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "RETRIEVAL EVAL RESULTS",
            "=" * 60,
            f"Provider : {self.embedding_provider} / {self.embedding_model}",
            f"Mode     : {self.retrieval_mode}",
            f"Cases    : {self.total_cases}",
            f"Labeled  : {self.positive_cases} positive / {self.negative_cases} no-match",
            f"Fetch k  : {self.fetch_k}  →  Return k: {self.return_k}",
            "",
            "── Primary Runbook Recall ──────────────────────────────",
        ]
        for k, r in sorted(self.recall_at_k.items()):
            bar = "█" * int(r * 20)
            lines.append(f"  Recall@{k:<2}  {r:.3f}  {bar}")

        lines += [
            "",
            f"  MRR       {self.mrr:.3f}",
            "",
            "── Multi-Runbook Recall (all expected in top-k) ────────",
        ]
        for k, r in sorted(self.multi_recall_at_k.items()):
            bar = "█" * int(r * 20)
            lines.append(f"  Recall@{k:<2}  {r:.3f}  {bar}")

        lines += [
            "",
            f"  Avg latency: {self.avg_latency_ms:.0f}ms",
            f"  P50 latency: {self.p50_latency_ms:.0f}ms",
            f"  P95 latency: {self.p95_latency_ms:.0f}ms",
        ]
        if self.false_match_rate is not None:
            lines.append(f"  No-match false suggestion rate: {self.false_match_rate:.3f}")
        lines += ["", "── By Difficulty ───────────────────────────────────────"]
        for diff, stats in sorted(self.by_difficulty.items()):
            lines.append(
                f"  {diff:<8}  n={stats['n']}  recall@{self.return_k}={stats['recall_at_k']:.3f}  mrr={stats['mrr']:.3f}"
            )

        lines += ["", "── By Category ─────────────────────────────────────────"]
        for cat, stats in sorted(self.by_category.items()):
            lines.append(
                f"  {cat:<16}  n={stats['n']}  recall@{self.return_k}={stats['recall_at_k']:.3f}  mrr={stats['mrr']:.3f}"
            )

        lines += ["", f"── Misses (primary not in top-{self.return_k}) ───────────────────────"]
        misses = [c for c in self.cases if not c.is_no_match and
                  (c.primary_rank is None or c.primary_rank > self.return_k)]
        if misses:
            for c in misses:
                lines.append(f"  [{c.id}] {c.primary_runbook}")
                lines.append(f"         \"{c.query_preview}\"")
                lines.append(f"         got: {c.retrieved_runbooks}")
        else:
            lines.append(f"  None — all primary runbooks retrieved in top-{self.return_k} ✓")

        lines.append("=" * 60)
        return "\n".join(lines)


# ── Core evaluation logic ────────────────────────────────────────────────────


def load_test_cases(path: str = TEST_CASES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["test_cases"]


def run_eval(
    settings: Settings | _BM25EvalSettings | None = None,
    k_values: list[int] = DEFAULT_K_VALUES,
    test_cases_path: str = TEST_CASES_PATH,
    with_classify: bool = False,
    retrieval_mode: str = "hybrid",
) -> EvalReport:
    """
    Run the full retrieval evaluation against the labeled test set.

    Args:
        settings:        Application settings.
        k_values:        List of k values to compute Recall@k for.
        test_cases_path: Path to the test-cases YAML file.
        with_classify:   If True, run the LLM classify node before retrieval
                         to translate plain-language alerts into infrastructure
                         vocabulary. Adds ~1-3s per test case (LLM call).
                         Default False keeps the fast embeddings-only path.
        retrieval_mode: "bm25", "semantic", or "hybrid".

    Returns:
        EvalReport with all metrics and per-case results.
    """
    if retrieval_mode not in {"bm25", "hybrid", "semantic"}:
        raise ValueError("retrieval_mode must be 'bm25', 'semantic', or 'hybrid'")
    if with_classify and retrieval_mode != "hybrid":
        raise ValueError("--classify requires hybrid retrieval")
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")

    if settings is None:
        settings = (
            _BM25EvalSettings(runbooks_dir=os.environ.get("RUNBOOKS_DIR", "data/runbooks"))
            if retrieval_mode == "bm25"
            else get_settings()
        )

    test_cases = load_test_cases(test_cases_path)
    if not test_cases:
        raise ValueError("The evaluation dataset contains no test cases")
    max_k = max(k_values)

    # The BM25 baseline uses the same parsed runbook chunks without ChromaDB
    # or provider credentials.
    retriever = (
        BM25Index.from_runbooks_dir(settings.runbooks_dir)
        if retrieval_mode == "bm25"
        else RunbookRetriever.from_settings(settings)
    )

    # Build the classify chain only if requested (requires LLM)
    classify_chain = None
    if with_classify:
        from src.agent.classify import CLASSIFY_PROMPT, ClassificationResult
        from src.providers.llm import get_llm_provider

        llm = get_llm_provider(settings)
        classify_chain = CLASSIFY_PROMPT | llm.with_structured_output(ClassificationResult)
        logger.info("Classify-augmented eval enabled (LLM: %s)", settings.llm_provider)

    logger.info(
        "Running eval: %d cases, k=%s, provider=%s/%s%s",
        len(test_cases),
        k_values,
        settings.embedding_provider,
        settings.active_embedding_model,
        " +classify" if with_classify else "",
    )

    case_results: list[CaseResult] = []

    for tc in test_cases:
        tc_id = tc["id"]
        query = tc["alert_description"].strip()
        is_no_match = tc.get("primary_runbook") is None
        primary = None if is_no_match else _normalise_runbook_name(tc["primary_runbook"])
        expected = [_normalise_runbook_name(r) for r in tc["expected_runbooks"]]
        if is_no_match and expected:
            raise ValueError(f"{tc_id}: no-match case must have no expected runbooks")

        # Build a run config so eval traces are tagged separately from
        # production traffic in LangSmith. Each test case gets its own
        # named trace, making it easy to find and inspect individual cases.
        tags = ["evaluation"]
        if with_classify:
            tags.append("classify")
        run_config = None
        if retrieval_mode != "bm25":
            run_config = build_run_config(
                settings=settings,
                run_name=f"eval_{tc_id}",
                tags=tags,
                metadata={
                    "test_case_id": tc_id,
                    "difficulty": tc.get("difficulty", "unknown"),
                    "category": tc.get("category", "unknown"),
                    "primary_runbook": primary,
                    "with_classify": with_classify,
                },
            )

        # Optionally augment BM25 via the classify node.
        # Semantic search always uses the raw query — changing the embedded
        # text would hurt cases that already have good vocabulary. The
        # extracted signals are passed as bm25_query only, boosting keyword
        # matching for vocabulary-poor alerts without touching semantic search.
        bm25_query = None
        family_filter = None
        if classify_chain is not None:
            try:
                result = classify_chain.invoke({"query": query}, config=run_config)
                if result.infrastructure_signals:
                    signals_text = " ".join(result.infrastructure_signals)
                    bm25_query = f"{query} {signals_text}"
                    family_filter = [f.value for f in result.families]
                    logger.debug(
                        "[%s] classify: families=%s signals=%s",
                        tc_id,
                        family_filter,
                        result.infrastructure_signals,
                    )
            except Exception as exc:
                logger.warning("[%s] classify failed: %s — using raw query", tc_id, exc)

        t0 = time.perf_counter()
        if retrieval_mode == "bm25":
            chunks = retriever.search(query, k=FETCH_K)
            retrieved = list(dict.fromkeys(chunk.runbook for chunk in chunks))[:max_k]
        else:
            matches = retriever.retrieve(
                query,
                return_k=max_k,
                hybrid=retrieval_mode == "hybrid",
                bm25_query=bm25_query,
                family_filter=family_filter,
            )
            retrieved = [match.runbook for match in matches]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Find rank of primary runbook (1-indexed)
        primary_rank = None
        for i, rb in enumerate(retrieved, 1):
            if rb == primary:
                primary_rank = i
                break

        # Were all expected runbooks retrieved in top-k?
        all_found = not is_no_match and all(rb in retrieved[:max_k] for rb in expected)

        case_results.append(
            CaseResult(
                id=tc_id,
                query_preview=query[:80].replace("\n", " "),
                primary_runbook=primary,
                expected_runbooks=expected,
                retrieved_runbooks=retrieved,
                primary_rank=primary_rank,
                all_expected_found=all_found,
                latency_ms=round(elapsed_ms, 1),
                difficulty=tc.get("difficulty", "unknown"),
                category=tc.get("category", "unknown"),
                is_no_match=is_no_match,
            )
        )

        rank_str = f"rank {primary_rank}" if primary_rank else "MISS"
        logger.debug("[%s] %s → %s (%s)", tc_id, tc_id, rank_str, f"{elapsed_ms:.0f}ms")

    return _aggregate(case_results, k_values, settings, retrieval_mode)


def _aggregate(
    cases: list[CaseResult],
    k_values: list[int],
    settings: Settings | _BM25EvalSettings,
    retrieval_mode: str = "hybrid",
) -> EvalReport:
    """Aggregate per-case results into an EvalReport."""
    n = len(cases)
    positives = [case for case in cases if not case.is_no_match]
    negatives = [case for case in cases if case.is_no_match]
    positive_n = len(positives)
    false_match_rate = (
        round(sum(bool(case.retrieved_runbooks) for case in negatives) / len(negatives), 4)
        if negatives else None
    )

    # Recall@k — fraction where primary is in top k
    recall_at_k = {}
    for k in k_values:
        hits = sum(1 for c in positives if c.primary_rank is not None and c.primary_rank <= k)
        recall_at_k[k] = round(hits / positive_n, 4) if positive_n else 0.0

    # MRR — mean of 1/rank for each case (0 if not found)
    mrr = round(
        sum(1 / c.primary_rank if c.primary_rank else 0.0 for c in positives) / positive_n
        if positive_n else 0.0,
        4,
    )

    # Multi-runbook recall: fraction where ALL expected runbooks appear in top-k
    max_k = max(k_values)
    multi_recall_at_k = {}
    for k in k_values:
        hits = sum(
            1 for c in positives
            if all(rb in c.retrieved_runbooks[:k] for rb in c.expected_runbooks)
        )
        multi_recall_at_k[k] = round(hits / positive_n, 4) if positive_n else 0.0

    avg_latency = round(sum(c.latency_ms for c in cases) / n, 1)
    latencies = sorted(c.latency_ms for c in cases)
    p50_latency = round(statistics.median(latencies), 1)
    p95_latency = round(latencies[math.ceil(0.95 * n) - 1], 1)

    # Break down by difficulty
    by_difficulty: dict[str, dict] = {}
    for diff in sorted({c.difficulty for c in positives}):
        subset = [c for c in positives if c.difficulty == diff]
        by_difficulty[diff] = _subset_stats(subset, max_k)

    # Break down by category
    by_category: dict[str, dict] = {}
    for cat in sorted({c.category for c in positives}):
        subset = [c for c in positives if c.category == cat]
        by_category[cat] = _subset_stats(subset, max_k)

    return EvalReport(
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.active_embedding_model,
        retrieval_mode=retrieval_mode,
        fetch_k=FETCH_K,
        return_k=max_k,
        total_cases=n,
        positive_cases=positive_n,
        negative_cases=len(negatives),
        false_match_rate=false_match_rate,
        recall_at_k=recall_at_k,
        mrr=mrr,
        multi_recall_at_k=multi_recall_at_k,
        avg_latency_ms=avg_latency,
        p50_latency_ms=p50_latency,
        p95_latency_ms=p95_latency,
        by_difficulty=by_difficulty,
        by_category=by_category,
        cases=cases,
    )


def _subset_stats(cases: list[CaseResult], k: int) -> dict:
    n = len(cases)
    if n == 0:
        return {"n": 0, "recall_at_k": 0.0, "mrr": 0.0}
    recall = sum(1 for c in cases if c.primary_rank is not None and c.primary_rank <= k) / n
    mrr = sum(1 / c.primary_rank if c.primary_rank else 0.0 for c in cases) / n
    return {"n": n, "recall_at_k": round(recall, 4), "mrr": round(mrr, 4)}


def _normalise_runbook_name(name: str) -> str:
    """Strip .md extension so comparisons work regardless of how names are stored."""
    return name.removesuffix(".md")


# ── CLI ──────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Run retrieval quality evaluation")
    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=DEFAULT_K_VALUES,
        metavar="K",
        help="k values for Recall@k (default: 1 3 5)",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default=TEST_CASES_PATH,
        metavar="PATH",
        help="Labeled test-case YAML (default: data/test-cases.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "semantic", "hybrid"),
        default="hybrid",
        help="Retrieval strategy to evaluate (default: hybrid)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Optional path to save results as JSON",
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        default=False,
        help=(
            "Run the LLM classify node before retrieval to augment vocabulary-poor "
            "queries. Adds ~1-3s per test case. Requires LLM provider to be configured."
        ),
    )
    args = parser.parse_args()

    report = run_eval(
        k_values=args.k,
        test_cases_path=args.cases,
        with_classify=args.classify,
        retrieval_mode=args.mode,
    )
    print("\n" + report.summary())

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Convert dataclasses to dicts for JSON serialization
        report_dict = asdict(report)
        with open(out_path, "w") as f:
            json.dump(report_dict, f, indent=2, default=str)
        print(f"\nResults saved to {out_path}")
