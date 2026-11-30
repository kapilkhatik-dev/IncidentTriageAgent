"""Checks for IncidentTriageAgent retrieval comparisons and latency reporting."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.evaluation.eval import CaseResult, _aggregate, run_eval


def _settings():
    return SimpleNamespace(
        embedding_provider="ollama",
        active_embedding_model="all-minilm",
    )


def test_report_includes_p50_and_nearest_rank_p95():
    cases = [
        CaseResult(
            id=f"case-{i}",
            query_preview="example",
            primary_runbook="compute-crashloop",
            expected_runbooks=["compute-crashloop"],
            retrieved_runbooks=["compute-crashloop"],
            primary_rank=1,
            all_expected_found=True,
            latency_ms=float(i),
            difficulty="easy",
            category="direct",
        )
        for i in range(1, 21)
    ]

    report = _aggregate(cases, [1, 3, 5], _settings(), "semantic")

    assert report.retrieval_mode == "semantic"
    assert report.p50_latency_ms == 10.5
    assert report.p95_latency_ms == 19.0
    assert report.recall_at_k[5] == 1.0


def test_report_labels_requested_k():
    case = CaseResult(
        id="case-1", query_preview="example", primary_runbook="a",
        expected_runbooks=["a"], retrieved_runbooks=["a"], primary_rank=1,
        all_expected_found=True, latency_ms=1.0, difficulty="easy", category="direct",
    )
    summary = _aggregate([case], [1, 3], _settings(), "bm25").summary()
    assert "recall@3=" in summary
    assert "top-3" in summary
    assert "recall@5=" not in summary


def test_semantic_mode_disables_hybrid_retrieval():
    retriever = MagicMock()
    retriever.retrieve.return_value = [SimpleNamespace(runbook="compute-crashloop")]
    test_cases = [{
        "id": "case-1",
        "alert_description": "Pod keeps restarting",
        "primary_runbook": "compute-crashloop.md",
        "expected_runbooks": ["compute-crashloop.md"],
    }]

    with (
        patch("src.evaluation.eval.load_test_cases", return_value=test_cases),
        patch("src.evaluation.eval.RunbookRetriever.from_settings", return_value=retriever),
        patch("src.evaluation.eval.build_run_config", return_value={}),
    ):
        report = run_eval(
            settings=_settings(),
            test_cases_path="custom.yaml",
            retrieval_mode="semantic",
        )

    retriever.retrieve.assert_called_once()
    assert retriever.retrieve.call_args.kwargs["hybrid"] is False
    assert report.total_cases == 1
    assert report.retrieval_mode == "semantic"


def test_bm25_baseline_runs_without_provider_settings():
    with patch("src.evaluation.eval.get_settings", side_effect=AssertionError("provider not needed")):
        report = run_eval(retrieval_mode="bm25")

    assert report.embedding_provider == "none"
    assert report.total_cases == 24
    assert report.recall_at_k[3] >= 0.9
