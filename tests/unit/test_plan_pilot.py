"""Token accounting and latency summary for the reviewable plan pilot."""

from types import SimpleNamespace

from scripts.run_plan_pilot import UsageCollector, pilot_summary


def test_usage_collector_reads_message_usage():
    collector = UsageCollector()
    response = SimpleNamespace(generations=[[
        SimpleNamespace(message=SimpleNamespace(
            usage_metadata={"input_tokens": 120, "output_tokens": 35},
            response_metadata={"token_usage": {"cost": 0.004}},
        ))
    ]])
    collector.on_llm_end(response)
    assert (collector.input_tokens, collector.output_tokens, collector.model_calls) == (120, 35, 1)
    assert collector.calls_with_usage == 1
    assert collector.calls_with_billed_cost == 1
    assert collector.billed_cost_usd == 0.004


def test_pilot_cost_requires_complete_usage():
    rows = [{
        "latency_ms": 100.0,
        "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000,
                  "model_calls": 2, "model_calls_with_usage": 2,
                  "billed_cost_usd": 3.1, "model_calls_with_billed_cost": 2},
        "plan": {"needs_review": True, "diagnostic_steps": ["check"],
                 "resolution_steps": ["resolve"]},
    }]
    summary = pilot_summary(rows, 2.0, 10.0)
    assert summary["p95_full_graph_ms"] == 100.0
    assert summary["estimated_cost_usd"] == 3.0
    assert summary["billed_cost_usd"] == 3.1
    assert summary["plans_needing_review"] == 1
    assert summary["generated_steps"] == 2

    rows[0]["usage"]["model_calls_with_usage"] = 1
    assert pilot_summary(rows, 2.0, 10.0)["estimated_cost_usd"] is None
    rows[0]["usage"]["model_calls_with_billed_cost"] = 1
    assert pilot_summary(rows)["billed_cost_usd"] is None
