"""Unit tests for core/schemas.py, core/gates.py, and core/storage.py (100% branch coverage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import BENCHMARK_UI_VERSION
from core.gates import evaluate_promotion_gates
from core.schemas import (
    EVAL_SCHEMA_VERSION,
    HARNESS_SCHEMA_VERSION,
    ROUTING_SCHEMA_VERSION,
    TB41_SCHEMA_VERSION,
    EvalCandidateRecord,
    HarnessBenchRecord,
    LegacyRunRecord,
    RoutingSnapshotRecord,
    TerminalBenchRecord,
    _opt_int,
    _parse_iso_duration_s,
    detect_artifact_kind,
    load_eval_candidate,
    load_harness_bench,
    load_legacy_run,
    load_routing_snapshot,
    load_terminal_bench,
    normalize_tb41_summary,
    parse_artifact,
)
from core.storage import (
    StorageRoots,
    atomic_write_json,
    import_json_artifact,
    resolve_storage_roots,
    scan_artifacts,
)


def _sample_eval_payload(*, v2: bool = True, pass_all: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "label": "x570-glimmer15",
        "endpoint": "https://x570-llm.vendeuvre.lan",
        "model": "x570-llm",
        "profile": "glimmer",
        "timestamp": "2026-12-20T10:00:00Z",
        "speed": {
            "curves": [
                {"target_ctx": 4096, "prefill_tok_s": 1687.0, "decode_tok_s": 87.2},
                {"target_ctx": 65536, "prefill_tok_s": 1814.0, "decode_tok_s": 136.5},
            ],
            "prefix_cache": {"speedup": 21.03},
            "concurrency": [
                {"concurrency": 1, "ok": 1, "errors": 0, "aggregate_tok_s": 37.4},
                {
                    "concurrency": 8,
                    "ok": 8 if pass_all else 7,
                    "errors": 0 if pass_all else 1,
                    "aggregate_tok_s": 50.5,
                },
            ],
        },
        "hermes_tools": {
            "passed": 4 if pass_all else 3,
            "total": 5,
            "malformed": 0,
            "raw_leaks": 0,
        },
        "coding": {"passed": 4 if pass_all else 2, "total": 4},
        "ocr": {
            "pages_scored": 6,
            "cer_mean": 0.0174 if pass_all else 0.09,
            "mean_wall_s": 6.05,
            "invalid_json": 0,
            "runaways": 0,
            "errors": 0,
        },
        "mrcr": {"exact_hits": 3 if pass_all else 2, "tasks_run": 3, "errors": 0},
        "hass": {
            "passed": 5 if pass_all else 4,
            "total": 5,
            "mean_ttft_s": 0.393 if pass_all else 1.5,
        },
    }
    if v2:
        payload["schema_version"] = EVAL_SCHEMA_VERSION
    return payload


def _sample_harness_payload(*, standalone_goose: bool = False) -> dict[str, Any]:
    if standalone_goose:
        return {
            "metadata": {
                "model": "openai/gpt-6.2-sol",
                "started_utc": "2026-12-19T23:00:00Z",
                "repeats": 2,
                "tasks": ["bugfix_interval_merge"],
            },
            "summary": {
                "harness": "goose-1.64.0",
                "repeats": 2,
                "runs": 2,
                "passed": 2,
                "pass_at_1": 1.0,
                "mean_duration_s": 31.1,
                "mean_cache_hit_ratio": 0.86,
                "total_cost_usd": 0.25,
            },
            "runs": [{"task": "bugfix_interval_merge", "passed": True}],
        }
    return {
        "schema_version": HARNESS_SCHEMA_VERSION,
        "metadata": {
            "timestamp": "2026-12-19T23:01:00Z",
            "model": "meta/muse-ember-1.1",
            "repeats": 3,
            "tasks": ["bugfix_interval_merge"],
            "harnesses": ["pi"],
        },
        "summary": {
            "repeats": 3,
            "by_harness": {
                "pi": {
                    "runs": 3,
                    "passed": 3,
                    "pass_at_1": 1.0,
                    "mean_duration_s": 18.98,
                    "mean_cache_hit_ratio": 0.85,
                    "total_cost_usd": 0.0364,
                },
                "bad": "skip-non-dict",
            },
        },
        "runs": [{"task": "bugfix_interval_merge", "passed": True}, "ignore-non-dict"],
    }


def test_schemas_detection_parsing_and_validation() -> None:
    assert BENCHMARK_UI_VERSION == "2.1.0"
    assert detect_artifact_kind("not-a-dict") == "unknown"
    assert detect_artifact_kind({"foo": "bar"}) == "unknown"
    assert (
        detect_artifact_kind({"schema_version": ROUTING_SCHEMA_VERSION, "kind": "bad"})
        == "unknown"
    )

    eval_v2 = parse_artifact(_sample_eval_payload(v2=True))
    assert isinstance(eval_v2, EvalCandidateRecord)
    assert eval_v2.curve_at(4096)["decode_tok_s"] == 87.2
    assert eval_v2.curve_at(123456) == {}
    assert eval_v2.max_concurrency_row()["concurrency"] == 8

    eval_v1 = parse_artifact(_sample_eval_payload(v2=False))
    assert isinstance(eval_v1, EvalCandidateRecord)
    assert eval_v1.schema_version == "eval-candidate-v1"

    empty_eval = load_eval_candidate({"label": "min", "speed": {}})
    assert empty_eval.max_concurrency_row() == {}

    with pytest.raises(ValueError, match="missing 'speed'"):
        load_eval_candidate({"label": "x"})
    with pytest.raises(ValueError, match="missing 'label'"):
        load_eval_candidate({"label": "  ", "speed": {}})

    # Harness v2 + cheap cloud tier + standalone Goose frontier tier + local tier
    h_v2 = parse_artifact(_sample_harness_payload())
    assert isinstance(h_v2, HarnessBenchRecord)
    assert h_v2.tier == "cheap_cloud"
    assert h_v2.harnesses == ["pi"]

    h_goose = parse_artifact(_sample_harness_payload(standalone_goose=True))
    assert isinstance(h_goose, HarnessBenchRecord)
    assert h_goose.tier == "frontier"
    assert h_goose.harnesses == ["goose"]

    h_local = load_harness_bench(
        {
            "metadata": {"model": "x570-llm", "tasks": []},
            "summary": {"by_harness": {"hermes": {"passed": 8, "runs": 8}}},
        }
    )
    assert h_local.tier == "local"

    with pytest.raises(ValueError, match="missing 'metadata'"):
        load_harness_bench({"metadata": {}, "summary": {}})
    with pytest.raises(ValueError, match="missing 'by_harness'"):
        load_harness_bench({"metadata": {"model": "m"}, "summary": {"other": 1}})

    # Routing snapshots: v2 + raw AAII + raw cache_sweep + raw ssim_cutoff
    r_v2 = parse_artifact(
        {
            "schema_version": ROUTING_SCHEMA_VERSION,
            "kind": "spillover_sweep",
            "timestamp": "2026-12-22",
        }
    )
    assert isinstance(r_v2, RoutingSnapshotRecord) and r_v2.kind == "spillover_sweep"

    r_aaii = parse_artifact(
        {
            "scores": {"m": 37},
            "index_total_cost_usd": {"m": 73.6},
            "_updated": "2026-12-19",
        }
    )
    assert (
        isinstance(r_aaii, RoutingSnapshotRecord) and r_aaii.kind == "pareto_frontier"
    )

    r_cache = parse_artifact({"limits_swept": [5.0], "A0_empirical_real_penalties": {}})
    assert isinstance(r_cache, RoutingSnapshotRecord) and r_cache.kind == "cache_sweep"

    r_ssim = parse_artifact(
        {"tasks": [{"task_id": "t1", "capable_score": 0.5}], "run_ts": "20261219"}
    )
    assert isinstance(r_ssim, RoutingSnapshotRecord) and r_ssim.kind == "ssim_cutoff"

    assert detect_artifact_kind({"tasks": [{"task_id": "no_score"}]}) == "unknown"
    with pytest.raises(ValueError, match="Unrecognized routing snapshot"):
        load_routing_snapshot({"foo": 1})

    # Legacy run
    legacy = parse_artifact(
        {
            "run_metadata": {
                "timestamp": "2026-07-08",
                "target_endpoint": "http://127.0.0.1:8081",
            },
            "model_settings": {
                "model_name": "Qwen3.6-27B",
                "base_quantization": "Q4_K_S",
                "kv_cache_quant": "q5_1",
            },
            "throughput_metrics": {
                "prefill_speed": 500.0,
                "decode_speed": 40.0,
                "ttft": None,
            },
        },
        filename="run_2026-07-08.json",
    )
    assert isinstance(legacy, LegacyRunRecord)
    assert legacy.prefill_tok_s == 500.0 and legacy.ttft_s is None

    with pytest.raises(ValueError, match="Legacy run missing"):
        load_legacy_run({"run_metadata": {}, "model_settings": {}})
    with pytest.raises(ValueError, match="Unsupported"):
        parse_artifact({"unknown": True})

    # Terminal-Bench 4.1 (terminal-bench-v1 + raw Harbor JobResult)
    assert _opt_int(True) == 0 and _opt_int(7) == 7
    assert _parse_iso_duration_s(None, "2027-01-01T00:00:00Z") is None
    assert _parse_iso_duration_s(" ", "2027-01-01T00:00:00Z") is None
    assert _parse_iso_duration_s("bad", "2027-01-01T00:00:00Z") is None
    assert _parse_iso_duration_s("2027-01-01T00:00:00", "2027-01-01T00:00:12") == 12.0

    raw_harbor = {
        "schema_version": 1,
        "id": "job-uuid-123",
        "started_at": "2027-01-01T10:00:00Z",
        "finished_at": "2027-01-01T10:05:00Z",
        "n_total_trials": 3,
        "stats": {
            "n_completed_trials": 3,
            "n_errored_trials": 1,
            "n_input_tokens": 3000,
            "n_cache_tokens": 2000,
            "n_output_tokens": 500,
            "cost_usd": 0.0,
        },
        "trial_results": [
            {
                "task_name": "wal-recovery-ordering",
                "trial_name": "wal-recovery-ordering__1",
                "agent_info": {
                    "name": "terminus-2",
                    "model_info": {"name": "openai/local-llm"},
                },
                "verifier_result": {"rewards": {"reward": 1.0}},
                "started_at": "2027-01-01T10:00:00Z",
                "finished_at": "2027-01-01T10:01:30Z",
                "agent_result": {
                    "n_input_tokens": 1000,
                    "n_cache_tokens": 800,
                    "n_output_tokens": 200,
                    "cost_usd": 0.0,
                },
            },
            {
                "task_name": "wal-recovery-ordering",
                "trial_name": "wal-recovery-ordering__2",
                "verifier_result": {"rewards": {"score": 0.0, "note": "skip"}},
                "agent_execution": {
                    "started_at": "2027-01-01T10:01:30Z",
                    "finished_at": "2027-01-01T10:02:00Z",
                },
                "exception_info": {"type": "TimeoutError"},
            },
            {
                "task_name": "music-harmony",
                "trial_name": "music-harmony__1",
                "verifier_result": {"rewards": {"note": "non-numeric"}},
                "reward": 1.0,
                "wall_s": 45.0,
            },
        ],
    }
    tb_from_raw = parse_artifact(raw_harbor)
    assert isinstance(tb_from_raw, TerminalBenchRecord)
    assert tb_from_raw.schema_version == TB41_SCHEMA_VERSION
    assert tb_from_raw.agent == "terminus-2"
    assert tb_from_raw.model == "openai/local-llm"
    assert tb_from_raw.repeats == 2
    assert tb_from_raw.passed_trials == 2
    assert tb_from_raw.total_trials == 3
    assert tb_from_raw.errored_trials == 1
    assert tb_from_raw.pass_rate == round(2 / 3, 4)
    assert tb_from_raw.mean_wall_s == 55.0
    assert tb_from_raw.token_usage["input_tokens"] == 3000
    assert tb_from_raw.metadata["job_id"] == "job-uuid-123"

    # Normalize with explicit task_domains (incl. terminal-bench/ prefix), repeats, metadata
    tb_norm = normalize_tb41_summary(
        {"timestamp": "2027-01-01T12:00:00Z", "trials": []},
        trials=[
            {
                "task": "music-harmony",
                "passed": True,
                "input_tokens": 500,
                "cache_tokens": 400,
                "output_tokens": 100,
                "cost_usd": 0.0,
            },
            {
                "task_name": "terminal-bench/batched-eval-parity",
                "passed": True,
            },
        ],
        task_domains={"music-harmony": "Media", "batched-eval-parity": "ML"},
        tier="smoke",
        agent="pi",
        model="x570-llm",
        host="x570",
        repeats=3,
        label="x570-smoke",
        metadata={"lan_only": True},
    )
    assert tb_norm["by_domain"] == {
        "ML": {"passed": 1, "total": 1, "pass_rate": 1.0},
        "Media": {"passed": 1, "total": 1, "pass_rate": 1.0},
    }
    assert tb_norm["mean_wall_s"] is None
    assert tb_norm["token_usage"]["input_tokens"] == 500
    assert tb_norm["metadata"]["lan_only"] is True
    tb_rec = parse_artifact(tb_norm)
    assert isinstance(tb_rec, TerminalBenchRecord) and tb_rec.label == "x570-smoke"

    # Oracle allows empty model="" through normalize_tb41_summary & load_terminal_bench
    tb_oracle = normalize_tb41_summary(
        {"timestamp": "2027-01-01T12:05:00Z"},
        trials=[
            {
                "task_name": "terminal-bench/wal-recovery-ordering",
                "passed": True,
            }
        ],
        task_domains={"wal-recovery-ordering": "Software"},
        tier="smoke",
        agent="oracle",
        model="",
        host="x570",
    )
    assert tb_oracle["model"] == ""
    assert tb_oracle["label"] == "x570-oracle-smoke"
    assert tb_oracle["by_domain"] == {
        "Software": {"passed": 1, "total": 1, "pass_rate": 1.0}
    }
    tb_oracle_rec = parse_artifact(tb_oracle)
    assert isinstance(tb_oracle_rec, TerminalBenchRecord)
    assert tb_oracle_rec.agent == "oracle" and tb_oracle_rec.model == ""

    # Empty trials fallback uses stats counts
    tb_empty = normalize_tb41_summary(
        {"stats": {"n_completed_trials": 0, "n_errored_trials": 2}}
    )
    assert tb_empty["total_trials"] == 0 and tb_empty["pass_rate"] == 0.0
    assert tb_empty["errored_trials"] == 2 and tb_empty["repeats"] == 1

    with pytest.raises(ValueError, match="missing 'label'"):
        load_terminal_bench({"schema_version": TB41_SCHEMA_VERSION, "label": "  "})
    with pytest.raises(ValueError, match="missing 'terminal-bench-v1'"):
        load_terminal_bench({"foo": "bar"})


def test_promotion_gates_all_branches() -> None:
    rec_pass = load_eval_candidate(_sample_eval_payload(pass_all=True))
    rep_pass = evaluate_promotion_gates(rec_pass)
    assert rep_pass.overall_passed is True
    assert rep_pass.passed_count == 5
    assert rep_pass.failed_count == 0
    assert rep_pass.skipped_count == 0

    rec_fail = load_eval_candidate(_sample_eval_payload(pass_all=False))
    rep_fail = evaluate_promotion_gates(rec_fail)
    assert rep_fail.overall_passed is False
    assert rep_fail.failed_count == 5

    # All-skipped minimal record
    rec_skip = load_eval_candidate({"label": "empty", "speed": {}})
    rep_skip = evaluate_promotion_gates(rec_skip)
    assert rep_skip.overall_passed is False
    assert rep_skip.skipped_count == 5

    # Edge cases: OCR scored=0, HASS missing TTFT, Concurrency max C=4 (<8)
    rec_edges = load_eval_candidate(
        {
            "label": "edges",
            "speed": {"concurrency": [{"concurrency": 4, "ok": 4, "errors": 0}]},
            "ocr": {
                "pages_scored": 0,
                "cer_mean": None,
                "mean_wall_s": None,
                "errors": 6,
            },
            "hass": {"passed": 0, "total": 5, "mean_ttft_s": None},
        }
    )
    rep_edges = evaluate_promotion_gates(rec_edges)
    assert rep_edges.failed_count == 3
    assert rep_edges.skipped_count == 2


def test_storage_scan_write_and_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist = tmp_path / "history"
    snap = tmp_path / "snapshots"
    roots = StorageRoots(history_dir=hist, snapshots_dir=snap)

    monkeypatch.setenv("BENCHMARK_HISTORY_DIR", str(hist))
    monkeypatch.setenv("BENCHMARK_SNAPSHOTS_DIR", str(snap))
    assert resolve_storage_roots() == roots
    monkeypatch.delenv("BENCHMARK_HISTORY_DIR")
    monkeypatch.delenv("BENCHMARK_SNAPSHOTS_DIR")
    default_roots = resolve_storage_roots()
    assert default_roots.history_dir.name == "history"

    # Empty scan works cleanly
    empty_reg = scan_artifacts(roots)
    assert empty_reg.evals == []
    assert empty_reg.latest_routing("pareto_frontier") is None

    # Populate history & snapshots + corrupt/invalid files + legacy runs
    atomic_write_json(hist / "evals" / "e1.json", _sample_eval_payload(), mode=0o600)
    assert ((hist / "evals" / "e1.json").stat().st_mode & 0o777) == 0o600
    atomic_write_json(snap / "harness" / "h1.json", _sample_harness_payload())
    atomic_write_json(
        hist / "terminal_bench" / "tb1.json",
        normalize_tb41_summary(
            {"timestamp": "2027-01-01T12:00:00Z"},
            trials=[{"task_name": "music-harmony", "passed": True}],
            task_domains={"music-harmony": "Media"},
            label="tb-smoke",
        ),
    )
    atomic_write_json(
        snap / "routing" / "r1.json",
        {
            "schema_version": ROUTING_SCHEMA_VERSION,
            "kind": "pareto_frontier",
            "scores": {},
            "index_total_cost_usd": {},
        },
    )
    atomic_write_json(snap / "routing" / "unknown.json", {"unrelated": 1})
    atomic_write_json(
        snap / "evals" / "invalid_eval.json",
        {"schema_version": EVAL_SCHEMA_VERSION, "label": ""},
    )
    (snap / "routing" / "broken.json").write_text("{bad", encoding="utf-8")
    (snap / "routing" / "list.json").write_text("[1, 2]", encoding="utf-8")
    (snap / "routing" / ".hidden.json").write_text("{}", encoding="utf-8")

    # Legacy runs + non-run file + invalid/corrupt legacy run
    atomic_write_json(hist / "endpoints.json", [])
    atomic_write_json(
        hist / "run_2026-07-08.json",
        {
            "run_metadata": {"timestamp": "2026-07-08", "target_endpoint": "local"},
            "model_settings": {"model_name": "Qwen"},
            "throughput_metrics": {},
        },
    )
    atomic_write_json(
        hist / "run_bad_schema.json", {"run_metadata": {}, "model_settings": {}}
    )
    (hist / "run_corrupt.json").write_text("{bad", encoding="utf-8")

    reg = scan_artifacts(roots)
    assert len(reg.evals) == 1
    assert len(reg.harnesses) == 1
    assert len(reg.terminal_bench) == 1
    assert len(reg.routing) == 1
    assert len(reg.legacy) == 1
    assert reg.latest_routing("pareto_frontier") is not None
    assert reg.latest_routing("spend_logs") is None
    assert len(reg.warnings) >= 5

    # Validated drag-and-drop JSON imports
    k_eval, p_eval = import_json_artifact(
        json.dumps(_sample_eval_payload()).encode("utf-8"), "my eval!.json", roots
    )
    assert k_eval == "eval" and p_eval.parent == hist / "evals"

    k_har, p_har = import_json_artifact(
        json.dumps(_sample_harness_payload()).encode("utf-8"), "!!!.json", roots
    )
    assert k_har == "harness" and p_har.name == "import_harness.json"

    k_rt, p_rt = import_json_artifact(
        json.dumps(
            {"schema_version": ROUTING_SCHEMA_VERSION, "kind": "spend_logs"}
        ).encode("utf-8"),
        "spend.json",
        roots,
    )
    assert k_rt == "routing" and p_rt.parent == hist / "routing"

    k_tb, p_tb = import_json_artifact(
        json.dumps(
            normalize_tb41_summary(
                {"timestamp": "2027-01-01T12:00:00Z"},
                trials=[],
                label="tb-import",
            )
        ).encode("utf-8"),
        "tb_run.json",
        roots,
    )
    assert k_tb == "terminal_bench" and p_tb.parent == hist / "terminal_bench"

    with pytest.raises(ValueError, match="Invalid UTF-8 JSON"):
        import_json_artifact(b"\xff\xfe", "bad.json", roots)
    with pytest.raises(ValueError, match="not a supported"):
        import_json_artifact(b'{"foo": "bar"}', "nope.json", roots)
