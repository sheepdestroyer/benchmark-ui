"""Hard promotion gate grader matching ``doc/manuals/llm-stack-evaluation.md`` §1."""

from __future__ import annotations

from dataclasses import dataclass

from core.schemas import EvalCandidateRecord

OCR_MAX_CER = 0.045
OCR_MAX_WALL_S = 30.0
HASS_MAX_MEAN_TTFT_S = 1.0
CONCURRENCY_TARGET_SLOTS = 8
HERMES_MIN_PASSED = 4


@dataclass(frozen=True)
class GateCheck:
    """Result of a single promotion gate criterion."""

    name: str
    passed: bool | None
    actual: str
    target: str
    detail: str = ""


@dataclass(frozen=True)
class GateReport:
    """Aggregated promotion gate scorecard for one evaluated candidate."""

    label: str
    overall_passed: bool
    passed_count: int
    failed_count: int
    skipped_count: int
    checks: list[GateCheck]


def _check_ocr(record: EvalCandidateRecord) -> GateCheck:
    target = f"CER <= {OCR_MAX_CER:.3f}, 0 inv/runaway, <{OCR_MAX_WALL_S:.0f}s/p"
    ocr = record.ocr
    if not ocr:
        return GateCheck("DIVORCE-IA OCR (FR+JA)", None, "skipped", target)
    cer = ocr.get("cer_mean")
    wall = ocr.get("mean_wall_s")
    inv = int(ocr.get("invalid_json") or 0)
    run = int(ocr.get("runaways") or 0)
    errs = int(ocr.get("errors") or 0)
    scored = int(ocr.get("pages_scored") or 0)
    if cer is None or wall is None or scored <= 0:
        return GateCheck(
            "DIVORCE-IA OCR (FR+JA)",
            False,
            f"scored={scored}, err={errs}",
            target,
            "No scored OCR pages",
        )
    passed = (
        float(cer) <= OCR_MAX_CER
        and inv == 0
        and run == 0
        and errs == 0
        and float(wall) < OCR_MAX_WALL_S
    )
    actual = f"CER {float(cer):.4f} ({float(wall):.2f}s/p, inv={inv}, run={run})"
    return GateCheck("DIVORCE-IA OCR (FR+JA)", passed, actual, target)


def _check_hass(record: EvalCandidateRecord) -> GateCheck:
    target = f"5/5 & <{HASS_MAX_MEAN_TTFT_S:.1f}s TTFT"
    hass = record.hass
    if not hass:
        return GateCheck("Home Assistant Assist", None, "skipped", target)
    passed_n = int(hass.get("passed") or 0)
    total_n = int(hass.get("total") or 0)
    ttft = hass.get("mean_ttft_s")
    if total_n <= 0 or ttft is None:
        return GateCheck(
            "Home Assistant Assist",
            False,
            f"{passed_n}/{total_n} (no TTFT)",
            target,
        )
    passed = passed_n == total_n and float(ttft) < HASS_MAX_MEAN_TTFT_S
    return GateCheck(
        "Home Assistant Assist",
        passed,
        f"{passed_n}/{total_n} ({float(ttft):.3f}s TTFT)",
        target,
    )


def _check_concurrency(record: EvalCandidateRecord) -> GateCheck:
    target = f"C>={CONCURRENCY_TARGET_SLOTS} & 0 err"
    rows = record.concurrency_rows()
    if not rows:
        return GateCheck("Host Concurrency (C=8)", None, "skipped", target)
    c8_rows = [
        r for r in rows if int(r.get("concurrency") or 0) >= CONCURRENCY_TARGET_SLOTS
    ]
    if not c8_rows:
        highest = int(rows[-1].get("concurrency") or 0)
        return GateCheck(
            "Host Concurrency (C=8)",
            False,
            f"max C={highest}",
            target,
            f"Tested concurrency below C={CONCURRENCY_TARGET_SLOTS}",
        )
    row = c8_rows[0]
    errs = int(row.get("errors") or 0)
    ok_n = int(row.get("ok") or 0)
    c_val = int(row.get("concurrency") or 0)
    agg = row.get("aggregate_tok_s")
    passed = errs == 0 and ok_n >= c_val
    return GateCheck(
        "Host Concurrency (C=8)",
        passed,
        f"C={c_val} ok={ok_n} err={errs} ({agg} agg tok/s)",
        target,
    )


def _check_mrcr(record: EvalCandidateRecord) -> GateCheck:
    target = "3/3 exact hits, 0 err"
    mrcr = record.mrcr
    if not mrcr:
        return GateCheck("Long-Context MRCR", None, "skipped", target)
    hits = int(mrcr.get("exact_hits") or 0)
    total = int(mrcr.get("tasks_run") or 0)
    errs = int(mrcr.get("errors") or 0)
    passed = total > 0 and hits == total and errs == 0
    return GateCheck(
        "Long-Context MRCR",
        passed,
        f"{hits}/{total} (err={errs})",
        target,
    )


def _check_coding_and_tools(record: EvalCandidateRecord) -> GateCheck:
    target = f"Coding 4/4 & Tools >={HERMES_MIN_PASSED}/5 (0 malformed/leaks)"
    coding = record.coding
    tools = record.hermes_tools
    if not coding and not tools:
        return GateCheck("Coding & Hermes Tools", None, "skipped", target)
    c_pass = int(coding.get("passed") or 0)
    c_tot = int(coding.get("total") or 0)
    t_pass = int(tools.get("passed") or 0)
    t_tot = int(tools.get("total") or 0)
    malformed = int(tools.get("malformed") or 0)
    leaks = int(tools.get("raw_leaks") or 0)
    coding_ok = c_tot > 0 and c_pass == c_tot
    tools_ok = (
        t_tot > 0 and t_pass >= HERMES_MIN_PASSED and malformed == 0 and leaks == 0
    )
    passed = coding_ok and tools_ok
    actual = f"Coding {c_pass}/{c_tot} · Tools {t_pass}/{t_tot} (mal={malformed}, leak={leaks})"
    return GateCheck("Coding & Hermes Tools", passed, actual, target)


def evaluate_promotion_gates(record: EvalCandidateRecord) -> GateReport:
    """Grade one candidate against all 5 hard homelab promotion gates."""
    checks = [
        _check_ocr(record),
        _check_hass(record),
        _check_concurrency(record),
        _check_mrcr(record),
        _check_coding_and_tools(record),
    ]
    passed_count = sum(1 for c in checks if c.passed is True)
    failed_count = sum(1 for c in checks if c.passed is False)
    skipped_count = sum(1 for c in checks if c.passed is None)
    overall = failed_count == 0 and passed_count > 0
    return GateReport(
        label=record.label,
        overall_passed=overall,
        passed_count=passed_count,
        failed_count=failed_count,
        skipped_count=skipped_count,
        checks=checks,
    )
