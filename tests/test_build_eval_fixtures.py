"""Unit tests for build_eval_fixtures.py (100% statement and branch coverage)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageFont

import bench_mrcr
import bench_ocr
import build_eval_fixtures as bef


def test_find_font_hits_existing_handles_oserror_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_font_file = tmp_path / "corrupt.ttf"
    bad_font_file.write_bytes(b"not a valid truetype font")

    # Corrupt font triggers OSError in real ImageFont.truetype and falls back to load_default()
    fallback = bef._find_font([str(bad_font_file)], 24)
    assert fallback is not None

    # Nonexistent candidates fall back directly to load_default()
    missing_only = bef._find_font([str(tmp_path / "nope.ttf")], 24)
    assert missing_only is not None

    # Existing valid candidate returns loaded truetype font
    sentinel = object()
    monkeypatch.setattr(
        ImageFont, "truetype", lambda path, size: (sentinel, path, size)
    )
    loaded = bef._find_font([str(tmp_path / "missing.ttf"), str(bad_font_file)], 24)
    assert loaded == (sentinel, str(bad_font_file), 24)


def test_render_page_variants_and_checksums(tmp_path: Path) -> None:
    ocr_dir = tmp_path / "pages"
    p1, sha1 = bef.render_page(ocr_dir, "latin.png", ["Hello", "World"])
    assert p1.is_file()
    assert sha1 == hashlib.sha256(p1.read_bytes()).hexdigest()
    with Image.open(p1) as img:
        assert img.size == (1240, 1754)

    p2, sha2 = bef.render_page(
        ocr_dir,
        "degraded_stamp.png",
        ["Ligne 1", "Ligne 2"],
        mono=True,
        degraded=True,
        stamp="CERTIFIÉ",
    )
    assert p2.is_file()
    assert sha2 == hashlib.sha256(p2.read_bytes()).hexdigest()

    p3, sha3 = bef.render_page(
        ocr_dir,
        "cjk.png",
        ["住民票の写し"],
        cjk=True,
    )
    assert p3.is_file()
    assert sha3 == hashlib.sha256(p3.read_bytes()).hexdigest()


def test_build_ocr_gold_compatible_with_bench_ocr(tmp_path: Path) -> None:
    ocr_dir = tmp_path / "ocr_gold"
    info = bef.build_ocr_gold(ocr_dir)
    assert info["pages"] == 6
    assert (ocr_dir / "gold.json").is_file()
    assert (ocr_dir / "manifest.json").is_file()

    cases = bench_ocr.load_ocr_gold_cases(ocr_dir, profile="full")
    assert len(cases) == 6
    by_id = {c["page_id"]: c for c in cases}
    assert "CERTIFIÉ CONFORME" in by_id["ocr-04-stamp-finance"]["text"]
    assert "住民票の写し" in by_id["ocr-05-bilingual-ja"]["text"]


def test_build_mrcr_tasks_deterministic_and_compatible_with_bench_mrcr(
    tmp_path: Path,
) -> None:
    p1 = tmp_path / "a" / "mrcr_tasks.json"
    p2 = tmp_path / "b" / "mrcr_tasks.json"
    compact_specs = (
        ("mrcr8-64k-0", 120, 2, 1),
        ("mrcr8-128k-0", 180, 3, 2),
        ("mrcr8-240k-0", 240, 4, 2),
    )
    info1 = bef.build_mrcr_tasks(p1, specs=compact_specs)
    info2 = bef.build_mrcr_tasks(p2, specs=compact_specs)
    assert info1["tasks"] == 3
    assert info1["size_bytes"] == info2["size_bytes"]
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")

    loaded = bench_mrcr.load_mrcr_tasks(p1, profile="full")
    assert len(loaded) == 3
    for task in loaded:
        assert task["kind"] == "mrcr"
        assert "prefix" in task["target"]
        assert task["target"]["answer"].startswith(task["target"]["prefix"])
        perfect = bench_mrcr.score_mrcr_task(
            task,
            {"choices": [{"message": {"content": task["target"]["answer"]}}]},
        )
        assert perfect["ratio"] == 1.0
        miss = bench_mrcr.score_mrcr_task(
            task, {"choices": [{"message": {"content": "WRONG"}}]}
        )
        assert miss["ratio"] == 0.0


def test_build_all_fixtures_and_cli_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "fixtures"
    rc = bef.main(["--output-dir", str(out_dir)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Wrote 6 OCR gold pages" in stdout
    assert "Wrote 3 MRCR tasks" in stdout
    assert (out_dir / "ocr_gold" / "gold.json").is_file()
    assert (out_dir / "mrcr_tasks.json").is_file()
    tasks = json.loads((out_dir / "mrcr_tasks.json").read_text(encoding="utf-8"))
    assert [t["id"] for t in tasks] == ["mrcr8-64k-0", "mrcr8-128k-0", "mrcr8-240k-0"]
