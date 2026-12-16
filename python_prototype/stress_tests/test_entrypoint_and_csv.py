"""Entrypoint and output contract probes for the legacy booth."""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[1]
ENTRYPOINT = PROJECT / "penalty_booth.py"


def _report_check(name: str, parameters: object, expected: object, actual: object) -> None:
    print(
        f"[stress] {name}: parameters={parameters!r}; "
        f"expected={expected!r}; actual={actual!r}"
    )
    assert actual == expected, (
        f"{name}: parameters={parameters!r}; expected={expected!r}; actual={actual!r}"
    )


def _load_entrypoint():
    spec = importlib.util.spec_from_file_location("stress_penalty_booth", ENTRYPOINT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_penalty_booth_is_syntactically_importable() -> None:
    """Keep the CLI and its --selftest entrypoint executable."""
    parameters = {"file": str(ENTRYPOINT)}
    try:
        compile(ENTRYPOINT.read_text(encoding="utf-8"), str(ENTRYPOINT), "exec")
        actual = "compiles"
    except SyntaxError as exc:
        actual = f"SyntaxError line {exc.lineno}: {exc.msg}"
    _report_check("penalty_booth compilation", parameters, "compiles", actual)


def test_simulated_kick_csv_has_four_finite_columns(tmp_path: Path, monkeypatch) -> None:
    """Write only into pytest's temporary directory; never touch app output files."""
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    module = _load_entrypoint()
    csv_path = tmp_path / "results.csv"
    snapshot_dir = tmp_path / "snapshots"
    monkeypatch.setitem(module.CONFIG, "RESULTS_CSV_PATH", str(csv_path))
    monkeypatch.setitem(module.CONFIG, "SNAPSHOT_DIR", str(snapshot_dir))

    record = module.PenaltyRecord(
        timestamp_iso="2026-01-01T00:00:00",
        result="GOAL",
        speed_kmh=10.0,
        score=80,
        rank_title="Test",
        detail_line="Synthetic centre goal",
        crossing_point=(640.0, 360.0),
        trail=[(100.0, 360.0), (640.0, 360.0)],
    )
    returned_csv, _ = module.ResultPanel.save_outputs(record, np.zeros((64, 64, 3), dtype="uint8"))
    with Path(returned_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    parameters = {
        "result": record.result,
        "speed_kmh": record.speed_kmh,
        "score": record.score,
        "output": str(csv_path),
    }
    data_rows = rows[1:] if rows else []
    actual = {
        "header_columns": len(rows[0]) if rows else 0,
        "row_columns": len(data_rows[0]) if data_rows else 0,
        "all_values_finite": bool(data_rows)
        and all(
            not (isinstance(value, str) and value.lower() == "nan")
            and (not value or not _is_float(value) or math.isfinite(float(value)))
            for value in data_rows[0]
        ),
    }
    expected = {"header_columns": 4, "row_columns": 4, "all_values_finite": True}
    print(f"[stress] CSV output: parameters={parameters!r}; expected={expected!r}; actual={actual!r}")
    assert actual == expected, f"CSV output: parameters={parameters!r}; actual={actual!r}"


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True
