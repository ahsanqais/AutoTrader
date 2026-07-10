"""اختبار csv_loader — تحميل تصدير TradingView إلى صيغة copy_rates() القياسية."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.backtesting.csv_loader import load_tradingview_csv


def _write_csv(path: Path, rows: str) -> Path:
    path.write_text(rows, encoding="utf-8")
    return path


def test_loads_basic_structure_and_ignores_extra_indicator_columns(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close,EMA,EMA.1,RSI,ATR\n"
        "1782955560,4054.1,4055.55,4052.84,4053.69,4055.14,4047.28,40.07,2.91\n"
        "1782955620,4053.28,4054.06,4051.05,4051.05,4054.98,4047.31,35.41,2.91\n"
    ))
    df = load_tradingview_csv(csv)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing
    assert len(df) == 2


def test_missing_volume_filled_with_zero_by_default(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close\n"
        "1782955560,1.1,1.2,1.0,1.15\n"
    ))
    df = load_tradingview_csv(csv)
    assert (df["volume"] == 0.0).all()


def test_missing_volume_raises_when_fill_disabled(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close\n"
        "1782955560,1.1,1.2,1.0,1.15\n"
    ))
    with pytest.raises(ValueError):
        load_tradingview_csv(csv, fill_missing_volume=False)


def test_real_volume_column_preserved_when_present(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close,volume\n"
        "1782955560,1.1,1.2,1.0,1.15,500\n"
    ))
    df = load_tradingview_csv(csv)
    assert df["volume"].iloc[0] == 500


def test_missing_required_column_raises(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low\n"
        "1782955560,1.1,1.2,1.0\n"
    ))
    with pytest.raises(ValueError):
        load_tradingview_csv(csv)


def test_duplicate_timestamps_raise(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close\n"
        "1782955560,1.1,1.2,1.0,1.15\n"
        "1782955560,1.15,1.25,1.05,1.20\n"
    ))
    with pytest.raises(ValueError):
        load_tradingview_csv(csv)


def test_unsorted_input_is_sorted_ascending(tmp_path):
    csv = _write_csv(tmp_path / "sample.csv", (
        "time,open,high,low,close\n"
        "1782955680,1.20,1.25,1.15,1.22\n"
        "1782955560,1.10,1.15,1.05,1.12\n"
    ))
    df = load_tradingview_csv(csv)
    assert df.index.is_monotonic_increasing
    assert df["close"].iloc[0] == 1.12
