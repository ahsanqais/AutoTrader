"""registry — يحمّل config/strategies.yaml و config/symbols.yaml، ويبني نسخ الاستراتيجيات ديناميكياً.

يُغلق هذا الملف المرحلة 1 برمجياً: "فرز وتخصيص كل أداة/استراتيجية لزوج العملات
الأنسب لها" أصبح بيانات (YAML) لا كوداً مبعثراً — الإضافة/الأرشفة تعديل بيانات.

الاستخدام:
    from src.strategies.registry import load_strategies, build_strategy
    reg = load_strategies()
    mfs = build_strategy(reg["MFS"])   # نسخة MFSStrategy جاهزة بمعاملات YAML
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT
from src.strategies.base import BaseStrategy

CONFIG_DIR = PROJECT_ROOT / "config"


@dataclass
class StrategyEntry:
    key: str
    module: str | None
    strategy_type: str
    status: str                     # "proven" | "archived" | "not_ported"
    verdict: str | None             # "accept" | "archive" | None
    assigned_symbols: list[str]
    timeframe: str | None
    pine_source: str
    params: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)  # بقية الحقول (gate_zero، notes، إلخ)

    def is_deployable(self) -> bool:
        """جاهزة للتشغيل الحيّ: لها كود (module) واجتازت البوابة (verdict=accept)."""
        return self.module is not None and self.verdict == "accept"


@dataclass
class SymbolEntry:
    key: str
    asset_class: str
    market_character: str           # "trending" | "ranging"
    broker_point: float | None
    raw: dict[str, Any] = field(default_factory=dict)


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_strategies(config_dir: Path = CONFIG_DIR) -> dict[str, StrategyEntry]:
    data = _load_yaml(config_dir / "strategies.yaml")
    out: dict[str, StrategyEntry] = {}
    for key, entry in (data.get("strategies") or {}).items():
        out[key] = StrategyEntry(
            key=key,
            module=entry.get("module"),
            strategy_type=entry.get("strategy_type", ""),
            status=entry.get("status", "unknown"),
            verdict=entry.get("verdict"),
            assigned_symbols=list(entry.get("assigned_symbols") or []),
            timeframe=entry.get("timeframe"),
            pine_source=entry.get("pine_source", ""),
            params=dict(entry.get("params") or {}),
            raw=entry,
        )
    return out


def load_symbols(config_dir: Path = CONFIG_DIR) -> dict[str, SymbolEntry]:
    data = _load_yaml(config_dir / "symbols.yaml")
    out: dict[str, SymbolEntry] = {}
    for key, entry in (data.get("symbols") or {}).items():
        out[key] = SymbolEntry(
            key=key,
            asset_class=entry.get("asset_class", ""),
            market_character=entry.get("market_character", ""),
            broker_point=entry.get("broker_point"),
            raw=entry,
        )
    return out


def build_strategy(entry: StrategyEntry, overrides: dict[str, Any] | None = None) -> BaseStrategy:
    """يستورد الفئة من entry.module ديناميكياً ويبنيها بمعاملات YAML (+ تجاوزات اختيارية)."""
    if entry.module is None:
        raise ValueError(f"لا module لـ '{entry.key}' — لم تُترجَم لبايثون بعد (status={entry.status})")

    module_path, _, class_name = entry.module.rpartition(".")
    module = importlib.import_module(module_path)
    strategy_cls = getattr(module, class_name)

    params = dict(entry.params)
    if overrides:
        params.update(overrides)
    return strategy_cls(params)


def deployable_pairs(config_dir: Path = CONFIG_DIR) -> list[tuple[str, str]]:
    """كل أزواج (strategy_key, symbol) الجاهزة للتشغيل الحيّ الآن — verdict=accept فقط."""
    strategies = load_strategies(config_dir)
    return [
        (key, symbol)
        for key, entry in strategies.items()
        if entry.is_deployable()
        for symbol in entry.assigned_symbols
    ]
