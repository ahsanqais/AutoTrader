"""tracker — سجل تسوية (reconciliation) لصفقات التشغيل الحيّ، لا سجل نوايا (المرحلة 5).

⚠ قرار معماري حاسم: mt5_broker.market_order يرسل SL/TP **مع** الأمر نفسه (OCO
من طرف الوسيط) — فالصفقة تُغلَق داخل MT5 مباشرة، لا عبر استدعاء من orchestrator.
لذلك هذا الملف **يُسوّي (reconcile)** الحالة الفعلية من MT5 دورياً بدل تسجيل
"نية" الحلقة فقط. هذا هو المصدر الوحيد الموثوق لِـ:
    - المقاييس الحيّة الحقيقية (compute_live_metrics — يُعيد استخدام backtesting/metrics.py
      حرفياً لضمان منهجية قياس واحدة؛ بدونها أي مقارنة حيّ↔باكتست مقارنة تفاح بكمثرى).
    - تغذية KillSwitch.on_trade_closed (لا مكان آخر في النظام يعرف متى أُغلقت
      صفقة حيّة فعلياً — SL/TP ينفَّذان من طرف الوسيط بلا إخطار مباشر).
    - حالة الحلقة (loop_state) لأمان إعادة التشغيل — لا شيء يعيش في الذاكرة فقط،
      فإعادة تشغيل الجهاز أثناء اختبار مستقبلي يمتدّ أشهر أمر متوقَّع لا استثناء.

كل صفقة تُخزَّن بعمودين متوازيين: predicted_* (ما توقّعناه وقت القرار من
evaluate_pair) و actual_* (ما نفّذه الوسيط فعلياً). الفارق بينهما هو بالضبط ما
تقيسه بوابة المرحلة 5 — لا مجرّد PF نهائي.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src.backtesting.metrics import BacktestMetrics, compute_metrics
from src.execution.failsafe import KillSwitch

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket INTEGER UNIQUE NOT NULL,
    strategy_key TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction INTEGER NOT NULL,
    lots REAL NOT NULL,
    predicted_entry REAL,
    predicted_sl REAL,
    predicted_tp REAL,
    opened_at TEXT NOT NULL,
    actual_entry_price REAL,
    status TEXT NOT NULL DEFAULT 'open',
    actual_exit_price REAL,
    actual_exit_time TEXT,
    actual_pnl REAL,
    exit_reason TEXT
);
CREATE TABLE IF NOT EXISTS loop_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

HistoryFn = Callable[[int], list[dict]]


class LiveTracker:
    """سجل SQLite: تسوية الصفقات المفتوحة + حالة حلقة آمنة لإعادة التشغيل."""

    def __init__(self, db_path: Path, read_only: bool = False):
        """Args:
            read_only: للقرّاء (اللوحة/المستمع) — يتخطّى إنشاء المخطّط (DDL = قفل كتابة
                وجيز على قاعدة يكتبها البوت الحيّ كل 60ث، سبب تنازع "database is locked"
                في تدقيق 2026-07-08) ويفتح الاتصال بوضع قراءة فقط (mode=ro) فلا يأخذ
                قفل كتابة إطلاقاً. الكُتّاب (run_live/run_sniper) يبقون على الافتراضي
                False فينشئون المخطّط ويكتبون كالمعتاد — سلوكهم غير متغيّر بايتاً.
                ⚠ في وضع read_only يجب أن تكون القاعدة موجودة مسبقاً (المستدعي يتحقّق
                عبر .exists())، ولا تُستدعى دوال الكتابة (record_open/reconcile/set_state).
        """
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.executescript(_SCHEMA)
                conn.commit()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            # URI بوضع قراءة فقط — يمنع أي قفل كتابة على قاعدة البوت الحيّ.
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0)
        else:
            conn = sqlite3.connect(self.db_path, timeout=5.0)  # مهلة انتظار صريحة عند قفل الكاتب
        conn.row_factory = sqlite3.Row
        return conn

    # ─── فتح/تسوية الصفقات ──────────────────────────────────────────────
    def record_open(
        self,
        *,
        ticket: int,
        strategy_key: str,
        symbol: str,
        direction: int,
        lots: float,
        predicted_entry: Optional[float],
        predicted_sl: Optional[float],
        predicted_tp: Optional[float],
        actual_entry_price: Optional[float],
        opened_at: Optional[datetime] = None,
    ) -> None:
        """يُستدعى فور نجاح order_send — يحفظ ما 'توقّعناه' وقت القرار قبل أي تسوية لاحقة."""
        ts = (opened_at or datetime.now(timezone.utc)).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO trades (ticket, strategy_key, symbol, direction, lots, predicted_entry, "
                "predicted_sl, predicted_tp, opened_at, actual_entry_price, status) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,'open')",
                (ticket, strategy_key, symbol, direction, lots, predicted_entry,
                 predicted_sl, predicted_tp, ts, actual_entry_price),
            )
            conn.commit()

    def open_tickets(self) -> list[int]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT ticket FROM trades WHERE status='open'").fetchall()
        return [int(r["ticket"]) for r in rows]

    def reconcile(self, history_fn: HistoryFn, kill_switch: Optional[KillSwitch] = None) -> list[int]:
        """يفحص كل صفقة 'open' مسجَّلة، ويُسوّيها إن أغلقها الوسيط فعلياً (SL/TP broker-side).

        history_fn(ticket) -> deals بنفس شكل MT5Broker.position_deals (قائمة قواميس
        بمفاتيح entry/price/time/profit/commission/swap/reason). حُقنت كدالة لا
        كائن MT5 مباشر — يسمح بالاختبار الكامل بلا اتصال حيّ.

        يُغذّي kill_switch.on_trade_closed بالربح/الخسارة الفعلي (شامل العمولة
        والسواب) — الاستدعاء الوحيد في كامل النظام الذي يعرف متى أُغلقت صفقة
        حيّة فعلياً، فلا بديل عنه لتفعيل عدّاد الخسائر المتتالية حيّاً.

        يُعيد قائمة التذاكر التي أُغلقت في هذا الاستدعاء (فارغة إن لا جديد).
        """
        closed_now: list[int] = []
        for ticket in self.open_tickets():
            deals = history_fn(ticket)
            out_deals = [d for d in deals if d.get("entry") == 1]  # DEAL_ENTRY_OUT
            if not out_deals:
                continue  # لا تزال مفتوحة فعلياً على الوسيط
            out = out_deals[-1]
            total_pnl = sum(
                d.get("profit", 0.0) + d.get("commission", 0.0) + d.get("swap", 0.0) for d in deals
            )
            exit_time = datetime.fromtimestamp(out["time"], tz=timezone.utc).isoformat()
            with closing(self._connect()) as conn:
                conn.execute(
                    "UPDATE trades SET status='closed', actual_exit_price=?, actual_exit_time=?, "
                    "actual_pnl=?, exit_reason=? WHERE ticket=?",
                    (out["price"], exit_time, total_pnl, out.get("reason", "unknown"), ticket),
                )
                conn.commit()
            closed_now.append(ticket)
            if kill_switch is not None:
                kill_switch.on_trade_closed(total_pnl)
        return closed_now

    # ─── مقاييس حيّة ─────────────────────────────────────────────────────
    def closed_trades_frame(self, strategy_key: Optional[str] = None) -> pd.DataFrame:
        """صفقات مُغلقة فعلياً (actual_*) — لا المُتوقَّعة. عمود pnl جاهز لـ compute_metrics."""
        query = "SELECT * FROM trades WHERE status='closed'"
        params: tuple = ()
        if strategy_key:
            query += " AND strategy_key=?"
            params = (strategy_key,)
        query += " ORDER BY actual_exit_time ASC"
        with closing(self._connect()) as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df = df.rename(columns={"actual_pnl": "pnl"})
        return df

    def compute_live_metrics(
        self, initial_capital: float, strategy_key: Optional[str] = None
    ) -> BacktestMetrics:
        """يُعيد استخدام backtesting/metrics.py حرفياً — منهجية قياس واحدة للباكتست
        والحيّ، وإلا أصبحت أي مقارنة حيّ↔باكتست مقارنة تفاح بكمثرى."""
        df = self.closed_trades_frame(strategy_key)
        return compute_metrics(df, initial_capital)

    # ─── حالة الحلقة (استئناف آمن بعد إعادة تشغيل/انقطاع) ──────────────
    def get_state(self, key: str) -> Optional[str]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM loop_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_state(self, key: str, value: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO loop_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            conn.commit()


def deviation_warning(
    live: BacktestMetrics, reference_pf: float, min_trades: int = 20, tolerance: float = 0.35
) -> Optional[str]:
    """يقارن PF الحيّ بمرجع الباكتست — إنذار مبكر لِـ repaint/فيد/تنفيذ (خطة المرحلة 5:
    "انحراف حيّ عن الباكتست = علامة إنذار"). لا يحكم قبل min_trades — عيّنة صغيرة ضجيج لا إشارة.
    """
    if live.num_trades < min_trades:
        return None
    if live.profit_factor != live.profit_factor:  # NaN (لا خسائر بعد أو لا صفقات)
        return None
    deviation = abs(live.profit_factor - reference_pf) / reference_pf
    if deviation > tolerance:
        return (
            f"⚠ انحراف PF الحيّ ({live.profit_factor:.2f}) عن مرجع الباكتست "
            f"({reference_pf:.2f}) يتجاوز {tolerance:.0%} — تحقّق من الفيد/التنفيذ/repaint."
        )
    return None
