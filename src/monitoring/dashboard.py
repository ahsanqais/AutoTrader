"""dashboard — لوحة Streamlit لمراقبة الاختبار المستقبلي حيّاً (المرحلة 5).

طبقة عرض فقط — لا تتخذ قرارات ولا ترسل أوامر: تقرأ من قواعد تسوية LiveTracker
(live_trades.db / sniper_trades.db) وسجلّ الخدمة، واستثناء وحيد للقراءة فقط:
مؤشر اتجاه السوق يسحب شموع H1 من MT5 (copy_rates — قراءة سوقية صرفة، مخبَّأة
5 دقائق، معزولة بـ try/except فلا تمسّ اللوحة إن غاب MT5). آمنة للتشغيل أثناء
الحلقات الحيّة نفسها.

الاستخدام:
    venv\\Scripts\\python.exe -m streamlit run src/monitoring/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import settings  # noqa: E402
from src.monitoring.tracker import LiveTracker, deviation_warning  # noqa: E402
from src.strategies.registry import load_strategies  # noqa: E402

DB_PATH = settings.results_dir / "live_trades.db"
SNIPER_DB_PATH = settings.results_dir / "sniper_trades.db"
SNIPER_CONTROL_PATH = Path(__file__).resolve().parent.parent.parent / "sniper_control.txt"
LIVE_LOG_PATH = settings.results_dir / "run_live.log"
HEARTBEAT_FRESH_S = 180    # نبضة أحدث من 3 دقائق = الخدمة تعمل (تكرارها كل ~60ث)
HEARTBEAT_STALE_S = 600

st.set_page_config(page_title="Auto Trader — الاختبار المستقبلي", page_icon="📈", layout="wide")


def _load_strategy_reference(strategy_key: str) -> dict:
    strategies = load_strategies()
    entry = strategies.get(strategy_key)
    if entry is None:
        return {}
    return entry.raw.get("gate_zero", {})


def _kill_switch_state(tracker: LiveTracker, strategy_key: str, symbol: str) -> dict | None:
    raw = tracker.get_state(f"kill_switch:{strategy_key}:{symbol}")
    return json.loads(raw) if raw else None


def _equity_curve(trades: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["time", "equity"])
    ordered = trades.sort_values("actual_exit_time")
    equity = initial_capital + ordered["pnl"].cumsum()
    return pd.DataFrame({"time": pd.to_datetime(ordered["actual_exit_time"]), "equity": equity})


# ─────────────────────────────────────────────────────────────────────────
# الأقسام العلوية الجديدة — عرض فقط، كل قسم معزول بـ try/except خاص:
# أي فشل يظهر كتحذير داخل قسمه ولا يمسّ بقية اللوحة أو أي بوت يعمل.
# ─────────────────────────────────────────────────────────────────────────
def _log_tail(path: Path, max_bytes: int = 20_000) -> str:
    """آخر جزء من سجلّ الخدمة — قراءة ذيل فقط (الملف قد يكون كبيراً)."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        return f.read().decode("utf-8", errors="replace")


def _render_mfs_status() -> None:
    st.subheader("🤖 حالة بوت MFS الحي")
    try:
        import time as _time

        if not LIVE_LOG_PATH.exists():
            st.warning("لا سجلّ خدمة بعد (run_live.log غير موجود) — الخدمة لم تعمل على هذا الجهاز.")
            return

        age_s = _time.time() - LIVE_LOG_PATH.stat().st_mtime
        cols = st.columns(4)
        with cols[0]:
            if age_s < HEARTBEAT_FRESH_S:
                st.success(f"🟢 **يعمل** — آخر نبضة قبل {age_s:.0f}ث")
            elif age_s < HEARTBEAT_STALE_S:
                st.warning(f"🟡 متأخر — آخر نبضة قبل {age_s / 60:.1f} دقيقة")
            else:
                st.error(f"🔴 متوقف على الأرجح — آخر نبضة قبل {age_s / 3600:.1f} ساعة")

        # إعدادات التشغيل من آخر سطر [start] في ذيل السجل
        tail = _log_tail(LIVE_LOG_PATH)
        start_lines = [ln for ln in tail.splitlines() if ln.startswith("[start]")]
        mode_txt = "—"
        if start_lines:
            last_start = start_lines[-1]
            live_mode = "dry_run=False" in last_start
            with_ai = "with_ai=True" in last_start
            mode_txt = ("تنفيذ فعلي (Demo)" if live_mode else "Dry-Run") + (" + فيتو AI" if with_ai else "")
        cols[1].metric("وضع التشغيل", mode_txt)

        # آخر شمعة مُعالَجة + حالة kill switch من قاعدة التسوية (قراءة فقط، دون إنشائها إن غابت)
        last_bar_txt, ks_txt = "—", "—"
        if DB_PATH.exists():
            tracker = LiveTracker(DB_PATH, read_only=True)  # قارئ — لا يقفل قاعدة البوت الحيّ
            last_bar = tracker.get_state("last_bar:MFS:XAUUSD.sd")
            if last_bar:
                last_bar_txt = last_bar.replace("T", " ").replace("+00:00", "")
            ks = _kill_switch_state(tracker, "MFS", "XAUUSD.sd")
            if ks is not None:
                ks_txt = f"🛑 مُطلَق" if ks.get("triggered") else f"✅ سليم (Equity {ks.get('last_equity', 0):.0f})"
        cols[2].metric("آخر شمعة H1 مُعالَجة", last_bar_txt, help="بتوقيت خادم الوسيط")
        cols[3].metric("Kill Switch", ks_txt)
    except Exception as exc:  # noqa: BLE001 — عزل صارم
        st.warning(f"تعذّر قراءة حالة MFS (بقية اللوحة غير متأثرة): {exc}")


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_h1_bars(symbol: str) -> pd.DataFrame | None:
    """سحب H1 للقراءة فقط (مخبَّأ 5 دقائق — لا ضغط على MT5 مع كل إعادة رسم).

    درس التوقيت مطبَّق: هامش أمامي (+12h) ثم إسقاط الشمعة قيد التكوين.
    يعيد None بصمت إن غاب MT5 — العرض يتكفّل بالرسالة.
    """
    try:
        from datetime import datetime, timedelta, timezone

        from src.execution.mt5_client import MT5Client

        end = datetime.now(timezone.utc)
        with MT5Client() as client:
            df = client.copy_rates(symbol, "H1", end - timedelta(days=60), end + timedelta(hours=12))
        return df.iloc[:-1]
    except Exception:  # noqa: BLE001
        return None


def _render_market_trend(symbol: str = "XAUUSD.sd") -> None:
    st.subheader(f"🧭 اتجاه السوق — {symbol}")
    try:
        from src.strategies.indicators import core

        df = _fetch_h1_bars(symbol)
        if df is None or len(df) < 220:
            st.info("تعذّر سحب بيانات كافية من MT5 حالياً — المؤشر غير متاح (لا يؤثر على البوتات).")
            return

        close = df["close"]
        ema50 = core.ema(close, 50).iloc[-1]
        ema200 = core.ema(close, 200).iloc[-1]
        # Efficiency Ratio على 120 شمعة — مقياس نظافة الترند (عتبة 0.10 من معايرتنا المقاسة:
        # وسيط ER عند K=120 ≈ 0.088 عبر الرموز؛ فوقه = حركة أنظف من المعتاد)
        K = 120
        er = abs(close.iloc[-1] - close.iloc[-1 - K]) / close.diff().abs().iloc[-K:].sum()
        atr_series = core.atr(df["high"], df["low"], close, 14)
        atr_now = atr_series.iloc[-1]
        atr_base = core.sma(atr_series, 100).iloc[-1]

        if er >= 0.10 and ema50 > ema200:
            badge, desc = st.success, f"📈 **صاعد** (ER={er:.2f} — حركة أنظف من المعتاد)"
        elif er >= 0.10 and ema50 < ema200:
            badge, desc = st.error, f"📉 **هابط** (ER={er:.2f} — حركة أنظف من المعتاد)"
        else:
            badge, desc = st.warning, f"↔ **عرضي/متذبذب** (ER={er:.2f} دون عتبة 0.10)"

        cols = st.columns([2, 1, 1, 1])
        with cols[0]:
            badge(desc)
            vol_state = "⚡ عاصف" if atr_now >= 2.0 * atr_base else ("🌊 نشط" if atr_now >= 1.3 * atr_base else "😴 هادئ")
            st.caption(f"التقلب: {vol_state} (ATR الآن {atr_now:.2f} مقابل متوسطه {atr_base:.2f}) — "
                       f"آخر شمعة مُغلقة: {df.index[-1].strftime('%m-%d %H:%M')} بتوقيت الخادم")
        cols[1].metric("السعر", f"{close.iloc[-1]:.2f}")
        cols[2].metric("EMA50", f"{ema50:.2f}")
        cols[3].metric("EMA200", f"{ema200:.2f}")

        recent = df.iloc[-120:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recent.index, y=recent["close"], mode="lines", name="الإغلاق",
                                 line=dict(width=2)))
        fig.add_trace(go.Scatter(x=recent.index, y=core.ema(close, 50).iloc[-120:], mode="lines",
                                 name="EMA50", line=dict(width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=recent.index, y=core.ema(close, 200).iloc[-120:], mode="lines",
                                 name="EMA200", line=dict(width=1, dash="dash")))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.1), xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:  # noqa: BLE001 — عزل صارم
        st.warning(f"تعذّر حساب اتجاه السوق (بقية اللوحة غير متأثرة): {exc}")


# ─────────────────────────────────────────────────────────────────────────
# قسم القنّاص شبه الآلي — إضافة معزولة كلياً: أي فشل هنا يظهر كتحذير داخل
# قسمه فقط ولا يمسّ عرض MFS أبداً (تحذير المستخدم الهندسي الصارم).
# ─────────────────────────────────────────────────────────────────────────
def _read_sniper_control() -> str:
    """نفس دلالات run_sniper.read_control بالضبط — غياب الملف/أي محتوى آخر = ACTIVE."""
    try:
        content = SNIPER_CONTROL_PATH.read_text(encoding="utf-8").strip().upper()
        return "PAUSED" if content.startswith("PAUSED") else "ACTIVE"
    except FileNotFoundError:
        return "ACTIVE"
    except Exception:
        return "ACTIVE"


def _write_sniper_control(state: str) -> None:
    SNIPER_CONTROL_PATH.write_text(state + "\n", encoding="utf-8")


def _render_sniper_section() -> None:
    st.divider()
    st.header("🎯 القنّاص شبه الآلي (SNIPER)")
    try:
        # ── مفتاح التحكم: الحالة + زر التبديل ──
        state = _read_sniper_control()
        col_state, col_btn, col_info = st.columns([1, 1, 2])
        with col_state:
            if state == "ACTIVE":
                st.success("✅ الحالة: **ACTIVE**")
            else:
                st.warning("⏸ الحالة: **PAUSED**")
        with col_btn:
            if state == "ACTIVE":
                if st.button("⏸ إيقاف مؤقت (Pause)", use_container_width=True, type="primary"):
                    _write_sniper_control("PAUSED")
                    st.rerun()
            else:
                if st.button("▶ تفعيل (Activate)", use_container_width=True, type="primary"):
                    _write_sniper_control("ACTIVE")
                    st.rerun()
        with col_info:
            st.caption(
                "PAUSED = لا صفقات جديدة، **والملاحقة (Trailing) والتسوية تستمران لحماية "
                f"المفتوح**. الملف: `{SNIPER_CONTROL_PATH.name}` — الخدمة تلتقط التغيير خلال ≤30 ثانية "
                "وتُرسل تنبيه تحوّل حالة على Telegram."
            )

        # ── سجل صفقات القنّاص ──
        if not SNIPER_DB_PATH.exists():
            st.info("لا قاعدة بيانات للقنّاص بعد — شغّل scripts/run_sniper.py أولاً.")
            return
        sniper_tracker = LiveTracker(SNIPER_DB_PATH, read_only=True)
        sniper_trades = sniper_tracker.closed_trades_frame(strategy_key="SNIPER")
        sniper_open = sniper_tracker.open_tickets()

        s_cols = st.columns(4)
        s_cols[0].metric("صفقات مُغلقة", len(sniper_trades))
        s_cols[1].metric("مفتوحة الآن", len(sniper_open))
        if not sniper_trades.empty:
            s_cols[2].metric("صافي الربح", f"{sniper_trades['pnl'].sum():+.2f}$")
            wins = (sniper_trades["pnl"] > 0).sum()
            s_cols[3].metric("Win Rate", f"{100 * wins / len(sniper_trades):.0f}%")

        if sniper_trades.empty:
            st.text("لا صفقات مُغلقة للقنّاص بعد — السجل سيظهر هنا فور أول إغلاق (آلي أو يدوي منك).")
        else:
            display_cols = [
                "ticket", "opened_at", "direction", "lots",
                "predicted_entry", "actual_entry_price",
                "predicted_sl", "predicted_tp", "actual_exit_price",
                "actual_exit_time", "pnl", "exit_reason",
            ]
            st.dataframe(
                sniper_trades[display_cols].sort_values("actual_exit_time", ascending=False),
                use_container_width=True,
            )
        if sniper_open:
            st.caption("تذاكر مفتوحة حالياً: " + ", ".join(str(t) for t in sniper_open))
    except Exception as exc:  # noqa: BLE001 — عزل صارم: قسم القنّاص لا يُسقط لوحة MFS أبداً
        st.error(f"تعذّر عرض قسم القنّاص (لوحة MFS غير متأثرة): {exc}")


def main() -> None:
    st.title("📈 Auto Trader — لوحة الاختبار المستقبلي (المرحلة 5)")
    st.caption(f"قاعدة البيانات: `{DB_PATH}`")

    # ─── الأقسام العلوية: نبضة البوت الحي + اتجاه السوق (عرض فقط، معزولان) ───
    _render_mfs_status()
    _render_market_trend("XAUUSD.sd")
    st.divider()

    if not DB_PATH.exists():
        st.warning("لا قاعدة بيانات بعد — شغّل scripts/run_live.py أولاً ليبدأ تسجيل الصفقات.")
        _render_sniper_section()  # قسم القنّاص مستقل عن قاعدة MFS
        return

    if st.sidebar.button("🔄 تحديث"):
        st.rerun()

    strategy_key = st.sidebar.selectbox("الاستراتيجية", ["MFS", "SRB_v3", "MRS"], index=0)
    symbol = st.sidebar.text_input("الرمز", value="XAUUSD.sd")
    initial_capital = st.sidebar.number_input("رأس المال المرجعي (لمنحنى equity)", value=10_000.0, step=100.0)

    tracker = LiveTracker(DB_PATH, read_only=True)  # اللوحة قارئة فقط
    trades = tracker.closed_trades_frame(strategy_key=strategy_key)
    open_tickets = tracker.open_tickets()

    # ─── بوابة الانتقال للحيّ (خطة المرحلة 5) ──────────────────────────
    reference = _load_strategy_reference(strategy_key)
    reference_pf = reference.get("python_pf_at_max_lookback")

    st.subheader("بوابة الانتقال إلى المرحلة 6 (الإطلاق الحيّ)")
    min_trades = settings.min_trades_for_judgment
    gate_cols = st.columns(3)
    gate_cols[0].metric("صفقات حيّة مُغلقة", len(trades), help=f"العتبة: ≥ {min_trades}")
    gate_cols[1].metric("صفقات مفتوحة الآن", len(open_tickets))
    if reference_pf is not None:
        gate_cols[2].metric("مرجع الباكتست (PF)", f"{reference_pf:.2f}")
    else:
        gate_cols[2].metric("مرجع الباكتست (PF)", "—")

    if len(trades) < min_trades:
        st.info(
            f"لم تُستوفَ بعد عيّنة الحكم ({len(trades)}/{min_trades} صفقة). "
            "أي مقياس أدناه إرشادي فقط حتى اكتمالها — دستور §2.1."
        )

    # ─── حالة Kill Switch ────────────────────────────────────────────
    ks_state = _kill_switch_state(tracker, strategy_key, symbol)
    st.subheader("Kill Switch")
    if ks_state is None:
        st.info("لا حالة محفوظة بعد لهذا الزوج — لم تُشغَّل الحلقة الحيّة عليه بعد.")
    elif ks_state["triggered"]:
        st.error(f"🛑 مُطلَق: {ks_state['reason']} — يتطلّب reset() يدوياً بعد مراجعة السبب.")
    else:
        st.success("✅ يعمل بشكل طبيعي")
    if ks_state is not None:
        ks_cols = st.columns(4)
        ks_cols[0].metric("Equity الحالي", f"{ks_state['last_equity']:.2f}")
        ks_cols[1].metric("قمة Equity", f"{ks_state['peak_equity']:.2f}")
        ks_cols[2].metric("بداية اليوم", f"{ks_state['day_start_equity']:.2f}")
        ks_cols[3].metric("خسائر متتالية", ks_state["consecutive_losses"])

    # ─── مقاييس حيّة مقابل الباكتست ───────────────────────────────────
    st.subheader("الأداء الحيّ مقابل الباكتست")
    live_metrics = tracker.compute_live_metrics(initial_capital, strategy_key=strategy_key)

    if live_metrics.num_trades == 0:
        st.info("لا صفقات مُغلقة فعلياً بعد لهذه الاستراتيجية.")
    else:
        m_cols = st.columns(4)
        m_cols[0].metric("Profit Factor", f"{live_metrics.profit_factor:.2f}")
        m_cols[1].metric("Max Drawdown", f"{live_metrics.max_drawdown_pct * 100:.1f}%")
        m_cols[2].metric("Expectancy", f"{live_metrics.expectancy:.2f}")
        m_cols[3].metric("Win Rate", f"{live_metrics.win_rate * 100:.1f}%")

        if reference_pf is not None:
            warning = deviation_warning(live_metrics, reference_pf)
            if warning:
                st.warning(warning)
            else:
                st.success(f"لا انحراف يُذكر عن مرجع الباكتست ({reference_pf:.2f}).")

        st.text(live_metrics.summary())

        # ─── منحنى Equity ──────────────────────────────────────────
        curve = _equity_curve(trades, initial_capital)
        if not curve.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=curve["time"], y=curve["equity"], mode="lines", name="Equity حيّ"))
            fig.update_layout(
                title="منحنى Equity (من الصفقات المُغلقة فعلياً)",
                xaxis_title="الوقت", yaxis_title="Equity",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

    # ─── سجل الصفقات ──────────────────────────────────────────────────
    st.subheader("سجل الصفقات المُغلقة")
    if trades.empty:
        st.text("لا صفقات مُغلقة بعد.")
    else:
        display_cols = [
            "ticket", "opened_at", "direction", "lots",
            "predicted_entry", "actual_entry_price",
            "predicted_sl", "predicted_tp", "actual_exit_price",
            "actual_exit_time", "pnl", "exit_reason",
        ]
        st.dataframe(trades[display_cols].sort_values("actual_exit_time", ascending=False), use_container_width=True)

    if open_tickets:
        st.subheader("صفقات مفتوحة حالياً (لم تُسوَّ بعد)")
        st.text(", ".join(str(t) for t in open_tickets))

    # ─── قسم القنّاص شبه الآلي (معزول — لا يمسّ ما فوقه) ─────────────────
    _render_sniper_section()


if __name__ == "__main__":
    main()
