# AutoTrader — Developer & Researcher Guide / دليل المطوّر والباحث

> English first, [العربية في الأسفل](#الدليل-العربي).

---

## 1. What is this?

AutoTrader is a complete algorithmic trading system for **XAUUSD (gold) on MetaTrader 5**, built in six phases over an intensive research program. It ships with:

- A **custom event-driven backtest engine** — next-bar-open entries, broker-side OCO (SL/TP) resolved through M1 data or an explicitly *pessimistic* fallback (never silent optimism).
- **Pine-Script-parity indicators** — hand-written to match TradingView's `ta.*` semantics exactly (EMA seeding, Wilder RMA, etc.), validated against real TradingView exports. This is why backtest numbers here can be compared 1:1 with a TradingView chart.
- The **edge-precheck methodology** (the most valuable part of this repo): before any strategy class is written, its core claim is reduced to a measurable conditional expectation and tested against a *pre-registered* statistical gate (event count ≥ 30, net-of-costs mean > 0, bootstrap CI90 lower bound > 0, in-sample only). If the raw effect doesn't exist, the idea is archived at the cost of ~2 minutes of compute instead of a week of engineering. See `scripts/edge_precheck*.py` and the `*_report.md` files for five real examples that each killed an idea.
- An **AI veto layer** — DeepSeek reads price statistics (never news it doesn't have) and may only *block* a signal, never open one.
- A **restart-safe live runner** with kill switch, position sizing from risk %, and full reconciliation against real MT5 deal history.
- **Telegram bot + Streamlit dashboard** for monitoring.

**The honest result:** one strategy (MFS — trend-following, gold H1) survived every gate with PF ≈ 1.9. Roughly 90 pre-registered gates across mean-reversion, breakout, pullback, news-expansion, overnight-drift, and pivot-bounce families all failed — and every failure report is included. Please read them before "improving" an archived idea; the evidence is stronger than intuition.

## 2. Architecture

```
src/
├── strategies/          # Phase 1 — strategies + indicators
│   ├── indicators/      #   core.py = Pine-parity primitives (EMA/RMA/RSI/ATR/…)
│   │   └── pivot_sr.py  #   pivot/zigzag detection (non-repainting, confirmed after N bars)
│   ├── base.py          #   BaseStrategy ABC (Signal, TradeSetup, optional hooks)
│   ├── mfs.py           #   ★ THE surviving strategy (port of tools/first/mfs_v2.pine)
│   ├── srb.py, mrs.py   #   archived strategies (kept as evidence + examples)
│   ├── breakout.py      #   archived
│   └── semi_auto_sniper.py  # archived (was a deliberate live cost-stress experiment)
├── backtesting/         # Phase 2 — engine.py, metrics.py, optimize.py (Optuna + walk-forward)
├── ai_engine/           # Phase 3 — deepseek_client, context (price-stats only), calendar, sentiment
├── execution/           # Phase 4 — mt5_client, mt5_broker, risk.py, failsafe.py (KillSwitch)
├── monitoring/          # Phase 5/6 — tracker.py (SQLite reconciliation), dashboard.py, telegram_listener.py
├── orchestrator.py      # pure decision fn (evaluate_pair) + side-effecting execute fn
└── config.py            # pydantic-settings — everything comes from .env

scripts/                 # runnable entry points (backtests, prechecks, live loop, health check)
config/                  # strategies.yaml (the strategy registry incl. verdicts), symbols.yaml
knowledge/               # the "engineering constitution" governing research discipline
tools/                   # original Pine Script sources (MFS/SRB/MRS)
tests/                   # 212 pytest tests, no network/MT5 needed for the pure-logic ones
*.md (root)              # the research reports — every archived idea's evidence
```

Key design rules you should keep if you extend this:
1. **The engine never lies optimistically.** Ambiguous same-bar SL+TP hits resolve via M1 or pessimistically.
2. **AI is veto-only and detachable.** `apply_ai_veto(decision, context=None)` passes through unchanged.
3. **Nothing goes live without passing pre-registered gates** (PF ≥ 1.2 OOS, sample-size floors, ±20% parameter-neighborhood robustness). One deliberate exception is documented in `config/strategies.yaml` as `executive_override` — labeled honestly, never re-framed as validated.
4. **Regime-filter thresholds are fixed a priori, never given to the optimizer** (otherwise Optuna retroactively deletes the worst historical periods).

## 3. Requirements & installation

- **Windows** (the `MetaTrader5` Python package is Windows-only)
- **Python 3.12**
- A **MetaTrader 5 terminal** installed and logged into a broker account (start with demo!)

```bash
cd AutoTrader_OpenSource
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Fill `.env`:

| Key | What it is |
|---|---|
| `DEEPSEEK_API_KEY` | optional — only needed for the AI veto / `--with-ai` flags |
| `MT5_LOGIN` / `MT5_PASSWORD` / `MT5_SERVER` | your MT5 account (demo first!) |
| `MT5_PATH` | path to `terminal64.exe` |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | optional — create a bot via @BotFather, then run `scripts/telegram_setup.py` to discover your chat id |
| `MAX_RISK_PER_TRADE` / `MAX_DAILY_LOSS` / `MAX_DRAWDOWN` | risk limits enforced by sizing + KillSwitch |

Verify the toolchain (no orders sent):

```bash
venv\Scripts\python -m pytest tests -q          # 212 tests, pure logic
venv\Scripts\python scripts\verify_broker.py     # MT5 connectivity check
venv\Scripts\python scripts\system_check.py      # full 13-point health check
```

**Broker gotcha #1:** on some brokers every plain symbol (`XAUUSD`) is *data-only* and the tradeable twin has a suffix (`XAUUSD.sd`) **with a genuinely different price history**. Always check `trade_mode` via `symbols_get()` before assuming.

**Broker gotcha #2:** MT5 server clocks are typically UTC+2/+3. If you pull bars with `copy_rates_range` using true-UTC end times, the newest bars are silently missing. The runners here add a forward margin and drop the forming bar — keep that pattern.

## 4. Running the backtest engine

The canonical entry point is **gate zero** — the reproduction gate for MFS:

```bash
venv\Scripts\python scripts\gate_zero.py --months 12
# add --use-m1 for M1-resolved OCO fills (needs M1 history depth)
```

Other examples:

```bash
venv\Scripts\python scripts\run_srb.py --symbol EURGBP --timeframe M15 --months 30
venv\Scripts\python scripts\run_mrs.py            # archived mean-reversion example
```

Programmatic use:

```python
from src.backtesting.engine import BacktestEngine, BacktestConfig
from src.strategies.mfs import MFSStrategy

engine = BacktestEngine(BacktestConfig(...))
result = engine.run(MFSStrategy(), df_h1)   # df from MT5Client.copy_rates()
```

Optimization (`src/backtesting/optimize.py`) wraps Optuna with **walk-forward windows and decision gates** (min trades, PF floor, DD ceiling, neighborhood robustness). Do not bypass the gates; they are the reason this repo contains one honest strategy instead of ten curve-fit ones.

**Before building any new strategy, copy the edge-precheck pattern:** take one of `scripts/edge_precheck_tpc.py` / `edge_precheck_swing_ratio.py` as a template, write your gate down *before* looking at any number, run it on in-sample data only, and archive the idea without regret if it fails. This discipline is the project's real edge.

## 5. Live bot & Telegram listener

> ⚠ **READ FIRST:** dry-run is the default everywhere. `--live` sends real orders. Use a **demo account** until you have months of forward-test evidence. The KillSwitch (daily-loss / total-DD / consecutive-loss triggers) is **sticky** — it never auto-resets by design.

**Live loop** (bar-close-synced, restart-safe — state lives in SQLite, not memory):

```bash
venv\Scripts\python scripts\run_live.py                 # dry-run (default)
venv\Scripts\python scripts\run_live.py --live --with-ai  # armed + AI veto
```

For unattended operation use `scripts\run_live_service.bat` (self-restarting wrapper, logs to `data/results/run_live.log`) registered as a Windows Scheduled Task — use PowerShell's `Register-ScheduledTask` with typed parameters (`New-ScheduledTaskAction -Execute ...`); `schtasks /tr` mangles paths containing spaces.

**Telegram listener** (separate read-only monitoring service — it never opens trades):

```bash
venv\Scripts\python scripts\telegram_setup.py            # one-time: discover your chat_id
venv\Scripts\python -m src.monitoring.telegram_listener  # start the bot
```

Commands: `/status` (trend/volatility read), `/report` (equity + open positions), `/close <ticket>`, `/kill` + `/kill_confirm` (emergency flatten-and-stop, two-step), `/alerts` (toggle EMA-cross / drawdown / daily-report alerts). Security: it answers **only** your `TELEGRAM_CHAT_ID` and drains stale commands on startup so an old `/kill` can never fire.

**Dashboard:**

```bash
venv\Scripts\python -m streamlit run src/monitoring/dashboard.py
```

## 6. Known limitations & honest notes

- **MT5 server time ≠ UTC** (see gotcha #2). The codebase is internally consistent about it; if you change the convention, re-run gate zero.
- **M1 history is shallow on many brokers** (~weeks). Backtests older than that fall back to pessimistic OCO resolution.
- **The AI layer has no news feed** and its prompt says so explicitly. `sentiment.py` can bridge to an external TradingAgents install (set `TRADINGAGENTS_REPO`), but it's an unwired prototype.
- **Mean-reversion ceiling:** four independent mean-reversion implementations all landed at PF ≈ 1.0–1.1 on this class of retail feeds. The ceiling appears to be the *pattern*, not the implementation. The reports have the details.
- The `semi_auto_sniper` strategy is archived and was **never statistically validated** — it exists because its owner deliberately ran it live as a cost-bleed experiment. Its registry entry says exactly that.

## 7. Disclaimer

This repository is educational/research material, **not investment advice**. Leveraged trading can result in the loss of all invested capital. Past backtest performance does not guarantee future results. You alone are responsible for anything you deploy.

---

<a name="الدليل-العربي"></a>
# الدليل العربي

## ١. ما هذا المشروع؟

نظام تداول خوارزمي متكامل للذهب (XAUUSD) على MetaTrader 5، بُني على ست مراحل ضمن برنامج بحثي منضبط. يتضمن:

- **محرك باكتست مخصص** (event-driven): دخول عند افتتاح الشمعة التالية، وحسم SL/TP المتزامنين عبر بيانات M1 أو تراجع **متشائم** صريح — المحرك لا يجامل أبداً.
- **مؤشرات بمطابقة Pine Script**: مكتوبة يدوياً لتطابق دلالات TradingView حرفياً (تمهيد EMA، RMA/Wilder…) — مُثبتة مقابل تصدير حقيقي من TradingView، ولهذا تُقارن أرقام الباكتست هنا مباشرة مع الشارت.
- **منهجية فحص الحافة المسبق** (أثمن ما في المستودع): قبل كتابة أي استراتيجية، يُختزل ادعاؤها الجوهري إلى توقّع شرطي قابل للقياس ويُختبر ضد بوابة إحصائية **مُسجَّلة قبل رؤية أي رقم** (عدد أحداث ≥30، متوسط صافٍ بعد التكاليف >0، حد CI90 الأدنى >0). إن غاب الأثر الخام، تُؤرشف الفكرة بكلفة دقيقتي حساب بدل أسبوع بناء. راجع `scripts/edge_precheck*.py` والتقارير `*_report.md` — خمسة أمثلة حقيقية قتلت خمس أفكار.
- **طبقة فيتو ذكاء اصطناعي**: DeepSeek يقرأ إحصائيات سعرية فقط (ولا يتظاهر بمعرفة الأخبار)، ويحق له **منع** إشارة فقط — لا يفتح صفقة أبداً.
- **حلقة تشغيل حي آمنة لإعادة التشغيل** مع KillSwitch وتحجيم مراكز من نسبة المخاطرة وتسوية كاملة مقابل سجل صفقات MT5 الفعلي.
- **بوت Telegram + لوحة Streamlit** للمراقبة.

**النتيجة بصدق:** استراتيجية واحدة (MFS — تتبّع ترند على ذهب H1) نجت من كل البوابات بـ PF≈1.9. نحو ٩٠ بوابة مُسجَّلة مسبقاً عبر عائلات الارتداد والاختراق والتراجع وانفجار الأخبار والانجراف الليلي ومحاور S/R **فشلت كلها** — وكل تقرير فشل مضمَّن عمداً. اقرأها قبل «تحسين» أي فكرة مؤرشفة؛ الدليل أقوى من الحدس.

## ٢. البنية

راجع الشجرة في القسم الإنجليزي أعلاه (القسم 2). القواعد الأربع الذهبية إن أردت التوسعة:
1. المحرك لا يكذب بتفاؤل — الغموض يُحسم متشائماً.
2. الذكاء الاصطناعي فيتو-فقط وقابل للفصل كلياً.
3. لا شيء يذهب للتشغيل الحي دون بوابات مُسجَّلة مسبقاً (PF≥1.2 خارج العيّنة، حد أدنى للعينة، متانة ±20% في جوار المعاملات).
4. عتبات فلاتر النظام تُثبَّت مسبقاً ولا تُعطى للمُحسِّن أبداً (وإلا حذف Optuna أسوأ الفترات التاريخية بأثر رجعي).

## ٣. المتطلبات والتثبيت

- **Windows** (حزمة `MetaTrader5` تعمل على Windows فقط) + **Python 3.12** + منصة MT5 مسجّلة دخول (ابدأ بحساب **تجريبي**!).

```bash
cd AutoTrader_OpenSource
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env    # ثم املأ المفاتيح — جدول الشرح في القسم الإنجليزي ٣
```

تحقّق قبل أي شيء:

```bash
venv\Scripts\python -m pytest tests -q          # 212 اختباراً — منطق صرف بلا شبكة
venv\Scripts\python scripts\verify_broker.py     # فحص جسر MT5
venv\Scripts\python scripts\system_check.py      # فحص صحة شامل (13 نقطة)
```

**فخّان شائعان لدى الوسطاء:** (١) بعض الوسطاء يجعلون الرمز العادي (`XAUUSD`) للبيانات فقط والتوأم القابل للتداول بلاحقة (`XAUUSD.sd`) **بتاريخ أسعار مختلف فعلاً** — افحص `trade_mode` دائماً. (٢) ساعة خادم MT5 عادة UTC+2/+3: سحب الشموع بنهاية UTC حقيقية يُسقط أحدث الشموع بصمت — سكربتات هذا المستودع تضيف هامشاً أمامياً وتُسقط الشمعة المتكوّنة؛ حافظ على هذا النمط.

## ٤. تشغيل محرك الباكتست

```bash
venv\Scripts\python scripts\gate_zero.py --months 12    # بوابة الصفر — إعادة إنتاج نتيجة MFS
venv\Scripts\python scripts\run_srb.py --symbol EURGBP --timeframe M15 --months 30
```

التحسين في `src/backtesting/optimize.py` يغلّف Optuna بنوافذ walk-forward وبوابات قرار — **لا تتجاوز البوابات**؛ هي سبب احتواء المستودع على استراتيجية صادقة واحدة بدل عشر مزوَّرة بالـ curve-fitting.

**قبل بناء أي استراتيجية جديدة**: انسخ نمط الفحص المسبق (خذ `scripts/edge_precheck_tpc.py` قالباً)، سجّل بوابتك **قبل** رؤية أي رقم، اختبر على العيّنة الداخلية فقط، وأرشف بلا ندم إن فشلت. هذا الانضباط هو الحافة الحقيقية للمشروع.

## ٥. البوت الحي ومستمع التليجرام

> ⚠ **اقرأ أولاً:** الوضع الافتراضي في كل مكان dry-run (بلا أوامر حقيقية). علم `--live` وحده يُرسل أوامر فعلية. استخدم حساباً **تجريبياً** حتى تجمع أشهراً من أدلة الاختبار الأمامي. الـ KillSwitch **لاصق** — لا يُعيد تفعيل نفسه أبداً، بالتصميم.

```bash
venv\Scripts\python scripts\run_live.py                  # dry-run افتراضياً
venv\Scripts\python scripts\run_live.py --live --with-ai   # مسلَّح + فيتو AI
```

للتشغيل الدائم: `scripts\run_live_service.bat` (غلاف ذاتي إعادة التشغيل) عبر مهمة Windows مجدولة — استخدم PowerShell بـ `Register-ScheduledTask` (المعاملات المكتوبة تتفادى خطأ تقسيم المسارات ذات الفراغات في `schtasks /tr`).

**مستمع التليجرام** (خدمة مراقبة قراءة-فقط — لا يفتح صفقات أبداً):

```bash
venv\Scripts\python scripts\telegram_setup.py             # مرة واحدة: اكتشاف chat_id
venv\Scripts\python -m src.monitoring.telegram_listener   # تشغيل البوت
```

الأوامر: `/status` و`/report` و`/close <ticket>` و`/kill`+`/kill_confirm` (طوارئ بخطوتين) و`/alerts` (تبديل تنبيهات تقاطع EMA/السحب/التقرير اليومي). الأمان: يستجيب **فقط** لـ`TELEGRAM_CHAT_ID` الخاص بك، ويُفرغ الأوامر المتراكمة عند الإقلاع كي لا يُنفَّذ `/kill` قديم أبداً.

**اللوحة:** `venv\Scripts\python -m streamlit run src/monitoring/dashboard.py`

## ٦. حدود معروفة وملاحظات صادقة

- توقيت خادم MT5 ≠ UTC (الفخ ٢ أعلاه) — الكود متسق داخلياً معه؛ إن غيّرت العرف أعد تشغيل بوابة الصفر.
- عمق M1 ضحل لدى وسطاء كثيرين (~أسابيع) — الباكتست الأقدم يلجأ للحسم المتشائم.
- طبقة AI بلا موصّل أخبار حي، و`sentiment.py` جسر لنسخة TradingAgents خارجية (اضبط `TRADINGAGENTS_REPO`) — نموذج أولي غير موصول.
- **سقف الارتداد للمتوسط:** أربع تطبيقات مستقلة كلها حطّت عند PF≈1.0–1.1 على هذا الصنف من فيود التجزئة — السقف على الأرجح خاصية *النمط* لا التنفيذ. التفاصيل في التقارير.
- استراتيجية `semi_auto_sniper` مؤرشفة و**لم تُصادَق إحصائياً قط** — وُجدت كتجربة حية متعمَّدة لقياس نزيف التكاليف، وسجلّها في `config/strategies.yaml` يقول ذلك حرفياً.

## ٧. إخلاء مسؤولية

هذا المستودع مادة بحثية/تعليمية و**ليس نصيحة استثمارية**. التداول بالرافعة قد يُفقدك كامل رأس المال. أداء الباكتست الماضي لا يضمن نتائج مستقبلية. أنت وحدك المسؤول عن أي شيء تنشره للتشغيل.
