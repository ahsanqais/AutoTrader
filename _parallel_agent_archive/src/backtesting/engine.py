import pandas as pd
import vectorbt as vbt
import numpy as np

class BacktestEngine:
    """
    محرك الاختبار الآلي (Backtesting Engine) باستخدام vectorbt.
    يتميز بالسرعة الفائقة في اختبار آلاف الإعدادات على ملايين البيانات التاريخية.
    """
    
    def __init__(self, initial_capital: float = 10000.0, fees: float = 0.0001):
        """
        تهيئة محرك الاختبار.
        """
        self.initial_capital = initial_capital
        self.fees = fees

    def run_backtest(self, price: pd.Series, entries: pd.Series, exits: pd.Series) -> vbt.Portfolio:
        """
        تشغيل اختبار تاريخي سريع بناءً على إشارات الدخول والخروج.
        """
        portfolio = vbt.Portfolio.from_signals(
            close=price,
            entries=entries,
            exits=exits,
            init_cash=self.initial_capital,
            fees=self.fees,
            freq='1D' # يمكن تعديله حسب الإطار الزمني (1h, 15m, etc.)
        )
        return portfolio

    def optimize_sma_crossover(self, df: pd.DataFrame, fast_windows: range, slow_windows: range) -> pd.DataFrame:
        """
        مثال لعملية الأتمتة والـ Optimization على استراتيجية تقاطع المتوسطات.
        يبحث عن أفضل تركيبة من (Fast SMA) و (Slow SMA).
        """
        close = df['Close']
        
        # إنشاء مصفوفات الإعدادات باستخدام vectorbt indicator factory
        fast_sma = vbt.MA.run(close, window=list(fast_windows))
        slow_sma = vbt.MA.run(close, window=list(slow_windows))
        
        # مواءمة الأبعاد للمقارنة
        entries = fast_sma.ma_crossed_above(slow_sma)
        exits = fast_sma.ma_crossed_below(slow_sma)
        
        # تشغيل المحفظة على جميع الاحتمالات في خطوة واحدة!
        portfolio = vbt.Portfolio.from_signals(
            close, entries, exits,
            init_cash=self.initial_capital,
            fees=self.fees,
            freq='1D'
        )
        
        # استخراج الإحصائيات الشاملة لكل الإعدادات
        stats = portfolio.stats()
        # vectorbt returns a DataFrame of stats when run on multiple combinations
        
        # استخراج عامل الربح (Profit Factor) والعائد الإجمالي
        # Note: Depending on the exact combination shape, the stats might need specific indexing
        # returning the raw portfolio object is better for flexible analysis
        return portfolio

    def save_results(self, portfolio: vbt.Portfolio, filepath: str):
        """
        حفظ نتائج الاختبار.
        """
        # يمكن حفظ الإحصائيات أو المخططات
        # portfolio.stats().to_csv(filepath)
        pass

# مثال للاستخدام:
# engine = BacktestEngine(initial_capital=5000.0)
# pf = engine.optimize_sma_crossover(df, fast_windows=range(10, 30, 5), slow_windows=range(50, 200, 50))
# print(pf.stats())
