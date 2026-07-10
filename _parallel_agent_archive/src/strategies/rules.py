import pandas as pd
import numpy as np

class StrategyRules:
    """
    نظام القواعد لربط المؤشرات الفنية بشروط البيع والشراء الأولية.
    يقوم بإرجاع 1 (شراء)، -1 (بيع)، 0 (انتظار).
    """

    @staticmethod
    def macd_crossover(df: pd.DataFrame) -> pd.Series:
        """
        استراتيجية تقاطع MACD.
        شراء: عندما يعبر خط MACD فوق خط الإشارة (Signal).
        بيع: عندما يعبر خط MACD تحت خط الإشارة.
        """
        # أسماء الأعمدة الافتراضية في pandas_ta للـ MACD(12,26,9)
        macd = df['MACD_12_26_9']
        signal = df['MACDs_12_26_9']
        
        signals = pd.Series(0, index=df.index, dtype=int)
        
        # الشراء عندما MACD يقطع الإشارة صعوداً
        buy_condition = (macd > signal) & (macd.shift(1) <= signal.shift(1))
        # البيع عندما MACD يقطع الإشارة هبوطاً
        sell_condition = (macd < signal) & (macd.shift(1) >= signal.shift(1))
        
        signals[buy_condition] = 1
        signals[sell_condition] = -1
        
        return signals

    @staticmethod
    def rsi_reversal(df: pd.DataFrame, overbought: float = 70.0, oversold: float = 30.0) -> pd.Series:
        """
        استراتيجية انعكاس RSI.
        شراء: عندما يكسر RSI مستوى ذروة البيع (Oversold) صعوداً.
        بيع: عندما يكسر RSI مستوى ذروة الشراء (Overbought) هبوطاً.
        """
        rsi = df['RSI_14']
        
        signals = pd.Series(0, index=df.index, dtype=int)
        
        # الشراء: السعر كان تحت 30 ثم صعد فوقه
        buy_condition = (rsi > oversold) & (rsi.shift(1) <= oversold)
        # البيع: السعر كان فوق 70 ثم نزل تحته
        sell_condition = (rsi < overbought) & (rsi.shift(1) >= overbought)
        
        signals[buy_condition] = 1
        signals[sell_condition] = -1
        
        return signals

    @staticmethod
    def ema_crossover(df: pd.DataFrame) -> pd.Series:
        """
        استراتيجية تقاطع المتوسطات المتحركة (EMA 20 & EMA 50).
        """
        ema_fast = df['EMA_20']
        ema_slow = df['EMA_50']
        
        signals = pd.Series(0, index=df.index, dtype=int)
        
        buy_condition = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
        sell_condition = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))
        
        signals[buy_condition] = 1
        signals[sell_condition] = -1
        
        return signals

    @classmethod
    def combine_signals(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        توليد جميع الإشارات من الاستراتيجيات المتوفرة لدمجها لاحقاً في محرك الذكاء الاصطناعي.
        """
        signals_df = pd.DataFrame(index=df.index)
        
        try:
            signals_df['signal_macd'] = cls.macd_crossover(df)
            signals_df['signal_rsi'] = cls.rsi_reversal(df)
            signals_df['signal_ema'] = cls.ema_crossover(df)
        except KeyError as e:
            raise KeyError(f"Missing required indicator column: {e}. Make sure to run TechnicalIndicators first.")
            
        return signals_df
