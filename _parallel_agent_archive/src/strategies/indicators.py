import pandas as pd
import pandas_ta as ta

class TechnicalIndicators:
    """
    مكتبة لحساب المؤشرات الفنية الأساسية لتصفية الاستراتيجيات.
    تعتمد على pandas_ta للحصول على كفاءة وسرعة عالية.
    """
    
    @staticmethod
    def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        إضافة مؤشرات الاتجاه (Trend).
        - SMA (Simple Moving Average)
        - EMA (Exponential Moving Average)
        - MACD
        """
        # المتوسطات المتحركة
        df.ta.sma(length=20, append=True)
        df.ta.sma(length=50, append=True)
        df.ta.sma(length=200, append=True)
        
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        
        # MACD (12, 26, 9)
        df.ta.macd(fast=12, slow=26, signal=9, append=True)
        
        return df
        
    @staticmethod
    def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        إضافة مؤشرات الزخم (Momentum).
        - RSI (Relative Strength Index)
        - Stochastic Oscillator
        """
        # RSI
        df.ta.rsi(length=14, append=True)
        
        # Stochastic
        df.ta.stoch(k=14, d=3, smooth_k=3, append=True)
        
        return df
        
    @staticmethod
    def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        إضافة مؤشرات التقلب (Volatility).
        - Bollinger Bands
        - ATR (Average True Range)
        """
        # Bollinger Bands
        df.ta.bbands(length=20, std=2, append=True)
        
        # ATR (يستخدم لاحقاً في إدارة المخاطر وتحديد الوقف)
        df.ta.atr(length=14, append=True)
        
        return df

    @classmethod
    def apply_all(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        تطبيق جميع المؤشرات الأساسية على البيانات.
        يجب أن يحتوي الـ DataFrame على أعمدة: Open, High, Low, Close, Volume.
        """
        df = df.copy()
        
        # التحقق من وجود الأعمدة المطلوبة
        required_cols = ['Open', 'High', 'Low', 'Close']
        for col in required_cols:
            if col not in df.columns and col.lower() not in df.columns:
                raise ValueError(f"Missing required column: {col}")
                
        df = cls.add_trend_indicators(df)
        df = cls.add_momentum_indicators(df)
        df = cls.add_volatility_indicators(df)
        
        return df

# مثال للاستخدام:
# df = pd.read_parquet('data.parquet')
# df_with_indicators = TechnicalIndicators.apply_all(df)
