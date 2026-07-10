import MetaTrader5 as mt5
import pandas as pd
from typing import Optional, Dict, Any

class MT5ExecutionBridge:
    """
    جسر التنفيذ لربط البوت بمنصة MetaTrader 5.
    يتعامل مع فتح وإغلاق الصفقات وإدارة المخاطر وحساب أحجام العقود (Lot Size).
    """

    def __init__(self, login: int = None, password: str = None, server: str = None):
        """
        تهيئة الاتصال بمنصة MT5.
        """
        self.login = login
        self.password = password
        self.server = server

    def connect(self) -> bool:
        """
        الاتصال بالمنصة وتسجيل الدخول.
        """
        if not mt5.initialize():
            print(f"MT5 Initialize failed, error code: {mt5.last_error()}")
            return False
            
        if self.login and self.password and self.server:
            authorized = mt5.login(self.login, password=self.password, server=self.server)
            if not authorized:
                print(f"MT5 Login failed, error code: {mt5.last_error()}")
                mt5.shutdown()
                return False
                
        print("Successfully connected to MetaTrader 5.")
        return True

    def disconnect(self):
        """
        إغلاق الاتصال.
        """
        mt5.shutdown()

    def get_current_price(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        جلب السعر الحالي (Bid/Ask) لزوج العملات.
        """
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            print(f"Failed to get tick for {symbol}")
            return None
            
        return {"bid": tick.bid, "ask": tick.ask}

    def calculate_lot_size(self, symbol: str, risk_percentage: float, stop_loss_pips: float) -> float:
        """
        حساب حجم العقد (Lot Size) ديناميكياً بناءً على نسبة المخاطرة المحددة من الرصيد.
        """
        account_info = mt5.account_info()
        if account_info is None:
            return 0.0
            
        balance = account_info.balance
        risk_amount = balance * (risk_percentage / 100.0)
        
        # للحصول على قيمة النقطة (Pip value)، يتطلب حسابات إضافية بناءً على الزوج
        # هذا تطبيق مبسط (يجب تخصيصه بناءً على نوع الحساب والرافعة المالية)
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return 0.0
            
        tick_value = symbol_info.trade_tick_value
        tick_size = symbol_info.trade_tick_size
        
        # تحويل الـ pips إلى نقاط MT5
        points = stop_loss_pips * 10 
        
        # حجم العقد
        if points > 0 and tick_value > 0:
            lot_size = risk_amount / (points * tick_value)
            
            # تقريب للحد الأدنى المسموح
            min_lot = symbol_info.volume_min
            max_lot = symbol_info.volume_max
            step = symbol_info.volume_step
            
            lot_size = round(lot_size / step) * step
            lot_size = max(min_lot, min(lot_size, max_lot))
            
            return round(lot_size, 2)
            
        return 0.01 # الحد الأدنى الافتراضي

    def place_order(self, symbol: str, order_type: int, lot: float, price: float, sl: float, tp: float, comment: str = "AI_Bot") -> Any:
        """
        إرسال أمر التداول (شراء أو بيع) للسوق.
        """
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": order_type, # mt5.ORDER_TYPE_BUY or mt5.ORDER_TYPE_SELL
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 123456, # المعرف السحري للبوت لتمييز صفقاته
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Order failed, retcode: {result.retcode}")
            return None
            
        print(f"Order successfully placed: Ticket {result.order}")
        return result
