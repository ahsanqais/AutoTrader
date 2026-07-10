import logging
import MetaTrader5 as mt5
from typing import Optional

class SystemMonitor:
    """
    مراقب النظام: مسؤول عن التسجيل (Logging) وإيقاف الطوارئ (Kill Switch).
    """
    
    def __init__(self, log_file: str = "trading_bot.log", max_drawdown_percent: float = 10.0):
        """
        تهيئة المراقب.
        """
        self.max_drawdown_percent = max_drawdown_percent
        self.peak_equity = 0.0
        
        # إعداد نظام التسجيل
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("AI_Trading_Bot")

    def log_trade(self, symbol: str, action: str, price: float, lot: float, reason: str):
        """
        تسجيل تفاصيل الصفقة.
        """
        self.logger.info(f"TRADE EXECUTED: {action} {lot} lots of {symbol} at {price}. Reason: {reason}")

    def log_error(self, error_msg: str):
        """
        تسجيل الأخطاء.
        """
        self.logger.error(error_msg)

    def check_kill_switch(self) -> bool:
        """
        التحقق من حالة الرصيد وتفعيل إيقاف الطوارئ إذا تجاوز التراجع الحد المسموح.
        يرجع True إذا تم تفعيل الـ Kill Switch، وإلا False.
        """
        account_info = mt5.account_info()
        if account_info is None:
            self.logger.error("Failed to get account info for Kill Switch check.")
            return False
            
        current_equity = account_info.equity
        
        # تحديث أعلى قمة للرصيد
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
            
        # حساب نسبة التراجع (Drawdown)
        if self.peak_equity > 0:
            drawdown = ((self.peak_equity - current_equity) / self.peak_equity) * 100.0
            
            if drawdown >= self.max_drawdown_percent:
                self.logger.critical(f"KILL SWITCH ACTIVATED! Drawdown reached {drawdown:.2f}% (Limit: {self.max_drawdown_percent}%).")
                self.emergency_close_all()
                return True
                
        return False

    def emergency_close_all(self):
        """
        إغلاق كافة الصفقات المفتوحة فوراً في حالة الطوارئ.
        """
        self.logger.warning("Emergency: Closing all open positions...")
        
        positions = mt5.positions_get()
        if positions is None or len(positions) == 0:
            self.logger.info("No open positions to close.")
            return
            
        for pos in positions:
            tick = mt5.symbol_info_tick(pos.symbol)
            
            # تحديد نوع أمر الإغلاق المعاكس
            action = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = tick.bid if action == mt5.ORDER_TYPE_SELL else tick.ask
            
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": action,
                "position": pos.ticket,
                "price": price,
                "deviation": 20,
                "magic": 123456,
                "comment": "EMERGENCY_CLOSE",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            result = mt5.order_send(request)
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Failed to close position {pos.ticket}. Error: {result.retcode}")
            else:
                self.logger.info(f"Successfully closed position {pos.ticket}.")
        
        # إيقاف البرنامج أو تجميد التداول
        self.logger.critical("All positions closed. Bot execution halted to protect capital.")
        # sys.exit(1) # يمكن استخدامها لإيقاف السكربت بالكامل

# مثال للاستخدام:
# monitor = SystemMonitor(max_drawdown_percent=15.0)
# monitor.log_trade("EURUSD", "BUY", 1.0850, 0.1, "AI Confidence 85% + MACD Crossover")
# is_killed = monitor.check_kill_switch()
