import os
from openai import AsyncOpenAI
import pandas as pd
import json

class AIDecisionEngine:
    """
    محرك اتخاذ القرار المبني على الذكاء الاصطناعي باستخدام نموذج DeepSeek.
    يقوم بدمج إشارات الاستراتيجيات الفنية مع تحليلات الذكاء الاصطناعي لاتخاذ قرار نهائي.
    """
    
    def __init__(self, api_key: str = None):
        """
        تهيئة المحرك.
        يجب تعيين مفتاح API إما من خلال المتغير أو من خلال ملف .env
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("DeepSeek API Key is missing. Please set DEEPSEEK_API_KEY.")
            
        # استخدام مكتبة OpenAI مع تغيير Base URL ليتوافق مع DeepSeek
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com" # افترضنا الرابط الافتراضي، يجب تعديله إن كان مختلفاً
        )

    async def evaluate_market_context(self, symbol: str, current_price: float, technical_signals: dict, trading_agents_report: str = "") -> dict:
        """
        إرسال حالة السوق الحالية إلى DeepSeek للحصول على قرار تداول.
        """
        
        prompt = f"""
        أنت محلل مالي وخبير تداول خوارزمي. يرجى تحليل البيانات التالية لزوج {symbol}:
        - السعر الحالي: {current_price}
        - إشارات المؤشرات الفنية: {json.dumps(technical_signals)}
        - تقرير TradingAgents: {trading_agents_report}
        
        بناءً على هذه البيانات، ما هو قرارك: (BUY, SELL, HOLD)؟
        أجب باستخدام تنسيق JSON فقط بالشكل التالي:
        {{"decision": "BUY/SELL/HOLD", "confidence": 0-100, "reason": "brief explanation"}}
        """

        try:
            response = await self.client.chat.completions.create(
                model="deepseek-chat", # أو deepseek-coder بناءً على الأفضلية
                messages=[
                    {"role": "system", "content": "You are a highly analytical trading AI. Only output JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1 # تقليل العشوائية للحصول على قرارات ثابتة
            )
            
            result = json.loads(response.choices[0].message.content)
            return result
            
        except Exception as e:
            print(f"Error calling DeepSeek API: {e}")
            return {"decision": "HOLD", "confidence": 0, "reason": str(e)}

    def combine_logic(self, technical_decision: int, ai_decision: str, ai_confidence: int, confidence_threshold: int = 70) -> str:
        """
        المنطق النهائي للجمع بين التحليل الفني والذكاء الاصطناعي.
        - technical_decision: 1 (شراء), -1 (بيع), 0 (انتظار)
        - ai_decision: 'BUY', 'SELL', 'HOLD'
        """
        final_decision = "HOLD"
        
        if technical_decision == 1 and ai_decision == "BUY" and ai_confidence >= confidence_threshold:
            final_decision = "BUY"
        elif technical_decision == -1 and ai_decision == "SELL" and ai_confidence >= confidence_threshold:
            final_decision = "SELL"
            
        return final_decision

# مثال للاستخدام (يجب أن يتم داخل حدث غير متزامن Async Loop):
# engine = AIDecisionEngine(api_key="your_api_key_here")
# decision = await engine.evaluate_market_context(
#     symbol="EURUSD", 
#     current_price=1.0850, 
#     technical_signals={"MACD": 1, "RSI": 0}
# )
