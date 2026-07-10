"""deepseek_client — غلاف رفيع حول DeepSeek API (متوافق مع OpenAI SDK).

طبقة اتصال معزولة عمداً عن context.py: تسهّل الاختبار (حقن عميل وهمي) ولا تفرض
شكل استخدام معيّن. لا منطق تداول هنا — فقط "أرسل رسالة، استلم رداً منظَّماً".
"""

from __future__ import annotations

import json
from typing import Any, Optional

from openai import OpenAI

from src.config import settings


class DeepSeekError(RuntimeError):
    """فشل استدعاء DeepSeek (شبكة، مفتاح غير صالح، رد غير صالح JSON...)."""


class DeepSeekClient:
    """غلاف حول OpenAI SDK موجَّه لـ base_url الخاص بـ DeepSeek.

    الإعدادات تُقرأ من src.config.settings افتراضياً (.env) — يمكن تجاوزها
    صراحة (مفيد للاختبار بمفتاح/عنوان وهميين، أو حقن عميل openai كامل).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[OpenAI] = None,
    ):
        self.model = model or settings.deepseek_model
        if client is not None:
            self._client = client
        else:
            key = api_key or settings.deepseek_api_key
            if not key:
                raise DeepSeekError(
                    "لا مفتاح DeepSeek API — تحقّق من DEEPSEEK_API_KEY في ملف .env"
                )
            self._client = OpenAI(api_key=key, base_url=base_url or settings.deepseek_base_url)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 600,
    ) -> dict[str, Any]:
        """يرسل رسالة ويطلب رداً بصيغة JSON صارمة، يُعيده كـ dict.

        temperature منخفضة افتراضياً (0.2): هذا سياق قرار مالي، لا كتابة إبداعية —
        نريد استقراراً بين الاستدعاءات المتتالية لا تنوّعاً.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # مصدر الخطأ متنوّع (شبكة، مصادقة، حصة) — نوحّده هنا
            raise DeepSeekError(f"فشل استدعاء DeepSeek: {exc}") from exc

        content = response.choices[0].message.content
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise DeepSeekError(f"رد DeepSeek ليس JSON صالحاً: {content!r}") from exc
