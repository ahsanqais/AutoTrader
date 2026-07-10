@echo off
REM ═══════════════════════════════════════════════════════════════════════
REM  غلاف خدمة القنّاص شبه الآلي — يصمد بعد إغلاق الطرفية بالخطأ وإعادة الجهاز.
REM  يعيد تشغيل run_sniper.py تلقائياً إن انهارت العملية بالكامل (فشل اتصال MT5
REM  عند الإقلاع مثلاً) — الحلقة الداخلية في run_sniper.py تمتص أخطاء كل دورة،
REM  وهذا الغلاف يمتص انهيار العملية كاملة.
REM
REM  الوسائط تُمرَّر كما هي (%*) إلى run_sniper.py:
REM    run_sniper_service.bat                       ⟵ dry-run آمن (تنبيهات DRY، بلا صفقات)
REM    run_sniper_service.bat --live                ⟵ تسليح فعلي (يفتح صفقات حقيقية)
REM    run_sniper_service.bat --live --with-sentiment ⟵ + قراءة DeepSeek بالتنبيه
REM
REM  ⚠ للتسليح الفعلي عبر مهمة مجدولة تعمل عند الإقلاع، مرّر --live في أمر التسجيل
REM     (راجع تعليمات التسجيل التي زوّدك بها المساعد). ابدأ dry-run أولاً بأمان.
REM ═══════════════════════════════════════════════════════════════════════
cd /d "F:\auto trader"

:loop
"F:\auto trader\venv\Scripts\python.exe" -u "F:\auto trader\scripts\run_sniper.py" %* >> "F:\auto trader\data\results\run_sniper.log" 2>&1
echo [%date% %time%] run_sniper.py exited with code %errorlevel% - restarting in 60s >> "F:\auto trader\data\results\run_sniper.log"
timeout /t 60 /nobreak >nul
goto loop
