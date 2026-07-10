@echo off
REM يُعيد تشغيل run_live.py تلقائياً إن انهارت العملية بالكامل (فشل اتصال MT5 عند
REM الإقلاع، إلخ) — الحلقة الداخلية في run_live.py نفسها تمتص أخطاء كل تكرار،
REM هذا الغلاف يمتص انهيار العملية كاملة. يُسجَّل عبر Task Scheduler عند تسجيل الدخول.
cd /d "F:\auto trader"

:loop
"F:\auto trader\venv\Scripts\python.exe" -u "F:\auto trader\scripts\run_live.py" --live --with-ai >> "F:\auto trader\data\results\run_live.log" 2>&1
echo [%date% %time%] run_live.py exited with code %errorlevel% - restarting in 60s >> "F:\auto trader\data\results\run_live.log"
timeout /t 60 /nobreak >nul
goto loop
