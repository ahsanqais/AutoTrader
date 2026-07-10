@echo off
REM إيقاف خدمة القنّاص: يوقف المهمة المجدولة (إن وُجدت) ثم يُنهي عمليات القنّاص وغلافه.
REM ⚠ لا يغلق الصفقات المفتوحة — الملاحقة تتوقف حيث هي. لإغلاق الصفقات استخدم /kill
REM    من بوت Telegram، أو أغلقها يدوياً في MT5.
echo إيقاف خدمة القنّاص...
schtasks /end /tn AutoTraderSniper 2>nul
taskkill /f /fi "IMAGENAME eq python.exe" /fi "COMMANDLINE eq *run_sniper.py*" 2>nul
for /f "tokens=2" %%p in ('tasklist /v /fi "IMAGENAME eq cmd.exe" ^| findstr /i "run_sniper_service"') do taskkill /f /pid %%p 2>nul
echo تم. (تأكّد في Task Manager إن لزم.)
