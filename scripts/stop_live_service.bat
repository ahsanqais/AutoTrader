@echo off
REM يوقف الحلقة الحيّة فوراً (ينهي شجرة العملية كاملة — الغلاف الخارجي والبايثون معاً).
echo Stopping AutoTraderLive...
schtasks /end /tn "AutoTraderLive"
echo.
echo تم الإيقاف لهذه الجلسة. الحلقة ستُعاد تلقائياً عند تسجيل الدخول القادم ما لم تُعطَّل المهمة:
echo   schtasks /change /tn "AutoTraderLive" /disable
echo لحذف المهمة نهائياً:
echo   schtasks /delete /tn "AutoTraderLive" /f
pause
