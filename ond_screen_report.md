# تقرير الفحص الكامل — OND (حساب إسلامي، سواب=0)

تم التوليد: 2026-07-08T16:26:39.533641+00:00 UTC

**النطاق:** UT100Roll تأكيدي (العابر الوحيد للفحص المُسبَق المُصحَّح)؛ US30Roll/US500Roll سياق استكشافي **مسقوف عند inconclusive بغضّ النظر عن أرقامه**. نسختا خروج معلنتان معاً (وقف+زمني / وقف+هدف). anchor=22/exit=16 مُثبَّتان بنيوياً. نموذج التكلفة = الفحص المُسبَق حرفياً (سبريد مقاس + 15pt لكل جهة + 0.30$). سواب=0 (إفادة المستخدم عن حسابه الإسلامي — التحقق التجريبي القاطع: حقل swap بأول تبييت في الاختبار الأمامي). مخاطرة فجوات نهاية الأسبوع مُنمذَجة طبيعياً (صفقة الجمعة تُحمل للاثنين). بوابات الحكم على OOS فقط.

---


## UT100Roll — تأكيدي

### V1_stop_time: **INCONCLUSIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 2.75}`
- In-sample: Trades: 604 | Net: 803.96 | PF: 1.320 | MaxDD: 2.28% (235.19) | Expectancy: 1.331 | Win%: 54.3 | Recovery: 3.42 | Sharpe: 2.02 | Sortino: 4.94
- **Out-of-sample: Trades: 385 | Net: 190.39 | PF: 1.061 | MaxDD: 3.62% (366.36) | Expectancy: 0.495 | Win%: 51.4 | Recovery: 0.52 | Sharpe: 0.45 | Sortino: 0.80**
- جوار sl_coef: base=2.75 -20%→PF=1.289 +20%→PF=1.279

### V2_stop_tp: **INCONCLUSIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 2.75, 'rr_ratio': 4.0}`
- In-sample: Trades: 604 | Net: 808.64 | PF: 1.322 | MaxDD: 2.23% (230.51) | Expectancy: 1.339 | Win%: 54.3 | Recovery: 3.51 | Sharpe: 2.03 | Sortino: 4.96
- **Out-of-sample: Trades: 385 | Net: 210.62 | PF: 1.068 | MaxDD: 3.62% (366.36) | Expectancy: 0.547 | Win%: 51.4 | Recovery: 0.57 | Sharpe: 0.50 | Sortino: 0.88**
- جوار sl_coef: base=2.75 -20%→PF=1.287 +20%→PF=1.279
- جوار rr_ratio: base=4.0 -20%→PF=1.318 +20%→PF=1.322


## US30Roll — استكشافي (مسقوف عند inconclusive)

### V1_stop_time: **INCONCLUSIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 2.5}`
- In-sample: Trades: 604 | Net: 1358.99 | PF: 1.345 | MaxDD: 3.88% (421.67) | Expectancy: 2.250 | Win%: 51.7 | Recovery: 3.22 | Sharpe: 1.60 | Sortino: 5.29
- **Out-of-sample: Trades: 385 | Net: 352.96 | PF: 1.091 | MaxDD: 5.37% (547.65) | Expectancy: 0.917 | Win%: 51.4 | Recovery: 0.64 | Sharpe: 0.63 | Sortino: 1.14**
- جوار sl_coef: base=2.5 -20%→PF=1.335 +20%→PF=1.309

### V2_stop_tp: **INCONCLUSIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 3.5, 'rr_ratio': 3.25}`
- In-sample: Trades: 604 | Net: 1388.90 | PF: 1.349 | MaxDD: 3.29% (356.92) | Expectancy: 2.299 | Win%: 52.5 | Recovery: 3.89 | Sharpe: 1.61 | Sortino: 4.57
- **Out-of-sample: Trades: 385 | Net: 166.21 | PF: 1.039 | MaxDD: 6.08% (618.89) | Expectancy: 0.432 | Win%: 52.2 | Recovery: 0.27 | Sharpe: 0.28 | Sortino: 0.42**
- جوار sl_coef: base=3.5 -20%→PF=1.320 +20%→PF=1.336
- جوار rr_ratio: base=3.25 -20%→PF=1.335 +20%→PF=1.346


## US500Roll — استكشافي (مسقوف عند inconclusive)

### V1_stop_time: **ARCHIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 3.75}`
- In-sample: Trades: 604 | Net: 7.30 | PF: 1.011 | MaxDD: 1.29% (130.19) | Expectancy: 0.012 | Win%: 48.7 | Recovery: 0.06 | Sharpe: 0.06 | Sortino: 0.16
- **Out-of-sample: Trades: 385 | Net: -103.54 | PF: 0.847 | MaxDD: 1.43% (143.59) | Expectancy: -0.269 | Win%: 48.6 | Recovery: -0.72 | Sharpe: -1.17 | Sortino: -1.62**
- جوار sl_coef: base=3.75 -20%→PF=1.011 +20%→PF=1.000

### V2_stop_tp: **ARCHIVE** (متانة: ✅)

- أفضل معاملات: `{'sl_coef': 3.75, 'rr_ratio': 2.75}`
- In-sample: Trades: 605 | Net: 13.10 | PF: 1.020 | MaxDD: 1.28% (129.46) | Expectancy: 0.022 | Win%: 48.6 | Recovery: 0.10 | Sharpe: 0.11 | Sortino: 0.29
- **Out-of-sample: Trades: 385 | Net: -103.54 | PF: 0.847 | MaxDD: 1.43% (143.59) | Expectancy: -0.269 | Win%: 48.6 | Recovery: -0.72 | Sharpe: -1.17 | Sortino: -1.62**
- جوار sl_coef: base=3.75 -20%→PF=1.009 +20%→PF=1.004
- جوار rr_ratio: base=2.75 -20%→PF=1.010 +20%→PF=1.016

