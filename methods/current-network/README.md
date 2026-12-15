# شبکهٔ Adaptive PCEN + GRU + CNN

[دیتاست و مانیفست](../../datasets/) · [خروجی فعلی](../../outputs/current_network_v2/) · [گزارش‌ها](../../reports/index.html)

از ریشهٔ مخزن، در محیط Python 3.12 دارای FFmpeg و بسته‌های آموزش اجرا کنید.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 numpy==2.2.6 scipy scikit-learn matplotlib
.\.venv\Scripts\python.exe methods/current-network/retrain.py
```

این اجرا داده‌های سری اول و گروه‌های واقعی بخش آموزش را برای یادگیری وزن‌ها به کار می‌گیرد. انتخاب وزن و آستانه با گروه‌های واقعی اعتبارسنجی انجام می‌شود. مجموعهٔ آزمون اصلی از گروه‌های واقعی کنارگذاشته‌شده تشکیل شده است. فایل‌های واقعی بدون فرمان به دلیل نبود شناسهٔ گروه، به‌صورت جداگانه بررسی می‌شوند.

برای یک اجرای تازه پس از ثبت نتایج، مسیر دیگری را با `--output` تعیین کنید. `--dataset` مسیر یک دیتاست سازگار با مانیفست را می‌پذیرد. خروجی پیش‌فرض `outputs/current_network_v2/` است و اپ وزن نسخهٔ منتشرشده را از زیرپوشهٔ `model` همان مسیر می‌خواند.

[مطالعهٔ قبلی CNN](../../other_commands.ipynb) و `study.py` برای بازتولید نتایج تاریخی‌اند. برای اجرا، [آرشیو آزمون تاریخی](https://github.com/aliallahverdizade2003/voice-command-classifier/raw/07a8a91bb3d9c9966470d58d13903575e28e784e/datasets/dataset_real_test_v1.zip) را با نام اصلی در ریشهٔ پروژه یا پوشهٔ محیط نوت‌بوک بگذارید.
