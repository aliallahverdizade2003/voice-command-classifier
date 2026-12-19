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

## ریزآموزی جفت‌فرمان‌های مشابه

`finetune_pairs.py` از وزن نسخهٔ فعلی و تقسیم گروهی ثبت‌شدهٔ همان نسخه استفاده می‌کند. در گروه‌های آموزش، نمونه‌های واقعی هر جفت که در یک گروه ضبط موجودند بیشتر تکرار می‌شوند. نمونه‌های Color Doppler، Decrease Depth و Decrease Gain سه‌بار، نمونه‌های مقابلشان دوبار و باقی داده‌ها یک‌بار در هر دور استفاده می‌شوند. معماری و پنجرهٔ ورودی حفظ می‌شوند.

```powershell
.\.venv\Scripts\python.exe methods/current-network/finetune_pairs.py
```

[نتیجهٔ مقایسه با نسخهٔ فعلی](../../outputs/paired_commands_v1/) روی همان گروه‌های آزمون ثبت‌شده است. خطاهای این آزمون به انتخاب جفت‌فرمان‌ها کمک کردند. نتیجه به بررسی مقایسه‌ای همین نمونه‌ها مربوط است.

## مقایسهٔ کانولوشن زمانی

`train_temporal.py` دو شبکهٔ زمانی با ورودی Log-Mel و PCEN ثابت را روی تقسیم ثبت‌شدهٔ پروژه آموزش می‌دهد. وزن منتخب این مطالعه نقطهٔ شروع نسخهٔ دوم مدل زمانی است.

```powershell
.\.venv\Scripts\python.exe methods/current-network/train_temporal.py
```

[معماری، منابع پژوهشی و نتیجهٔ آزمون](../../outputs/temporal_commands_v1/)


## ریزآموزی شبکهٔ زمانی نسخهٔ ۲

`finetune_temporal.py` فقط وزن شبکهٔ زمانی را ریزآموزی می‌کند. مسیر تازه‌ای برای خروجی انتخاب کنید. اسکریپت از وزن موجود نسخهٔ ۱، داده‌های پروژه و تقسیم گروهی قبلی استفاده می‌کند. اجرای دوبارهٔ دو مدل دیگر لازم نیست.

```powershell
.\.venv\Scripts\python.exe methods/current-network/finetune_temporal.py --output outputs/temporal_replay
```

[وزن، تنظیمات و ارزیابی نسخهٔ ۲](../../outputs/temporal_commands_v2/) شامل مشخصات انتخاب وزن روی اعتبارسنجی، پیش‌بینی‌های آزمون و مقایسهٔ دو نسخه است. هنگام پیش‌بینی، تنظیم `mel_offsets` در فایل پیکربندی همراه وزن خوانده می‌شود. برای بازپخش فایل از `evaluation.predict_audio(path, "outputs/temporal_commands_v2/model")` استفاده کنید.
