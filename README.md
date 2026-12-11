# Voice Command Classifier

پروژهٔ پایان‌نامهٔ کارشناسی برای تشخیص فرمان‌های صوتی سونوگرافی با پردازش سیگنال و یادگیری ماشین.

**آخرین نتیجهٔ Zipformer** روی ۴۷۵ ضبط آزمون، ۳۱۸ تشخیص درست (۶۶٫۹۵٪)، ۱۳ فرمان اشتباه و ۱۴۴ مورد بدون تشخیص بود. [گزارش فارسی آزمایش‌ها](./methods/sherpa-onnx/SHERPA_ONNX_REPORT.md)

| بخش | محتوا |
| --- | --- |
| [اپ آزمون روی کامپیوتر](./app/) | ضبط با یک دکمه، تشخیص با مدل منتخب و ثبت آمار بازخورد |
| [دیتاست‌ها](./datasets/) | مجموعهٔ تست صوت واقعی، راهنمای مانیفست و مشخصات داده |
| [روش‌ها](./methods/) | خط مبنا، نوت‌بوک ریزتنظیم، نسخهٔ آوایی و نتایج |
| [نسخهٔ آوایی](./methods/sherpa-onnx/phonetic/) | آخرین نوت‌بوک، فایل کلیدواژه و معیارهای تفصیلی |
| [Hey Nova](./Hey_Nova.ipynb) | مدل تشخیص عبارت بیدارباش |
| [مدل CNN فرمان‌ها](./other_commands.ipynb) | مدل Adaptive PCEN + GRU + CNN برای ۱۴ فرمان و کلاس منفی |

## اجرای سریع نسخهٔ آوایی

1. [فایل ZIP تست](./datasets/dataset_real_test_v1.zip) را دانلود کن و در Files کولب بارگذاری کن.
2. [نوت‌بوک را در Colab باز کن](https://colab.research.google.com/github/aliallahverdizade2003/voice-command-classifier/blob/main/methods/sherpa-onnx/phonetic/other_commands_sherpa_phonetic.ipynb) و سلول‌ها را از بالا به پایین اجرا کن. اولین اجرا وزن‌های رسمی مدل را دانلود می‌کند و پیش‌بینی روی CPU انجام می‌شود.

[درس‌نامهٔ فارسی پروژه](./voice-command-classifier-guide-fa.html) · [گزارش بارگذاری و آموزش مجدد مدل‌های اولیه](./training-inference-report-fa.html)
