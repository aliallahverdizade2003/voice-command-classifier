# شبکهٔ Adaptive PCEN + GRU + CNN

[نوت‌بوک اصلی](../../other_commands.ipynb) · [نسخهٔ پشتیبان](../../other_commands_backup.ipynb) · [تقسیم دیتاست CNN](../../datasets/current_network_v1/)

- `dataset.py` — ممیزی و آماده‌سازی WAVها و تقسیم بر اساس جلسه.
- `similarity.py` — بررسی شباهت زیاد بین ضبط‌های هم‌کلاس.
- `network.py` — معماری پایه و شیوه‌های مختلف استخراج ویژگی و تجمیع CNN.
- `training.py` — آموزش، افزایش داده و انتخاب چک‌پوینت با اعتبارسنجی.
- `evaluation.py` — تثبیت آزمون، کالیبراسیون و پیش‌بینی فایل جدید.
- `plots.py` — نمودارهای ممیزی، آموزش و ماتریس درهم‌ریختگی.
- `study.py` — اجرای مراحل از نوت‌بوک یا خط فرمان.

```bash
python methods/current-network/study.py --allow-repartition-historical-test
```

[گزارش و وزن‌های ذخیره‌شده](../../outputs/current_network_v1/)
