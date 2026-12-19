# Voice Command Classifier

پروژهٔ پایان‌نامهٔ کارشناسی برای تشخیص ۱۴ فرمان صوتی سونوگرافی با شبکهٔ Adaptive PCEN + GRU + CNN و یک کلاس بدون فرمان.

[دانلود اپ برای آزمون محلی](https://github.com/aliallahverdizade2003/voice-command-classifier/releases/latest/download/voice-command-app.zip) · [راهنمای اجرا](./app/README.md) · [دانلود سه ماتریس مرجع](https://raw.githubusercontent.com/aliallahverdizade2003/voice-command-classifier/main/reports/reference-matrices.zip)

هر ضبط با سه مدل اصلی، ریزآموزی جفت‌ها و [کانولوشن زمانی نسخهٔ ۲](./outputs/temporal_commands_v2/) سنجیده می‌شود. در آزمایشگاه صدا می‌توانید فیلترها را مقایسه کنید و برای شش فرمان مشابه، مدل سوم را با صدای خودتان شخصی کنید. تب گزارش‌ها سه ماتریس خطا و خروجی PNG و CSV دارد.

- [گزارش‌ها و آخرین نتیجه](./reports/index.html)
- [دیتاست کامل و مانیفست](./datasets/)
- [آموزش دوباره با دیتاست کامل](./methods/current-network/)
- [مدل و خروجی‌های ارزیابی فعلی](./outputs/current_network_v2/)
- [مطالعات Zipformer](./methods/sherpa-onnx/) و [مدل بیدارباش Hey Nova](./Hey_Nova.ipynb)

روی ویندوز، از پوشهٔ پروژه `app\start-windows.cmd` را اجرا کنید. در اپ، برای آزمون خودکار روی فرمان موردنظر بزنید، آن را بگویید و ضبط را پایان دهید. گزارش‌ها با باز کردن `reports/index.html` در مرورگر در دسترس‌اند.
