# Voice Command Classifier

پروژهٔ پایان‌نامهٔ کارشناسی برای تشخیص ۱۴ فرمان صوتی سونوگرافی با شبکهٔ Adaptive PCEN + GRU + CNN و یک کلاس بدون فرمان.

[دانلود اپ برای آزمون محلی](https://github.com/aliallahverdizade2003/voice-command-classifier/releases/latest/download/voice-command-app.zip) · [راهنمای اجرا و تست](./app/V4.md) · [دانلود سه ماتریس مرجع](https://raw.githubusercontent.com/aliallahverdizade2003/voice-command-classifier/main/reports/reference-matrices.zip)

دستیار [نوا نسخهٔ ۴٫۱](./app/V4.md) پس از شنیدن Hey Nova فرمان‌های متوالی را با V3.2 تشخیص می‌دهد. هر فرمان معتبر مهلت پنج‌ثانیه‌ای را تمدید می‌کند. این نسخهٔ آزمایشی هویت گوینده را تأیید نمی‌کند و فرمانی به دستگاه پزشکی نمی‌فرستد.

- [آموزش و مقایسهٔ مدل اولیه و ترکیبی بیدارباش در نسخهٔ ۴٫۱](./outputs/hey_nova_v4_1/)
- [دیتاست ترکیبی](./datasets/hey_nova_41/) · [وزن مدل اولیه](./outputs/hey_nova_v4_1/original.pth) · [وزن مدل ترکیبی](./outputs/hey_nova_v4_1/mixed.pth)

- [داده‌های اصلی Hey Nova](./datasets/hey_nova/) و [سنجش وزن آزمایشی روی آن‌ها](./outputs/assistant_v4/hey_nova_original.json)
- [نتایج آزمون نوا](./outputs/assistant_v4/) و [مدل فرمان‌های V3.2](./outputs/temporal_commands_v3_2/)

- [گزارش‌ها و آخرین نتیجه](./reports/index.html)
- [دیتاست کامل و مانیفست](./datasets/)
- [آموزش دوباره با دیتاست کامل](./methods/current-network/)
- [مدل و خروجی‌های ارزیابی فعلی](./outputs/current_network_v2/)
- [مطالعات Zipformer](./methods/sherpa-onnx/) و [مدل بیدارباش Hey Nova](./Hey_Nova.ipynb)

در ویندوز از پوشهٔ پروژه `app\start-windows.cmd` را اجرا کنید. «شروع شنیدن» را بزنید و بگویید «Hey Nova Increase Gain». برای مقایسهٔ مدل‌های قدیمی از مخزن کامل، `app\start-windows.cmd --legacy` را اجرا کنید. گزارش‌های قبلی در `reports/index.html` در دسترس‌اند.
