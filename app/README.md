# اپ آزمون فرمان صوتی

[دانلود آخرین بسته از GitHub Releases](https://github.com/aliallahverdizade2003/voice-command-classifier/releases/latest/download/voice-command-app.zip) · [گزارش ارزیابی مدل](../reports/index.html)

اپ مدل CNN آموزش‌دیده با دیتاست کامل را روی CPU کامپیوتر اجرا می‌کند. صدا در همان کامپیوتر پردازش می‌شود.

## اجرا

۱. Python ۶۴بیتی، ترجیحاً نسخهٔ ۳٫۱۲، نصب کنید. در ویندوز `start-windows.cmd` را از پوشهٔ `app` اجرا کنید. در Linux یا macOS با Apple Silicon از داخل پوشه `sh start.sh` را اجرا کنید. اگر بستهٔ انتشار را گرفته‌اید، ابتدا آن را استخراج کنید.

۲. بار اول کتابخانه‌ها نصب می‌شوند. وقتی صفحهٔ محلی باز شد، مجوز میکروفون را بدهید.

۳. برای **تست یک فرمان مشخص** روی نام فرمان کلیک کنید. بعد از شروع ضبط آن را بگویید و «پایان ضبط و تشخیص» را بزنید. اپ پاسخ را با فرمان انتخاب‌شده مقایسه و نتیجه را ثبت می‌کند. برای **تست آزاد** با دکمهٔ «شروع ضبط» آغاز کنید و بعد از تشخیص، بازخورد را دستی ثبت کنید.

اگر صفحه خودکار باز نشد، آدرس چاپ‌شده را در Chrome یا Edge به‌روز باز کنید. اگر درگاه ۸۷۶۵ اشغال بود، `start-windows.cmd --port 0` یا `sh start.sh --port 0` را اجرا کنید. با `Ctrl+C` می‌توانید اپ را ببندید.

## آمار و انتشار

آمار دقت از آزمون‌های دارای نتیجهٔ خودکار یا بازخورد دستی به دست می‌آید. فقط نتیجه و بازخورد در SQLite محلی ذخیره می‌شوند. با تغییر وزن یا کالیبراسیون، آمار نسخهٔ مدل جدا محاسبه می‌شود.

- ویندوز · `%LOCALAPPDATA%\VoiceCommandLab\trials.sqlite3`
- macOS · `~/Library/Application Support/VoiceCommandLab/trials.sqlite3`
- لینوکس · `~/.local/share/voice-command-lab/trials.sqlite3` یا زیر `$XDG_DATA_HOME`

`build_package.py` بسته را با وزن و تنظیمات `outputs/current_network_v2/model/` می‌سازد. GitHub Actions بستهٔ بررسی‌شده را پس از پوش تغییرات اپ یا مدل در GitHub Releases قرار می‌دهد.
