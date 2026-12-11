# اپ آزمون فرمان صوتی

[دانلود آخرین بسته از Releases](https://github.com/aliallahverdizade2003/voice-command-classifier/releases/latest/download/voice-command-app.zip) · [فایل ZIP داخل مخزن](https://github.com/aliallahverdizade2003/voice-command-classifier/raw/refs/heads/main/app/voice-command-app.zip)

این اپ همان شبکهٔ CNN منتخب پروژه و آستانهٔ ثبت‌شدهٔ آن را روی CPU کامپیوتر اجرا می‌کند. صدا به سرور خارجی فرستاده نمی‌شود.

## اجرا

1. Python ۶۴بیتی، ترجیحاً [نسخهٔ ۳٫۱۲](https://www.python.org/downloads/)، نصب کنید. در ویندوز گزینهٔ افزودن Python به PATH را فعال کنید.
2. ZIP را کامل استخراج کنید. در ویندوز `start-windows.cmd` را اجرا کنید. در Linux یا macOS با Apple Silicon از داخل پوشه `sh start.sh` را اجرا کنید.
3. بار اول کتابخانه‌ها از اینترنت نصب می‌شوند. وقتی صفحهٔ محلی باز شد، به مرورگر اجازهٔ میکروفون بدهید. یک بار برای شروع و یک بار برای پایان ضبط روی همان دکمه بزنید.
4. پس از هر تشخیص، درست یا اشتباه بودن آن را ثبت کنید. اگر اشتباه بود، وارد کردن فرمان واقعی اختیاری است. با `Ctrl+C` در پنجرهٔ اجرا می‌توانید اپ را ببندید.

اگر صفحه خودکار باز نشد، آدرس چاپ‌شده در پنجرهٔ اجرا را در Chrome یا Edge به‌روز باز کنید. اگر درگاه ۸۷۶۵ اشغال بود، `start-windows.cmd --port 0` یا `sh start.sh --port 0` را اجرا کنید.

## آمار و نسخه‌ها

آمار دقت از جواب‌های ثبت‌شده محاسبه می‌شود. فقط نتیجه و بازخورد در SQLite محلی ذخیره می‌شوند. اپ صدای ضبط‌شده را ذخیره نمی‌کند. اگر وزن یا کالیبراسیون مدل تغییر کند، آمار نسخهٔ جدید جدا محاسبه می‌شود. داده‌های قبلی در همان پایگاه محلی می‌مانند.

- ویندوز · `%LOCALAPPDATA%\VoiceCommandLab\trials.sqlite3`
- macOS · `~/Library/Application Support/VoiceCommandLab/trials.sqlite3`
- لینوکس · `~/.local/share/voice-command-lab/trials.sqlite3` یا زیر `$XDG_DATA_HOME`

## فایل‌ها و انتشار

- `local_app.py` اجرای مدل و ثبت بازخورد، و `ui.js` و `capture.js` رابط و ضبط میکروفون را پیاده می‌کنند.
- پوشهٔ `model/` در ZIP شامل وزن، کالیبراسیون و کد همان شبکه است. `release.json` نسخه و هش فایل‌ها را مشخص می‌کند.
- `build_package.py` از وزن و تنظیماتِ ثبت‌شده در `outputs/current_network_v1/` بسته می‌سازد. با ثبت نسخهٔ تازهٔ وزن یا تنظیمات در `main`، GitHub Actions فایل ZIP پوشهٔ `app/` را به‌روز می‌کند و آن را در یک Release با تگ تازه منتشر می‌کند. اگر آموزش از یک Workflow دیگر انجام شود، پس از ثبت خروجی‌های آموزش، Workflow انتشار را فراخوانی کنید.
