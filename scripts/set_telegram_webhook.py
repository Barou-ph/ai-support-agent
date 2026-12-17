"""Points your Telegram bot at the deployed app.

    TELEGRAM_BOT_TOKEN=... TELEGRAM_SECRET=... python -m scripts.set_telegram_webhook https://your-app.onrender.com
"""
import os
import sys

import httpx

base = sys.argv[1].rstrip("/")
r = httpx.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/setWebhook",
               json={"url": f"{base}/webhooks/telegram", "secret_token": os.environ.get("TELEGRAM_SECRET", ""),
                     "allowed_updates": ["message"]})
print(r.json())
