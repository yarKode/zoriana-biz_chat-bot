"""Перевірка журналу подій через справжній інтерфейс: три діалоги у вебчаті (Chrome, Playwright).

    .venv/bin/python scripts/check_logging.py

Запускає сервер із порожньою текою даних, проходить три діалоги в браузері і копіює журнал, який записав
сервер, у artifacts/sessions/browser_check.jsonl; знімок другого діалогу – browser_check.png.
Перевіряє, що кожен хід записано, кінці й передачі позначено, а ім'я й телефон у журнал не потрапили.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright
from screenshots import FULL_HEIGHT, free_port, run_steps, wait_server

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "sessions"
NAME, PHONE = "Марта", "050 222 33 44"

DIALOGS = [
    [("b", "Послуги"), ("b", "Сімейні справи"), ("b", "Вартість"), ("b", "Так, допомогло")],
    [("t", "колишній не платить аліменти на дитину"), ("b", "Залишити заявку"), ("t", NAME),
     ("t", PHONE), ("b", "Погоджуюсь")],
    [("t", "у мене проблема, не знаю з чого почати")],  # відвідувач закриває чат після уточнення
]


def main() -> None:
    data = Path(tempfile.mkdtemp(prefix="zoriana-check-"))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "zoriana_bot.web:app", "--port", str(port)],
                              cwd=ROOT, env=os.environ | {"DATA_DIR": str(data)},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 900, "height": 900}, device_scale_factor=2)
            for i, steps in enumerate(DIALOGS, 1):
                page.goto(url + "/?demo")
                # Переходи і результат класифікатора (демо-режим) – крупніше, щоб на рисунку звіту були ≥ 7,5 pt.
                page.add_style_tag(content=FULL_HEIGHT + " .meta{font-size:15px;line-height:1.35}")
                page.wait_for_selector(".msg.bot")
                run_steps(page, steps)
                if i == 2:
                    page.locator("#chat").screenshot(path=str(OUT / "browser_check.png"))
            browser.close()
    finally:
        server.terminate()
        server.wait()

    shutil.copy(data / "events.jsonl", OUT / "browser_check.jsonl")
    records = [json.loads(line) for line in (data / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    sessions = list(dict.fromkeys(r["session"] for r in records))
    expected_turns = [len(steps) + 1 for steps in DIALOGS]
    turns = [sum(r["session"] == s for r in records) for s in sessions]
    raw = (data / "events.jsonl").read_text(encoding="utf-8")
    checks = {
        "діалогів у журналі": (len(sessions), len(DIALOGS)),
        "записів у кожному діалозі (ходи + відкриття)": (turns, expected_turns),
        "кінцеві стани": ([next((r["end"] for r in records if r["session"] == s and r["end"]), "–")
                           for s in sessions], ["К1", "К2", "–"]),
        "передача адвокату в другому діалозі": (any(r["handoff"] for r in records if r["session"] == sessions[1]),
                                                True),
        "ім'я і телефон у журналі": (NAME in raw or PHONE in raw or "+380502223344" in raw, False),
    }
    for name, (actual, expected) in checks.items():
        print("✓" if actual == expected else "✗", name, actual)
    if any(actual != expected for actual, expected in checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
