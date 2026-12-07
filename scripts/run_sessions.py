"""Тестові сесії лабораторної роботи № 5: умовні відвідувачі V01 – V30 спілкуються з ботом через HTTP API.

    .venv/bin/python scripts/run_sessions.py

Скрипт запускає сервер (uvicorn) з порожньою текою даних, і кожен відвідувач із zoriana_bot/visitors.py
проходить свою сесію так само, як із браузера: POST /api/start, потім POST /api/event на кожну дію.
Журнал подій пише сам сервер (zoriana_bot/analytics.py); скрипт лише копіює його в
artifacts/sessions/events.jsonl. Поруч – plan.json: сценарій, мета, очікуваний результат, мітки фраз і
еталонна довжина діалогу (той самий відвідувач із класифікатором, що розпізнає все правильно).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoriana_bot.controller import Controller, Inbox, Session  # noqa: E402
from zoriana_bot.nlu.stub import ScriptedClassifier  # noqa: E402
from zoriana_bot.visitors import VISITORS, Phrase, Progress, Visitor, act, oracle, to_event  # noqa: E402

OUT = ROOT / "artifacts" / "sessions"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def play(v: Visitor, start, send) -> tuple[int, str, dict[str, str]]:
    """Проводить сесію відвідувача. Повертає кількість його дій, стан, у якому сесія закінчилася, і
    стан, до якого бот перейшов після кожної фрази вільного тексту."""
    progress = Progress()
    routes = {}
    reply = start()
    while (action := act(v, reply, progress)) is not None:
        if isinstance(action, Phrase):
            progress.last_phrase = action
        event = to_event(action)
        if event["type"] != "idle":
            progress.actions += 1
        reply = send(event)
        if isinstance(action, Phrase):
            routes[action.text] = reply["state"]
    return progress.actions, reply["state"], routes


def over_http(url: str, v: Visitor) -> tuple[int, str, dict[str, str]]:
    session = {}

    def start() -> dict:
        reply = post(url + "/api/start", {"label": v.id})
        session["id"] = reply["session_id"]
        return reply

    def send(event: dict) -> dict:
        return post(url + "/api/event", {"session_id": session["id"], "event": event})

    return play(v, start, send)


def with_oracle(v: Visitor) -> tuple[int, str, dict[str, str]]:
    """Еталон: той самий відвідувач, але класифікатор розпізнає кожну фразу правильно."""
    bot = Controller(ScriptedClassifier(oracle(v)), Inbox())
    session = Session()

    def view(reply) -> dict:
        return asdict(reply) | {"buttons": [{"id": b, "label": label} for b, label in reply.buttons]}

    return play(v, lambda: view(bot.handle(session, {"type": "start"})),
                lambda event: view(bot.handle(session, event)))


def wait_server(url: str) -> None:
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/config", timeout=1)
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("сервер не запустився")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = Path(tempfile.mkdtemp(prefix="zoriana-sessions-"))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "zoriana_bot.web:app", "--port", str(port)],
                              cwd=ROOT, env=os.environ | {"DATA_DIR": str(data)},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    plan = []
    try:
        wait_server(url)
        for v in VISITORS:
            actions, end, _ = over_http(url, v)
            ideal_actions, ideal_end, ideal_routes = with_oracle(v)
            plan.append({
                "id": v.id, "scenario": v.scenario, "title": v.title, "goal": v.goal, "expected": v.expected,
                "ideal_actions": ideal_actions, "ideal_end": ideal_end,
                # route – стан, до якого бот мав би перейти після фрази, якби класифікатор її розпізнав
                "phrases": [asdict(p) | {"route": ideal_routes.get(p.text)} for p in v.phrases()],
            })
            print(f"{v.id} {v.scenario:2} дій {actions:2} (еталон {ideal_actions:2})  кінець {end:3} "
                  f"(очікувано {v.expected})  {v.title}")
    finally:
        server.terminate()
        server.wait()
    shutil.copy(data / "events.jsonl", OUT / "events.jsonl")
    (OUT / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT / 'events.jsonl'} ({sum(1 for _ in open(OUT / 'events.jsonl', encoding='utf-8'))} записів), "
          f"{OUT / 'plan.json'}")


if __name__ == "__main__":
    main()
