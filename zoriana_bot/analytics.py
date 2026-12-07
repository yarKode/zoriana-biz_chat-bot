"""Журнал подій для аналітики (лабораторна робота № 5): один запис JSON Lines на кожен хід діалогу.

Хід – одна подія від інтерфейсу (відкриття чату, кнопка, текст, неактивність) і відповідь бота на неї.
Запис містить усе, що потрібно для трьох метрик лаби 5:

- end (К1–К5) – частка успішно завершених сесій;
- event (button, text) – довжина діалогу в діях відвідувача;
- nlu.zone – частка фраз, які класифікатор С13 не розпізнав (низька зона або збій сервісу); ймовірності
  намірів, напряму й фрагмента в nlu потрібні, щоб розібрати помилки класифікатора.

Персональних даних журнал не містить: введення в полях імені й телефону (С7, С8) не пишеться, лише
вільний текст, переданий класифікатору (як у журналі нерозпізнаних фраз лаби 3). Ім'я і телефон
отримує тільки адвокат (handoffs.jsonl). Сесія позначається умовним ідентифікатором (uuid вебчату і,
для тестових сесій, label на кшталт "V01").
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .controller import Reply, Session
from .tree import ENDS, FIELDS


class EventLog:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.records: list[dict] = []
        self._turns: dict[str, int] = {}

    def record(self, session: Session, event: dict, before: str, reply: Reply) -> dict:
        kind = event.get("type", "start")
        turn = self._turns.get(session.id, -1) + 1
        self._turns[session.id] = turn
        text = (event.get("text") or "").strip() if kind == "text" else ""
        nlu = None
        if reply.nlu:
            nlu = {k: reply.nlu.get(k) for k in ("status", "intent", "zone", "confidence", "area", "fragment")}
            if nlu["confidence"] is not None:
                nlu["confidence"] = round(nlu["confidence"], 3)
            details = reply.nlu.get("details") or {}
            if "intent_probs" in details:
                # Три найімовірніші наміри моделі ("other" – поза темою) і впевненість напряму й фрагмента.
                nlu["top3"] = dict(list(details["intent_probs"].items())[:3])
                nlu["area_p"], nlu["fragment_p"] = details.get("area_p"), details.get("fragment_p")
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "session": session.id,
            "label": session.label,
            "turn": turn,
            "event": kind,
            "button": event.get("id") if kind == "button" else None,
            # Лише текст для класифікатора, без імені й телефону.
            "text": text if text and before not in FIELDS else None,
            "from": before or None,
            "to": reply.state,
            "path": [to for _, to, _ in reply.trace],
            "nlu": nlu,
            "handoff": any(to == "С12" for _, to, _ in reply.trace),
            "end": reply.state if reply.state in ENDS else None,
        }
        self.records.append(record)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
