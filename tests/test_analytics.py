"""Журнал подій лаби 5: що пишеться на кожен хід і чого в журналі бути не повинно."""

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    import importlib

    import zoriana_bot.web as web

    importlib.reload(web)
    return TestClient(web.app), tmp_path


def run(c, label, *events):
    sid = c.post("/api/start", json={"label": label}).json()["session_id"]
    for event in events:
        res = c.post("/api/event", json={"session_id": sid, "event": event})
        assert res.status_code == 200, res.text
    return sid


def log(folder):
    return [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def B(button):
    return {"type": "button", "id": button}


def T(text):
    return {"type": "text", "text": text}


def test_one_record_per_turn_with_end_and_handoff(client):
    c, data = client
    sid = run(c, "V99", B("apply"), T("Андрій"), T("067 123 45 67"), B("agree"))
    records = log(data)
    assert [r["turn"] for r in records] == [0, 1, 2, 3, 4]
    assert {r["session"] for r in records} == {sid} and {r["label"] for r in records} == {"V99"}
    assert [r["event"] for r in records] == ["start", "button", "text", "text", "button"]
    assert [r["to"] for r in records] == ["С1", "С7", "С8", "С10", "К2"]
    assert records[-1]["path"] == ["С12", "К2"]
    assert records[-1]["handoff"] is True and records[-1]["end"] == "К2"
    assert not any(r["handoff"] or r["end"] for r in records[:-1])


def test_no_name_or_phone_in_log(client):
    c, data = client
    run(c, None, B("apply"), T("Андрій"), T("067 123 45 67"), B("agree"))
    text = (data / "events.jsonl").read_text(encoding="utf-8")
    assert "Андрій" not in text and "067 123 45 67" not in text and "+380671234567" not in text
    # Ім'я й телефон отримує лише адвокат.
    assert "Андрій" in (data / "handoffs.jsonl").read_text(encoding="utf-8")


def test_free_text_with_classifier_result(client):
    c, data = client
    run(c, "V98", T("ааа"))
    record = log(data)[-1]
    assert record["text"] == "ааа" and record["path"] == ["С13", "С15"]
    assert record["nlu"]["zone"] == "low" and record["nlu"]["intent"] == "unknown"


def test_idle_end_and_service_failure(client, monkeypatch):
    c, data = client
    run(c, "V97", B("services"), {"type": "idle"}, {"type": "idle"})
    records = log(data)
    assert [r["event"] for r in records[-2:]] == ["idle", "idle"] and records[-1]["end"] == "К5"

    import zoriana_bot.web as web
    from zoriana_bot.nlu.stub import FailingClassifier

    monkeypatch.setattr(web.bot, "nlu", FailingClassifier())
    run(c, "V96", T("потрібен адвокат"))
    assert log(data)[-1]["nlu"] == {"status": "error", "intent": None, "zone": None, "confidence": None,
                                    "area": None, "fragment": None}


def test_visitor_sessions_follow_plan():
    """Еталонні сесії (класифікатор розпізнає все правильно) закінчуються так, як заплановано."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_sessions import with_oracle

    from zoriana_bot.visitors import VISITORS

    for v in VISITORS:
        _, end, _ = with_oracle(v)
        assert end == v.expected or (v.expected == "–" and end == v.leave_at), v.id
