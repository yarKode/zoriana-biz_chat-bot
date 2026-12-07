"""Обробка журналу подій лаби 5: перевірка даних, метрики, таблиці й графіки.

    .venv/bin/python scripts/analyze_sessions.py [artifacts/sessions/events.jsonl]

Вхід – журнал подій сервера (events.jsonl) і план тестових сесій (plan.json, scripts/run_sessions.py).
Вихід у artifacts/sessions/: sessions.csv (одна сесія – один рядок), phrases.csv (фрази вільного тексту),
metrics.json (значення метрик і перевірка даних), fig_*.png (графіки для звіту).

Метрики:
  M1 Частка успішно завершених сценаріїв = сесії з кінцем К1, К2 або К3 / усі сесії з хоча б однією дією × 100 %
  M2 Середня довжина діалогу = дії відвідувача (кнопки й повідомлення) у сесіях / кількість сесій
  M3 Частка нерозпізнаних фраз = фрази в низькій зоні або зі збоєм класифікатора / усі фрази, передані
     класифікатору С13 × 100 %
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "sessions"
SUCCESS = {"К1", "К2", "К3"}
ACTIONS = {"button", "text"}
FIELDS = ["ts", "session", "label", "turn", "event", "button", "text", "from", "to", "path", "nlu", "handoff", "end"]

# Палітра: слоти 1–4 категоріальної палітри скіла dataviz у фіксованому порядку; текст – нейтральними кольорами.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 250,
})


def load(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def check(df: pd.DataFrame, plan: pd.DataFrame) -> dict:
    """Повнота й коректність даних: поля, нумерація ходів, початок і кінець сесій, відповідність плану."""
    problems = []
    missing = [f for f in FIELDS if f not in df.columns]
    if missing:
        problems.append(f"немає полів {missing}")
    for session, g in df.groupby("session", sort=False):
        turns = g["turn"].tolist()
        if turns != list(range(len(turns))):
            problems.append(f"{session}: пропущені ходи {turns}")
        if g.iloc[0]["event"] != "start":
            problems.append(f"{session}: немає події start")
        ends = g.index[g["end"].notna()].tolist()
        if ends and ends[0] != g.index[-1]:
            problems.append(f"{session}: події після кінцевого стану")
    if df["label"].nunique() != df["session"].nunique():
        problems.append("мітки сесій не взаємно однозначні з ідентифікаторами")
    unknown = set(df["label"]) - set(plan["id"])
    if unknown:
        problems.append(f"сесії поза планом {sorted(unknown)}")
    lost = set(plan["id"]) - set(df["label"])
    if lost:
        problems.append(f"заплановані сесії без записів {sorted(lost)}")
    classified = df[df["nlu"].notna()]
    no_text = classified["text"].isna().sum()
    if no_text:
        problems.append(f"{no_text} результатів класифікатора без тексту фрази")
    return {"records": len(df), "sessions": int(df["session"].nunique()), "problems": problems}


def per_session(df: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, g in df.groupby("label", sort=False):
        ends = g["end"].dropna()
        if len(ends):
            g = g.loc[:ends.index[0]]  # одиниця аналізу – від відкриття чату до першого кінцевого стану
        nlu = g["nlu"].dropna()
        rows.append({
            "label": label,
            "actions": int(g["event"].isin(ACTIONS).sum()),
            "end": ends.iloc[0] if len(ends) else "–",
            "handoff": bool(g["handoff"].any()),
            "phrases": len(nlu),
            "fallbacks": int(sum(n.get("zone") == "low" or n.get("status") == "error" for n in nlu)),
            "first_ts": g["ts"].iloc[0],
        })
    s = pd.DataFrame(rows).merge(plan[["id", "scenario", "title", "goal", "expected", "ideal_actions"]],
                                 left_on="label", right_on="id").drop(columns="id")
    s["success"] = s["end"].isin(SUCCESS)
    s["as_planned"] = s["end"] == s["expected"]
    s["excess"] = s["actions"] - s["ideal_actions"]
    return s


def per_phrase(df: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    truth = {(v["id"], p["text"]): p for _, v in plan.iterrows() for p in v["phrases"]}
    rows = []
    for _, r in df[df["nlu"].notna()].iterrows():
        n, t = r["nlu"], truth.get((r["label"], r["text"]), {})
        rows.append({
            "label": r["label"], "text": r["text"], "from": r["from"], "to": r["to"],
            "zone": n.get("zone") or "збій", "confidence": n.get("confidence"), "intent": n.get("intent"),
            "area": n.get("area"), "fragment": n.get("fragment"),
            "true_intent": t.get("intent"), "true_area": t.get("area"), "true_fragment": t.get("fragment"),
            "expected_to": t.get("route"),
            "second": list((n.get("top3") or {}).items())[1][0] if len(n.get("top3") or {}) > 1 else None,
            "second_p": list((n.get("top3") or {}).items())[1][1] if len(n.get("top3") or {}) > 1 else None,
            "fragment_p": n.get("fragment_p"),
        })
    p = pd.DataFrame(rows)
    p["route_ok"] = p["to"] == p["expected_to"]
    return p


def metrics(s: pd.DataFrame, p: pd.DataFrame) -> dict:
    active = s[s["actions"] > 0]
    return {
        "M1": {"name": "Частка успішно завершених сценаріїв", "numerator": int(active["success"].sum()),
               "denominator": len(active), "value": round(100 * active["success"].mean(), 1), "unit": "%"},
        "M2": {"name": "Середня довжина діалогу", "total_actions": int(active["actions"].sum()),
               "sessions": len(active), "value": round(active["actions"].mean(), 2), "unit": "дії",
               "median": float(active["actions"].median()), "min": int(active["actions"].min()),
               "max": int(active["actions"].max()), "ideal_mean": round(active["ideal_actions"].mean(), 2),
               "excess_total": int(active["excess"].sum()), "excess_sessions": int((active["excess"] > 0).sum())},
        "M3": {"name": "Частка нерозпізнаних фраз", "numerator": int(s["fallbacks"].sum()),
               "denominator": int(s["phrases"].sum()), "value": round(100 * s["fallbacks"].sum() / s["phrases"].sum(), 1),
               "unit": "%", "route_ok": int(p["route_ok"].sum()),
               "zones": {z: int(n) for z, n in p["zone"].value_counts().items()}},
    }


def _bar_labels(ax, bars, values, inside_color="white"):
    for bar, value in zip(bars, values):
        if value:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2, str(value),
                    ha="center", va="center", color=inside_color, fontsize=8.5, fontweight="bold")


def fig_outcomes(s: pd.DataFrame, path: Path) -> None:
    """Результати сесій за сценаріями: горизонтальні складені стовпці."""
    order = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Н"]
    names = {"S1": "S1 Основний шлях", "S2": "S2 Термінове", "S3": "S3 Вільний текст",
             "S4": "S4 Нерозпізнаний запит", "S5": "S5 Некоректне введення", "S6": "S6 Назад і меню",
             "S7": "S7 Немає відповіді", "S8": "S8 Відмова від згоди", "Н": "Н Неактивність (С17)"}
    cats = [("Успішно (К1–К3)", lambda g: g["success"], BLUE),
            ("Відмова від згоди (К4)", lambda g: g["end"] == "К4", ORANGE),
            ("Завершено через неактивність (К5)", lambda g: g["end"] == "К5", AQUA),
            ("Чат закрито без результату", lambda g: g["end"] == "–", YELLOW)]
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    left = pd.Series(0, index=order)
    for title, rule, color in cats:
        counts = pd.Series({sc: int(rule(s[s["scenario"] == sc]).sum()) for sc in order})
        bars = ax.barh([names[o] for o in order], counts, left=left, color=color, height=0.62,
                       edgecolor="white", linewidth=1.2, label=title)
        _bar_labels(ax, bars, counts.tolist(), "white" if color in (BLUE, ORANGE) else INK)
        left += counts
    ax.invert_yaxis()
    ax.set_xlabel("Кількість сесій")
    ax.set_xticks(range(0, int(left.max()) + 1))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_length(s: pd.DataFrame, mean: float, path: Path) -> None:
    """Довжина діалогу кожної сесії: еталонні дії і зайві дії через помилки класифікатора."""
    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    labels = [f"{r.label} {r.scenario}" for r in s.itertuples()]
    base = ax.barh(labels, s["ideal_actions"], color=BLUE, height=0.64, edgecolor="white", linewidth=1.0,
                   label="Дії, потрібні з правильним розпізнаванням (еталон)")
    extra = ax.barh(labels, s["excess"].clip(lower=0), left=s["ideal_actions"], color=ORANGE, height=0.64,
                    edgecolor="white", linewidth=1.0, label="Зайві дії через помилки класифікатора")
    _bar_labels(ax, base, s["ideal_actions"].tolist())
    _bar_labels(ax, extra, s["excess"].clip(lower=0).tolist())
    ax.axvline(mean, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(mean + 0.1, -0.9, f"середнє {mean:.2f}".replace(".", ","), color=INK, fontsize=8.5, va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Кількість дій відвідувача (кнопки й повідомлення)")
    ax.set_xticks(range(0, int((s["ideal_actions"] + s["excess"].clip(lower=0)).max()) + 1))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=1, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_phrases(p: pd.DataFrame, path: Path) -> None:
    """Фрази вільного тексту за зонами впевненості: чи обрав бот правильну гілку дерева рішень."""
    zones = [("high", "Висока (p ≥ 0,55)"), ("medium", "Середня (0,35 ≤ p < 0,55)"), ("low", "Низька (p < 0,35 або \"поза темою\")")]
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    ok = [int(((p["zone"] == z) & p["route_ok"]).sum()) for z, _ in zones]
    bad = [int(((p["zone"] == z) & ~p["route_ok"]).sum()) for z, _ in zones]
    names = [n for _, n in zones]
    b1 = ax.barh(names, ok, color=BLUE, height=0.58, edgecolor="white", linewidth=1.2,
                 label="Бот перейшов у правильний стан")
    b2 = ax.barh(names, bad, left=ok, color=ORANGE, height=0.58, edgecolor="white", linewidth=1.2,
                 label="Бот перейшов не в той стан")
    _bar_labels(ax, b1, ok)
    _bar_labels(ax, b2, bad)
    for y, (a, b) in enumerate(zip(ok, bad)):
        if a + b == 0:
            ax.text(0.1, y, "0", va="center", color=INK, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Кількість фраз")
    ax.set_xticks(range(0, max(a + b for a, b in zip(ok, bad)) + 1))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    events = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "events.jsonl"
    df = load(events)
    plan = pd.DataFrame(json.loads((events.parent / "plan.json").read_text(encoding="utf-8")))
    quality = check(df, plan)
    s = per_session(df, plan)
    p = per_phrase(df, plan)
    m = metrics(s, p)
    m["data_check"] = quality
    s.to_csv(OUT / "sessions.csv", index=False)
    p.to_csv(OUT / "phrases.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    fig_outcomes(s, OUT / "fig_outcomes.png")
    fig_length(s, m["M2"]["value"], OUT / "fig_length.png")
    fig_phrases(p, OUT / "fig_phrases.png")
    print(f"записів {quality['records']}, сесій {quality['sessions']}, проблем у даних: {len(quality['problems'])}")
    for problem in quality["problems"]:
        print("  –", problem)
    for key in ("M1", "M2", "M3"):
        print(f"{key} {m[key]['name']}: {m[key]['value']} {m[key]['unit']}")


if __name__ == "__main__":
    main()
