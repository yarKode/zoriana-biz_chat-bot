"""Тестові сесії лабораторної роботи № 5: умовні відвідувачі і правила, за якими вони відповідають боту.

Кожен відвідувач (V01 – V30) має мету (отримати відповідь сайту, залишити заявку, термінове звернення,
відмовитися від згоди, піти) і сценарій лаби 2 (S1 – S8) або лаби 3 (Н – неактивність, С17). Перше
повідомлення і заплановані відхилення (помилка в номері, "Назад", "Головне меню", пауза) задано наперед,
а на те, що бот покаже далі, відвідувач реагує за простими правилами (act): обирає свій напрям,
підтверджує здогадку бота, лише якщо вона правильна, повертається назад, якщо бот показав не той напрям.
Тому шлях сесії залежить від справжнього класифікатора, а не записаний у скрипті.

Для кожної фрази вільного тексту вказано, як її мав би зрозуміти бот (Phrase.intent, area, fragment), за
тими самими правилами розмітки, що й навчальний датасет (nlu/dataset.txt: у термінових фраз і трудових
спорів напряму немає). За цими мітками працює ідеальний класифікатор (oracle): з ним рахується еталонна
довжина діалогу і стан, у який бот мав перейти після кожної фрази.

Ім'я й телефон тестових відвідувачів вигадані; у журнал подій вони не потрапляють.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .content import AREAS, FRAGMENTS
from .nlu import NluResult
from .nlu.model import is_question

MAX_ACTIONS = 20  # запобіжник скрипта від зациклення, а не модель терпіння відвідувача


@dataclass
class Phrase:
    text: str
    intent: str  # service, apply, human, urgent, unknown – як фразу мав би зрозуміти бот (мітка)
    area: str | None = None
    fragment: str | None = None


def B(button: str) -> dict:
    return {"type": "button", "id": button}


IDLE = {"type": "idle"}


@dataclass
class Visitor:
    id: str
    scenario: str  # S1 – S8 (лаба 2) або Н (неактивність, С17 лаби 3)
    title: str
    goal: str  # info, apply, urgent, lawyer, refuse, leave
    expected: str  # очікуваний кінцевий стан К1 – К5 або "–" (відвідувач закриває чат)
    area: str | None = None  # напрям, який має на увазі відвідувач
    fragment: str | None = None  # відповідь сайту, яку він шукає (мета info)
    urgent_kind: str = "criminal"
    first: Phrase | None = None  # перше повідомлення вільним текстом; None – починає з кнопок
    detours: dict[str, list] = field(default_factory=dict)  # стан → дії при першому потраплянні в нього
    names: list[str] = field(default_factory=lambda: ["Олена"])
    phones: list[str] = field(default_factory=lambda: ["067 123 45 67"])
    leave_at: str | None = None  # стан, у якому відвідувач закриває чат

    def phrases(self) -> list[Phrase]:
        found = [self.first] if self.first else []
        for actions in self.detours.values():
            found += [a for a in actions if isinstance(a, Phrase)]
        return found


P = Phrase
VISITORS: list[Visitor] = [
    # S1. Основний шлях кнопками
    Visitor("V01", "S1", "Вартість послуг у господарському спорі", "info", "К1", area="business", fragment="cost"),
    Visitor("V02", "S1", "Заявка з цивільної справи", "apply", "К2", area="civil", names=["Ігор"]),
    Visitor("V03", "S1", "Заявка без визначеного напряму", "apply", "К2", area=None, names=["Тетяна"],
            detours={"С1": [B("services")]}),
    # S2. Термінове звернення
    Visitor("V04", "S2", "Термінове кнопками: кримінальне провадження", "urgent", "К3", area="criminal"),
    Visitor("V05", "S2", "Затримання сина, вільний текст", "urgent", "К3", area="criminal",
            first=P("сина щойно затримала поліція, що робити", "urgent")),
    Visitor("V06", "S2", "ДТП і вилучення прав, вільний текст російською", "urgent", "К3", area="traffic",
            urgent_kind="traffic", first=P("попал в аварию, сейчас забирают права", "urgent")),
    # S3. Вільний текст і повернення в правила
    Visitor("V07", "S3", "Аліменти, питання вільним текстом", "apply", "К2", area="family",
            first=P("колишній чоловік не платить на дитину, як стягнути борг", "service", "family")),
    Visitor("V08", "S3", "Вартість спору з постачальником російською", "info", "К1", area="business",
            fragment="cost", first=P("сколько стоит ведение спора с поставщиком", "service", "business", "cost")),
    Visitor("V09", "S3", "Оскарження рішення податкової", "apply", "К2", area="state",
            first=P("хочу оскаржити податкове повідомлення-рішення", "service", "state")),
    Visitor("V10", "S3", "Онлайн-консультація щодо спадщини", "info", "К1", area="civil", fragment="online",
            first=P("можна отримати консультацію по відеозв'язку щодо спадщини?", "service", "civil", "online")),
    Visitor("V11", "S3", "Незаконне звільнення", "apply", "К2", area="civil", names=["Віктор"],
            first=P("мене звільнили з роботи без жодної причини", "service")),
    Visitor("V12", "S3", "Питання про вартість в описі напряму", "info", "К1", area="family", fragment="cost",
            detours={"С3": [P("а скільки коштуватиме справа про розлучення?", "service", "family", "cost")]}),
    # S4. Нерозпізнаний запит
    Visitor("V13", "S4", "Нечіткий запит, напрям з уточнення", "apply", "К2", area="civil",
            first=P("у мене проблема, не знаю з чого почати", "unknown")),
    Visitor("V14", "S4", "Два нечіткі повідомлення поспіль", "lawyer", "К2", area=None, names=["Павло"],
            first=P("доброго дня, підкажіть будь ласка", "unknown"),
            detours={"С15": [P("ну це складно пояснити", "unknown")]}),
    Visitor("V15", "S4", "Нечіткий запит російською, адвокат з уточнення", "lawyer", "К2", area=None,
            first=P("есть один вопрос", "unknown"), detours={"С15": [B("lawyer")]}),
    Visitor("V16", "S4", "Сусіди заливають квартиру", "apply", "К2", area="civil",
            first=P("сусіди зверху вже втретє заливають мою квартиру", "service", "civil")),
    # S5. Некоректне введення
    Visitor("V17", "S5", "Неповний номер телефону", "apply", "К2", area=None, phones=["067 12", "0671234567"]),
    Visitor("V18", "S5", "Дві помилки в номері, допомога з телефоном", "lawyer", "К2", area=None,
            phones=["не хочу давати номер", "+38 067", "067 765 43 21"]),
    Visitor("V19", "S5", "Ім’я цифрами", "apply", "К2", area=None, names=["12345", "Марія"]),
    # S6. Повернення до попереднього етапу і головного меню
    Visitor("V20", "S6", "Помилковий напрям, \"Назад\"", "apply", "К2", area="family",
            detours={"С2": [B("area:civil")]}),
    Visitor("V21", "S6", "\"Головне меню\" під час заявки і продовження", "apply", "К2", area=None,
            detours={"С8": [B("menu")]}),
    Visitor("V22", "S6", "Вихід із заявки в меню і закриття чату", "leave", "–", area="criminal",
            detours={"С8": [B("menu"), B("menu")]}, leave_at="С1"),
    # S7. Питання, відповіді на яке немає на сайті
    Visitor("V23", "S7", "Робота у вихідні", "apply", "К2", area=None,
            first=P("ви працюєте у вихідні дні?", "service")),
    Visitor("V24", "S7", "Оплата частинами", "apply", "К2", area=None,
            first=P("чи можна оплатити послуги частинами?", "service")),
    Visitor("V25", "S7", "Виїзд в інші міста, російською", "apply", "К2", area=None,
            first=P("а вы выезжаете в другие города?", "service")),
    # S8. Відмова від згоди на обробку даних
    Visitor("V26", "S8", "Відмова від згоди і завершення", "refuse", "К4", area=None,
            detours={"С10": [B("disagree")]}),
    Visitor("V27", "S8", "Відмова, повернення до згоди і передача", "apply", "К2", area=None,
            detours={"С10": [B("disagree")], "С11": [B("back_to_consent")]}),
    Visitor("V28", "S8", "Відмова, вихід у меню і закриття чату", "leave", "–", area=None,
            detours={"С10": [B("disagree")], "С11": [B("menu")]}, leave_at="С1"),
    # Н. Неактивність (С17, лаба 3)
    Visitor("V29", "Н", "Пауза і продовження", "info", "К1", area="business", fragment="online",
            detours={"С2": [IDLE]}),
    Visitor("V30", "Н", "Дві паузи поспіль", "leave", "К5", area="family", detours={"С3": [IDLE, IDLE]}),
]


def oracle(visitor: Visitor) -> dict[str, NluResult]:
    """Результати ідеального класифікатора для фраз відвідувача: правильний намір, висока зона."""
    results = {}
    for p in visitor.phrases():
        zone = "low" if p.intent == "unknown" else "high"
        results[p.text] = NluResult(intent=p.intent, zone=zone, confidence=0.9 if zone == "high" else 0.1,
                                    area=p.area, fragment=p.fragment, is_question=is_question(p.text))
    return results


def confirms(p: Phrase | None, nlu: dict) -> bool:
    """Чи погодиться відвідувач зі здогадкою бота в С14: порівнює те, що бот показав у питанні."""
    if p is None:
        return False
    if nlu.get("intent") == "service" and nlu.get("area"):
        return p.intent == "service" and nlu["area"] == p.area
    if nlu.get("intent") == "service" and nlu.get("fragment"):
        return nlu["fragment"] == p.fragment
    return nlu.get("intent") == p.intent


@dataclass
class Progress:
    """Що відвідувач уже зробив у сесії."""
    actions: int = 0
    queue: list = field(default_factory=list)
    used: set[str] = field(default_factory=set)
    names: int = 0
    phones: int = 0
    last_phrase: Phrase | None = None


def _shown_area(messages: list[str]) -> str | None:
    for m in messages:
        for key, (title, _) in AREAS.items():
            if m.startswith(title + "."):
                return key
    return None


def _shown_fragment(messages: list[str]) -> str | None:
    for m in messages:
        for key, (_, text) in FRAGMENTS.items():
            if m == text:
                return key
    return None


def act(v: Visitor, reply: dict, p: Progress) -> dict | Phrase | None:
    """Наступна дія відвідувача у відповідь на репліку бота; None – відвідувач закриває чат."""
    state = reply["state"]
    if reply["ended"] or p.actions >= MAX_ACTIONS:
        return None
    if v.leave_at == state and p.actions > 0 and not p.queue:
        return None
    if state in v.detours and state not in p.used:
        p.used.add(state)
        p.queue = list(v.detours[state])
    if p.queue:
        return p.queue.pop(0)

    if state == "С1":
        if v.first and "С1" not in p.used:
            p.used.add("С1")
            return v.first
        if v.goal == "urgent":
            return B("urgent")
        if v.goal == "lawyer":
            return B("lawyer")
        if v.goal == "info" or v.area:
            return B("services")
        return B("apply")
    if state in ("С2", "С15"):
        if v.area:
            return B("area:" + v.area)
        return B("lawyer") if state == "С15" else B("undecided")
    if state == "С3":
        if v.area and _shown_area(reply["messages"]) not in (None, v.area):
            return B("back")  # бот показав не той напрям
        if v.goal == "info" and v.fragment in ("cost", "online"):
            return B("frag:" + v.fragment)
        return B("apply")
    if state == "С4":
        if v.goal == "info" and _shown_fragment(reply["messages"]) == v.fragment:
            return B("helped")
        return B("apply")
    if state == "С5":
        return B("apply")
    if state == "С6":
        return B("urgent:" + v.urgent_kind)
    if state == "С7":
        p.names += 1
        return {"type": "text", "text": v.names[min(p.names, len(v.names)) - 1]}
    if state == "С8":
        p.phones += 1
        return {"type": "text", "text": v.phones[min(p.phones, len(v.phones)) - 1]}
    if state == "С9":
        return B("retry_phone")
    if state == "С10":
        return B("agree")
    if state == "С11":
        return B("finish")
    if state == "С14":
        return B("yes") if confirms(p.last_phrase, reply.get("nlu") or {}) else B("other_area")
    if state == "С16":
        return B("continue_app")
    if state == "С17":
        return B("continue")
    return B("menu")


def to_event(action: dict | Phrase) -> dict:
    if isinstance(action, Phrase):
        return {"type": "text", "text": action.text}
    return action
