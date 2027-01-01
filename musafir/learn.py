"""What the app learns from its mistakes. Faults from the checker and visitors'
reports are kept for the owner to look at. Only what the owner approves is used
on later trips. Without a database the app plans as before."""

import hashlib
import json
import re
from datetime import date, timedelta

from .facts import database

RECHECK = timedelta(days=183)  # hours and prices change, so they come back for review
KEPT_DAYS = 90  # faults and reports older than this are deleted
REPORTS_A_DAY = 100  # from all visitors together, so the list cannot be flooded
KINDS = ("hours", "closed_days", "shut", "price", "no_transit", "renamed", "gone")
WEEK = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
TABLES = """
CREATE TABLE IF NOT EXISTS musafir_faults (
    key text PRIMARY KEY, rule text, place text, city text, note text, count int, seen timestamptz);
CREATE TABLE IF NOT EXISTS musafir_approved (
    key text PRIMARY KEY, place text, city text, kind text, value jsonb, expires date);
"""


async def run(work):
    """What work(connection) returns, or None if there is no database or it fails."""
    async def with_tables(db):
        await db.execute(TABLES)
        return await work(db)

    return await database(with_tables)


def town(city: str) -> str:
    return city.split(",")[0].strip().lower()


def words(name: str) -> frozenset:
    # shortcut: the same words in any order. "Wat Arun Temple" is not "Wat Arun".
    return frozenset(re.findall(r"\w+", name.lower())) - {"the", "visit", "of"}


def clean(text, most: int) -> str:
    """One line of plain text: it goes into a table row or the AI's prompt."""
    return " ".join(re.sub(r"[|*<>\x00-\x1f]+", " ", str(text or "")).split())[:most]


# ---------- Faults and reports ----------


async def add(faults: list) -> bool:
    """faults: (key, rule, place, city, note). The same one again is counted."""
    async def work(db):
        await db.execute(f"DELETE FROM musafir_faults WHERE seen < now() - interval '{KEPT_DAYS} days'")
        await db.executemany(
            "INSERT INTO musafir_faults VALUES ($1, $2, $3, $4, $5, 1, now()) "
            "ON CONFLICT (key) DO UPDATE SET count = musafir_faults.count + 1, note = $5, seen = now()",
            faults,
        )
        return True

    return bool(await run(work))


async def record(faults: list) -> None:
    """faults: (rule, place, city, note) from the checker."""
    if faults:
        await add(list({
            (key := f"{rule}|{place}|{city}|{'' if place else note}".lower()): (key, rule, place, city, note[:300])
            for rule, place, city, note in faults
        }.values()))


def found(problems: list, plan: str, places: list, cities: list) -> list:
    """The checker's problems as faults, with the place of the row where there is one."""
    lines, faults = plan.splitlines(), []
    for problem in problems:
        line = lines[problem.line] if problem.line is not None else ""
        place = next((p for p in places if p["name"] in line), None)
        faults.append((
            problem.rule, place["name"] if place else "",
            place["city"] if place else ", ".join(map(town, cities)),
            re.sub(r"^\d{1,2}:\d{2}: ", "", problem.text),
        ))
    return faults


async def report(note: str, cities: list, plan_id: str) -> bool:
    """A visitor's report. False if it was not saved."""
    note, city = clean(note, 500), ", ".join(map(town, cities))

    async def work(db):
        today = await db.fetchval(
            "SELECT count(*) FROM musafir_faults WHERE rule = 'report' AND seen > now() - interval '1 day'"
        )
        if today >= REPORTS_A_DAY:
            return False
        key = "report|" + hashlib.sha256(f"{plan_id}|{note}".encode()).hexdigest()
        await db.execute(
            "INSERT INTO musafir_faults VALUES ($1, 'report', '', $2, $3, 1, now()) ON CONFLICT (key) DO NOTHING",
            key, city, note,
        )
        return True

    return bool(await run(work))


# ---------- Approved facts ----------


def read_value(kind: str, text: str) -> dict:
    """The owner's words as a fact. ValueError says what is expected."""
    text = clean(text, 200)
    if kind == "hours":
        times = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)\s*(?:-|to)\s*([01]?\d|2[0-4]):([0-5]\d)", text)
        if times:
            h1, m1, h2, m2 = map(int, times.groups())
            if h1 * 60 + m1 < h2 * 60 + m2 <= 24 * 60:
                return {"opens": h1 * 60 + m1, "closes": h2 * 60 + m2}
        raise ValueError("Write the hours like 09:00-17:00.")
    if kind == "closed_days":
        days = [d[:3].lower() for d in re.findall(r"[A-Za-z]+", text) if d.lower() != "and"]
        if days and all(d in WEEK for d in days) and len(set(days)) < 7:
            return {"closed": sorted({WEEK.index(d) for d in days})}
        raise ValueError("Write the weekdays it is closed, like Monday, Tuesday.")
    if kind == "shut":
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", text)
        if len(dates) == 2 and date.fromisoformat(dates[0]) <= date.fromisoformat(dates[1]):
            return {"first": dates[0], "last": dates[1]}
        raise ValueError("Write the first and last day, like 2027-01-05 to 2027-03-01.")
    if kind == "price":
        if re.fullmatch(r"\d{1,3}(\.\d+)?", text):
            return {"usd": float(text)}
        raise ValueError("Write one adult's ticket in US dollars, like 12.")
    if kind == "renamed":
        if text:
            return {"name": text[:100]}
        raise ValueError("Write the new name.")
    if kind in ("no_transit", "gone"):
        return {}
    raise ValueError("Unknown kind of fact.")


async def approve(place: str, city: str, kind: str, text: str, fault: str = "") -> bool:
    """Use this fact from now on, and take the fault it answers off the list."""
    place, city = clean(place, 100), clean(city, 60)
    if not words(place) or not town(city):
        raise ValueError("Give the place and its city.")
    value = read_value(kind, text)
    expires = None
    if kind == "shut":
        expires = date.fromisoformat(value["last"])
    elif kind not in ("renamed", "gone"):
        expires = date.today() + RECHECK
    key = f"{kind}|{' '.join(sorted(words(place)))}|{town(city)}"

    async def work(db):
        await db.execute(
            "INSERT INTO musafir_approved VALUES ($1, $2, $3, $4, $5, $6) "
            "ON CONFLICT (key) DO UPDATE SET place = $2, value = $5, expires = $6",
            key, place, city, kind, json.dumps(value), expires,
        )
        if fault:
            await db.execute("DELETE FROM musafir_faults WHERE key = $1", fault)
        return True

    return bool(await run(work))


async def delete(table: str, key: str) -> bool:
    name = {"fault": "musafir_faults", "fact": "musafir_approved"}[table]

    async def work(db):
        await db.execute(f"DELETE FROM {name} WHERE key = $1", key)
        return True

    return bool(await run(work))


async def everything() -> dict | None:
    """Both lists for the owner's page, or None if the database cannot be read."""
    async def work(db):
        faults = await db.fetch(
            "SELECT key, rule, place, city, note, count, seen FROM musafir_faults ORDER BY count DESC, seen DESC LIMIT 200"
        )
        facts = await db.fetch("SELECT key, place, city, kind, value, expires FROM musafir_approved ORDER BY city, place")
        return {
            "faults": [dict(f) | {"seen": f["seen"].date().isoformat()} for f in faults],
            "facts": [dict(f) | {
                "value": json.loads(f["value"]),
                "expires": f["expires"] and f["expires"].isoformat(),
                "expired": bool(f["expires"] and f["expires"] < date.today()),
            } for f in facts],
        }

    return await run(work)


async def approved(cities: list) -> list:
    """The facts in force for these cities, with one query."""
    towns = [town(c) for c in cities]
    rows = await run(lambda db: db.fetch(
        "SELECT place, city, kind, value FROM musafir_approved "
        "WHERE (expires IS NULL OR expires >= CURRENT_DATE) AND trim(split_part(lower(city), ',', 1)) = ANY($1)",
        towns, timeout=5,
    ))
    return [dict(row) | {"value": json.loads(row["value"])} for row in rows or []]


def about(place: dict, facts: list) -> list:
    return [f for f in facts if town(f["city"]) == town(place["city"]) and words(f["place"]) == words(place["name"])]


def during(value: dict, start: date | None, days: int) -> bool:
    first = start or date.today()
    return date.fromisoformat(value["first"]) <= first + timedelta(days=days - 1) and first <= date.fromisoformat(value["last"])


def unavailable(facts: list, start: date | None, days: int) -> str:
    """A line for the AI's prompt, so that it does not suggest places that are shut."""
    names = sorted({
        f["place"] for f in facts
        if f["kind"] == "gone" or f["kind"] == "shut" and during(f["value"], start, days)
    })
    return f"\nLeave out these, which are shut or no longer exist: {', '.join(names)}.\n" if names else ""


def apply(places: list, facts: list, start: date | None, days: int) -> list:
    """The places as the approved facts say they are."""
    kept = []
    for place in places:
        mine = about(place, facts)
        if any(f["kind"] == "gone" or f["kind"] == "shut" and during(f["value"], start, days) for f in mine):
            continue
        for fact in sorted(mine, key=lambda f: f["kind"] == "renamed"):  # the new name last
            if fact["kind"] in ("hours", "closed_days", "price", "renamed"):
                place.update(fact["value"])
            elif fact["kind"] == "no_transit":
                place["taxi"] = True
        kept.append(place)
    return kept
