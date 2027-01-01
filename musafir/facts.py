"""The fact store: real places, kept in the database so that every visitor and
every server process shares them. Without a key or a database it still works,
with less: no confirmed hours, and nothing kept after a restart."""

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone

import httpx

from .schedule import road_km

logger = logging.getLogger(__name__)

KEPT = timedelta(days=30)  # places and hours change rarely
NEAR = 15  # km from where the AI put it. Farther is another place of that name.
memory = {}  # key: (value, checked_at)
DAYS = ["mo", "tu", "we", "th", "fr", "sa", "su"]
HOURS = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")


async def database(work):
    """What work(connection) returns, or None if there is no database or it fails."""
    url = os.getenv("DATABASE_URL")
    if not url:
        return None
    import asyncpg

    try:
        connection = await asyncpg.connect(url.split("?")[0].replace("+asyncpg", ""), ssl="require", timeout=5)
        try:
            try:
                await connection.execute(
                    "CREATE TABLE IF NOT EXISTS musafir_facts (key text PRIMARY KEY, value jsonb, checked_at timestamptz)"
                )
            except asyncpg.UniqueViolationError:
                pass  # another visitor made it at the same moment
            return await work(connection)
        finally:
            await connection.close()
    except Exception as error:  # the error text can contain the password
        logger.warning("Fact store unavailable: %s", type(error).__name__)
        return None


async def load(keys: list) -> None:
    """Bring these facts into memory, all with one query."""
    rows = await database(lambda db: db.fetch(
        "SELECT key, value, checked_at FROM musafir_facts WHERE key = ANY($1)", keys, timeout=5
    ))
    for row in rows or []:
        memory[row["key"]] = json.loads(row["value"]), row["checked_at"]


def known(key: str) -> dict | None:
    value, checked = memory.get(key, (None, None))
    return value if checked and datetime.now(timezone.utc) - checked < KEPT else None


async def save(found: dict) -> None:
    now = datetime.now(timezone.utc)
    memory.update({key: (value, now) for key, value in found.items()})
    await database(lambda db: db.executemany(
        "INSERT INTO musafir_facts VALUES ($1, $2, $3) "
        "ON CONFLICT (key) DO UPDATE SET value = $2, checked_at = $3",
        [(key, json.dumps(value), now) for key, value in found.items()], timeout=5,
    ))


def read_hours(text: str) -> dict | None:
    """OpenStreetMap opening hours, such as "Tu-Su 09:00-17:00; Mo off", as
    {"opens": minutes, "closes": minutes, "closed": [weekdays]}. None if the
    text says something that this does not understand."""
    text = (text or "").strip().lower()
    if text == "24/7":
        return {"opens": 0, "closes": 24 * 60, "closed": []}
    open_days, shut, hours = set(), set(), None
    for part in filter(None, (p.strip() for p in text.split(";"))):
        days = set()
        while found := re.match(rf"({'|'.join(DAYS)})(?:\s*-\s*({'|'.join(DAYS)}))?\s*,?\s*", part):
            a, b = DAYS.index(found[1]), DAYS.index(found[2] or found[1])
            days |= {(a + i) % 7 for i in range((b - a) % 7 + 1)}
            part = part[found.end():]
        if part.startswith("ph"):
            continue  # public holidays
        if part in ("off", "closed") and days:
            shut |= days
        elif found := HOURS.match(part):  # the first of the day's opening times
            h1, m1, h2, m2 = map(int, found.groups())
            if hours is None:
                hours = h1 * 60 + m1, (h2 * 60 + m2) or 24 * 60
            open_days |= days or set(range(7))
        else:
            return None
    if not hours or hours[1] <= hours[0]:
        return None
    return {"opens": hours[0], "closes": hours[1], "closed": sorted(shut | set(range(7)) - open_days)}


async def look_up(client, name: str, city: str, at: list) -> dict | None:
    """What Geoapify knows of a place, {} if it has no such place nearby, or None
    if it could not be asked."""
    key = os.getenv("GEOAPIFY_API_KEY")
    try:
        reply = await client.get("v1/geocode/search", params={
            "text": f"{name}, {city.split(',')[0]}", "bias": f"proximity:{at[1]},{at[0]}", "limit": 1, "apiKey": key,
        })
        reply.raise_for_status()
        found = reply.json()["features"]
        if not found:
            return {}
        place = found[0]["properties"]
        position = [place["lat"], place["lon"]]
        # A bare town or district means that the place itself is unknown.
        if place.get("result_type") not in ("amenity", "building", "street", "suburb") or road_km(position, at) > NEAR:
            return {}
        fact = {"at": position, "hours": None}
        details = await client.get("v2/place-details", params={"id": place["place_id"], "apiKey": key})
        if details.is_success and details.json().get("features"):
            fact["hours"] = read_hours(details.json()["features"][0]["properties"].get("opening_hours"))
        return fact
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as error:
        logger.warning("Place lookup failed: %s", type(error).__name__)  # the URL holds the key
        return None


async def confirm(places: list) -> list:
    """The places with real positions and opening hours. One that the map does not
    know keeps what the AI said, marked as an estimate."""
    def key_of(place: dict) -> str:
        return f"place:{place['name']}|{place['city']}".lower()

    missing = [key_of(p) for p in places if known(key_of(p)) is None]
    if missing:
        await load(missing)
    limit, found = asyncio.Semaphore(5), {}
    async with httpx.AsyncClient(base_url="https://api.geoapify.com/", timeout=8) as client:

        async def one(place: dict) -> None:
            key = key_of(place)
            if known(key) is None and os.getenv("GEOAPIFY_API_KEY"):
                async with limit:
                    fact = await look_up(client, place["name"], place["city"], place["at"])
                if fact is not None:
                    found[key] = fact

        await asyncio.gather(*(one(place) for place in places))
    if found:
        await save(found)

    def confirmed(place: dict) -> dict:
        fact = known(key_of(place))
        if not fact or road_km(fact["at"], place["at"]) > NEAR:  # a namesake, also one kept from before
            return place
        hours = dict(fact["hours"] or {})
        if hours:  # often without the closing days, so nobody is sent to a door that one of the two calls shut
            closed = sorted({*hours["closed"], *place.get("closed", [])})
            hours["closed"] = closed if len(closed) < 7 else hours["closed"]
            if place.get("told"):
                opens, closes = max(hours["opens"], place["opens"]), min(hours["closes"], place["closes"])
                if closes - opens >= place["minutes"]:
                    hours |= {"opens": opens, "closes": closes}
        return place | {"at": fact["at"], "source": "map"} | hours

    return [confirmed(place) for place in places]
