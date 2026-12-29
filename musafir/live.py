"""Real flight fares and hotel rates from SerpApi (Google Flights and Hotels).

Needs SERPAPI_API_KEY. Without it, or when a search fails, the functions return
None or nothing and the app falls back to the model's estimates.
"""

import asyncio
import json
import logging
import os
import re
from datetime import date, datetime, timedelta

import httpx

from .costs import read_cost
from .flights import DAY, FLIGHT, as_hours, day_city, join_row, read_time, split_row
from .checks import split_days
from .rides import FIRST_TRAIN, PER_USD, minutes_to

logger = logging.getLogger(__name__)

# The free plan has 250 searches a month, so the same search is not repeated.
# shortcut: kept in memory, so a restart searches again.
cache = {}


def enabled() -> bool:
    return bool(os.getenv("SERPAPI_API_KEY"))


async def search(**params) -> dict | None:
    key = (date.today(), json.dumps(params, sort_keys=True))
    if key in cache:
        return cache[key]
    secret = os.getenv("SERPAPI_API_KEY", "")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                "https://serpapi.com/search.json", params=params | {"api_key": secret}
            )
        data = response.json()
        if response.status_code != 200 or data.get("error"):
            message = str(data.get("error") or response.status_code)
            logger.warning("SerpApi: %s", message.replace(secret or "-", "***"))
            return None
    except (httpx.HTTPError, ValueError) as error:
        # The error text can contain the key, so log only its type.
        logger.warning("SerpApi search failed: %s", type(error).__name__)
        return None
    if len(cache) >= 100:
        del cache[next(iter(cache))]
    cache[key] = data
    return data


def exchange(source: str, target: str) -> float:
    """How much of target one unit of source is worth, roughly."""
    if source == target or not source or not target:
        return 1
    if source not in PER_USD or target not in PER_USD:
        logger.warning("No exchange rate from %s to %s", source, target)
        return 1
    return PER_USD[target] / PER_USD[source]


def trip_dates(start_date: str, days: int) -> tuple[date, date, bool]:
    """Departure and return, and whether the app had to assume the departure."""
    try:
        start = date.fromisoformat(start_date)
    except (ValueError, TypeError):
        start = None
    assumed = not start or start <= date.today()
    if assumed:
        start = date.today() + timedelta(days=30)
    return start, start + timedelta(days=max(1, (days or 5) - 1)), assumed


def airports(codes: str) -> str:
    """Itami has only domestic flights, but the model often names it for Osaka.
    Sorted, so that the same trip finds its saved search."""
    return ",".join(sorted(set(codes.replace("ITM", "KIX").split(","))))


def value(option: dict, back: bool = False, fastest: int = 0, ride: int = 0) -> float:
    """The price, counted as 3% more for each hour it takes longer than the fastest,
    and 25% more if it lands before 6 or leaves too early: before 6, or on the way
    back before the first train gets there 3 hours ahead."""
    start = option["flights"][0].get("departure_airport") or {}
    end = option["flights"][-1].get("arrival_airport") or {}
    leaves, lands = (read_time(str(place.get("time"))[-5:]) or 0 for place in (start, end))
    first = FIRST_TRAIN + max(minutes_to(start.get("id")), ride) + 180 if back else 6 * 60
    fine = leaves >= first and lands >= 6 * 60
    longer = max(0, (option.get("total_duration") or fastest) - fastest) / 60
    return option["price"] * (1 if fine else 1.25) * (1 + 0.03 * longer)


def options(data: dict | None, back: bool = False, ride: int = 0) -> list:
    """The priced flights of a response, the best value of Google's best first."""
    data = data or {}
    for group in ("best_flights", "other_flights"):
        found = [o for o in data.get(group, []) if o.get("price") and o.get("flights")]
        if found:
            fastest = min((o["total_duration"] for o in found if o.get("total_duration")), default=0)
            return sorted(found, key=lambda o: value(o, back, fastest, ride))
    return []


def one_way(option: dict) -> dict:
    """When one direction leaves and lands, by the local clocks."""
    segments = option["flights"]
    leaves = datetime.fromisoformat(segments[0]["departure_airport"]["time"])
    lands = datetime.fromisoformat(segments[-1]["arrival_airport"]["time"])
    days = (lands.date() - leaves.date()).days
    return {
        "time": f"{leaves:%H:%M}",
        "shift": days * DAY
        + (lands.hour - leaves.hour) * 60
        + lands.minute
        - leaves.minute,
        "duration": option.get("total_duration") or 0,
        "airlines": ", ".join(dict.fromkeys(s["airline"] for s in segments)),
        "numbers": ", ".join(s.get("flight_number", "") for s in segments),
        "stops": [layover.get("id", "") for layover in option.get("layovers", [])],
        "from": segments[0]["departure_airport"]["id"],
        "to": segments[-1]["arrival_airport"]["id"],
        "from_name": segments[0]["departure_airport"].get("name", ""),
        "to_name": segments[-1]["arrival_airport"].get("name", ""),
        "date": f"{leaves:%d %b %Y}",
    }


async def flights(
    home: str,
    outbound_to: str,
    return_from: str,
    start: date,
    end: date,
    currency: str,
    adults: int,
    ride: int = 0,
) -> dict | None:
    """The fare for the whole journey, with the flights there and back.
    ride: minutes to the airport on the way home, if that is a long way."""
    home, outbound_to, return_from = map(airports, (home, outbound_to, return_from))
    query = {"engine": "google_flights", "currency": currency, "adults": adults}
    if return_from == outbound_to:
        query |= {
            "type": 1,
            "departure_id": home,
            "arrival_id": outbound_to,
            "outbound_date": str(start),
            "return_date": str(end),
        }
    else:  # fly home from another city
        legs = [(home, outbound_to, start), (return_from, home, end)]
        query |= {
            "type": 3,
            "multi_city_json": json.dumps(
                [{"departure_id": a, "arrival_id": b, "date": str(d)} for a, b, d in legs]
            ),
        }
    there = options(await search(**query))
    if not there or not there[0].get("departure_token"):
        return None
    # The way back, and the price of both, need the chosen flight's token.
    back = options(await search(**query, departure_token=there[0]["departure_token"]), back=True, ride=ride)
    if not back:
        return None
    try:
        return {
            "price": back[0]["price"],
            "currency": currency,
            "adults": adults,
            "out": one_way(there[0]),
            "back": one_way(back[0]),
        }
    except (KeyError, IndexError, ValueError, TypeError):
        logger.warning("SerpApi flights came back in an unexpected form")
        return None


def flight_section(found: dict, home: str, first: str, last: str, assumed: bool) -> str:
    people = f"{found['adults']} adult{'s' * (found['adults'] > 1)}"
    parts = [
        f"**Google Flights, checked {date.today():%d %b %Y}:** "
        f"{found['currency']} {found['price']:,} round trip for {people}."
    ]
    for way, origin, destination in (("out", home, first), ("back", last, home)):
        flight = found[way]
        stops = f"via {', '.join(flight['stops'])}" if flight["stops"] else "non-stop"
        lands = read_time(flight["time"]) + flight["shift"]
        later = f" (+{lands // DAY} day)" if lands >= DAY else ""
        # "A to B: 8 h" is what the app reads the durations from.
        parts.append(
            f"{origin} to {destination}: {as_hours(flight['duration'])}, {stops}\n"
            f"- {flight['date']}, {flight['airlines']} ({flight['numbers']})\n"
            f"- Leaves {flight['from']} at {flight['time']}, lands {flight['to']} at "
            f"{lands % DAY // 60:02}:{lands % 60:02}{later}, local times"
        )
    if assumed:
        parts.append("No travel dates were given, so these assume the dates above.")
    return "\n\n".join(parts)


def apply_flights(itinerary: str, found: dict, origin: str, home: str) -> str:
    """Put the real times and fare into the flight rows."""
    days = split_days(itinerary)
    for number, day in enumerate(days):
        lines = day.split("\n")
        for i, line in enumerate(lines):
            cells = split_row(line)
            flight = FLIGHT.search(cells[1]) if cells else None
            way = flight[1].upper() if flight else ""
            if way == "OUTBOUND":
                lines[i] = join_row([found["out"]["time"], cells[1], f"{found['price']}"])
            elif way == "RETURN":
                route = f"RETURN FLIGHT: {origin} to {home}"
                lines[i] = join_row([found["back"]["time"], route, "0"])
        days[number] = "\n".join(lines)
    return "".join(days)


# Google lists hotels of these neighbours under Dubai and Singapore.
NEXT_CITY = re.compile(r"Sharjah|Ajman|Johor", re.I)


# Google calls hostels hotels, so go by what their name or description says.
# shortcut: chains that say it in neither are listed by hand. Add one when it shows up.
HOSTEL = re.compile(
    r"hostel|poshtel|\bdorms?\b|dormitor|\bcapsules?\b|\bpods?\b|backpack|\bbunks?\b"
    r"|zostel|gostops|dreamyard|madpackers|\bmillennials\b", re.I
)
BED = 8  # dollars a night. Below that it is a bed in a shared room, not a room.


def asks_hostel(request: str) -> bool:
    wanted = re.sub(r"(?i)\b(?:no|not|without|avoid)\s+(?:\w+\s+){0,2}?(?:hostel|dorm|capsule)\w*", "", request)
    return bool(re.search(r"(?i)hostel|\bdorm|backpack|capsule", wanted))


def minutes(text: str) -> int:
    """"1 hr 16 min" as minutes."""
    hours, rest = re.search(r"(\d+)\s*hr", text or ""), re.search(r"(\d+)\s*min", text or "")
    return (int(hours[1]) * 60 if hours else 0) + (int(rest[1]) if rest else 0)


def about(hotel: dict) -> dict:
    """What the rides and meals need to know: where it is, whether breakfast is
    free, and the minutes to the airport."""
    at = hotel.get("gps_coordinates") or {}
    airports = {}
    for place in hotel.get("nearby_places", []):
        ways = {t.get("type"): minutes(t.get("duration")) for t in place.get("transportations", [])}
        if "airport" in place.get("name", "").lower() and ways.get("Taxi"):
            airports[place["name"]] = {"taxi": ways["Taxi"], "public": ways.get("Public transport", 0)}
    return {
        "at": [at["latitude"], at["longitude"]] if "latitude" in at and "longitude" in at else None,
        "breakfast": "Free breakfast" in hotel.get("amenities", []),
        "airports": airports,
    }


async def city_hotels(
    city: str, start: date, end: date, currency: str, adults: int, luxury: bool, hostel: bool = False
) -> list[dict]:
    data = await search(
        engine="google_hotels",
        q=f"hotels in {city}",
        check_in_date=str(start),
        check_out_date=str(end),
        currency=currency,
        adults=adults,
    )
    found = []
    for hotel in (data or {}).get("properties", []):
        rate = (hotel.get("rate_per_night") or {}).get("extracted_lowest")
        if rate and hotel.get("name") and hotel.get("type", "hotel") == "hotel":
            if NEXT_CITY.search(hotel["name"]) and not NEXT_CITY.search(city):
                continue
            rating = hotel.get("overall_rating") or 0
            found.append(
                {"name": short_name(hotel["name"]), "city": city, "rate": round(rate), "rating": rating}
                | about(hotel)
                | {"shared": bool(HOSTEL.search(f"{hotel['name']} {hotel.get('description')}"))
                   or rate < BED * PER_USD.get(currency, 0)}
            )
    if not hostel:
        found = [hotel for hotel in found if not hotel["shared"]] or found
    good = [hotel for hotel in found if hotel["rating"] >= 4] or found
    # The cheapest well-rated ones, or the best-rated if luxury was asked for.
    order = (lambda h: -h["rating"]) if luxury else (lambda h: h["rate"])
    return sorted(good, key=order)[:3]


async def hotels(
    cities: list, start: date, end: date, currency: str, adults: int, luxury: bool, hostel: bool = False
) -> list[dict]:
    """Up to three hotels for each city, or nothing if any city has none."""
    found = await asyncio.gather(
        *(city_hotels(c, start, end, currency, adults, luxury, hostel) for c in cities)
    )
    return [hotel for city in found for hotel in city] if all(found) else []


def short_name(name: str) -> str:
    """Some listings carry an advert after the name."""
    return name.split("|")[0].strip() or name


def hotel_section(found: list, currency: str, start: date, end: date) -> str:
    rows = [
        f"- **{h['name']}**" + ("" if h["name"].endswith(f", {h['city']}") else f", {h['city']}")
        + f": {currency} {h['rate']:,} per night"
        + (f", rated {h['rating']}" if h["rating"] else "")
        for h in found
    ]
    return (
        f"**Google Hotels, checked {date.today():%d %b %Y}**, "
        f"rates for {start:%d %b} to {end:%d %b %Y}:\n\n" + "\n".join(rows)
    )


CHECK = re.compile(
    r"^\W*((?i:check)\W?(?i:in|out))\b(?!.*\b(?i:and|then|breakfast|lunch|dinner|rest)\b)"
    r"(?:\s+[^,;+&(]+(?:, [A-Z][\w ]*)?)?(?:\s*\(.*)?$"
)
NIGHT = re.compile(r"(?i)\|\W*hotel night\s*:\s*([^|]+)")


def plain(name: str) -> str:
    """The model changes the dashes and quotes in names."""
    return re.sub(r"\W+", " ", name).strip().lower()


def apply_hotels(itinerary: str, found: list) -> str:
    """Charge every night at a real hotel's rate, also one the model left out."""
    days = split_days(itinerary)
    city = ""
    for number, day in enumerate(days):
        city = day_city(day) or city
        lines = day.split("\n")
        nights = [i for i, line in enumerate(lines) if NIGHT.search(line)]
        for i in reversed(nights[:-1]):  # the model sometimes writes it at check-in too
            del lines[i]
        here = [h for h in found if h["city"].lower() == city.lower()]
        rows = [i for i, line in enumerate(lines) if split_row(line)]
        # add_landings takes it out again if the traveller is still flying.
        if here and rows and 0 < number < len(days) - 1 and not re.search(
            r"(?i)hotel night|return flight|overnight|night (?:train|bus)", day
        ):
            last = next((h for h in here if plain(h["name"]) in plain("".join(days[:number]))), here[0])
            lines.insert(rows[-1] + 1, join_row(["23:00", f"Hotel night: {last['name']}", "0"]))
        night = NIGHT.search("\n".join(lines))
        named = plain(night[1]) if night else ""
        booked = next((h["name"] for h in here or found if named and (named in plain(h["name"]) or plain(h["name"]) in named)), "")
        short = re.split(r"\s*(?:[,|:–]|\s-|-\s)", booked)[0]
        own = re.compile(rf"\b(?:the )?{re.escape(short)}\b", re.I) if len(short.split()) > 1 else None
        sleeps = bool(night)
        paid = here or found or any(NIGHT.search(line) and read_cost(split_row(line)[2], "") for line in lines)
        for i, line in enumerate(lines):
            cells = split_row(line)
            if sleeps and paid and cells and re.match(r"\W*check\W?in\b", cells[1], re.I) and read_cost(cells[2], "") != 0:
                # The night has its own row.
                cells = [cells[0], re.sub(r"\s*\([^)]*\b(?:room|night)\b[^)]*\)", "", cells[1]), "0"]
                lines[i] = join_row(cells)
            if found and cells and (check := CHECK.match(cells[1])):  # it can name another hotel
                where = "at hotel" if check[1].lower().endswith("in") else "from the hotel"
                lines[i] = join_row([cells[0], f"{check[1]} {where}", *cells[2:]])
            elif cells and own and not NIGHT.search(line):  # "Dinner at Ambay Villa"
                lines[i] = join_row([cells[0], own.sub("the hotel", cells[1]), *cells[2:]])
            night = NIGHT.search(line) if cells else None
            if not night:
                continue
            named = plain(night[1])
            match = next(
                (h for h in here or found if plain(h["name"]) in named or named in plain(h["name"])),
                here[0] if here else None,
            )
            if match:
                lines[i] = join_row([cells[0], f"Hotel night: {match['name']}", str(match["rate"])])
        days[number] = "\n".join(lines)
    return "".join(days)


def airport_ways(itinerary: str, found: list, flight: dict | None) -> tuple:
    """Google's minutes from the first and the last night's hotel to the airports of
    the flights there and back, or None where it does not say."""
    nights = [plain(night) for night in NIGHT.findall(itinerary)]
    if not flight or not nights:
        return None, None

    def way(night: str, airport: str) -> dict | None:
        return next((h["airports"].get(airport) for h in found if plain(h["name"]) == night), None)

    return way(nights[0], flight["out"]["to_name"]), way(nights[-1], flight["back"]["from_name"])
