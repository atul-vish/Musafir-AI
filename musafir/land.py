"""Short trips go by train, bus or car instead of flying."""

import re

from .checks import moves_city, split_days
from .flights import FLIGHT, as_hours, clock, join_row, read_time, split_row
from .rides import PER_USD, level

LONGEST = 6  # hours each way. Beyond that flying is quicker, airport time included.
ASKED_LONGEST = 14  # if the user asks for a train, bus or car: one day of travel
SPEED = {"train": 250, "bus": 80, "car": 80}  # km/h at best, to catch hours that are too low
MODES = {"train": "Train", "bus": "Bus", "car": "Private car"}

FLY = re.compile(r"\b(?:fly|flying|flights?|plane|airlines?|by air)\b", re.I)
LAND = re.compile(
    r"\b(?:by|take|taking|via|on|using)\s+(?:\w+\s+){0,2}?(?P<by>train|rail|bus|road|car|cab|taxi)\b"
    r"|\b(?P<road>road\W?trip|driv(?:e|ing)|self\W?drive)\b", re.I
)

# The app writes the way to and from the station itself.
AT_STATION = re.compile(r"\b(?:railway|train|bus) (?:station|stand)\b|\bdeparture train\b|^\W*end of\b", re.I)
UNWANTED = re.compile(
    r"\b(?:instead of|rather than|not|no|without|avoid)\s+(?:\w+\s+){0,3}?"
    r"(?:trains?|rail|bus|road|car|driv\w+|fly\w*|flights?|plane)\b", re.I
)


def asked_mode(*messages: str) -> str:
    """How the user wants to travel: flight, train, bus, car or "" if not said.
    The first message that says it counts."""
    for message in messages:
        message = UNWANTED.sub("", message or "")
        land = LAND.search(message)
        if land:
            word = (land["by"] or "car").lower()
            return {"rail": "train", "train": "train", "bus": "bus"}.get(word, "car")
        if FLY.search(message):
            return "flight"
    return ""


def number(value) -> float:
    """The model sometimes writes 1500 as "₹1,500"."""
    digits = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(digits[0]) if digits else 0


def choose_land(way, asked: str, domestic: bool, adults: int, currency: str, cities: list) -> dict | None:
    """The journey by land in each direction, or None to fly. way is the model's
    {"mode", "km", "hours", "fare"} for one direction; fare is one ticket or one car."""
    if asked == "flight" or not (domestic or asked) or not isinstance(way, dict):
        return None
    mode = asked or str(way.get("mode")).lower()
    km, hours, fare = (number(way.get(key)) for key in ("km", "hours", "fare"))
    if mode not in MODES or not (km and hours):
        return None
    hours = max(hours, km / SPEED[mode])
    if hours > (ASKED_LONGEST if asked else LONGEST):
        return None
    # From 0.5 to 60 dollars an hour is believable.
    usd = PER_USD.get(currency)
    if usd and not 0.5 * usd <= fare / hours <= 60 * usd:
        fare = 10 * usd * hours * level(cities)
    count = -(-adults // 4) if mode == "car" else adults
    return {"mode": mode, "minutes": round(hours * 4) * 15, "fare": round(fare * count)}


def leaves(land: list) -> tuple[int, int]:
    """When to set off there, and back home so as to arrive by about 21:30.
    land has one journey each way."""
    return 7 * 60, max(7 * 60, min(17 * 60, 21 * 60 + 30 - land[1]["minutes"]))


def travel_section(land: list, asked: str, home: str, first: str, last: str, currency: str) -> str:
    names = [MODES[way["mode"]].lower() for way in land]
    why = "as you asked" if asked else "because flying would save little time on such a short trip"
    rows = "\n".join(
        f"- {a} to {b} by {name}: about {as_hours(way['minutes'])}, leaving around {clock(at)}, "
        f"about {currency} {way['fare']:,}"
        for a, b, name, way, at in zip((home, last), (first, home), names, land, leaves(land))
    )
    return (
        f"**By {' and '.join(dict.fromkeys(names))}**, {why}.\n\n{rows}\n\nThe times and fares are "
        "AI estimates for all travellers, so check a timetable or a map before booking."
        + ("" if asked else " Ask for flights if you would rather fly.")
    )


def land_rule(land: list, home: str, first: str, last: str) -> str:
    there, back = leaves(land)
    return f"""- The trip goes by {land[0]["mode"]}, not by air. Do NOT write the journeys between {home} and
  {first} or {last}, rides from or to a station, or any flight, because the app adds them.
- On Day 1 the first row is at {clock(there + land[0]["minutes"] + 45)} or later, in {first}.
- On the last day plan nothing after {clock(back - 75)}."""


def land_journey(itinerary: str, land: list, home: str, first: str, last: str) -> str:
    """Write the journeys there and back, and drop what overlaps them."""
    start, *days = [day.split("\n") for day in split_days(itinerary)]
    if not days:
        return itinerary
    there, back = leaves(land)
    arrives = there + land[0]["minutes"]
    stations = [{"train": "station", "bus": "bus station"}.get(way["mode"]) for way in land]
    ready = arrives + (45 if stations[0] else 0)

    def journey(way: dict, at: int, a: str, b: str) -> str:
        activity = f"{MODES[way['mode']]}: {a} → {b}, arrives about {clock(at + way['minutes'])}"
        return join_row([clock(at), activity, str(way["fare"])])

    def kept(lines: list, earliest: int, latest: int, nights: bool) -> list:
        """The rows from earliest to latest, without the model's own journeys."""
        result = []
        for line in lines:
            cells = split_row(line)
            at = read_time(cells[0]) if cells else None
            if at is not None:
                activity = cells[1]
                if FLIGHT.search(line) or re.search(r"(?i)\bairport\b", activity) or AT_STATION.search(activity) or moves_city(activity, [home]) or (
                    re.search(rf"(?i)\b{re.escape(home)}\b", activity) and moves_city(activity, [first])
                ):
                    continue
                if "hotel night" in activity.lower():
                    if not nights:
                        continue
                elif re.search(r"(?i)check\W?(?:in|out)\b", activity):
                    line = join_row([clock(min(max(at, earliest), latest)), *cells[1:]])
                elif not earliest <= at <= latest:
                    continue
            result.append(line)
        return result

    def add(lines: list, new: list, first_row: bool) -> None:
        table = [i for i, line in enumerate(lines) if split_row(line)]
        timed = [i for i in table if read_time(split_row(lines[i])[0]) is not None]
        if table:
            at = timed[0] if timed and first_row else table[-1] + 1
            lines[at:at] = new

    days[0] = kept(days[0], ready, 24 * 60 - 1, nights=True)
    days[-1] = kept(days[-1], 0, back - 75, nights=False)
    new = [journey(land[0], there, home, first)]
    if stations[0]:
        new.append(join_row([clock(arrives + 15), f"Public transport from the {stations[0]} to the hotel", "0"]))
    if not re.search(r"(?i)check\W?in\b", "\n".join(days[0])) and len(days) > 1:
        new.append(join_row([clock(ready), "Check-in at hotel", "0"]))
    add(days[0], new, first_row=True)
    new = [journey(land[1], back, last, home)]
    if stations[1]:
        new.insert(0, join_row([clock(back - 60), f"Public transport to the {stations[1]}", "0"]))
    add(days[-1], new, first_row=False)
    return "".join("\n".join(lines) for lines in [start, *days])
