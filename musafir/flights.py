"""Works out time differences and landing times. LLMs often get them wrong."""

import re
from datetime import date, datetime, time
from importlib.resources import files
from zoneinfo import ZoneInfo

from .checks import split_days
from .costs import read_cost

TIME = re.compile(r"\b(\d{1,2}):(\d{2})\s*([ap]m)?", re.I)
FLIGHT = re.compile(r"\b(OUTBOUND|CONNECTING|RETURN) FLIGHT\b", re.I)
# These still have to happen after a late landing. Other activities are dropped.
ESSENTIAL = re.compile(
    r"check.?in\b|transfer|taxi|\bcab\b|shuttle|airport|immigration|hotel night", re.I
)
DAY = 24 * 60
# Going to the airport, which has no place after the flight has already landed.
TO_AIRPORT = re.compile(r"\bto (?:the )?(?:[\w-]+ ){0,4}airport\b", re.I)
AIRPORT = 60  # minutes from landing to the first activity


def find_zone(city: str | None, zone: str | None) -> str | None:
    """The time zone of "City,CountryCode". The model's zone name is only used
    for countries with several zones, because it is sometimes wrong."""
    country = (city or "").rpartition(",")[2].strip().upper()
    table = files("tzdata").joinpath("zoneinfo/zone.tab").read_text("utf-8")
    zones = [r.split("\t")[2] for r in table.splitlines() if r.startswith(f"{country}\t")]
    return zones[0] if len(zones) == 1 else zone


def clock_changes(from_zone, to_zone, start_date) -> int | None:
    """Minutes the destination's clock is ahead, or None if a zone is unknown."""
    try:
        day = date.fromisoformat(start_date)
    except (TypeError, ValueError):
        day = date.today()
    noon = datetime.combine(day, time(12))
    try:
        start, end = (
            noon.replace(tzinfo=ZoneInfo(zone)).utcoffset()
            for zone in (from_zone, to_zone)
        )
    except (TypeError, ValueError, OSError, LookupError):
        return None
    return round((end - start).total_seconds() / 60)


def flight_minutes(flights: str) -> int | None:
    """The first flight duration in the flight section."""
    pattern = (
        r"(?:\d+\s*[-‑–]\s*)?(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?\b"
        r"(?:\W*(\d+)\s*m)?"
    )
    for match in re.finditer(pattern, flights, re.I):
        # Models sometimes list a leg from a city to itself, as "0 h 0 min".
        if minutes := round(float(match[1]) * 60) + int(match[2] or 0):
            return minutes
    return None


def as_hours(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    return " ".join([f"{hours} h"] * (hours > 0) + [f"{rest} min"] * (rest > 0))


def read_time(cell: str) -> int | None:
    match = TIME.search(cell)
    if not match:
        return None
    hour, minute, half = int(match[1]), int(match[2]), (match[3] or "").lower()
    if half:
        hour = hour % 12 + 12 * (half == "pm")
    return hour * 60 + minute


def clock(minutes: int, twelve_hour: bool = False) -> str:
    hour, minute = divmod(minutes % DAY, 60)
    if twelve_hour:
        return f"{hour % 12 or 12:02}:{minute:02} {'PM' if hour >= 12 else 'AM'}"
    return f"{hour:02}:{minute:02}"


def landing(departure: int, shift: int, twelve_hour: bool = False) -> str:
    days = {-1: " the day before", 0: "", 1: " the next day"}
    day = (departure + shift) // DAY
    return clock(departure + shift, twelve_hour) + days.get(day, f" {day} days later")


def usual_departure(shift: int) -> int:
    """Leave and land between 07:00 and 22:00 if possible."""
    departure = min(max(7 * 60, 7 * 60 - shift), 22 * 60, 22 * 60 - shift)
    return departure if departure >= 5 * 60 else 20 * 60


def lands_much_earlier(shift: int, departure: int, guess: int | None) -> bool:
    """Whether a draft written for the guessed flight has too little to do after
    the real landing. A later landing only needs rows taken out."""
    if guess is None:
        return True
    lands, expected = departure + shift, usual_departure(guess) + guess
    return lands // DAY < expected // DAY or (
        lands % DAY < 16 * 60 and lands < expected - 4 * 60
    )


def outbound_rule(shift: int, departure: int | None = None) -> str:
    """Tell the model when to fly, so that it plans a first day that works.
    A real flight comes with its departure time."""
    unless = "" if departure is not None else " unless the user asks for another time,"
    if departure is None:
        departure = usual_departure(shift)
    lands = departure + shift
    if lands >= DAY:
        first_day = "Day 1 has only this flight and no hotel night. Day 2 starts"
    else:
        first_day = "The first row after the flight on Day 1 is"
    return (
        f"The outbound flight leaves at {clock(departure)},{unless} and lands at {landing(departure, shift)}, local time. "
        f"{first_day} at {clock(lands + AIRPORT)} or later."
    )


def split_row(line: str) -> list[str]:
    """The cells of a Time | Activity | Cost row, or [] for other lines."""
    cells = line.strip().removeprefix("|").removesuffix("|").split("|")
    return [cell.strip() for cell in cells] if len(cells) >= 3 else []


def join_row(cells: list[str]) -> str:
    return f"| {' | '.join(cells)} |"


def leg_minutes(flights: str, origin: str, destination: str) -> int | None:
    """The duration given for one leg of a trip with several flights."""
    leg = (
        rf"\b{re.escape(origin)}\b[^\n]{{0,30}}?(?:→|->|–|\bto\b)[^\n]{{0,30}}?"
        rf"\b{re.escape(destination)}\b"
    )
    for match in re.finditer(leg, flights, re.I):
        if minutes := flight_minutes(flights[match.end() : match.end() + 600]):
            return minutes
    return None


def drop_repeated_flights(lines: list[str]) -> list[str]:
    """A flight written twice would be charged twice, so keep the first."""
    seen, kept = set(), []
    for line in lines:
        cells = split_row(line)
        if cells and FLIGHT.search(line):
            route = re.search(r"(?i)([\w .'-]+?)\s+to\s+([\w .'-]+)", cells[1])
            if route:
                key = tuple(part.strip().lower() for part in route.groups())
                if key in seen:
                    continue
                seen.add(key)
        kept.append(line)
    return kept


def one_outbound(itinerary: str) -> str:
    """Only the first flight comes from home. The model also calls a later one
    on the trip outbound, which would get the fare and times of the first."""
    first, *rest = re.split(r"(?i)(?=\bOUTBOUND FLIGHT\b)", itinerary)
    if not rest:
        return itinerary
    later = [re.sub(r"(?i)^OUTBOUND", "CONNECTING", part) for part in rest[1:]]
    return "".join([first, rest[0], *later])


def add_landings(
    itinerary: str, shifts: list | None, connecting: dict | None = None
) -> str:
    """Write the landing times into the flight rows, and fix the plan around
    them. A shift is local landing time minus local departure time: shifts is
    [out, back], and connecting has one for each city flown to on the way."""
    lines = drop_repeated_flights(itinerary.splitlines())
    i = 0
    while i < len(lines):
        cells = split_row(lines[i])
        # Only a table row is a flight, not a heading such as "Return Flight".
        flight = FLIGHT.search(lines[i]) if cells else None
        departure = read_time(cells[0]) if cells else None
        if flight:
            lines[i] = FLIGHT.sub("Flight", lines[i])
        home = bool(flight) and flight[1].upper() == "RETURN"
        shift = None
        if flight:
            shift = shifts[home] if shifts else None
            destination = cells[1].lower().rpartition(" to ")[2] if cells else ""
            stops = [city for city in connecting or {} if city in destination]
            if not home and (stops or flight[1].upper() == "CONNECTING"):
                shift = connecting[stops[0]] if stops else None
        if shift is not None and departure is not None:
            twelve_hour = bool(re.search(r"[ap]m", cells[0], re.I))
            route = re.split(r"[,;(]|\blands?\b|\barriv", cells[1], flags=re.I)[0]
            cells[0] = clock(departure, twelve_hour)
            cells[1] = (
                f"{FLIGHT.sub('Flight', route).strip()}, lands at "
                f"{landing(departure, shift, twelve_hour)} local time"
            )

            # Rows above the flight but later than it belong below it.
            top = i
            while top and split_row(lines[top - 1]) and (
                read_time(split_row(lines[top - 1])[0]) is not None
            ):
                top -= 1
            above = [r for r in lines[top:i] if read_time(split_row(r)[0]) <= departure]
            late = [r for r in lines[top:i] if r not in above]
            below = [] if home else after_landing(late + lines[i + 1 :], departure + shift)
            i = top + len(above)
            lines = [*lines[:top], *above, join_row(cells), *below]
        if home:  # nothing on this trip can follow the flight home
            return "\n".join(lines[: i + 1])
        i += 1
    return "\n".join(lines)


def day_city(day: str) -> str:
    """The city in "Day 3 – Tokyo → Kyoto – Travel": the one the day ends in."""
    heading = re.match(r"[ \t#*]*Day\s*\d+\s*[–—:|-]\s*(.+)", day)
    if not heading:
        return ""
    return re.split(r"[–—]| - ", heading[1])[0].split("→")[-1].strip(" *")


def fix_return_city(itinerary: str) -> str:
    """Fly home from the city the traveller ends in, not where they landed."""
    days = split_days(itinerary)[1:]
    home = next((day for day in days if re.search(r"(?i)\bRETURN FLIGHT\b", day)), "")
    nights = [day for day in days if re.search(r"(?i)\bhotel night\b", day)]
    route = re.search(
        r"(?im)^\|[^\n]*?\bRETURN FLIGHT\b\W*([^|,;(\n]+?)\s+to\s+[^|\n]+", home
    )
    city = day_city(nights[-1]) if nights else ""
    # The last day's heading has to agree that it starts there.
    if not (route and city and city in home.split("\n")[0]):
        return itinerary
    origin = route[1]
    # Leave it if they are the same, or the day already travels there.
    rows = home[: route.start()].splitlines()
    before = "\n".join(row for row in rows if row.startswith("|"))  # not the heading
    if city.lower() in origin.lower() or re.search(
        rf"(?i)(?:\bto|→|->)\s*{re.escape(origin)}\b", before
    ):
        return itinerary
    before_origin, _, after_origin = route[0].rpartition(origin)
    fixed = before_origin + city + after_origin
    return itinerary.replace(route[0], fixed, 1)


def ensure_return(itinerary: str, origin: str, home: str) -> str:
    """Put the flight home back if the last day lost it or never had it."""
    rows = [split_row(line) for line in itinerary.splitlines()]
    activities = [cells[1].lower() for cells in rows if cells]
    if not (origin and home) or not any(FLIGHT.search(a) for a in activities):
        return itinerary  # not a trip the app knows to be flying
    if any(
        "return flight" in a or re.search(rf"flight\b.*\bto {re.escape(home.lower())}", a)
        for a in activities
    ):
        return itinerary
    row = f"| 15:00 | RETURN FLIGHT: {origin} to {home} | 0 |"
    lines = itinerary.rstrip().splitlines()
    last_day = split_days(itinerary)[-1]
    if not split_row(lines[-1]):
        if "|" in last_day:  # text after the table: put the row under the table
            at = max(i for i, line in enumerate(lines) if split_row(line))
            return "\n".join([*lines[: at + 1], row, *lines[at + 1 :]])
        currency = re.search(r"Cost\s*\(?\s*([A-Z]{3})", itinerary)
        cost = f"Cost ({currency[1]})" if currency else "Cost"
        lines += ["", f"| Time | Activity | {cost} |", "|---|---|---|"]
    return "\n".join([*lines, row])


def after_landing(lines: list[str], lands: int) -> list[str]:
    """Drop or delay what is planned before the landing. lands is in minutes
    from midnight of the departure day, so over 24 hours is the next day."""
    kept, waiting = [], []  # waiting: rows for the day of the landing
    earliest = lands + AIRPORT
    for number, line in enumerate(lines):
        cells = split_row(line)
        if cells and FLIGHT.search(line):
            return kept + lines[number:]
        if cells and cells[0].strip("* ").lower().startswith("time"):  # a new day
            lands -= DAY
            earliest -= DAY
            if earliest <= 0:
                return kept + lines[number:]
        planned = read_time(cells[0]) if cells else None
        if planned is None:
            kept.append(line)
            continue

        rows = [(0, row) for row in waiting] if lands < DAY else []
        waiting = waiting if lands >= DAY else []
        for planned, cells in [*rows, (planned, cells)]:
            essential = ESSENTIAL.search(cells[1])
            free = read_cost(cells[-1].strip("* "), "") == 0
            if free and re.match(r"\W*(arriv|land)", cells[1], re.I):
                continue  # the flight row already says it
            if free and TO_AIRPORT.search(cells[1]):
                continue
            if lands >= DAY:
                if essential and not re.search("hotel night", cells[1], re.I):
                    waiting.append(cells)
                continue
            if planned < lands and not essential:
                continue
            if planned < earliest:
                twelve_hour = bool(re.search(r"[ap]m", cells[0], re.I))
                cells[0] = clock(min(earliest, DAY - 1), twelve_hour)
                earliest += 30
            kept.append(join_row(cells))
    return kept
