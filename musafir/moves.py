"""Moves between cities: the rides, the headings and the hotel nights must agree."""

import re

from .checks import INCLUDED, RIDE, split_days
from .flights import DAY, FLIGHT, clock, join_row, read_time, split_row

HEADING = re.compile(r"^(\W*Day\s*\d+\s*[–—:|-]\s*)(.+?)(\W*)$", re.I)
MOVER = re.compile(rf"{RIDE.pattern}|\b(?:flight|drive|car|taxi|cab|transfer|boat)\b", re.I)
THERE_AND_BACK = re.compile(r"\bround\W?trip\b|\bday (?:trip|tour)\b|\bairport\b", re.I)
EVENING = 17 * 60


def goes_to(activity: str, names: list) -> str | None:
    """The city of the trip that a ride ends in."""
    if not MOVER.search(activity) or THERE_AND_BACK.search(activity):
        return None
    end = re.search(r"(?:→|->|\bto\b)(.*)", activity, re.I)
    places = "|".join(map(re.escape, names))
    city = re.search(rf"(?i)\b(?:{places})\b", end[1]) if end else None
    return next(n for n in names if n.lower() == city[0].lower()) if city else None


def join_cities(itinerary: str, cities: list, fly_from: str = "") -> str:
    """Follow the traveller from city to city. Adds a ride where a day starts
    somewhere else, names the city each day really ends in, and spends the last
    night in fly_from if the flight home leaves from there. cities are
    "City,CountryCode" in the order of the trip."""
    names = [c.split(",")[0].strip() for c in cities]
    land = {n: c.rpartition(",")[2].strip().upper() for n, c in zip(names, cities)}
    if len(names) < 2:
        return itinerary
    days = [day.split("\n") for day in split_days(itinerary)]

    def times(lines: list) -> list:
        """(line number, time, activity) of the rows."""
        rows = [(i, split_row(line)) for i, line in enumerate(lines)]
        return [(i, read_time(c[0]), c[1]) for i, c in rows if c and read_time(c[0]) is not None]

    def ride(at: int, origin: str, city: str) -> str:
        # Without a fare, so that it is asked for with the others.
        return join_row([clock(at), f"Train {origin} → {city}", "0"])

    def rename(lines: list, route: str, theme: str = "") -> None:
        heading = HEADING.match(lines[0])
        if heading:
            theme = theme or "".join(re.split(r"\s(?:[–—]|-)\s", heading[2], maxsplit=1)[1:])
            lines[0] = heading[1] + route + (f" – {theme}" if theme else "") + heading[3]

    here = names[0]
    for number, lines in enumerate(days[1:], 1):
        morning = here
        heading = HEADING.match(lines[0])
        route = re.split(r"\s(?:[–—]|-)\s", heading[2])[0] if heading else ""
        named = [n for part in re.split(r"→|->", route) for n in names if re.search(rf"(?i)\b{re.escape(n)}\b", part)]
        rows = times(lines)

        going_home = any(re.search(r"(?i)\breturn flight\b", row[2]) for row in rows)
        if going_home and fly_from in names and here != fly_from and number > 1 and land[here] == land[fly_from]:
            # The flight can be too early for a long ride that morning, so
            # travel the evening before.
            # shortcut: allows 3.5 hours for the ride. Look its time up if trips need more.
            before = days[number - 1]
            late = [r for r in times(before) if r[1] >= EVENING]
            nights = [i for i, _, a in late if re.search(r"(?i)hotel night", a)]
            dinner = next((i for i, _, a in late if re.search(r"(?i)\bdinner\b", a)), None)
            new = [ride(EVENING, here, fly_from)]
            if dinner is not None:
                new.append(join_row(["20:30", "Dinner near the hotel", split_row(before[dinner])[-1]]))
            new += [join_row(["22:30", "Hotel night: your hotel", split_row(before[i])[-1]]) for i in nights[-1:]]
            gone = {i for i, _, _ in late}
            at = max((i for i, _, _ in times(before) if i not in gone), default=None)
            if at is not None:
                before[:] = [
                    line
                    for i, old in enumerate(before)
                    for line in ([] if i in gone else [old]) + (new if i == at else [])
                ]
                rename(before, f"{here} → {fly_from}")
                here = fly_from
                lines[:] = [
                    line for line in lines
                    if not (cells := split_row(line)) or FLIGHT.search(line) or goes_to(cells[1], names) != here
                ]
                rename(lines, here)
            continue

        moves = [city for _, _, activity in rows if (city := goes_to(activity, names))]
        wanted = next((n for n in named if n != here), None)
        if wanted and wanted not in moves and rows and land[wanted] == land[here] and not going_home:
            first = next((r for r in rows if not INCLUDED.search(r[2]) and "breakfast" not in r[2].lower()), rows[-1])
            ahead = [r[1] for r in rows if r[0] < first[0]]
            at = min(max([8 * 60, *(t + 30 for t in ahead)]), first[1], DAY - 1)
            lines.insert(first[0], ride(at, here, wanted))
            moves.insert(0, wanted)
        for city in moves:
            here = city
        if not moves and wanted:
            here = wanted
        if named and named[-1] != here and not going_home:
            trip = f"Day trip to {named[-1]}" if morning == here else ""
            rename(lines, here if morning == here else f"{morning} → {here}", trip)
    return "".join("\n".join(lines) for lines in days)
