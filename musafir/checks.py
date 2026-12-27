"""Finds and fills what the itinerary left out: days, fares, and repeated or defunct names."""

import re

from .costs import read_cost

HEADING = r"[ \t#*]*Day\s*\d+(?![^\n]*total)"
PASS = re.compile(r"\b(?:JR|rail|Eurail|Interrail)[\s-]*pass\b", re.I)
NOT_A_RIDE = re.compile(r"\b(?:buy|purchase|activate|collect|exchange|pick up)\b", re.I)


def split_days(itinerary: str) -> list[str]:
    """The text before Day 1, then one part per day."""
    return re.split(rf"(?mi)^(?={HEADING})", itinerary)


def insert_days(itinerary: str, extra: str, count: int) -> str:
    """Put up to count days from extra before the flight home, and renumber."""
    start, *days = split_days(itinerary)
    new = split_days(extra)[1 : count + 1]
    at = len(days) - bool(days and re.search(r"\breturn flight\b", days[-1], re.I))
    days[at:at] = new
    days = [
        re.sub(r"(?i)\bDay\s*\d+", f"Day {number}", day.strip(), count=1)
        for number, day in enumerate(days, 1)
    ]
    return "\n\n".join(filter(None, [start.strip(), *days]))


def unpaid_pass(itinerary: str) -> str | None:
    """The first row using a rail pass, if the pass itself is never charged."""
    rows = [r for r in itinerary.splitlines() if "|" in r and PASS.search(r)]
    costs = [read_cost(r.strip(" |").split("|")[-1].strip(" *"), "") for r in rows]
    return rows[0] if rows and all(cost == 0 for cost in costs) else None


def pass_rides(itinerary: str) -> list[str]:
    """Rides on a pass that is never paid for, so each needs its own fare."""
    if not unpaid_pass(itinerary):
        return []
    return [
        row
        for row in itinerary.splitlines()
        if "|" in row and PASS.search(row) and not NOT_A_RIDE.search(row)
    ]


def add_fares(itinerary: str, reply: str) -> str:
    """Charge each ride its single fare: one number per line, in order."""
    rows = pass_rides(itinerary)
    fare = r"\W*(?:[A-Z]{3})?\W*(\d[\d,]*)\W*(?:[A-Z]{3})?\W*"
    fares = [m[1] for line in reply.splitlines() if (m := re.fullmatch(fare, line))]
    if not rows or len(fares) != len(rows):
        return itinerary
    for row, price in zip(rows, fares):
        time, activity, *_ = row.strip().strip("|").split("|")
        priced = f"| {time.strip()} | {activity.strip()}, single fare estimate | {price} |"
        itinerary = itinerary.replace(row, priced, 1)
    return itinerary


DEFUNCT = r"\**\b(?:Vistara|GoAir|Go First|Jet Airways)\b\**(?:\s*\([^)\n]*\))?"


def drop_defunct_airlines(flights: str) -> str:
    """Take airlines that no longer fly out of lists; the model still names them."""
    # A bullet or table row of its own.
    flights = re.sub(rf"(?mi)^[ \t]*(?:[-*•]|\|)[ \t]*{DEFUNCT}[^\n]*(?:\n|$)", "", flights)
    # First in a list: the next name takes its place.
    first = rf"(?mi)([:|]\**[ \t]*|^[ \t]*){DEFUNCT}[ \t]*(?:,|;|/|&|\band\b|\bor\b)[ \t]*"
    while (cleaned := re.sub(first, r"\1", flights)) != flights:
        flights = cleaned
    # Later in a list. "Air India (formerly Vistara)" is not a list, so it stays.
    later = rf"(?i)[ \t]*(?:,|;|/|&|\band\b|\bor\b)(?:[ \t]*(?:and|or)\b)?[ \t]*{DEFUNCT}"
    return re.sub(later, "", flights)


def drop_repeated_hotels(hotels: str) -> str:
    """The list without a hotel that was already named."""
    seen, kept, dropping = set(), [], False
    for line in hotels.splitlines():
        item = re.match(r"(?:[-*•]|\d+[.)]|\|)\s+(.*)", line)
        if item:
            bold = re.match(r"\*\*(.+?)\*\*", item[1])
            name = bold[1] if bold else re.split(r"[–—:|(,]| - ", item[1])[0]
            name = name.strip(" *:").lower()
            dropping = name in seen
            seen.add(name)
        elif not line.startswith((" ", "\t")):
            dropping = False
        if not dropping:
            kept.append(line)
    return "\n".join(kept)
