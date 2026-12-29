"""Finds and fills what the itinerary left out: days, fares, and repeated or defunct names."""

import re

from .costs import read_cost

HEADING = r"[ \t#*]*Day\s*\d+(?![^\n]*total)"
PASS = re.compile(r"\b(?:JR|rail|Eurail|Interrail)[\s-]*pass\b", re.I)
NOT_A_RIDE = re.compile(r"\b(?:buy|purchase|activate|collect|exchange|pick up)\b", re.I)
RIDE = re.compile(r"\b(?:train|shinkansen|rail|bus|ferry|coach|rapid|express|JR)\b", re.I)
# Always paid for, so a 0 here means that the model skipped the prices.
PAID = re.compile(
    r"\b(?:lunch|dinner|meal|food tour|museum|tickets?|cruise|ceremony|aquarium)\b", re.I
)
# Paid for elsewhere: the return flight in the outbound fare, the room's extras.
INCLUDED = re.compile(r"\b(?:flight|breakfast|(?<!not )included|check[\W_]?(?:in|out))\b", re.I)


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


TRAVEL_PASS = re.compile(
    r"\b(?:JR|\w*rail|travel|transport|transit|metro|subway|train|bus|city|day|tourist)[\s-]*pass(?:es)?\b", re.I
)


OTHER_WAY = r"\b(?:bus(?:es)?|trains?|public transport)\b"


def drop_pass_advice(summary: str, by_car: bool = False) -> str:
    """The plan prices single tickets, so nothing shows that a pass is cheaper.
    And by_car: someone who drives there is not told to take a bus or train."""
    unwanted = re.compile(f"{TRAVEL_PASS.pattern}|{OTHER_WAY}", TRAVEL_PASS.flags) if by_car else TRAVEL_PASS
    kept = []
    for line in summary.split("\n"):
        if unwanted.search(line):
            if re.match(r"\s*(?:[-*•]|\d+[.)])\s", line):
                continue
            sentences = re.split(r"(?<=[.!?]) +", line)
            line = " ".join(s for s in sentences if not unwanted.search(s))
        if line.strip() not in ("-", "*", "•"):
            kept.append(line)
    return "\n".join(kept)


# "At Marine Drive" is a street.
CAR = re.compile(r"\b(?:car|taxi|cab|(?<!marine )drive|van|jeep)\b", re.I)


def moves_city(activity: str, cities: list) -> bool:
    """Whether a row goes to another city of the trip, not to a sight there."""
    places = "|".join(re.escape(c.split(",")[0].strip()) for c in cities if c)
    return bool(places) and bool(
        re.search(rf"(?i)(?:→|->|\bto)\s*(?:{places})\W*(?:\(.*)?$", activity.strip())
    )


def fare_rides(itinerary: str, cities: list) -> list[str]:
    """Rides between cities, or on a pass, to price one by one.
    None if a pass is bought, because then the rides are paid for."""
    rows = [r for r in itinerary.splitlines() if "|" in r]
    bought = [r for r in rows if PASS.search(r) and NOT_A_RIDE.search(r)]
    if any(read_cost(last_cell(r), "") for r in bought):
        return []
    places = "|".join(re.escape(c.split(",")[0].strip()) for c in cities if c)

    def between_cities(row: str) -> bool:
        return bool(
            places
            and RIDE.search(row)
            and re.search(r"→|->|\bto\b", row)
            and re.search(rf"(?i)\b(?:{places})\b", row)
        )

    def unpaid_car(row: str) -> bool:
        cells = row.strip().strip("|").split("|")
        return bool(
            len(cells) == 3 and CAR.search(row) and moves_city(cells[1], cities)
        ) and read_cost(last_cell(row), "") == 0

    return [
        r
        for r in rows
        if (PASS.search(r) or between_cities(r) or unpaid_car(r))
        and not NOT_A_RIDE.search(r)
        and not re.search(r"(?i)\bflight\b", r)
    ]


# Costs nothing by itself. Asked for a price, the model makes up a budget.
LEISURE = re.compile(
    r"\b(?:shopping|souvenirs?|browse|relax\w*|leisure|free time|pool|beach|sun(?:set|rise)|walk|stroll|viewpoint)\b", re.I
)


def unpriced(itinerary: str) -> list[str]:
    """The rows that cost 0, if some of them cannot be free."""
    rows = [
        r
        for r in itinerary.splitlines()
        if re.match(r"\|\s*\d", r)
        and read_cost(last_cell(r), "") == 0
        and not INCLUDED.search(r)
        and (PAID.search(r) or not LEISURE.search(r) or RIDE.search(r))
    ]
    return rows if any(PAID.search(r) for r in rows) else []


def last_cell(row: str) -> str:
    return row.strip(" |").split("|")[-1].strip(" *")


def add_fares(itinerary: str, rows: list[str], reply: str) -> str:
    """Charge each ride its fare. One line per ride, such as "JPY 14,000 x 0.57":
    the local fare and the exchange rate. The app does the multiplying."""
    line = r"(?m)^\W*(?:\d+[.)]\s+)?([A-Z]{3})\s*(\d[\d,]*(?:\.\d+)?)\s*[x×*]\s*(\d*\.?\d+)\W*$"
    fares = re.findall(line, reply)
    if len(fares) != len(rows):
        return itinerary
    for row, (currency, local, rate) in zip(rows, fares):
        time, activity, *_ = row.strip().strip("|").split("|")
        activity = re.sub(r"\s*\([^)]*pass\b[^)]*\)", "", activity, flags=re.I)
        activity = re.sub(rf"(?i),?\s*(?:using|with|on)\s+(?:the\s+)?{PASS.pattern}", "", activity)
        amount = float(local.replace(",", ""))
        if not amount:  # it really is free
            continue
        activity = re.sub(r"\s*\([^)]*\b(?:free|omitted|not included|self\W?pay)\b[^)]*\)", "", activity, flags=re.I)
        about = "fare about" if RIDE.search(row) else "about"
        priced = (
            f"| {time.strip()} | {activity.strip()} ({about} {currency} {amount:,.0f}) "
            f"| {round(amount * float(rate)):,} |"
        )
        itinerary = itinerary.replace(row, priced, 1)
    return itinerary


def label_free(itinerary: str) -> str:
    """Say why a row costs nothing, instead of showing 0."""
    lines = itinerary.splitlines()
    for number, line in enumerate(lines):
        cells = line.strip().strip("|").split("|")
        if len(cells) != 3 or cells[2].strip() != "0":
            continue
        activity = cells[1]
        if PASS.search(activity):
            label = "Not priced"
        elif INCLUDED.search(activity):
            label = "Included"
        elif (RIDE.search(activity) or CAR.search(activity)) and not re.search(r"\bwalk", activity, re.I):
            label = "Not priced"
        else:
            label = "Free"
        lines[number] = f"|{cells[0]}|{activity}| {label} |"
    return "\n".join(lines)


# Places that models still send people to.
CLOSED = re.compile(r"Daikanransha|Palette Town|VenusFort|Oedo Onsen|Robot Restaurant|\bThe Pointe\b", re.I)


# Names that the model garbles, also in its list of places.
MISNAMED = [
    (re.compile(r"\bBasilica\s(?:of|de)\sBom\s(?!Jesus\b)\w+"), "Basilica of Bom Jesus"),
    # Reopened under this name in November 2026.
    (re.compile(r"\bDubai Museum\b(?! of)"), "Al Fahidi Fort Museum"),
]


def fix_names(itinerary: str) -> str:
    for wrong, name in MISNAMED:
        itinerary = wrong.sub(name, itinerary)
    return itinerary


def fix_places(itinerary: str) -> str:
    """Drop closed places, and put teamLab Borderless where it moved to in 2024."""
    rows = [r for r in itinerary.splitlines() if not ("|" in r and CLOSED.search(r))]
    return re.sub(
        r"(?i)(teamlab borderless)(?![^|\n]*azabudai)[^|\n]*", r"\1, Azabudai Hills ", "\n".join(rows)
    )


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
