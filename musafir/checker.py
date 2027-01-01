"""The last check of a finished plan, against the rules R1 to R16 of the product
requirements. It reads the plan as the traveller will, and shares no code with the
steps that write it, so that one mistake cannot hide in both. No LLM involved."""

import re
from datetime import date, datetime, timedelta
from math import asin, cos, radians, sin, sqrt
from statistics import median
from typing import NamedTuple


class Problem(NamedTuple):
    rule: str
    day: int  # 0 for the whole plan
    text: str
    line: int | None = None  # of the itinerary


class Row(NamedTuple):
    line: int
    day: int
    at: int  # minutes after midnight
    text: str
    cost: str

    @property
    def amount(self) -> float | None:
        """What it adds to the total, or None if that is unclear."""
        if re.match(r"(?:free|included|[-–—]*$)", self.cost, re.I):
            return 0
        plain = re.sub(r"[,\s₹$€£]|^[A-Z]{3}", "", self.cost)
        return float(plain) if re.fullmatch(r"\d+(?:\.\d+)?", plain) else None

    @property
    def clock(self) -> str:
        return f"{self.at // 60:02d}:{self.at % 60:02d}"


VEHICLE = (
    r"(?:public transport|airport (?:train|bus|taxi)|narita express|private car|taxi|cab|metro|subway|mrt|train|tram"
    r"|bus|ferry|shinkansen|limited express|scooter|car|drive|auto\W?rickshaw|rickshaw|tuk\W?tuk|songthaew|transfer|depart)"
)
# Bought every time, unlike a ticket.
DRINK = re.compile(r"^\W*(?:\w+ )?(?:tea|coffee|snacks?|drinks?)\b", re.I)
RIDE = re.compile(
    rf"^(?:(?:early |shared |quick )?{VEHICLE}\b.*(?:\b(?:to|back|from|via)\b|→|->)|walk (?:back )?to\b(?!.*,)"
    rf"|(?:return|back) (?:to|by|via|{VEHICLE})\b|drive\b)", re.I
)
FLIGHT = re.compile(r"^(?:\w+ )?flight\b", re.I)
LANDS = re.compile(r"\blands at (\d{1,2}):(\d{2})(.*\bnext day\b)?", re.I)
NIGHT = re.compile(r"^(?:.*\W)?hotel night\b", re.I)
CHECK_IN = re.compile(r"\bcheck\W?(?:in|out)\b", re.I)
TO_HOTEL = re.compile(r"\b(?:to|back to) (?:the )?hotel\b(?! (?:lobby|area))|\bhotel (?:lobby|area)\b|→ ?hotel\b", re.I)
AT_HOTEL = re.compile(r"\b(?:at|near|in) (?:the |your )?hotel\b|\bhotel (?:lounge|pool|beach|bar)\b|\bcheck\W?in\b|^rest\b", re.I)
AIRPORT = re.compile(r"\bto (?:the )?(?:\w+ )?airport\b", re.I)
FROM_AIRPORT = re.compile(r"\bfrom (?:the )?(?:\w+ )?airport\b", re.I)
LUNCH = re.compile(r"\b(?:lunch|brunch)\b", re.I)
DINNER = re.compile(r"\b(?:dinner|supper|bbq|barbecue|food (?:tour|crawl|walk))\b", re.I)
MEAL = re.compile(r"\b(?:breakfast|lunch|brunch|dinner|supper)\b", re.I)
IDLE = re.compile(r"\b(?:relax\w*|pool|stroll|shopping|souvenirs?|browse|free time)\b", re.I)
PAID_FOR = re.compile(r"\b(?:tickets?|entry|admission|spa|massage|yacht|cruise|safari|tour|kayak\w*|parasail\w*|sports?)\b", re.I)
# Closed in the evening, unless the row says that it is not a visit inside.
DAYTIME = re.compile(r"\b(?:fort|palace|museum|zoo|sanctuary|national park|caves?|rock shelters|botanic\w*)\b", re.I)
AFTER_DARK = re.compile(r"\b(?:walk|stroll|show|lights?|illuminat\w*|night|sunset|teamlab|exterior|outside|area|market)\b", re.I)
WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
HELD = re.compile(rf"\b({'|'.join(WEEK)}|weekend)s?\W+(?:\w+\W+){{0,2}}?(?:market|bazaar|haat)\b", re.I)
# Facts that the plan's text does not show. A fact store takes this over later.
MARKET_DAYS = {r"\banjuna flea": {2}, r"\barpora\b.*\bmarket|\bmarket\b.*\barpora": {5}, r"\bchatuchak\b": {5, 6}}
NOT_THERE = {
    r"\bbasilica (?:of|de) bom (?!jesus)": "no such place (the Basilica of Bom Jesus is meant)",
    r"daikanransha|palette town|venusfort|oedo onsen|robot restaurant": "closed for good",
    r"teamlab borderless(?!.*azabudai)": "it moved to Azabudai Hills in 2024",
}
# "Delhi to Japan" and "Indore to Rajasthan" are reached through their cities.
# shortcut: the regions people ask for most. Another one shows a false warning until it is added.
REGIONS = set(
    "india japan thailand singapore malaysia indonesia vietnam cambodia china nepal bhutan france italy spain germany "
    "switzerland austria greece turkey turkiye egypt morocco kenya maldives mauritius australia canada england uk usa "
    "america europe asia africa uae sri new south north rajasthan kerala himachal uttarakhand kashmir ladakh sikkim "
    "meghalaya assam gujarat punjab maharashtra karnataka tamil madhya uttar andaman bali".split()
)
# shortcut: the places sold with desert safaris that people ask for. Another one shows a false warning until it is added.
DESERT = re.compile(
    r"dubai|abu dhabi|sharjah|ras al khaimah|doha|qatar|oman|muscat|saudi|riyadh|egypt|cairo|hurghada|sharm|morocco|marrakech"
    r"|jordan|wadi rum|namibia|rajasthan|jaisalmer|jodhpur|bikaner|pushkar|ladakh|nubra|kutch", re.I
)
LONG_SAFARI = 4 * 60  # with the drive there; a safari of one or two hours is not sold


def clean(text: str) -> str:
    """The same text with ordinary spaces, hyphens and quotes."""
    return re.sub(r"[\u00a0\u202f\u2009]", " ", re.sub(r"[‐‑]", "-", text)).replace("’", "'").strip(" *")


def words(text: str) -> str:
    found = re.findall(r"[^\W_]+", clean(text).lower())
    return f" {' '.join(found)} "


def name_of(city: str) -> str:
    return city.split(",")[0].strip()


def road_km(a: list, b: list) -> float:
    """By road: about 1.3 times the straight line."""
    (lat1, lon1), (lat2, lon2) = (map(radians, place) for place in (a, b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 1.3 * 12742 * asin(sqrt(h))


def least_minutes(km: float) -> float:
    """No car or train within a region does it faster."""
    return km / 25 * 60 if km <= 10 else 24 + (km - 10) / 60 * 60


class Day(NamedTuple):
    number: int
    title: str
    rows: list
    total: str
    line: int
    currency: str


def read_days(itinerary: str) -> list[Day]:
    days = []
    for i, line in enumerate(itinerary.splitlines()):
        if heading := re.match(r"[ \t#*]*Day\s*(\d+)(.*)", line, re.I):
            if "|" not in line:
                days.append(Day(int(heading[1]), clean(heading[2]).strip(" –-—:"), [], "", i, ""))
                continue
        if not days or "|" not in line:
            continue
        cells = [clean(cell) for cell in line.strip().strip("|").split("|")]
        if re.match(r"cost", cells[-1], re.I):
            code = re.search(r"\b[A-Z]{3}\b", cells[-1])
            days[-1] = days[-1]._replace(currency=code[0] if code else "")
        elif re.match(r"day \d+ total", cells[0], re.I):
            days[-1] = days[-1]._replace(total=cells[-1])
        elif len(cells) == 3 and (time := re.match(r"(\d{1,2}):(\d{2})$|\W*$", cells[0])) and re.search(r"\w", cells[1]):
            rows = days[-1].rows  # a night can be without a time
            at = int(time[1]) * 60 + int(time[2]) if time[1] else rows[-1].at if rows else 0
            rows.append(Row(i, len(days), at, cells[1], cells[2]))
    return days


def number_in(text: str) -> float | None:
    found = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    return float(found[0].replace(",", "")) if found else None


def drive_minutes(text: str) -> float | None:
    """How long a drive takes at least: as it says, or by its distance."""
    if not re.search(r"\bdrive\b|\bprivate car\b|\btaxi\b", text, re.I):
        return None
    if said := re.search(r"\b(\d+) h(?: (\d+) min)?\b", text):
        return int(said[1]) * 60 + int(said[2] or 0)
    if far := re.search(r"(\d[\d,]*) ?km\b", text):
        return float(far[1].replace(",", "")) / 75 * 60
    return None


def in_section(state: dict, name: str) -> str:
    return clean(state.get(name) or "")


def hotel_dates(state: dict) -> tuple[date, date] | None:
    """The nights that the hotel prices are for."""
    found = re.search(r"rates for (\d+ \w{3}) to (\d+ \w{3} \d{4})", in_section(state, "hotel_results"))
    if not found:
        return None
    end = datetime.strptime(found[2], "%d %b %Y").date()
    start = datetime.strptime(f"{found[1]} {end.year}", "%d %b %Y").date()
    return (start if start <= end else start.replace(year=end.year - 1)), end


def first_day(state: dict) -> date | None:
    flight = (state.get("live_flight") or {}).get("out") or {}
    if flight.get("date"):
        return datetime.strptime(flight["date"], "%d %b %Y").date()
    return (hotel_dates(state) or [None])[0]


def check(state: dict, itinerary: str) -> list[Problem]:
    """Every broken rule. state holds the request and the prices and positions found for it."""
    unread = [Problem("R14", 0, "The app could not read your request, so hotels, prices and the weather are guesses. Please send it again.")] if state.get("unread") else []
    days = read_days(itinerary)
    if not any(day.rows for day in days):
        return [*unread, Problem("R14", 0, "The plan has no days.")]
    found = [
        *unread,
        *money(state, days, itinerary),
        *hours(days),
        *moves(state, days),
        *dates(state, days),
        *journeys(days),
        *visits(state, days),
        *meals(state, days),
        *request(state, days, itinerary),
        *weather(state, len(days)),
    ]
    return sorted(dict.fromkeys(found), key=lambda p: (p.day, p.line or 0, int(p.rule[1:])))


def on(row: Row, rule: str, text: str) -> Problem:
    return Problem(rule, row.day, f"{row.clock}: {text}", row.line)


# ---------- R1 to R3: money ----------


def money(state: dict, days: list, itinerary: str):
    rows = [row for day in days for row in day.rows]
    codes = {day.currency for day in days if day.rows}
    if "" in codes:
        yield Problem("R1", 0, "The costs do not say their currency.")
    elif len(codes) > 1:
        yield Problem("R1", 0, f"The costs are in several currencies: {', '.join(sorted(codes))}.")
    code = next(iter(codes)) if len(codes) == 1 else ""
    flight, hotels = state.get("live_flight") or {}, state.get("live_hotels") or []
    asked = state.get("currency") or ""

    # A live price in another currency must not arrive unchanged.
    if code and flight.get("currency") not in (None, code):
        for row in rows:
            if FLIGHT.match(row.text) and row.amount and row.amount == flight["price"]:
                yield on(row, "R1", f"the fare is {flight['price']:,} {flight['currency']}, but is added up as {code}.")
    for row in rows:
        hotel = hotel_of(row, hotels) if NIGHT.match(row.text) else None
        if hotel and row.amount is not None:
            if code and asked and asked != code:
                if row.amount == hotel["rate"]:
                    yield on(row, "R1", f"the room is {hotel['rate']:,} {asked}, but is added up as {code}.")
            elif abs(row.amount - hotel["rate"]) > 0.02 * hotel["rate"]:
                yield on(row, "R3", f"the room was found for {hotel['rate']:,}, not {row.cost}.")

    # Each fare and room once.
    fares = [row for row in rows if FLIGHT.match(row.text) and row.amount]
    home = words(state.get("home") or "")
    if flight and len(fares) > 1 and home.strip() and f" to{home}" in words(fares[-1].text):
        yield on(fares[-1], "R2", "the round trip was already charged with the first flight.")
    for day in days:
        nights = [row for row in day.rows if NIGHT.match(row.text) and row.amount]
        for row in day.rows:
            if nights and CHECK_IN.search(row.text) and not NIGHT.match(row.text) and row.amount:
                yield on(row, "R2", "the room is charged at check-in and again as the hotel night.")
        if len(nights) > 1:
            yield on(nights[-1], "R2", "this day is charged two hotel nights.")
        for row, after in zip(day.rows, day.rows[1:]):
            if RIDE.match(row.text) and RIDE.match(after.text) and re.search(r"from the hotel$", row.text, re.I) and row.amount and after.amount and not AIRPORT.search(after.text):
                yield on(after, "R2", "the ride there is charged twice.")
    usual = {}
    for kind, pattern in (("lunch", LUNCH), ("dinner", DINNER)):
        paid = [row.amount for row in rows if pattern.search(row.text) and not RIDE.match(row.text) and row.amount]
        usual[kind] = median(paid) if paid else 0
        for row in rows:
            if pattern.search(row.text) and not RIDE.match(row.text) and row.amount is not None:
                if 0 < row.amount < usual[kind] / 5 or re.search(r"\((?:[^)]*, ?)?public transport\)", row.text, re.I) and row.amount < usual[kind] / 3:
                    yield on(row, "R2", f"{row.cost} is the price of a ride, not of a {kind}.")
                elif row.amount == 0 and row.cost.lower() in ("free", "0") and not re.search(r"\binclu|\bcamp\b", row.text, re.I):
                    yield on(row, "R3", f"the {kind} has no price.")

    # The sums, and prices nobody can explain.
    for row in rows:
        if row.amount is None:
            yield on(row, "R3", f"“{row.text}” has no clear price ({row.cost}).")
        said = re.search(rf"\babout {code} ([\d,]+)\)", row.text) if code else None
        if said and row.amount and not 0.5 <= number_in(said[1]) / row.amount <= 2:
            yield on(row, "R3", f"it says {said[1]}, but {row.cost} is charged.")
        if (
            row.amount and IDLE.search(row.text) and not PAID_FOR.search(row.text) and not RIDE.match(row.text)
            and not MEAL.search(row.text) and row.amount >= 1.5 * (usual["dinner"] or usual["lunch"] or row.amount)
        ):
            yield on(row, "R3", f"nothing explains the price of {row.cost} for “{row.text}”.")
    for day in days:
        total, amounts = number_in(day.total), [row.amount for row in day.rows]
        if day.rows and None not in amounts and (total is None or abs(total - sum(amounts)) > 1):
            yield Problem("R3", day.number, f"the day's costs add up to {sum(amounts):,.0f}, not {day.total or 'nothing'}.", day.line)
    grand = re.search(r"\*\*Trip total: ([^*]*)\*\*", itinerary)
    amounts = [row.amount for row in rows]
    if None not in amounts and (not grand or number_in(grand[1]) is None or abs(number_in(grand[1]) - sum(amounts)) > 1):
        yield Problem("R3", 0, f"All costs add up to {sum(amounts):,.0f}, not {grand[1] if grand else 'the total shown'}.")


def hotel_of(row: Row, hotels: list) -> dict | None:
    said = words(re.sub(r"(?i)^.*?hotel night\W*", "", row.text))
    return next((h for h in hotels if words(h["name"]) in said or len(said) > 8 and said in words(h["name"])), None)


# ---------- R4: one thing at a time ----------


def needed(row: Row) -> int:
    """Minutes that an activity takes at least, if its own words say so."""
    if re.search(r"\bdesert safari\b", row.text, re.I) and not RIDE.match(row.text):
        return LONG_SAFARI
    if RIDE.match(row.text) or FLIGHT.match(row.text):
        return 0
    if said := re.search(r"\((?:[^)]*\W)?(\d+(?:\.\d)?)[ -]?(hours?|h|min(?:utes)?)\b", row.text, re.I):
        return round(float(said[1]) * (60 if said[2].lower().startswith("h") else 1))
    return 0


def hours(days: list):
    for day in days:
        for row, after in zip(day.rows, day.rows[1:]):
            if after.at < row.at:
                yield on(after, "R4", f"“{after.text}” is listed after something later.")
            elif after.at < row.at + needed(row):
                yield on(after, "R4", f"“{after.text}” starts before “{row.text}” is over.")
            elif after.at == row.at and not any(CHECK_IN.search(r.text) or NIGHT.match(r.text) for r in (row, after)):
                yield on(after, "R4", f"“{after.text}” starts at the same time as “{row.text}”.")
            if NIGHT.match(row.text) and not CHECK_IN.search(row.text):
                yield on(after, "R4", "it is planned after the day has ended at the hotel.")
        for i, row in enumerate(day.rows):
            lands = LANDS.search(row.text)
            if not lands or i + 1 == len(day.rows):
                continue
            after = day.rows[i + 1]
            if lands[3] or after.at < int(lands[1]) * 60 + int(lands[2]):
                yield on(after, "R4", "it starts before the flight has landed.")


# ---------- R5, R6, R8: where the traveller is ----------


def moves(state: dict, days: list):
    hotels, places = state.get("live_hotels") or [], state.get("places") or {}
    cities = [name_of(city) for city in state.get("cities") or []]
    home = state.get("home") or ""
    known = [*cities, home] if home else cities

    def city_in(text: str) -> str:
        """The city that a piece of a row names, and nothing else than that."""
        text = words(re.split(r"[(–,]| - | via ", text)[0])
        return next((city for city in known if city and text == words(city)), "")

    def journey(row: Row) -> tuple[str, str] | None:
        """From one city of the trip to another."""
        if FLIGHT.match(row.text) or RIDE.match(row.text) or re.search("→|->", row.text):
            parts = re.split(r"→|->|\bto\b", re.sub(r"(?i)^.*?\bflight\W+", "", row.text))
            to = city_in(parts[-1]) if len(parts) > 1 else ""
            if to:
                before = words(parts[-2])
                origin = max((c for c in known if c and c != to and words(c) in before), key=lambda c: before.rfind(words(c)), default="")
                return (origin, to) if origin or FLIGHT.match(row.text) else None
        return None

    def spot(text: str, near: list | None) -> list | None:
        """Where the place that a row names is, by the positions given with the plan."""
        said, best = words(text), None
        for full, spots in places.items():
            name, _, area = clean(full).partition("(")
            if len(words(name)) <= 5 or words(name) not in said:
                continue
            for at in spots:
                rank = (bool(area) and words(area) in said, len(name), -(road_km(at, near) if near else 0))
                best = max(best or (rank, at), (rank, at))
        return best and best[1]

    slept_in = ""  # the city
    slept_at = None  # the position of the hotel
    for day in days:
        night = next((row for row in reversed(day.rows) if NIGHT.match(row.text)), None)
        hotel = hotel_of(night, hotels) if night else None
        tonight = hotel.get("at") if hotel else None
        city = slept_in
        trips = [journey(row) for row in day.rows]
        last_trip = max((i for i, trip in enumerate(trips) if trip), default=-1)
        here = slept_at if day.number > 1 else None  # a position, or None if unknown
        place = "hotel" if day.number > 1 else "?"  # hotel, out or ?
        for i, row in enumerate(day.rows):
            after = day.rows[i + 1] if i + 1 < len(day.rows) else None
            base = tonight if last_trip < i and tonight else slept_at
            if trips[i]:
                origin, to = trips[i]
                if city and origin and origin != city:
                    rule = "R8" if FLIGHT.match(row.text) else "R6"
                    yield on(row, rule, f"it leaves from {origin}, but the traveller is in {city}.")
                minutes = drive_minutes(row.text)
                stop = next((r for r in day.rows[i + 1 :] if not re.search(r"\bon the way\b|\ben route\b|\bstop\b|\bhighway\b|\broadside\b|^(?:breakfast|lunch|coffee)", r.text, re.I)), None)
                if minutes and stop and stop.at + 15 < row.at + minutes:
                    yield on(stop, "R5", f"the drive to {to} takes until about {int(row.at + minutes) // 60 % 24:02d}:{int(row.at + minutes) % 60:02d}.")
                city, here, place = to, None, "?"
                continue
            if FLIGHT.match(row.text):
                city, here, place = "", None, "?"
                continue
            if FROM_AIRPORT.search(row.text):
                here, place = tonight, "hotel"
                continue
            if AIRPORT.search(row.text) and RIDE.match(row.text):
                here, place = None, "?"
                continue
            if NIGHT.match(row.text):
                if place == "out" and (tonight is None or here is None or road_km(here, tonight) > 1.5):
                    yield on(row, "R6", "the plan does not say how the traveller gets back to the hotel.")
                if hotel and city and hotel.get("city") and hotel["city"] != city and hotel["city"] in cities:
                    yield on(row, "R6", f"the hotel is in {hotel['city']}, but the day ends in {city}.")
                continue
            if RIDE.match(row.text):
                if re.search(r"\bfrom the hotel\b", row.text, re.I) and place == "out":
                    yield on(row, "R6", "it starts from the hotel, but the traveller is somewhere else.")
                back = bool(TO_HOTEL.search(row.text))
                nearest = after if after and not RIDE.match(after.text) and not NIGHT.match(after.text) else None
                to = base if back else spot(re.split(r"\bto\b", row.text)[-1], base) or (nearest and spot(nearest.text, base))
                if here and to and after:
                    km = road_km(here, to)
                    walks = row.text.lower().startswith("walk")
                    if km < 200 and after.at - row.at + 10 < (km * 12 if walks else least_minutes(km)) and not re.search(r"shinkansen|express", row.text, re.I):
                        yield on(row, "R5", f"about {km:.0f} km is too far for the {after.at - row.at} minutes until {after.clock}.")
                here, place = to, "hotel" if back else "out"
                continue
            if AT_HOTEL.search(row.text):
                if CHECK_IN.search(row.text) or not here or not base or road_km(here, base) <= 2:
                    here, place = base, "hotel"
                    continue
            at = spot(row.text, base)
            if place == "hotel" and not at and (CHECK_IN.search(row.text) or not re.search(r"\W[A-Z]", row.text)):
                continue  # it names no other place
            if at and base and road_km(at, base) > 200 and MEAL.search(row.text):
                at = None  # another restaurant of the chain
            if at and base and road_km(at, base) > 200:
                yield on(row, "R10", f"its position is about {road_km(at, base):,.0f} km from the hotel.")
                here, place = None, "out"
                continue
            if at and here and (km := road_km(here, at)) > 2.5:
                yield on(row, "R6", f"the plan does not say how the traveller gets there, about {km:.0f} km.")
            if place == "hotel" and (at is None or here and road_km(here, at) <= 2.5) and (MEAL.search(row.text) or at):
                here = at or here  # around the corner
                continue
            here, place = at or here, "out"
        slept_in = (hotel or {}).get("city") or (city if night else "")
        slept_at = tonight if night else None
    yield from airport_time(state, days)


def airport_time(state: dict, days: list):
    """R8: time to check in for each flight."""
    countries = {words(name_of(city)): city.rpartition(",")[2].strip().upper() for city in state.get("cities") or []}
    for day in days:
        for i, row in enumerate(day.rows):
            if not FLIGHT.match(row.text) or not i:
                continue
            ends = [c for name, c in countries.items() if name in words(row.text)]
            least = 120 if state.get("domestic") or len(ends) > 1 and len(set(ends)) == 1 else 180
            ride = next((r for r in reversed(day.rows[:i]) if RIDE.match(r.text) and AIRPORT.search(r.text)), None)
            last = ride or next((r for r in reversed(day.rows[:i]) if not CHECK_IN.search(r.text)), None)
            if last and row.at - last.at < least + (0 if ride else 45):
                yield on(last, "R8", f"the flight leaves at {row.clock}, so the airport must be reached {least // 60} hours before.")


# ---------- R7: dates ----------


def dates(state: dict, days: list):
    nights = 0
    for day, after in zip(days, days[1:]):
        flies = any((lands := LANDS.search(row.text)) and lands[3] for row in day.rows)
        if any(NIGHT.match(row.text) for row in day.rows):
            nights += 1
        elif day.rows and not flies:
            yield Problem("R7", day.number, "the day has no hotel night.", day.line)
    priced = hotel_dates(state)
    if priced and (priced[1] - priced[0]).days < nights:
        yield Problem("R7", 0, f"Hotel prices are for {(priced[1] - priced[0]).days} nights, but the trip has {nights}.")
    flight = state.get("live_flight")
    if not flight:
        return
    legs = [row for day in days for row in day.rows if FLIGHT.match(row.text)]
    for row, leg in ((legs or [None])[0], "out"), ((legs or [None])[-1], "back"):
        if not row or row.clock != flight[leg]["time"].zfill(5):
            yield Problem("R7", row.day if row else 0, f"The flight found leaves at {flight[leg]['time']}, not {row.clock if row else 'shown'}.", row and row.line)
    if flight["back"].get("date") and flight["out"].get("date"):
        start, end = (datetime.strptime(flight[leg]["date"], "%d %b %Y").date() for leg in ("out", "back"))
        if (end - start).days + 1 != len(days):
            yield Problem("R7", 0, f"The flights cover {(end - start).days + 1} days, first to last, but the plan has {len(days)} days.")


# ---------- R9 to R11: sights ----------


SMALL_WORDS = frozenset(
    "visit explore tour short entry entrance ticket tickets admission guided of the to at on in and a an".split()
)


def journeys(days: list):
    """R5, R6: a day trip needs a way there, and nothing happens in a town before the drive to it."""
    for day in days:
        for i, row in enumerate(day.rows):
            if re.match(r"(?i)\W*day trip\b", row.text) and not re.search(r"\b(?:by|train|bus|tour)\b", row.text, re.I) and not any(RIDE.match(r.text) for r in day.rows[:i]):
                yield on(row, "R5", f"there is no ride to get to “{row.text}”.")
            drive = re.match(r"(?i)\W*drive [^→]+→\s*([^(→]+)", row.text)
            for before in day.rows[:i] if drive else []:
                if words(drive[1]) in words(before.text):
                    yield on(before, "R6", f"“{before.text}” is in {drive[1].strip()}, before you have driven there.")


# ---------- R9 to R11: sights ----------


def visits(state: dict, days: list):
    start, places = first_day(state), [clean(p).partition("(")[0] for p in state.get("places") or {}]
    cities = [name_of(c) for c in state.get("cities") or []]
    paid = {}  # by city, because two can both have a City Palace
    for day in days:
        told = sand = False  # of a market, of a desert safari
        city = max((c for c in cities if words(c) in words(day.title)), key=lambda c: words(day.title).rfind(words(c)), default="")
        weekday = (start + timedelta(days=day.number - 1)).weekday() if start else None
        for i, row in enumerate(day.rows):
            for pattern, why in NOT_THERE.items():
                if re.search(pattern, row.text, re.I):
                    yield on(row, "R10", f"“{row.text}”: {why}.")
            if not sand and re.search(r"\bdesert\b.{0,20}?\bsafari\b", row.text, re.I) and not DESERT.search(f"{day.title} {city or ' '.join(cities)}"):
                sand = True
                yield on(row, "R10", f"“{row.text}”: there is no desert there.")
            if NIGHT.match(row.text) or CHECK_IN.search(row.text) or FLIGHT.match(row.text) or MEAL.search(row.text):
                continue
            ride = bool(RIDE.match(row.text))
            text = re.split(r"\bto\b", row.text)[-1] if ride else row.text
            there = day.rows[i + 1].at if ride and i + 1 < len(day.rows) else row.at
            if DAYTIME.search(text) and not AFTER_DARK.search(text) and there >= 17 * 60 + 45 and not TO_HOTEL.search(row.text):
                yield on(row, "R9", f"“{row.text}” is probably closed by then.")
            held = HELD.search(row.text)
            open_on = {5, 6} if held and held[1].lower() == "weekend" else {WEEK.index(held[1].lower())} if held else next(
                (on_days for pattern, on_days in MARKET_DAYS.items() if re.search(pattern, row.text, re.I)), None
            )
            if open_on and weekday is not None and weekday not in open_on and not told:
                told = True
                yield on(row, "R9", f"it is only held on {' and '.join(WEEK[d].capitalize() for d in sorted(open_on))}, and this is a {WEEK[weekday].capitalize()}.")
            if ride or not row.amount or IDLE.search(row.text) or DRINK.search(row.text) or re.search(r"\b(?:hire|rent\w*)\b", row.text, re.I):
                continue
            name = max((p for p in places if len(words(p)) > 5 and words(p) in words(row.text)), key=len, default="")
            said = words(re.sub(r"\([^)]*\)", " ", name or row.text)).split()
            key = frozenset(said) - SMALL_WORDS
            # "Lake Pichola boat ride" and "Boat ride on Lake Pichola"
            same = next((k for c, k in paid if c == city and (key == k or min(len(k), len(key)) > 2 and (k <= key or key <= k))), None)
            if same and len("".join(key)) > 5:
                yield on(row, "R11", f"“{row.text}” is already paid for on day {paid[city, same]}.")
            paid.setdefault((city, key), day.number)


# ---------- R12, R13: meals and rest ----------


def meals(state: dict, days: list):
    lands_later = 0
    for day in days:
        rows = day.rows
        if not rows:
            continue
        away = [(0, lands_later + 60)] if lands_later else []  # (from, to): on a journey
        lands_later = 0
        for i, row in enumerate(rows):
            after = rows[i + 1].at if i + 1 < len(rows) else 24 * 60
            if lands := LANDS.search(row.text):
                if lands[3]:
                    lands_later = int(lands[1]) * 60 + int(lands[2])
                begin = 0 if day.number == 1 else row.at - 120
                away.append((begin, 24 * 60 if lands[3] or i + 1 == len(rows) else int(lands[1]) * 60 + int(lands[2]) + 60))
            elif FLIGHT.match(row.text):
                away.append((row.at - 120, 24 * 60))
            elif RIDE.match(row.text) and (AIRPORT.search(row.text) or FROM_AIRPORT.search(row.text) or re.search("→|->", row.text)):
                away.append((row.at, after))
            elif re.search(r"\bdesert safari\b", row.text, re.I):
                away.append((row.at, max(after, row.at + LONG_SAFARI)))
        driving = sum(drive_minutes(row.text) or 0 for row in rows if RIDE.match(row.text))
        ends = rows[-1].at if not NIGHT.match(rows[-1].text) else 24 * 60
        for kind, pattern, start, end in ("lunch", LUNCH, 12 * 60, 14 * 60), ("dinner", DINNER, 19 * 60, 20 * 60 + 30):
            if any(pattern.search(row.text) for row in rows):
                continue
            if kind == "dinner" and not any(NIGHT.match(row.text) for row in rows):
                continue
            begins = rows[0].at if day.number == 1 else 0
            if begins <= start and ends >= end and all(b <= start or a >= end for a, b in away):
                yield Problem("R12", day.number, f"no {kind} is planned.", day.line)
        if driving > 8 * 60:
            last = max(i for i, row in enumerate(rows) if RIDE.match(row.text) and drive_minutes(row.text))
            for row in rows[last + 1 :]:
                if not (RIDE.match(row.text) or MEAL.search(row.text) or CHECK_IN.search(row.text) or NIGHT.match(row.text) or AT_HOTEL.search(row.text)):
                    yield on(row, "R13", f"after {driving / 60:.0f} hours of driving, only dinner should follow.")


# ---------- R14, R15: the request and the weather ----------


COMPANY = re.compile(
    r"\b(?:we|us|our|couple|honeymoon|famil\w+|wife|husband|partner|friends?|adults?|people|persons?|pax|travell?ers?"
    r"|group|parents?|mother|father|mom|dad|brothers?|sisters?|kids?|child\w*|son|daughter|\w+friend|colleagues?"
    r"|(?:for|of) (?:two|three|four|five|six|[2-9])|hum|log|parivar|dost)\b(?! ?-?days?)", re.I
)


def request(state: dict, days: list, itinerary: str):
    asked = state.get("days") or 0
    if asked and len(days) != asked and "This plan covers only" not in itinerary:
        yield Problem("R14", 0, f"The plan has {len(days)} days instead of {asked}.")
    if empty := [day.number for day in days if not day.rows]:
        yield Problem("R14", empty[0], "nothing is planned for this day.")
    home = state.get("home") or ""
    text = clean(state.get("trip_request") or "")
    shown = words(" ".join([*(day.title for day in days), *(row.text for day in days for row in day.rows)]))
    goal = re.search(rf"\b{re.escape(home)} to ([A-Z][a-z]+)\b", text, re.I) if home else None
    if goal and goal[1][0].isupper() and goal[1].lower() not in REGIONS and words(goal[1]) not in shown:
        yield Problem("R14", 0, f"The plan never reaches {goal[1]}.")
    for city in map(name_of, state.get("cities") or []):
        if words(city) not in shown and city != home:
            yield Problem("R14", 0, f"The plan leaves out {city}.")
    rows = [row for day in days for row in day.rows]
    legs = [row for row in rows if FLIGHT.match(row.text)]
    if len(legs) == 1 and home and re.search(rf"\bto (?:{re.escape(home)}|home)\b", legs[0].text, re.I):
        yield on(legs[0], "R14", "the plan flies home, but did not fly there.")
    elif len(legs) == 1 and home:
        yield on(legs[0], "R14", "the plan has no journey home.")
    said = f"{state.get('user_message') or ''} {text}"
    if (state.get("adults") or 1) > 1 and said.isascii() and not COMPANY.search(said):
        yield Problem("R14", 0, f"The plan is for {state['adults']} people, but the request names no one else.")
    flight = state.get("live_flight") or {}
    if flight.get("adults", state.get("adults")) != state.get("adults"):
        yield Problem("R14", 0, f"The fare is for {flight['adults']} travellers, not {state.get('adults')}.")


def weather(state: dict, days: int):
    start, text = first_day(state), in_section(state, "weather_results")
    shown = re.findall(r"\b(20\d\d-\d\d-\d\d)\b", text)
    if not start or not shown or re.search(r"check again a few days before", text, re.I):
        return
    if max(shown) < start.isoformat() or min(shown) > (start + timedelta(days=days - 1)).isoformat():
        yield Problem("R15", 0, f"The forecast is for {shown[0]} to {shown[-1]}, not for the trip, which starts on {start}.")


# ---------- R16: the summary ----------

SIGHTS = r"museum|galler(?:y|ies)|fort|palace|temple|shrine|beach|market|bazaar|souk|zoo|aquarium|safari|waterfall|falls|vineyard|cruise|monaster(?:y|ies)|lake|castle"


# The plan itself says when to leave for the airport, so no tip may say another time.
AIRPORT_TIP = re.compile(r"(?i)\bairport\b.*\bhours?\b|\bhours?\b.*\b(?:airport|flight|departure)\b")


# The flights are chosen, so a tip cannot say when to arrive.
ARRIVAL_TIP = re.compile(r"(?i)\b(?:arriv\w+|land(?:ing)?|fly(?:ing)? in)\b(?: early)?(?: in the)? (?:morning|afternoon|evening)\b|\b(?:morning|evening) (?:arrival|flight)\b")


# Things a tip can tell the traveller to take. Once is enough.
GEAR = (r"umbrella|rain ?coat|rain jacket|poncho", r"sun ?screen|sun ?block|sun hat|sunglasses", r"water bottle",
        r"\bsim\b|wi.?fi", r"\bshoes|footwear", r"power ?bank|charger", r"adapt[eo]r", r"breathable")
# "But evenings are warm", which they are not in the cool months.
WARM_NIGHTS = (r"(?:(?:the )?(?:evenings|nights)(?: (?:are|can be|stay|remain|get|turn))?(?: (?:quite|pleasantly|still|often))? (?:warm|hot|balmy)"
               r"|(?:warm|hot|balmy) (?:evenings|nights))\b")
WARM = r"(?<!rain )(?:jackets?|sweaters?|fleece|cardigan|hoodie|warm (?:layers?|clothes|clothing))"


def check_tip(line: str, shown: str, given: set, hot: bool, cool: bool = False) -> str:
    """The tip, or "" if it repeats an earlier one or names what the trip does not have.
    given: the things already advised. hot: warm all day and night."""
    if re.search(r"(?i)\b(?:street.?cars?|trams?)\b", line) and not re.search(r"(?i)\btram", shown):
        return ""
    if hot and not re.search(r"(?i)air.?con|temple|mosque|church|mountain|hill", line):
        line = re.sub(rf"(?i),? (?:with|and|plus) (?:an? )?(?:(?:light|thin) )?\b{WARM}\b[^.;,]*", "", line)
        if re.search(rf"(?i)\b{WARM}\b", line):
            return ""
    if cool:
        line = re.sub(rf"(?i)(?:[,;]| but| and| while| though)+ (?:with )?{WARM_NIGHTS}[^.;,]*", "", line)
        if re.search(rf"(?i)\b{WARM_NIGHTS}", line):
            return ""
    gear = {thing for thing in GEAR if re.search(rf"(?i){thing}", line)}
    if gear and gear <= given:
        return ""
    given |= gear
    return line


def check_summary(summary: str, itinerary: str, kinds_seen: str = "", hot: bool = False, cool: bool = False) -> str:
    """R16: the summary without the sentences that name a sight the plan does not have.
    kinds_seen: what the places are, where their names do not say it."""
    shown = words(f"{itinerary} {kinds_seen}")

    def missing(sentence: str) -> bool:
        if re.search(r"(?i)\b(?:replac(?:es|ed|ing)|swaps|swapped|swapping|full days?)\b", sentence):
            return True  # the plan shows what changed, the summary cannot know it
        kinds = {re.sub(r"(?:ies|y)$", "", kind.lower()) for kind in re.findall(rf"(?i)\b({SIGHTS})s?\b", sentence)}
        return any(kind not in shown for kind in kinds)

    lines = []
    tips, given = False, set()
    for line in summary.split("\n"):
        tips = tips or "recommendation" in line.lower()
        if tips and re.match(r"\s*(?:[-*•]|\d+[.)])\s", line):
            line = check_tip(line, itinerary, given, hot, cool)
            if not line:
                continue
        if (AIRPORT_TIP.search(line) or ARRIVAL_TIP.search(line)) and re.match(r"\s*(?:[-*•]|\d+[.)])\s", line):
            continue
        label = re.match(r"\W*\*\*[^*]+\*\*:?\s*|\W*", line)[0]
        sentences = [s for s in re.split(r"(?<=[.!?]) +(?=\S)", line[len(label) :]) if s.strip()]
        kept = [s for s in sentences if not missing(s)]
        towns = [*dict.fromkeys(
            town.strip()
            for day in read_days(itinerary) if day.title
            for town in day.title.split(" – ")[0].split("→")
        )]
        lost = not tips and sentences and sentences[0] not in kept  # the opening is gone
        if sentences and (not kept or lost):
            if not kept and len(sentences) == 1 and re.match(r"\s*(?:[-*•]|\d+[.)])\s", line):
                continue  # one tip less
            *first, last = towns or ["the places below"]
            kept = [f"A trip to {', '.join(first)} and {last}." if first else f"A trip to {last}.", *kept]
        lines.append(label + " ".join(kept) if sentences else line)
    return "\n".join(lines)


MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
         r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b(?:\.(?= \d))?")
DATE = re.compile(rf"\b(?:(\d{{1,2}})(?:st|nd|rd|th)? ({MONTH})|({MONTH}) (\d{{1,2}})(?:st|nd|rd|th)?\b)(,? \d{{4}})?")
HOMEWARD = re.compile(r"(?i)\b(?:arriv\w+|land\w*|back|home)\b[^.]*$")


def fix_dates(summary: str, first: date, last: date) -> str:
    """The summary with no date outside the trip: the model counts one day too
    many. The day after the last one stands where it speaks of getting home."""
    def right(found: re.Match) -> str:
        day, month = (found[1], found[2]) if found[1] else (found[4], found[3])
        number = "janfebmaraprmayjunjulaugsepoctnovdec".index(month[:3].lower()) // 3 + 1
        # The year nearest the trip's, so that one over New Year reads right.
        try:
            said = min((date(y, number, int(day)) for y in (first.year - 1, first.year, first.year + 1)),
                       key=lambda d: abs((d - first).days))
        except ValueError:
            return found[0]
        home = said == last + timedelta(days=1) and HOMEWARD.search(found.string[: found.start()])
        if first <= said <= last or home:
            return found[0]
        true = first if said < first else last
        word = f"{true:%B}" if len(month.rstrip(".")) > 3 else f"{true:%b}"
        text = f"{true.day} {word}" if found[1] else f"{word} {true.day}"
        return text + (f"{found[5][:-4]}{true.year}" if found[5] else "")

    return DATE.sub(right, summary)


# ---------- What the traveller sees ----------


def mark(itinerary: str, problems: list[Problem]) -> str:
    """The plan with a warning on top and on each row that breaks a rule."""
    if not problems:
        return itinerary
    lines = itinerary.splitlines()
    for number in {p.line for p in problems if p.line is not None}:
        cells = lines[number].split("|")
        if len(cells) == 5:
            cells[2] = f" ⚠ {cells[2].strip()} "
            lines[number] = "|".join(cells)
    count = f"{len(problems)} thing{'s' * (len(problems) > 1)}"
    told = [f"> - {f'Day {p.day}, ' if p.day else ''}{p.text}" for p in problems]
    return "\n".join([
        f"> **⚠ Not final: the app's own check found {count} to put right.** Rows with ⚠ are affected.", ">",
        *told, "", *lines,
    ])
