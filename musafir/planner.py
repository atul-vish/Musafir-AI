"""The new planner: the AI only suggests places. Code orders them, adds the
rides and meals, prices every row and writes the plan. The same input always
gives the same plan. Turned on with MUSAFIR_PLANNER=new."""

import json
import re
from datetime import date, datetime, timedelta
from itertools import combinations, permutations
from math import acos, degrees, radians, sin, tan
from statistics import median
from zoneinfo import ZoneInfo

from . import learn
from .checks import label_free
from .costs import with_totals
from .flights import clock, find_zone, read_time
from .land import MODES, leaves
from .rides import AIRPORTS, FIRST_TRAIN, LAST_TRAIN, OTHER, PER_USD, level
from .road import leave
from .schedule import USUAL, road_km, travel

PER_DAY = 4  # sights
AREA = 40  # km between the sights of one day
FAR = 100  # km from the hotel. Farther does not work as an outing.
CHEAP_FAR = 60  # the same on a tight budget, unless the request names the place
START, END = 9 * 60, 20 * 60
DINNER = 19 * 60
LATE = 22 * 60  # no dinner is planned after this
WAIT = 60  # minutes to wait for a place to open, at most
ROOM = 30  # dollars, where no live price was found
FARE = 0.12  # dollars per km by train or air, where no live price was found
# Usual opening hours, where the map has none. None: any time of the day.
KINDS = {
    "sight": (9 * 60, 17 * 60 + 30), "museum": (10 * 60, 17 * 60), "temple": (7 * 60, 19 * 60),
    "beach": (7 * 60, 19 * 60), "park": (7 * 60, 18 * 60), "market": (11 * 60, 21 * 60),
    "evening": (17 * 60, 22 * 60), "activity": (9 * 60, 18 * 60),
}
MOST = {"temple": 10, "beach": 0, "park": 15, "market": 0, "activity": 60}  # dollars a head
# Corrections the map and the AI are slow to learn.
RENAMED = {
    r"(?i)^(?:the )?dubai museum\b.*": "Al Fahidi Fort Museum",  # reopened 26 Nov 2026
    r"(?i).*\bdubai fountains?\b.*": "Dubai Fountain",
}
CORRECTED = {"Al Fahidi Fort Museum": {"kind": "museum", "opens": 10 * 60, "closes": 20 * 60, "usd": 7},
    # Evening shows every half hour. The two early ones are easy to miss.
    "Dubai Fountain": {"kind": "evening", "opens": 18 * 60, "closes": 23 * 60, "minutes": 30, "usd": 0},
}
# Seen on the ticket of a bigger place, so not a visit of its own.
INSIDE = {r"wat phra kaew|emerald buddha": "Grand Palace", r"sistine chapel": "Vatican Museum"}
# No bus or train goes up to these.
NO_TRANSIT = r"ancient th[ei]ra"
# Train fares the AI puts far too low, in dollars.
FARES = {frozenset(("tokyo", "kyoto")): 90, frozenset(("tokyo", "osaka")): 95}
# Countries whose trains between cities run at about 200 km/h.
FAST_RAIL = re.compile(r",(?:JP|CN|FR|ES|IT|KR|DE)$")
# How the AI may say that people travel between two cities: the word in the plan
# and the most km/h in a straight line, to catch a time that cannot be true.
BETWEEN = {"train": ("Train", 300), "bus": ("Bus", 100), "ferry": ("Ferry", 80), "car": ("Private car", 100), "flight": ("Flight", 900)}
STATION = {"train": 0.03, "bus": 0.03, "ferry": 0.07}  # ports are farther out
UNKNOWN = "Transfer"  # nobody said how
SLOW_TRAIN = 450  # km by road. Farther takes all day on an ordinary train, so people fly.
SAFARI = re.compile(r"(?i)\bdesert\b.{0,20}?\bsafari\b")
DESERT = re.compile(r"(?i)^(?:dubai|abu dhabi|sharjah|ras al khaimah|doha|jaisalmer)\b")  # where one is sold
SAFARI_PRICE = 45  # dollars a head, with dinner
TOWNS = {"panaji", "panjim", "old goa", "goa"}  # too vague to visit, as is a city of the trip
NOT_SIGHTS = re.compile(r"(?i)\b(?:airport|station|hotel|restaurant|caf[eé]|information cent(?:er|re))\b")
CLOSED = re.compile(r"(?i)daikanransha|palette town|venusfort|oedo onsen|robot restaurant")
SPECIAL_DAYS = {r"anjuna flea": {2}, r"arpora.*market|market.*arpora": {5}, r"chatuchak": {5, 6}}


# Hours and entry prices the map and the AI often get wrong. Twelve closing
# times are those of January to December.
HOURS = {
    r"team.?lab planets": {"usd": 25},  # JPY 3,600-3,800 in early 2027; the AI has said free
    r"tokyo national museum": {"closed": [0]},
    r"kyoto railway museum": {"closed": [2]},
    r"museum of (?:prehistoric )?thera": {"closes": 15 * 60 + 30},  # all year
    r"\bain dubai\b": {"usd": 40, "opens": 10 * 60, "closes": 21 * 60},  # AED 145
    r"olympian zeus": {"opens": 8 * 60, "closes": [1020] * 3 + [1200] * 7 + [1020] * 2},
    r"ancient th[ei]ra": {"usd": 11, "opens": 8 * 60 + 30, "closes": 15 * 60 + 30, "closed": [2]},  # EUR 10
    r"chinatown heritage cent": {"usd": 19, "opens": 10 * 60, "closes": 19 * 60},  # SGD 25, reopened 2025
    r"\bwat arun\b": {"usd": 6, "closes": 18 * 60},  # THB 200
    r"bangkok art (?:&|and) culture cent": {"usd": 0, "opens": 10 * 60, "closes": 20 * 60, "closed": [0]},
    r"^(?:the )?(?:athens )?acropolis(?: of athens)?$": {"usd": 33},  # EUR 30
    r"tsukiji.*market": {"closes": 14 * 60, "closed": [6]},
    r"meiji (?:jingu|shrine)": {"closes": [980, 1010, 1040, 1070, 1090, 1110, 1100, 1080, 1040, 1000, 970, 960]},
    r"shinjuku gyoen": {"opens": 9 * 60, "closes": [990] * 3 + [1080] * 6 + [990] * 3, "closed": [0]},
}
# Shut for a while: the first and last day of the closure.
SHUT = {r"miraikan|emerging science": (date(2026, 10, 1), date(2027, 4, 22)),
        # The path is shut for rockfall since February 2025, with no date to reopen.
        r"\bred beach\b.*santorini": (date(2025, 2, 1), date(2027, 12, 31))}


def stated(item: dict, opens: int, closes: int) -> tuple[int, int, list]:
    """The opening hours and closed days the AI gives, where they make sense."""
    found = [read_time(str(item.get(key) or "")) for key in ("opens", "closes")]
    if None not in found and found[0] < found[1]:
        opens, closes = found
    days = item.get("closed") if isinstance(item.get("closed"), list) else []
    week = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
    closed = sorted({week.index(str(d)[:3].lower()) for d in days if str(d)[:3].lower() in week})
    return opens, closes, closed if len(closed) < 7 else []


def dates(start: date | None, days: int) -> str:
    return f"\nDates: {start:%d %b %Y} to {start + timedelta(days=max(1, days) - 1):%d %b %Y}" if start else ""


def prompt(trip_request: str, days: int, cities: list, weather: str, road: dict | None = None, start: date | None = None) -> str:
    whole, wanted = days, round(max(1, days) * 3 * 1.5)
    if road:  # nothing is seen on the days of the long drives
        driving = {leg["day"] for leg in road["legs"]}
        stays = [town for day, town in enumerate(road["nights"], 1) if day not in driving]
        if stays:
            cities, days, wanted = list(dict.fromkeys(stays)), len(stays), 4 * len(stays)
    where = ", ".join(city.split(",")[0] for city in cities) or "the destination"
    names = [city.split(",")[0] for city in cities]
    # A city can turn into a day trip, so also the way past it. And two can be
    # swapped later, so all the ways where they are few.
    pairs = [] if road else list(combinations(names, 2)) if len(names) < 5 else [*zip(names, names[1:]), *zip(names, names[2:])]
    rides = f"""
Next to "places", also give "rides", how most people travel between these cities,
or how the request asks to: {"; ".join(f"{a} to {b}" for a, b in pairs)}.
"rides": [{{"from": "{pairs[0][0]}", "to": "{pairs[0][1]}", "by": "train", "minutes": 150, "usd": 40}}]
by is one of {", ".join(BETWEEN)}. Never a train where no railway goes, such as to an
island. minutes is the usual time on the way, for a flight only the time in the air,
and usd is one adult's ticket, or the whole car.
""" if pairs else ""
    return f"""
Suggest places to visit for this trip. Do not write an itinerary: the app plans
the days, times, rides, meals and prices itself.

Request: {trip_request}
Cities: {where}
Days: {days}{dates(start, whole)}
Weather: {weather[:600]}

Reply with JSON only, {wanted} places or a few less, the best first, spread over
the cities:
{{"places": [{{"name": "Fort Aguada", "city": "Goa", "kind": "sight",
  "minutes": 90, "price_usd": 0, "lat": 15.4920, "lon": 73.7737,
  "opens": "09:30", "closes": "18:00", "closed": ["Friday"], "inside": "", "transit": true}}]}}

kind is one of {", ".join(KINDS)}. price_usd is the entry price for one
foreign adult, 0 if it is free. opens and closes are the hours in the month of the visit, and
closed lists the weekdays it is shut, or [] if it opens every day. Most museums and
many palaces shut one day a week. inside is the name of the bigger place
that a place is a part of and shares its ticket with, as Wat Phra Kaew is of the Grand
Palace, otherwise "". transit is false only where no public bus or train
goes near, as at a ruin on a steep hill. Leave out a place that is shut on those dates,
for repairs or for the season. Where a desert safari is sold, include
one named "Desert Safari". Name only places that exist and are open. No restaurants, hotels,
stations or airports, and no whole town or district.
{rides}"""


# A follow-up that only adds, removes or swaps places.
EDIT = re.compile(r"(?i)\b(?:swap|replace|remove|skip|drop|add|include|instead of|take out)\b")
# Words that change more than the places, so the whole trip is planned again.
WIDER = re.compile(
    r"(?i)\b(?:plan|days?|nights?|weeks?|budget|cheap\w*|price|cost|under|hotels?|hostel|flights?|fly|train|car|road|adults?"
    r"|people|persons?|dates?|month|city|cities)\b|[₹$€£¥]|\d{3}"
)


def typed_after(message: str, first: str) -> str:
    """What was typed after the first request, when it was left in the box and
    added to. Otherwise the whole message."""
    said = lambda text: re.findall(r"\w+", text.lower())
    for i in range(1, len(message)):
        if first and said(message[:i]) == said(first) and not message[i].isalnum():
            return message[i:].strip(" .,;:-\"'\n") or message
    return message


def goes_to(change: str, city: str) -> bool:
    """Whether the change names the city itself, not a place such as Osaka Castle."""
    return bool(re.search(rf"(?i)\b{re.escape(city)}\b(?=\s*(?:$|[.,;!?]|and\b|too\b|as well\b|instead\b))", change))


def reorder(change: str, cities: list) -> list | None:
    """The cities with two of them exchanged, if the change asks for that."""
    found = re.search(r"(?i)\b(?:swap|switch|exchange|interchange)\s+(?:the order of\s+)?(.+?)\s+(?:with|and|for)\s+(.+?)(?:\s+please)?[\s.,!]*$", change)
    names = [city.split(",")[0].strip().lower() for city in cities]
    if not found or any(found[i].lower() not in names for i in (1, 2)):
        return None
    a, b = (names.index(found[i].lower()) for i in (1, 2))
    swapped = list(cities)
    swapped[a], swapped[b] = swapped[b], swapped[a]
    return swapped


def is_edit(message: str) -> bool:
    return bool(EDIT.search(message) and not WIDER.search(message))


def edit_prompt(message: str, places: list, cities: list, start: date | None = None, days: int = 1) -> str:
    listed = "; ".join(f"{p['name']} ({p['city'].split(',')[0]})" for p in places)
    return f"""
The traveller wants to change the places of their trip. Do not suggest a new trip
and do not write an itinerary.

Places now: {listed}
Cities: {", ".join(city.split(",")[0] for city in cities)}{dates(start, days)}
Change asked for: {message}

Reply with JSON only, naming only what the change asks for:
{{"remove": ["<a name from the places now>"],
  "add": [{{"name": "<the place asked for>", "city": "<one of the cities>", "kind": "sight",
    "minutes": <for the visit>, "price_usd": <entry for one foreign adult, 0 if free>,
    "lat": <latitude>, "lon": <longitude>, "opens": "<HH:MM>", "closes": "<HH:MM>",
    "closed": [<weekdays it is shut, such as "Monday">]}}]}}

kind is one of {", ".join(KINDS)}.
"""


def words_of(name: str) -> set:
    return set(re.findall(r"\w+", name.lower())) - {"the", "visit", "of"}


def pin(places: list, itinerary: str) -> list:
    """The places, each with the day the plan has it on, so that a change leaves
    the others where they are."""
    days = {}
    parts = re.split(r"\*\*Day (\d+) ", itinerary)
    for number_, text in zip(parts[1::2], parts[2::2]):
        for found in re.findall(r"\| (?:Visit|Explore) (.+?)(?: \(entry\))? \|", text):
            days[found] = int(number_)
    return [{k: v for k, v in p.items() if k != "day"} | ({"day": days[p["name"]]} if p["name"] in days else {}) for p in places]


def edit(places: list, reply: str, cities: list, message: str = "") -> list | None:
    """The places with the change made, each new one where the one it replaces
    was. None if the reply changes nothing, or brings in a place other than the one named."""
    try:
        change = json.loads(re.search(r"\{.*\}", reply or "", re.S)[0])
        unwanted = [words_of(str(n)) for n in change.get("remove") or []]
        added = read(json.dumps({"places": change.get("add") or []}), cities)
    except (TypeError, ValueError, AttributeError):
        return None
    named = re.search(r"(?i)\b(?:swap|replace)\b.+?\b(?:for|with)\s+(?!(?:an?|some|another|something)\b)(.+)", message)
    wanted = [words_of(p["name"]) for p in added]
    if named and not any(words & words_of(named[1]) for words in wanted):
        target = words_of(named[1])  # the AI may leave out a place it sees listed
        listed = [words for p in places if (words := words_of(p["name"])) <= target or target <= words]
        if not listed:
            return None
        wanted += listed
    # What was asked for is planned before the rest, also when it was already listed.
    places = [p | {"asked": True} if words_of(p["name"]) in wanted else p for p in places]
    asked = any(words_of(p["name"]) in wanted for p in places)
    added = [p | {"asked": True} for p in added if all(words_of(p["name"]) != words_of(old["name"]) for old in places)]
    result, spare, gone, freed = [], list(added), False, []
    for place in places:
        own = words_of(place["name"])
        if not any(words and (words <= own or own <= words) for words in unwanted):
            result.append(place)
            continue
        gone = True
        if "day" in place:
            freed.append((place["city"], place["day"]))
        match = next((p for p in spare if p["city"] == place["city"]), None)
        if match:
            spare.remove(match)
            result.append(match)
    changed = [*spare, *result]  # the rest go first, to be fitted in
    for i, place in enumerate(changed):  # what is asked for takes the day that is freed
        if place.get("asked") and "day" not in place:
            found = next((f for f in freed if f[0] == place["city"]), None)
            if found:
                freed.remove(found)
                changed[i] = place | {"day": found[1]}
    return changed if gone or added or asked else None


def number(value, default: float = 0) -> float:
    try:
        found = float(value)
    except (TypeError, ValueError):
        return default
    return found if found == found and abs(found) < 1e7 else default


def read_rides(reply: str) -> list:
    """The ways between the cities in the AI's reply. Trip.between checks them."""
    try:
        listed = json.loads(re.search(r"\{.*\}", reply or "", re.S)[0]).get("rides")
    except (TypeError, ValueError, AttributeError):
        return []
    return [
        {"ends": [str(r.get(end) or "").split(",")[0].strip().lower() for end in ("from", "to")],
         "by": r["by"], "minutes": number(r.get("minutes")), "usd": number(r.get("usd"))}
        for r in (listed if isinstance(listed, list) else []) if isinstance(r, dict) and r.get("by") in list(BETWEEN)
    ]


# Words that do not make it another place.
SAME = {"the", "at", "in", "of", "from", "sunset", "sunrise", "view", "viewing", "viewpoint", "watching",
        "village", "town", "district", "neighbourhood", "neighborhood", "walk", "stroll"}


def one_each(places: list) -> list:
    """"Oia Village" and "Sunset at Oia" are one outing. The one at sunset stays."""
    def core(place: dict) -> tuple:
        words = set(re.findall(r"\w+", place["name"].lower())) - SAME
        return place["city"], frozenset(words - {place["city"].split(",")[0].strip().lower()})

    best = {}
    for place in sorted(places, key=lambda p: "sunset" not in p["name"].lower()):
        if core(place)[1]:
            best.setdefault(core(place), place)
    return [p for p in places if not core(p)[1] or best[core(p)] is p]


def read(reply: str, cities: list) -> list:
    """The places of the AI's reply that are complete enough to plan with."""
    found = re.search(r"\{.*\}", reply or "", re.S)
    try:
        listed = json.loads(found[0])["places"]
    except (TypeError, ValueError, KeyError):
        return []
    names = {city.split(",")[0].strip().lower(): city for city in cities}
    places, seen = [], set()
    for item in listed if isinstance(listed, list) else []:
        if not isinstance(item, dict):
            continue
        name = re.sub(r"[|\n*]+", " ", str(item.get("name") or "")).split("(")[0].strip()
        for old, new in RENAMED.items():
            name = re.sub(old, new, name)
        city = names.get(str(item.get("city") or "").split(",")[0].strip().lower())
        city = city or (cities[0] if len(cities) == 1 else None)
        at = [number(item.get("lat"), 999), number(item.get("lon"), 999)]
        key = frozenset(re.findall(r"\w+", name.lower())) - {"the", "visit", "of"}
        if not (name and city and key) or abs(at[0]) > 90 or abs(at[1]) > 180 or key in seen or name.lower() in TOWNS | set(names) or CLOSED.search(name) or NOT_SIGHTS.search(name):
            continue
        seen.add(key)
        kind = item.get("kind") if item.get("kind") in KINDS else "sight"
        if SAFARI.search(name):
            if not DESERT.search(city):
                continue
            kind = "safari"
        opens, closes = KINDS.get(kind, (15 * 60, 21 * 60))
        opens, closes, closed = stated(item, opens, closes)
        places.append({
            "name": name, "city": city, "kind": kind, "at": at, "opens": opens, "closes": closes, "closed": closed,
            "minutes": int(min(240, max(30, number(item.get("minutes"), 90)))),
            "usd": min(MOST.get(kind, 40), max(0, number(item.get("price_usd")))), "source": "estimate", "said": at,
            "told": None not in [read_time(str(item.get(key) or "")) for key in ("opens", "closes")],
            "inside": next((whole for part, whole in INSIDE.items() if re.search(part, name, re.I)), str(item.get("inside") or "")),
            "taxi": item.get("transit") is False or bool(re.search(NO_TRANSIT, name, re.I)),
        })
    places = one_each(places)
    # One visit for a place and what is inside it on the same ticket.
    return [p for p in places if not (len(p["inside"]) > 3 and any(
        p["inside"].lower() in q["name"].lower() and q is not p and q["city"] == p["city"] and not q["inside"] for q in places
    ))]


class Trip:
    """What is the same for every day."""

    def __init__(self, state: dict):
        self.cities = state.get("cities") or []
        self.home = state.get("home") or ""
        self.days = state.get("days") or 5
        self.adults = state.get("adults") or 1
        self.currency = state.get("currency") if state.get("currency") in PER_USD else "USD"
        self.rate = PER_USD[self.currency]
        self.level = level(self.cities)
        self.flight = state.get("live_flight")
        self.land = state.get("land")
        self.road = state.get("road")
        self.domestic = state.get("domestic")
        self.shifts = state.get("landing_shifts") or [120, 120]
        said = f"{state.get('user_message') or ''} {state.get('trip_request') or ''}"
        self.said = said.lower()
        self.tight = bool(re.search(r"(?i)\bcheap|\blow.?cost|\bbudget\b|\bunder\b.*\d", said))
        self.cab = bool(re.search(r"(?i)\b(?:taxi|cab|private car|chauffeur)", said))
        self.rides = state.get("rides") or []
        self.airports = state.get("airports") or {}
        self.airport_ride = state.get("airport_ride") or 0  # minutes, from the last city
        # Minutes that the clocks of each country are ahead of home.
        self.clocks = {c.rpartition(",")[2]: ahead for c, ahead in zip(state.get("arrivals") or [], state.get("changes") or [])}
        self.hotels = {}
        for hotel in state.get("live_hotels") or []:  # the first of a city is the one chosen
            self.hotels.setdefault(hotel["city"].split(",")[0].strip().lower(), hotel)

    def between(self, a: str, b: str, km: float) -> tuple[str, int, float]:
        """How to go from one city to another: the mode, minutes and dollars for
        everyone. As the AI says if that can be true, otherwise by the distance."""
        ends = {name(a).lower(), name(b).lower()}
        one_airport = km <= SLOW_TRAIN and set.intersection(*(set(self.airports.get(end, end).split(",")) for end in ends))
        for ride in self.rides:
            by, minutes = ride["by"], ride["minutes"]
            if set(ride["ends"]) != ends or by == "flight" and (self.land or one_airport):
                continue
            if max(20, km / 1.3 / BETWEEN[by][1] * 60) <= minutes <= (20 if by == "flight" else 10) * 60:
                usd = min(max(ride["usd"], 1), 20 + km * 0.6)
                if by == "train":
                    least = km * 0.13 if b.endswith(",JP") and km > 100 else 0  # what a Shinkansen costs at least
                    usd = max(usd, least, FARES.get(frozenset(ends), 0))
                return by, round(minutes / 5) * 5, usd * (-(-self.adults // 4) if by == "car" else self.adults)
        fast = FAST_RAIL.search(b) and km > 100
        if km > (900 if fast else SLOW_TRAIN) and not self.land:
            return "flight", int(40 + km / 17), km * FARE * self.adults
        fare = km * 0.17 if fast else max(km, 50) * FARE / 2 * self.level
        by = "train" if fast or self.land else ""
        return by, round((30 + (km * 0.3 if fast else km)) / 15) * 15, fare * self.adults

    def later(self, a: str, b: str) -> int:
        """Minutes that the clocks in b are ahead of those in a."""
        there, here = (self.clocks.get(c.rpartition(",")[2]) for c in (b, a))
        return 0 if None in (there, here) else there - here

    def money(self, usd: float) -> str:
        return self.cost(usd * self.rate)

    @staticmethod
    def cost(amount: float) -> str:
        return f"{round(amount):d}"

    def meal(self, kind: str) -> str:
        return self.money(USUAL[kind] * self.level * self.adults)

    def hotel(self, city: str) -> dict:
        return self.hotels.get(name(city).lower(), {})


def name(city: str) -> str:
    return city.split(",")[0].strip()


class Day:
    def __init__(self, number_: int, title: str, weekday: int | None):
        self.number, self.title, self.weekday, self.rows = number_, title, weekday, []
        self.lunch = self.dinner = False

    def add(self, at: int, text: str, cost: str = "0") -> int:
        """A row, never before the one above it. Returns its time."""
        if self.rows:
            at = max(at, self.rows[-1][0] + 5)
        at = min(at, 24 * 60 - 5)
        self.rows.append((at, text, cost))
        return at

    def table(self, currency: str) -> str:
        rows = "\n".join(f"| {clock(at)} | {text} | {cost} |" for at, text, cost in self.rows)
        return f"**Day {self.number} – {self.title}**\n\n| Time | Activity | Cost ({currency}) |\n|---|---|---|\n{rows}\n"


def ride(trip: Trip, a: list, b: list, to: str, apart: float = 0, cab: bool = False) -> tuple[str, int, str]:
    """The row, minutes and cost of going from a to b. apart: the km between the
    places as the AI gave them, in case the map found a namesake."""
    km = road_km(a, b)
    if km <= 1 < apart:
        km = apart
    mode, minutes, usd = travel(km, trip.level, trip.adults, trip.cab or cab)
    cost = trip.money(usd)
    if trip.road and km > 1 and trip.road.get("own"):
        mode, minutes, cost = "Drive", travel(km, trip.level, trip.adults, True)[1], trip.cost(max(km, 3) * trip.road["rate"])
    if mode == "Public transport" and km > 5:
        minutes += 10  # walking to the stop and changing
    far = f" (about {km:.0f} km)" if km > 15 else ""
    row = f"Walk {to}" if mode == "Walk" else f"{mode} {to}{far}"
    return row, max(5, minutes), cost


def simulate(trip: Trip, day: Day, order: tuple, start: int, base: list, end: int, back: bool) -> tuple:
    """One way to spend a day: its rows, the places that fit and the minutes on
    the way. base is the hotel. back: the day ends there."""
    plan = Day(day.number, day.title, day.weekday)
    plan.rows, plan.lunch, plan.dinner = list(day.rows), day.lunch, day.dinner
    now, here, done, moving = start, base, [], 0

    def eat(at: int, kind: str, where: str) -> int:
        setattr(plan, kind, True)
        return plan.add(at, f"{kind.capitalize()} {where}", trip.meal(kind)) + 60

    for place in order:
        apart = road_km(done[-1]["said"], place["said"]) if done and "said" in done[-1] and "said" in place else 0
        row, minutes, cost = ride(trip, here, place["at"], f"to {place['name']}", apart,
                                  place.get("taxi") or bool(done and done[-1].get("taxi")))
        dine = not plan.dinner and bool(done) and now >= DINNER  # before going on
        arrive = now + minutes + (60 if dine else 0)
        begin = max(arrive, place["opens"])
        lunch_first = not plan.lunch and begin + place["minutes"] > 14 * 60 and now >= 11 * 60
        if lunch_first:
            begin = max(begin, max(now, 12 * 60) + 60 + minutes)
        if done and begin - arrive - (60 if lunch_first else 0) > WAIT:
            continue
        finish = begin + place["minutes"]
        home_at = finish + (ride(trip, place["at"], base, "back to hotel", cab=place.get("taxi"))[1] if back else 0)
        home_at += 60 if not (plan.lunch or lunch_first) and finish >= 11 * 60 + 30 else 0
        if finish > min(place["closes"], 22 * 60) or home_at > end:
            continue
        if lunch_first:
            now = eat(max(now, 12 * 60), "lunch", "at a local restaurant nearby" if done else "near the hotel")
        if dine:
            now = eat(now, "dinner", "at a local restaurant nearby")
        now = plan.add(max(now, begin - minutes), row, cost) + minutes
        visit = f"Explore {place['name']}" if place["kind"] in ("market", "beach", "park") else f"Visit {place['name']}"
        if place["usd"]:
            visit, price = f"{visit} (entry)", trip.money(place["usd"] * trip.adults)
        else:
            price = "Free"
        now = plan.add(max(now, begin), visit, price) + place["minutes"]
        here, moving = place["at"], moving + minutes
        done.append(place)
        if not plan.lunch and now >= 12 * 60:
            now = eat(now, "lunch", "at a local restaurant nearby")
    if back and here is not base:
        if not plan.lunch and now >= 11 * 60 + 30:
            now = eat(max(now, 12 * 60), "lunch", "at a local restaurant nearby")
        row, minutes, cost = ride(trip, here, base, "back to hotel", cab=bool(done and done[-1].get("taxi")))
        now = plan.add(now, row, cost) + minutes
        moving += minutes
    return plan, done, moving, now


def fill(trip: Trip, day: Day, places: list, start: int, base: list, end: int, most: int, back: bool = True) -> tuple:
    """Spend the hours from start on the best of the places, in the best order.
    Returns the places used and when the traveller is free again."""
    chosen = []
    for _ in range(min(most, len(places))):  # the best one, then its neighbours
        rest = [p for p in places if p not in chosen and day.weekday not in p["closed"]
                and (not chosen or road_km(chosen[0]["at"], p["at"]) <= AREA)]
        if not rest:
            break
        near = chosen[-1]["at"] if chosen else None
        chosen.append(min(rest, key=lambda p: road_km(near, p["at"])) if near else rest[0])
    best = max(
        (simulate(trip, day, order, start, base, end, back) for order in permutations(chosen)),
        key=lambda found: (sum(p.get("asked", False) for p in found[1]), len(found[1]), -found[2]),
    )
    plan, done, _, now = best
    for place in places:  # the chosen can be too long together, so others go in the gap
        if len(done) >= most or now >= end - 90:
            break
        if place in done or day.weekday in place["closed"] or done and road_km(done[0]["at"], place["at"]) > AREA:
            continue
        found = max(
            (simulate(trip, day, order, start, base, end, back) for order in permutations([*done, place])),
            key=lambda f: (sum(p.get("asked", False) for p in f[1]), len(f[1]), -f[2]),
        )
        if len(found[1]) > len(done):
            plan, done, _, now = found
    day.rows, day.lunch, day.dinner = plan.rows, plan.lunch, plan.dinner
    return done, now


def safari(trip: Trip, day: Day, place: dict) -> None:
    """The afternoon and evening, fetched from the hotel and brought back."""
    day.add(15 * 60, "Desert safari with hotel pickup (dinner included)", trip.money((place["usd"] or SAFARI_PRICE) * trip.adults))
    day.add(21 * 60, "Back to hotel with the tour (included)", "Included")
    day.dinner = True


def evening(trip: Trip, day: Day, now: int, night: str | None) -> None:
    """Lunch and dinner if still missing, and the hotel for the night."""
    if not day.lunch and now <= 13 * 60 + 30 and (not day.rows or day.rows[0][0] <= 12 * 60):
        now = day.add(max(now, 12 * 60), "Lunch near the hotel", trip.meal("lunch")) + 60
        day.lunch = True
    if night is None:
        return
    if not day.dinner and max(now, DINNER) <= LATE:
        now = day.add(max(now, DINNER), "Dinner near the hotel", trip.meal("dinner")) + 60
        day.dinner = True
    hotel = trip.hotel(night)
    rate = trip.cost(hotel["rate"]) if hotel else trip.money(ROOM * max(1, trip.level * 1.5))
    day.add(max(now, 21 * 60), f"Hotel night: {hotel.get('name') or 'your hotel'}", rate)


def centre(trip: Trip, city: str, places: list) -> list:
    """Where the night is spent: the hotel, or where most of the city's sights are."""
    if trip.hotel(city).get("at"):
        return trip.hotel(city)["at"]
    spots = [p["at"] for p in places if p["city"] == city] or [p["at"] for p in places] or [[0, 0]]
    return [median(s[0] for s in spots), median(s[1] for s in spots)]


def airport(trip: Trip, city: str, code: str, full: str = "", at: int | None = None) -> tuple[str, int, str]:
    """How the airport is reached: the mode, minutes and cost. full: its name.
    at: the time of the ride, where known. No trains run in the small hours."""
    code = code or trip.airports.get(name(city).lower(), "").split(",")[0]
    _, public, taxi, minutes = AIRPORTS.get(code, OTHER)
    listed = trip.hotel(city).get("airports") or {}
    ways = listed.get(full) or ({} if full else next(iter(listed.values()), {}))  # not another airport's
    cab = trip.cab or trip.level < 1 or at is not None and not FIRST_TRAIN <= at % (24 * 60) <= LAST_TRAIN
    usual = trip.airport_ride if code and trip.cities and city == trip.cities[-1] else 0
    # The known times are those of the airport's own city, not of a town two hours away.
    shared = any(code in trip.airports.get(name(c).lower(), "").split(",") for c in trip.cities if c != city)
    known = code in AIRPORTS and not (shared and max(ways.get("taxi") or 0, usual) > minutes + 30)
    if not known and ways:  # nobody spends 45 minutes more on the bus with luggage
        cab = cab or not ways.get("public") or ways["public"] > ways["taxi"] + 45
    if not known:  # the hotel listing can name another airport than the flight's
        minutes = ways.get("taxi" if cab else "public") or usual or minutes
        if cab and ways:  # by its length, as an airport can be next to the town
            taxi = min(120, max(5, 2 + (minutes - 5) / 1.7))
        public, taxi = public * trip.level, taxi * trip.level  # the known fares are those of the country
    usd = taxi * -(-trip.adults // 4) if cab else public * trip.adults
    return "Taxi" if cab else "Public transport", minutes, trip.money(usd)


def overnight(trip: Trip) -> bool:
    """The flight out lands the next day, so the first night is spent in the air."""
    if trip.road or trip.land or not trip.home:
        return False
    out = (trip.flight or {}).get("out") or {}
    departs = read_time(out.get("time", "")) or 9 * 60
    return departs + int(out.get("shift") or trip.shifts[0]) >= 24 * 60


def day_trips(state: dict, places: list, stay_in: set) -> tuple[dict, list]:
    """A town that would get a single night, next door to where the traveller
    already sleeps, is visited from there instead."""
    trip = Trip(state)
    cities = list(trip.cities)
    while not trip.road:
        stay = nights(Trip(state | {"cities": cities}))
        spot = {city: centre(trip, city, places) for city in cities}
        for before, city in zip(cities, cities[1:-1]):  # arrival and departure cities stay
            if name(city) not in stay_in and stay[:-1].count(city) == 1 and (km := road_km(spot[before], spot[city])) <= CHEAP_FAR and trip.between(before, city, km)[0] not in ("ferry", "flight"):
                places = [p | {"city": before, "trip": name(city)} if p["city"] == city else p for p in places]
                cities.remove(city)
                break
        else:
            break
    return state | {"cities": cities}, places


def nights(trip: Trip) -> list:
    """The city of each day, which is where its night is."""
    cities = trip.cities or ["the destination"]
    if trip.road:
        towns = {name(c).lower(): c for c in cities}
        listed = [towns.get(town.lower(), town) for town in trip.road["nights"]]
        return [*listed, listed[-1]]
    air = 1 if overnight(trip) and trip.days - 2 >= len(cities) else 0  # never at the cost of a city
    count = max(1, trip.days - 1 - air)  # no city is new on the day of leaving
    share, extra = divmod(count, len(cities))
    listed = [city for i, city in enumerate(cities) for _ in range(share + (i < extra))][:count]
    listed = [*[cities[0]] * air, *listed]
    return [*listed, listed[-1]][: trip.days]


def noon(city: str, longitude: float, day: date) -> int | None:
    """When the sun is highest, by the clock there. None if the country has
    several time zones."""
    zone = find_zone(city, None)
    if not zone:
        return None
    ahead = datetime(day.year, day.month, day.day, 12, tzinfo=ZoneInfo(zone)).utcoffset()
    return round(12 * 60 + ahead.total_seconds() / 60 - 4 * longitude)


def sunset(latitude: float, day: date, noon: int = 12 * 60) -> int:
    """Minutes after midnight, to the quarter before. Without a known noon it
    is early rather than late, as many places are an hour later by the clock."""
    tilt = radians(-23.4) * sin(radians(360 / 365 * (day.timetuple().tm_yday + 101)))
    half = degrees(acos(max(-1, min(1, -tan(radians(latitude)) * tan(tilt))))) * 4
    return int(noon + half) // 15 * 15


def settle(trip: Trip, day: Day, arrive: int) -> int:
    """At the hotel. Returns when the traveller is free to go out."""
    early = arrive < 13 * 60
    free = day.add(arrive, "Leave your bags at the hotel (check-in is usually from 15:00)" if early else "Check-in at hotel") + 45
    if free < 8 * 60:  # in the small hours: nothing to see yet, and no breakfast had
        if free <= 7 * 60:
            day.add(free, "Free time near the hotel")
        free = day.add(8 * 60, "Breakfast near the hotel", trip.meal("breakfast")) + 60
    return free


def schedule(state: dict, places: list, start: date | None) -> tuple[str, dict]:
    """The itinerary and the position of every place in it."""
    trip = Trip(state)
    stay = nights(trip)
    total = len(stay)
    drives = {leg["day"]: leg for leg in trip.road["legs"]} if trip.road else {}
    left, days, positions = list(places), [], {}
    late = None  # an overnight flight's landing, in minutes of day 2
    for number_, city in enumerate(stay, 1):
        before = stay[number_ - 2] if number_ > 1 else None
        first, last = number_ == 1, number_ == total
        weekday = (start + timedelta(days=number_ - 1)).weekday() if start else None
        moves = before and before != city and not trip.road
        where = f"{name(before)} → {name(city)}" if moves else name(city)
        day = Day(number_, f"{where} – {'Arrival' if first else 'Departure' if last else 'Sights'}", weekday)
        base = centre(trip, city, places)
        free, night, back = START, None if last else city, True
        here = [
            p for p in left if p["city"] == city
            and road_km(base, p["at"]) <= (CHEAP_FAR if trip.tight and p["name"].lower() not in trip.said else FAR)
        ]
        remaining = max(1, sum(1 for c in stay[number_ - 1 :] if c == city))
        pinned = any("day" in p for p in places)
        if pinned:  # a changed plan: each day keeps its own sights
            here = [p for p in here if p.get("day") == number_ or p.get("asked") and p.get("day", 0) < number_]
        if remaining == 1:  # the day trip goes on the last day here
            here.sort(key=lambda p: not p.get("trip"))
        here.sort(key=lambda p: not p.get("asked"))
        # Keep enough for the later days of this city.
        here = here if pinned else here[: max(1, -(-len(here) // remaining)) + PER_DAY]
        end, sights = END, True

        leaving = None  # the rows of the journey home
        if last and not first and not trip.road:
            if trip.land:
                way = trip.land[1]
                departs = leaves(trip.land)[1]
                leaving = []
                if way["mode"] != "car":
                    row, minutes, cost = ride(trip, base, [base[0] + 0.03, base[1]], "to the station")
                    leaving.append((departs - 60, row, cost))
                leaving.append((departs, f"{MODES[way['mode']]}: {name(city)} → {trip.home}, arrives about {clock(min(departs + way['minutes'], 1439))}", trip.cost(way["fare"])))
            elif trip.home:
                way = (trip.flight or {}).get("back") or {}
                departs = read_time(way.get("time", "")) or 18 * 60
                mode, minutes, cost = airport(trip, city, way.get("from", ""), way.get("from_name", ""),
                                             departs - (120 if trip.domestic else 180) - 60)
                out = max(0, departs - (120 if trip.domestic else 180) - minutes)
                leaving = [
                    (out, f"{mode} to the airport", cost),
                    (departs, f"Flight: {name(city)} to {trip.home}" + (f", from {way['from']}" if way.get("from") else ""), "0" if trip.flight else trip.money(0)),
                ]
            if leaving:
                end, day.dinner = leaving[0][0] - 15, True  # no dinner before leaving

        if number_ in drives:
            leg = drives[number_]
            sets_off = leave(leg)
            day.title = f"{leg['from']} → {leg['to']} – {'Drive home' if last else 'Drive'}"
            if not first:
                day.add(sets_off - 45, "Breakfast at hotel", breakfast(trip, before or city))
            hours, minutes = divmod(leg["minutes"], 60)
            day.add(sets_off, f"Drive {leg['from']} → {leg['to']} (about {leg['km']:,} km, {hours} h {minutes} min)", trip.cost(leg["fare"]))
            arrive = sets_off + leg["minutes"]
            if arrive > 13 * 60:
                day.add(12 * 60 + 30, "Lunch stop on the way", trip.meal("lunch"))
                day.lunch = True
                arrive += 30
            if not last:
                free = settle(trip, day, arrive)
            else:
                free = arrive
            sights = leg["minutes"] <= 5 * 60 and not last
        elif first and trip.land:
            way = trip.land[0]
            there = leaves(trip.land)[0]
            arrive = there + way["minutes"]
            day.add(there, f"{MODES[way['mode']]}: {trip.home} → {name(city)}, arrives about {clock(arrive)}", trip.cost(way["fare"]))
            if arrive > 13 * 60:
                day.lunch = True  # on the way
            if way["mode"] != "car":
                row, minutes, cost = ride(trip, base, [base[0] + 0.03, base[1]], "from the station to the hotel")
                arrive = day.add(arrive + 15, row, cost) + minutes
            free = settle(trip, day, arrive)
        elif first and trip.home:
            out = (trip.flight or {}).get("out") or {}
            departs = read_time(out.get("time", "")) or 9 * 60
            lands = departs + int(out.get("shift") or trip.shifts[0])
            over = lands >= 24 * 60
            price = trip.cost(trip.flight["price"]) if trip.flight else trip.money(2 * FARE * 2000 * trip.adults)
            day.add(departs, f"Flight: {trip.home} to {name(city)}, lands at {clock(lands % (24 * 60))}{' next day' if over else ''} local time", price)
            if over:
                late, sights, night = lands - 24 * 60, False, None
            else:
                mode, minutes, cost = airport(trip, city, out.get("to", ""), out.get("to_name", ""), lands + 45)
                arrive = day.add(lands + 45, f"{mode} from the airport to the city", cost) + minutes
                free = settle(trip, day, arrive)
                day.lunch = arrive > 14 * 60
        elif late is not None:
            out = (trip.flight or {}).get("out") or {} if number_ == 2 else {}  # else a flight between two stops
            mode, minutes, cost = airport(trip, city, out.get("to", ""), out.get("to_name", ""), late + 45)
            arrive = day.add(late + 45, f"{mode} from the airport to the city", cost) + minutes
            free = settle(trip, day, arrive)
            day.lunch = arrive > 14 * 60  # eaten on the way
            late = None
        else:
            free = 7 * 60
            if not leaving or leaving[0][0] >= 9 * 60:  # else there is no time for it
                free = day.add(8 * 60, "Breakfast at hotel", breakfast(trip, before or city)) + 60
            if moves:
                km = road_km(centre(trip, before, places), base)
                by, hours, usd = trip.between(before, city, km)
                ahead = trip.later(before, city)
                if by != "flight":
                    minutes = hours + ahead
                    off = STATION.get(by)  # degrees to the station or port; none for a car
                    if off:
                        old = centre(trip, before, places)
                        row, walk, cost = ride(trip, old, [old[0] + off, old[1]], f"to the {'port' if by == 'ferry' else 'station'}")
                        free = day.add(free, row, cost) + walk + 20
                    day.add(free, f"{BETWEEN[by][0] if by else UNKNOWN} {name(before)} → {name(city)}, arrives about {clock(min(free + minutes, 1439))}", trip.money(usd))
                    if free + minutes > 13 * 60 + 30:
                        day.add(12 * 60 + 30, "Lunch on the way", trip.meal("lunch"))
                        day.lunch = True
                    if free + minutes > 20 * 60 + 30:
                        day.add(19 * 60 + 30, "Dinner on the way", trip.meal("dinner"))
                        day.dinner = True
                    free += minutes
                    if off:
                        row, walk, cost = ride(trip, base, [base[0] + off, base[1]], f"from the {'port' if by == 'ferry' else 'station'} to the hotel")
                        free = day.add(free + 15, row, cost) + walk
                    free = settle(trip, day, free)
                else:
                    mode, minutes, cost = airport(trip, before, "")
                    early = 120 if before.rpartition(",")[2] == city.rpartition(",")[2] else 180
                    departs = max(free + minutes + early, 13 * 60)
                    there = day.add(departs - early - minutes, f"{mode} to the airport", cost) + minutes
                    day.add(min(max(there + 15, 12 * 60), departs - 45), "Lunch at the airport", trip.meal("lunch"))
                    lands = max(0, departs + hours + ahead)
                    # shortcut: a night in the air needs a day more in that city, else it is cut off at midnight.
                    over = lands >= 24 * 60 and number_ + 1 < total and stay[number_] == city
                    codes = [trip.airports.get(name(c).lower(), "").split(",")[0] for c in (before, city)]
                    by_way = f", from {codes[0]} to {codes[1]}" if all(codes) else ""  # a town can have none of its own
                    day.add(departs, f"Flight: {name(before)} to {name(city)}{by_way}, lands at {clock(lands % (24 * 60) if over else min(lands, 1439))}{' next day' if over else ''} local time", trip.money(usd))
                    day.lunch = True
                    if over:
                        late, sights, night = lands - 24 * 60, False, None
                    else:
                        mode, minutes, cost = airport(trip, city, "", at=lands + 45)
                        arrive = day.add(lands + 45, f"{mode} from the airport to the city", cost) + minutes
                        free = settle(trip, day, arrive)

        tour = next((p for p in left if p["kind"] == "safari" and p["city"] == city), None)
        here = [p for p in here if p["kind"] != "safari"]
        tour = tour if sights and not leaving and not first and number_ not in drives and free <= 9 * 60 else None
        if tour:
            end = 14 * 60 + 15
        if sights and free < end - 90:
            share = len(here) if pinned else -(-sum(1 for x in left if x["city"] == city and x["kind"] != "safari") // remaining)
            done, free = fill(trip, day, here, free, base, end, min(PER_DAY, max(2, share)), back)
            if free < 16 * 60 and not last and not first and not tour:
                if not day.lunch and free <= 13 * 60 + 30:
                    free = day.add(max(free, 12 * 60), "Lunch near the hotel", trip.meal("lunch")) + 60
                    day.lunch = True
                free = day.add(max(free, 10 * 60), "Free time near the hotel") + 120
            towns = dict.fromkeys(p["trip"] for p in done if p.get("trip"))
            if towns:
                day.title += f", day trip to {', '.join(towns)}"
            for place in done:
                left.remove(place)
                positions[place["name"]] = [place["at"]]
        if tour:
            if not day.lunch:
                day.add(max(12 * 60, free), "Lunch near the hotel", trip.meal("lunch"))
                day.lunch = True
            safari(trip, day, tour)
            left.remove(tour)
            free = 21 * 60
        if leaving:
            if not day.lunch and leaving[0][0] >= 13 * 60:
                free = day.add(max(12 * 60, min(free, leaving[0][0] - 60)), "Lunch near the hotel", trip.meal("lunch")) + 60
                day.lunch = True
            if sights and leaving[0][0] - max(free, 10 * 60) >= 150:  # say so, not an unexplained gap
                day.add(max(free, 10 * 60), "Free time near the hotel")
            for row in leaving:
                day.add(*row)
        elif late is None or number_ > 1:
            evening(trip, day, free, night)
        days.append(day)
    return "\n".join(day.table(trip.currency) for day in days), positions


def breakfast(trip: Trip, city: str) -> str:
    return "Included" if trip.hotel(city).get("breakfast") else trip.meal("breakfast")


def near_sights(hotels: list, places: list) -> list:
    """The hotels with those close to the sights of their city first, so that the
    days are not spent riding in. The order is otherwise kept."""
    def away(hotel: dict) -> float:
        city = hotel["city"].split(",")[0].strip().lower()
        # The ride to each sight. A safari fetches people from any hotel.
        rides = [road_km(hotel["at"], p["at"]) for p in places
                 if p["city"].split(",")[0].strip().lower() == city and p.get("kind") != "safari"] if hotel.get("at") else []
        return sum(rides) / len(rides) if rides else 0

    far = {id(h): away(h) for h in hotels}
    best = {}
    for h in hotels:
        if far[id(h)]:
            best[h["city"]] = min(far[id(h)], best.get(h["city"], far[id(h)]))
    # Up to 3 km more on the average ride is not worth another hotel.
    return sorted(hotels, key=lambda h: max(far[id(h)], best.get(h["city"], 0) + 3))


def build(state: dict, places: list, faults: list | None = None) -> tuple[str, dict]:
    """The finished plan with totals, and the positions of its places. A place
    that the last check rejects is left out, noted in faults, and the plan is
    made again."""
    from .checker import check

    start = None
    flight = ((state.get("live_flight") or {}).get("out") or {}).get("date")
    if flight:
        start = datetime.strptime(flight, "%d %b %Y").date()
    else:
        from .live import trip_dates

        start = trip_dates(state.get("start_date"), state.get("days"))[0]
    if start:
        places = [p for p in places if not any(
            first <= start + timedelta(days=(state.get("days") or 5) - 1) and start <= last and re.search(pattern, f"{p['name']}, {p['city']}", re.I)
            for pattern, (first, last) in SHUT.items()
        )]
    if start:  # outdoor pools are shut in the cold months, north and south
        cold = lambda latitude: latitude > 30 and start.month in (11, 12, 1, 2, 3, 4) or latitude < -30 and 5 <= start.month <= 10
        places = [p for p in places if not (cold(p["at"][0]) and re.search(r"(?i)\b(?:water ?park|aqua ?park)\b", p["name"]))]
    for place in places:
        high = noon(place["city"], place["at"][1], start) if start else None
        dark = sunset(place["at"][0], start, high or 12 * 60) if start else 0
        if start and re.search(r"(?i)\bsunset\b", place["name"]):
            place["opens"], place["closes"] = dark - 60, dark + 60
        if start and place["kind"] in ("park", "beach") and (high or abs(place["at"][0]) > 30):
            place["closes"] = min(place["closes"], dark)
        for pattern, open_on in SPECIAL_DAYS.items():
            if re.search(pattern, place["name"], re.I):
                place["closed"] = sorted(set(range(7)) - open_on)
    days = state.get("days") or 5
    for city in state.get("cities") or []:
        if days >= 3 and not state.get("no_safari") and DESERT.search(city) and not any(p["city"] == city and p["kind"] == "safari" for p in places):
            places = [*places, {
                "name": "Desert Safari", "city": city, "kind": "safari", "at": centre(Trip(state), city, places),
                "opens": 15 * 60, "closes": 21 * 60, "closed": [], "minutes": 6 * 60, "usd": SAFARI_PRICE, "source": "estimate",
            }]
    for place in places:
        place.update(CORRECTED.get(place["name"], {}))
        for pattern, hours in HOURS.items():
            if re.search(pattern, place["name"], re.I):
                closes = hours.get("closes")
                place.update(hours | ({"closes": closes[(start or date.today()).month - 1]} if isinstance(closes, list) else {}))
    places = learn.apply(places, state.get("corrections") or [], start, days)
    state = state | {"live_hotels": near_sights(state.get("live_hotels") or [], places)}
    stay_in = set()  # towns that no day trip could reach
    for _ in range(6):
        shown, moved = day_trips(state, places, stay_in)
        text, positions = schedule(shown, moved, start)
        plan = label_free(with_totals(text))
        lines = plan.splitlines()
        rejected = [
            (problem, p)
            for problem in check(state | {"places": positions}, plan)
            if problem.line is not None and problem.rule in ("R5", "R6", "R9", "R10", "R11")
            for p in places
            if p["name"] in lines[problem.line]
        ]
        wrong = {p["name"] for _, p in rejected}
        if faults is not None:
            faults.extend(learn.found([problem for problem, _ in rejected], plan, places, state.get("cities") or []))
        missed = {p["trip"] for p in moved if p.get("trip") and f"day trip to {p['trip']}" not in plan}
        stay_in |= missed
        if not wrong and not missed:
            break
        places = [p for p in places if p["name"] not in wrong]
    return plan, positions
