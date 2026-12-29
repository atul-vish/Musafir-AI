"""Local rides and meals of each day. The itinerary model names the places and
where they are; the distances, times, fares and missing rows are worked out here."""

import re
from datetime import date
from math import asin, ceil, cos, radians, sin, sqrt
from statistics import median

from .checker import DESERT
from .checks import CAR, INCLUDED, last_cell, moves_city, split_days
from .costs import read_cost
from .flights import DAY, clock, join_row, read_time, split_row
from .rides import (
    AT_HOTEL, FIRST_TRAIN, HIRED, MEAL_ROW, NAMED, PAUSE, PER_USD, TAXI, TO_HOTEL, WALK_TO,
    WITH_TICKET, city_ride, level, timed, trip_currency,
)

PLACE = re.compile(r"^\W*(\w.*?)\W*[:|]\s*\W?(-?\d{1,2}\.\d+)\W*[,|]\s*(-?\d{1,3}\.\d+)\W*$")
MEALS = {
    "breakfast": re.compile(r"\b(?:breakfast|brunch)\b", re.I),
    "lunch": re.compile(r"\b(?:lunch|brunch)\b", re.I),
    "dinner": re.compile(r"\b(?:dinner|supper|food (?:tour|crawl|walk))\b", re.I),
}
ESTIMATE = re.compile(r"\s*\(about [A-Z]{3} [\d,]+\)")  # written by add_fares, often far too high
USUAL = {"breakfast": 5, "lunch": 8, "dinner": 12}  # dollars each, where nothing is cheap
FLIGHT = re.compile(r"^\W*(?:\w+ )?flight\b", re.I)
LANDS = re.compile(r"\b(?:lands at|arrives about) (\d{1,2}:\d{2})(?P<later>.*\bday\b)?", re.I)
# Written by the app with real or worked out times, so nothing may move them.
FIXED = re.compile(r"^\W*(?:\w+ )?flight\b|\bthe airport\b|\bthe (?:bus )?station\b|\barrives about\b|\bwith the tour\b", re.I)
TO_TERMINAL = re.compile(r"\bto the (?:airport|(?:bus )?station)\b", re.I)
WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MARKET_DAY = re.compile(
    rf"\b({'|'.join(WEEK)}|weekend)s?\W+(?:\w+\W+){{0,2}}?(?:market|bazaar|haat)\b"
    rf"|\b(?:market|bazaar|haat)\W+(?:(?:on|every|only)\W+)?({'|'.join(WEEK)}|weekend)", re.I
)
# Markets that are open on some days only, though their names do not say so.
ONLY_ON = {"anjuna flea": "wednesday", "arpora market": "saturday", "chatuchak": "weekend"}
# Closed in the evening, unless the row says that it is an evening visit.
DAYTIME = re.compile(r"\b(?:fort|palace|museum|zoo|sanctuary|national park|caves?|rock shelters|botanical|gallery|waterfalls?)\b", re.I)
AFTER_DARK = re.compile(r"\b(?:night|evening|sunset|lights?|show|illuminat\w*|teamlab|dinner|market|bazaar|beach|walk|stroll)\b", re.I)
LAST_ENTRY = 17 * 60 + 30
HIRED_BIKE = r"\b(scooter|scooty|moped|motorbike|motorcycle|(?:self\W?drive|rental|hire) car)\b"
HIRE = re.compile(rf"\b(?:hire|rent|pick\W?up|collect)\b.*{HIRED_BIKE}|{HIRED_BIKE}.*\b(?:hire|rental|rent)\b", re.I)
GIVE_BACK = re.compile(rf"\b(?:return|drop)\b.*{HIRED_BIKE}", re.I)
SHORT = re.compile(r"check\W?(?:in|out)\b|\brest\b|\bfreshen\b|\bluggage\b", re.I)


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def read_places(itinerary: str) -> tuple[str, dict]:
    """The itinerary without its list of places, and where each of them is."""
    lines, places = [], {}
    for line in itinerary.split("\n"):
        found = PLACE.match(line)
        if found and timed(line) is None:
            # Two cities can both have a "City Palace".
            places.setdefault(found[1].strip(" *"), []).append([float(found[2]), float(found[3])])
        elif not re.fullmatch(r"\W*places\W*", line, re.I):
            lines.append(line)
    return "\n".join(lines).rstrip() if places else itinerary, places


def road_km(a: list, b: list) -> float:
    """By road: about 1.3 times the straight line."""
    (lat1, lon1), (lat2, lon2) = (map(radians, place) for place in (a, b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 1.3 * 2 * 6371 * asin(sqrt(h))


def travel(km: float, rides: float, adults: int, cab: bool) -> tuple[str, int, float]:
    """How to go this far: the mode, minutes and dollars. rides is what they cost
    in the country compared with elsewhere, see rides.level."""
    if km <= 1:
        return "Walk", ceil(km * 3) * 5, 0
    public = 10 + (3 if rides < 1 else 1.8) * km
    # Buses crawl and taxis are cheap in the same countries.
    if cab or rides < 1 and public > 60:
        fare = (2 + min(km, 60) + 0.35 * max(0, km - 60)) * rides * -(-adults // 4)
        return "Taxi", ceil((5 + 1.7 * km) / 5) * 5, fare
    return "Public transport", ceil(public / 5) * 5, 2 * max(1, km / 10) * rides * adults


def closes(activity: str) -> bool:
    return bool(DAYTIME.search(activity)) and not AFTER_DARK.search(activity)


def day_rows(lines: list) -> tuple[int, int, list]:
    """Where the timed rows of a day start and end, and [time, activity, cost] of each."""
    at = [i for i, line in enumerate(lines) if timed(line) is not None and len(split_row(line)) == 3]
    if not at:
        return 0, 0, []
    rows = [[timed(lines[i]), *split_row(lines[i])[1:]] for i in at]
    return at[0], at[-1] + 1, sorted(rows, key=lambda row: row[0])


def write_rows(lines: list, first: int, last: int, rows: list) -> list:
    return [*lines[:first], *(join_row([clock(at), name, cost]) for at, name, cost in rows), *lines[last:]]


def night_hotel(rows: list, hotels: list) -> dict | None:
    night = next((plain(name) for _, name, _ in rows if "hotel night" in name.lower()), "")
    return next((h for h in hotels if night and plain(h["name"]) in night), None)


# ---------- Market days ----------


def open_on(activity: str) -> set:
    """The weekdays (0 is Monday) of a market that is not held every day."""
    found = MARKET_DAY.search(activity)
    day = (found[1] or found[2]).lower() if found else next(
        (day for name, day in ONLY_ON.items() if set(name.split()) <= set(plain(activity).split())), ""
    )
    return {5, 6} if day == "weekend" else {WEEK.index(day)} if day else set()


def market_days(itinerary: str, cities: list, start: date) -> str:
    """Put a weekly market on its weekday, by swapping two whole days of the same
    stay. If no such day is free, leave the market out."""
    days = split_days(itinerary)

    def weekday(number: int) -> int:
        return (start.weekday() + number - 1) % 7

    def rows_of(number: int) -> list:
        return day_rows(days[number].split("\n"))[2]

    def fits(rows: list, number: int) -> bool:
        return all(not (held := open_on(name)) or weekday(number) in held for _, name, _ in rows)

    def night(number: int) -> str:
        return next((plain(name) for _, name, _ in rows_of(number) if "hotel night" in name.lower()), "")

    def stays(number: int) -> bool:
        """A full day that starts and ends in the same hotel."""
        return 1 < number < len(days) - 1 and night(number) == night(number - 1) != "" and not any(
            FIXED.search(name) or moves_city(name, cities) for _, name, _ in rows_of(number)
        )

    for number in range(1, len(days)):
        rows = rows_of(number)
        if fits(rows, number):
            continue
        other = next((
            n for n in range(2, len(days) - 1)
            if n != number and stays(n) and stays(number) and night(n) == night(number)
            and fits(rows, n) and fits(rows_of(n), number)
        ), None)
        if other:
            days[number], days[other] = (
                re.sub(r"(?i)\bDay\s*\d+", f"Day {n}", days[old], count=1)
                for n, old in ((number, other), (other, number))
            )
            continue
        lines = days[number].split("\n")
        first, last, _ = day_rows(lines)
        kept, dropping, since = [], False, None
        for row in rows:
            closed = open_on(row[1]) and weekday(number) not in open_on(row[1])
            if closed and kept and city_ride(kept[-1][1]) and not TO_HOTEL.search(kept[-1][1]):
                since = kept.pop()[0]  # the ride there
            if closed and since is None:
                since = row[0]
            dropping = closed or dropping and "market" in row[1].lower()
            if not dropping:
                if since is not None and TO_HOTEL.search(row[1]):
                    row[0] = since  # nothing to wait for
                since = None
                kept.append(row)
        days[number] = "\n".join(write_rows(lines, first, last, kept))
    return "".join(days)


# ---------- Meals ----------


DESERT_SAFARI = re.compile(r"\bdesert\b.{0,20}?\bsafari\b", re.I)
EVENT = re.compile(r"\b(?:cruise|safari|show|tour|crawl)\b", re.I)  # a meal sold with something else
RESTS = re.compile(r"^\W*(?:free time|rest|relax)\b.*\bnear (?:the )?hotel\b", re.I)
STROLL = re.compile(r"\b(?:walk\w*|stroll\w*|sunset)\b", re.I)


def stay_near(itinerary: str, places: dict, hotels: list, cities: list = (), request: str = "", tight: bool = False) -> str:
    """Once back at the hotel, no evening trip to a place over 30 km away just to
    walk there, and the meal before it is eaten near the hotel. tight (a road trip
    on a budget): no outing over 60 km from the hotel, unless the request names it.
    No desert safari either where there is no desert."""
    no_desert = not DESERT.search(" ".join(cities))
    days = [day.split("\n") for day in split_days(itinerary)]
    for lines in days:
        first, last, rows = day_rows(lines)
        changed = False
        if no_desert and any(DESERT_SAFARI.search(text) for text in [*lines[:first], *(row[1] for row in rows)]):
            safari = [row[0] for row in rows if re.search(r"(?i)\bsafari\b", row[1])]
            rows = [row for row in rows if not re.search(r"(?i)\bsafari\b", row[1])]
            if safari:  # its hours are free now
                rows = sorted([*rows, [safari[0], "Free time near the hotel", "0"]], key=lambda row: row[0])
            lines[:first] = [re.sub(r"(?i)\s*(?:&|\band\b)\s*(?:[\w\u2010\u2011-]+ ){0,2}safari\b", "", line) for line in lines[:first]]
            changed = True
        hotel = night_hotel(rows, hotels) if rows else None
        if not (hotel and hotel.get("at")):
            if changed:
                lines[:] = write_rows(lines, first, last, rows)
            continue
        far = {
            name for name, spots in places.items()
            if tight and plain(name) and not re.search(rf"(?i)\b{re.escape(plain(name).split()[0])}\b", request)
            and min(road_km(at, hotel["at"]) for at in spots) > 60
        }
        leaves = next((i for i, row in enumerate(rows) if any(f" {plain(n)} " in f" {plain(row[1])} " for n in far)), None)
        if leaves is not None:
            towns = {plain(n).split()[0] for n in far}
            after = [row for row in rows[leaves:] if MEAL_ROW.search(row[1]) or "hotel night" in row[1].lower()]
            for row in after:
                if MEAL_ROW.search(row[1]):
                    row[1] = f"{row[1].split()[0]} near the hotel"
            free = [max(rows[leaves][0], 10 * 60), "Free time near the hotel", "0"]
            rows = sorted(rows[:leaves] + [free] + after, key=lambda row: row[0])
            for row in rows:  # a meal there, before the ride was listed
                if MEAL_ROW.search(row[1]) and any(re.search(rf"(?i)\b{t}\b", row[1]) for t in towns):
                    row[1] = f"{row[1].split()[0]} near the hotel"
            lines[:first] = [re.sub(r"\b(?:North|South) ", "", line) for line in lines[:first]]  # not going there now
            changed = True
        back, gone = False, []
        for row in list(rows):
            named = next((n for n in places if plain(n) and f" {plain(n)} " in f" {plain(row[1])} "), "")
            if AT_HOTEL.search(row[1]) or TO_HOTEL.search(row[1]):
                back = True
            elif named and back and row[0] >= 18 * 60 and STROLL.search(row[1]) and not read_cost(row[2], "") and (
                min(road_km(at, hotel["at"]) for at in places[named]) > 30
            ):
                rows.remove(row)
                gone.append(plain(named).split()[0])
            elif named and not MEAL_ROW.search(row[1]):
                back = False
        for row in rows:
            for town in gone:
                if MEAL_ROW.search(row[1]) and re.search(rf"(?i)\b{re.escape(town)}\b", row[1]):
                    row[1] = f"{row[1].split()[0]} near the hotel"
        if gone or changed:
            lines[:] = write_rows(lines, first, last, rows)
    return "".join("\n".join(day) for day in days)


def busy(rows: list, cities: list, first_day: bool) -> list:
    """(from, to, stops): when the traveller is on a journey. A car can stop for a meal."""
    spans = []
    for i, (at, name, _) in enumerate(rows):
        after = rows[i + 1][0] if i + 1 < len(rows) else DAY
        lands = LANDS.search(name)
        if FLIGHT.match(name) or lands:
            end = DAY if not lands or lands["later"] else read_time(lands[1])
            # The trip starts with the first journey, and ends with the last.
            spans.append((0 if first_day and not spans else at, max(end, after) if after < DAY else DAY, False))
        elif "airport" in name.lower() or TO_TERMINAL.search(name) or re.search(r"\bfrom the (?:bus )?station\b", name):
            # Nothing comes before the way from the airport.
            spans.append((0 if not i and re.search(r"\b(?:from|land\w*|arriv\w*)\b", name, re.I) else at, after, False))
        elif i + 1 < len(rows) and "with the tour" in rows[i + 1][1]:
            spans.append((at, after, False))
        elif moves_city(name, cities):
            spans.append((at, after, bool(CAR.search(name))))
    return spans


def add_meals(itinerary: str, cities: list, adults: int, hotels: list, luxury: bool = False, tight: bool = False) -> str:
    """Lunch and dinner whenever the traveller is free then, and breakfast after a
    night in a hotel. Added meals cost what the others of the trip do. Unless luxury
    is asked for, none costs over three times the usual price, and on a budget none over
    the usual price in that country."""
    rate = PER_USD.get(trip_currency(itinerary))
    if not rate:
        return itinerary
    days = [day.split("\n") for day in split_days(itinerary)]
    price, most = {}, {}
    for kind, words in MEALS.items():
        paid = [
            cost for line in itinerary.split("\n")
            if timed(line) is not None and words.search(line) and (cost := read_cost(last_cell(line), ""))
        ]
        most[kind] = USUAL[kind] * rate * adults * (level(cities) if tight else 3)
        price[kind] = median(paid) if paid else USUAL[kind] * rate * adults * level(cities)
        if not luxury:
            price[kind] = min(price[kind], most[kind])

    slept = None  # last night's hotel, or False if it is not a known one
    for number, lines in enumerate(days):
        first, last, rows = day_rows(lines)
        if not rows:
            continue
        spans = busy(rows, cities, number == 1)

        def free(at: int, length: int = 45) -> bool:
            return at >= 0 and all(end <= at or start >= at + length for start, end, _ in spans)

        for row in rows:
            for kind, words in MEALS.items():
                cost = read_cost(row[2], "")
                if not words.search(row[1]) or city_ride(row[1]) or WALK_TO.search(row[1]):
                    continue
                if cost == 0 and kind != "breakfast" and not INCLUDED.search(row[1]) and row[2] == "0":
                    row[2] = f"{price[kind]:.0f}"
                if cost and not luxury and cost > round(most[kind]) and (tight and not EVENT.search(row[1]) or ESTIMATE.search(row[1])):
                    row[1:] = [ESTIMATE.sub("", row[1]), f"{most[kind]:.0f}"]
                    continue
                if cost and not price[kind] / 3 <= cost <= price[kind] * 3:
                    row[2] = f"{price[kind]:.0f}"  # out of line with the rest of the trip
        if slept is not None:
            meal = next((row for row in rows if MEALS["breakfast"].search(row[1])), None)
            at = min(8 * 60 + 30, rows[0][0] - 45)
            if not meal and at >= 6 * 60 + 30 and free(at):
                meal = [at, "Breakfast at hotel", f"{price['breakfast']:.0f}"]
                rows.insert(0, meal)
            if meal and slept and ("hotel" in meal[1].lower() or not NAMED.search(meal[1])):
                if slept.get("breakfast"):
                    meal[1:] = ["Breakfast at hotel (included)", "0"]
                elif not read_cost(meal[2], ""):
                    meal[1:] = ["Breakfast at hotel", f"{price['breakfast']:.0f}"]

        tonight = any("hotel night" in name.lower() for _, name, _ in rows)
        for kind, start, best, end in (("lunch", 12 * 60, 12 * 60 + 30, 14 * 60 + 30), ("dinner", 18 * 60 + 30, 19 * 60, 21 * 60)):
            if any(MEALS[kind].search(name) for _, name, _ in rows):
                continue
            taken = []  # what each row needs at least
            for i, (at, name, _) in enumerate(rows):
                after = rows[i + 1][0] if i + 1 < len(rows) else DAY
                taken.append((at, min(after, at + (30 if city_ride(name) or SHORT.search(name) else 60))))
            slots = [
                at for at in range(start, end + 1, 15)
                if free(at) and not any(a < at + 45 and at < b for a, b in taken if a < DAY)
            ]
            ride = next((i for i, row in enumerate(rows) if re.search(r"\bto the airport\b", row[1])), None)
            stop = next((s for s in spans if s[2] and s[0] + 60 <= best and s[1] >= best + 60), None)
            name = ""
            if kind == "dinner" and not tonight and ride is None:
                continue
            if stop:
                at, name = best, f"{kind.capitalize()} stop on the way"
            elif slots:
                at = min(slots, key=lambda slot: abs(slot - best))
            elif ride is not None and ride + 1 < len(rows) and FLIGHT.match(rows[ride + 1][1]):
                # Time at the airport: from an hour after leaving, to an hour before the flight.
                at = max(rows[ride][0] + 75, start - 30)
                if at > min(end, rows[ride + 1][0] - 60):
                    continue
                name = f"{kind.capitalize()} at the airport"
            else:  # between two rows; follow() moves the later ones
                at = next((row[0] for row in rows if best <= row[0] <= end and free(row[0], 0)), None)
                if at is None:
                    continue
            before = [row[1] for row in rows if row[0] < at]
            if not name:
                here = not before or AT_HOTEL.search(before[-1]) or TO_HOTEL.search(before[-1])
                name = f"{kind.capitalize()} {'near the hotel' if here else 'at a local restaurant nearby'}"
            rows.insert(len(before), [at, name, f"{price[kind]:.0f}"])
        if tonight:  # not in bed before dinner is over
            night = next(row for row in rows if "hotel night" in row[1].lower())
            night[0] = max(night[0], max((row[0] + 60 for row in rows if row is not night and row[0] < DAY - 90), default=0))
            rows.sort(key=lambda row: row[0])
        slept = (night_hotel(rows, hotels) or False) if tonight else None
        days[number] = write_rows(lines, first, last, rows)
    return "".join("\n".join(lines) for lines in days)


# ---------- Rides ----------


def follow(itinerary: str, places: dict, hotels: list, cities: list, adults: int = 1, taxi: bool = False, road: float | None = None) -> str:
    """Follow the traveller from place to place: one ride for each distance, as long
    and as dear as it is far, and later rows moved if it takes longer. Without a
    place's position, its rides stay as they are. road: the cost per km if the
    traveller has a car all the time."""
    rate = PER_USD.get(trip_currency(itinerary))
    if not rate:
        return itinerary
    rides = level(cities)
    paid = [
        cost for line in itinerary.split("\n")
        if timed(line) is not None and re.search(r"public transport|metro|\bbus\b", line, re.I)
        and "airport" not in line.lower() and not moves_city(split_row(line)[1], cities)
        and (cost := read_cost(last_cell(line), ""))
    ]
    usual = 2 * rides * adults * rate
    if paid and usual / 2 <= median(paid) <= usual * 3:
        usual = median(paid)  # the same as the other rides of the trip

    def way(km: float, cab: bool) -> tuple[str, int, float]:
        """The mode, the minutes and the fare."""
        if hired and km > 1:  # it is paid for the day
            return hired, travel(km, rides, adults, True)[1], 0
        if road and km > 1:
            return "Drive", travel(km, rides, adults, True)[1], max(km, 3) * road
        mode, minutes, usd = travel(km, rides, adults, cab)
        return mode, minutes, usual * max(1, km / 10) if mode == "Public transport" else usd * rate

    def spot(text: str, near: list | None) -> tuple | None:
        """The place of the trip that a text names, by its name and position."""
        said, found = f" {plain(text)} ", []
        for full, spots in places.items():
            name, _, area = full.partition("(")  # "Mum's Kitchen (Panaji)"
            words = plain(name).split()
            if len(plain(name)) <= 3 or f" {plain(name)} " not in said and not (
                len(words) > 1 and set(words) <= set(said.split())  # "Night market at Arpora"
            ):
                continue
            there = bool(plain(area)) and f" {plain(area)} " in said
            if area and not there and (
                re.search(r"\b(?:outlet|branch)\b", said) or any(f" {other} " in said for other in areas)
            ):
                continue  # another one of the same name
            for at in spots:
                km = road_km(at, near) if near else 0
                if road and 150 <= km < 250:
                    # shortcut: a day trip that the model puts too far out counts as 45 km.
                    at, km = [h + (a - h) * 45 / km for h, a in zip(near, at)], 45
                if km < 150:  # farther it is another city's, or the model is wrong
                    found.append((there, len(plain(name)), -km, name.strip(), at))
        if not found:  # "Parasailing at Baga Beach" is where "Britto's (Baga)" is
            for full, spots in places.items():
                area = full.partition("(")[2]
                if len(plain(area)) > 3 and plain(area) not in names and f" {plain(area)} " in said:
                    found += [(0, 0, 0, area.strip(" )"), at) for at in spots if not near or road_km(at, near) < 150]
        return max(found)[3:] if found else None

    areas = {plain(name.partition("(")[2]) for name in places} - {""}
    names = {plain(city.split(",")[0]) for city in cities}
    hired = ""  # what the traveller rides that day
    days = [day.split("\n") for day in split_days(itinerary)]
    base = None  # where last night's hotel is
    slept = False
    for number, lines in enumerate(days):
        first, last, rows = day_rows(lines)
        if not rows:
            continue
        hotel = night_hotel(rows, hotels)
        tonight = hotel["at"] if hotel and hotel.get("at") else None
        hire = next((row for row in rows if HIRE.search(row[1]) and not GIVE_BACK.search(row[1]) and not moves_city(row[1], cities)), None)
        if hire:
            i = rows.index(hire)
            if i and city_ride(rows[i - 1][1]) and not TO_HOTEL.search(rows[i - 1][1]) and not FIXED.search(rows[i - 1][1]):
                del rows[i - 1]  # these are hired at the hotel
            for row in rows[rows.index(hire) + 1 :]:
                if GIVE_BACK.search(row[1]):
                    if TO_HOTEL.search(row[1]):
                        row[1] = "Public transport back to hotel"
                    else:
                        rows.remove(row)  # it goes back in the evening
        moves = [i for i, row in enumerate(rows) if moves_city(row[1], cities)]
        for i, row in enumerate(rows):  # free time at the hotel: the ride home comes first
            if not RESTS.search(row[1]):
                continue
            for j in range(i + 1, len(rows)):
                if city_ride(rows[j][1]):
                    if TO_HOTEL.search(rows[j][1]):
                        rows.insert(i, [row[0], *rows.pop(j)[1:]])
                    break
        here, resting = base, slept  # resting: at the hotel, wherever that is
        stood = None, False, 0, None  # where the last ride started
        hired, out, gone = "", None, []  # out: the only ride since the hotel
        done, ready = [], 0  # done: [time, activity, cost, minutes it needs, is a ride]
        unplaced = False  # out at a sight whose position is not known
        for i, (at, name, cost) in enumerate(rows):
            if any(row is rows[i] for row in gone):
                continue
            after = rows[i + 1][0] if i + 1 < len(rows) else DAY
            home = base if moves and i <= moves[-1] or tonight is None else tonight
            night = "hotel night" in name.lower()
            if FIXED.search(name) or moves_city(name, cities) or re.search(r"\btrain\b", name, re.I):
                hired = ""
            elif hire and i and rows[i - 1] is hire:
                hired = next(filter(None, HIRE.search(hire[1]).groups())).capitalize()
            if FIXED.search(name) and not re.search(r"\b(?:lunch|dinner)\b", name, re.I):
                while done and not SHORT.search(done[-1][1]) and not FIXED.search(done[-1][1]) and (
                    done[-1][4] or done[-1][0] + min(30, done[-1][3]) > at
                ) and (done[-1][0] + done[-1][3] > at or not done[-1][4]):
                    done.pop()  # no time left for it
                done.append([at, name, cost, 0, True])
                arrives = re.search(r"\bfrom the (?:airport|(?:bus )?station)\b|\bwith the tour\b", name)
                here, resting, ready = (home, True, after) if arrives else (None, False, at)
                continue
            if moves_city(name, cities):
                if CAR.search(name) and base and tonight and base != tonight:
                    fare = way(road_km(base, tonight), True)[2]
                    if (read_cost(cost, "") or 0) < fare / 2:
                        cost = f"{round(fare, -1):.0f}"
                at = max(at, ready)
                done.append([at, name, cost, after - rows[i][0], True])
                here, resting, ready = tonight, True, at + after - rows[i][0]
                continue

            back = bool(TO_HOTEL.search(name) or re.search(r"\bback to hotel\b", name, re.I))
            on_foot = bool(WALK_TO.search(name))
            if back and here and home and i + 1 < len(rows) and at >= 18 * 60 and (
                MEALS["dinner"].search(rows[i + 1][1]) and not NAMED.search(rows[i + 1][1])
                and max(at, ready) + way(road_km(here, home), bool(TAXI.search(name)))[1] > 21 * 60
            ):  # eat before a long way back
                dinner = [max(at, ready, 18 * 60 + 30), "Dinner at a local restaurant nearby", rows[i + 1][2]]
                rows[i : i + 2] = [dinner, [dinner[0] + 45, name, cost]]
                (at, name, cost), after, back, on_foot = dinner, dinner[0] + 45, False, False
            via = None
            if back and city_ride(name) and here and home and (
                not SHORT.search(name) or road_km(here, home) > 50  # too far to freshen up
            ):
                # Only passing by the hotel: go straight to the next place.
                j = next((j for j in range(i + 1, len(rows)) if not city_ride(rows[j][1])), i)
                then = rows[j]
                away = road_km(here, home)
                to = spot(then[1], home)
                label = re.search(r"\b(?:at|in|near|on|along)\s+(?:the\s+)?([A-Z][^(|,&]+)", then[1])
                there = at + way(away, bool(TAXI.search(name)))[1]
                if j > i and then[0] - max(there, ready) <= 90 and not (
                    AT_HOTEL.search(then[1]) or FIXED.search(then[1]) or SHORT.search(then[1])
                    or moves_city(then[1], cities) or re.search(r"\bhotel\b", then[1], re.I)
                ):
                    if to and away + road_km(home, to[1]) - road_km(here, to[1]) > 8:
                        via = to
                    elif not to and label and away > 25:
                        # shortcut: not in the list, so taken to be halfway back.
                        via = label[1].strip(), [(a + b) / 2 for a, b in zip(here, home)]
                if via:
                    gone = [*gone, *rows[i + 1 : j]]
                    back, after = False, then[0]
                    name = f"{'Taxi' if TAXI.search(name) and road_km(here, via[1]) > 5 else 'Public transport'} to {via[0]}"
                    meal_at = 18 * 60 + 30 if MEALS["dinner"].search(then[1]) else 12 * 60
                    arrive = max(at, ready) + way(road_km(here, via[1]), bool(TAXI.search(name)))[1]
                    sooner = then[0] - max(meal_at, -(-arrive // 5) * 5)
                    if MEAL_ROW.search(then[1]) and sooner > 0 and not any(
                        FIXED.search(row[1]) or moves_city(row[1], cities) for row in rows[j:]
                    ):  # no waiting for it, and home earlier
                        for row in rows[j:]:
                            row[0] -= sooner
                        after = then[0]
            if (city_ride(name) or on_foot and back) and not WITH_TICKET.search(re.sub(r"\([^)]*\)", "", name)):
                following = next((row[1] for row in rows[i + 1 :] if not city_ride(row[1])), "")
                own = via or (spot(re.split(r"\bto\b", name, flags=re.I)[-1], home) if not back else None)
                if not via and not back and not own and i + 1 < len(rows) and city_ride(rows[i + 1][1]) and not (
                    TO_HOTEL.search(rows[i + 1][1]) or FIXED.search(rows[i + 1][1]) or moves_city(rows[i + 1][1], cities)
                ):
                    continue  # the next row is the same ride
                if back and re.search("→|->", name):  # "site → Hotel"
                    name = f"{'Taxi' if TAXI.search(name) else 'Public transport'} back to hotel"
                then = spot(following, home)
                if own and not via and "(" not in name and then and i + 1 < len(rows) and not city_ride(rows[i + 1][1]) and road_km(own[1], then[1]) > 3:
                    own, name = then, f"{'Taxi' if TAXI.search(name) else 'Public transport'} to {then[0]}"  # nothing to do there
                if not back and max(at, ready) > LAST_ENTRY and closes(own[0] if own else ""):
                    continue
                if not back and not resting and "from the hotel" in name:
                    to = re.search(r"\b(?:at|in|near|on|along)\s+(?:the\s+)?([A-Z][^(|,&]+)", following)
                    name = name.replace("from the hotel", f"to {to[1].strip()}" if to else "to the next stop")
                goal = ("hotel", home) if back else own or spot(following, home)
                # Without a distance: until the next row, or 20 minutes before another ride.
                minutes = 20 if not via and i + 1 < len(rows) and city_ride(rows[i + 1][1]) else min(30, max(0, after - at))
                km = None
                if goal and goal[1] and here:
                    km = road_km(here, goal[1])
                    if back and unplaced and km < 1:  # not at the hotel, wherever it is
                        km = 20
                    name = re.sub(r"\s*\(\d+(?:\.\d+)? km\)", "", name)  # the model's guess
                    if km < 0.3 and done and done[-1][4]:
                        continue  # already there
                    cab = taxi or bool(TAXI.search(name) or HIRED.search(name))
                    mode, minutes, fare = way(km, cab)
                    if mode == "Walk":
                        name, cost = f"Walk {'back to hotel' if back else 'to ' + goal[0]}", "0"
                    else:
                        if mode == "Taxi" and not cab or on_foot or hired or road:
                            name = f"{mode} {'back to hotel' if back else 'to ' + goal[0]}"
                        elif not back and plain(goal[0]) not in plain(name):
                            name = f"{name} to {goal[0]}"
                        if not fare / 2 <= (read_cost(cost, "") or 0) <= fare * 3:
                            cost = f"{fare:.0f}"
                there = re.search(r"\bto\s+([^(|]+?)\s*(?:\(|$)", done[-1][1]) if done and not back else None
                if there and not km and re.search(rf"\bto (?:the )?{re.escape(plain(there[1]))} (?!to\b)\w", plain(name)) and (
                    done[-1][4] or city_ride(done[-1][1]) or moves_city(done[-1][1], cities)
                ):  # to Ueno Park, right after the train to Ueno
                    name, cost = re.sub(r"(?i)^.*?\bto\b", "Walk to", name), "0"
                if hired and not name.startswith("Walk"):
                    name = re.sub(r"(?i)(?<=\w)\W+(?:(?:or|and)\s+)?public transport\b", "", name)
                    if not name.startswith(hired):
                        name = f"{hired} back to hotel" if back else re.sub(r"^(?:Public transport|Taxi|Metro|Bus|\w+\W?rickshaw)\b", hired, name)
                    cost = "Included"
                elif road and not name.startswith(("Walk", "Drive")):
                    # shortcut: 10 km each way if the model gave no position.
                    name = "Drive back to hotel" if back else re.sub(r"^(?:Public transport|Taxi|Metro|Bus|\w+\W?rickshaw)\b", "Drive", name)
                    cost = f"{10 * road:.0f}"
                elif back and out and not road and out[1] != cost and (km is None or out[2] is not None and abs(km - out[2]) < 3) and FIRST_TRAIN <= at < DAY - 30 and not name.startswith("Walk"):
                    # The same way as this morning costs the same.
                    name, cost = f"{'Taxi' if TAXI.search(out[0]) else 'Public transport'} back to hotel", out[1]
                stayed, out = out, (name, cost, km) if resting and not back and not name.startswith("Walk") else None
                stood = here, resting, ready, stayed
                visit = goal and spot(following, home) == goal  # else the ride is an outing by itself
                if not back and after < DAY and (after - at < minutes or visit and after - at > minutes + 20):
                    at = (after - minutes) // 5 * 5  # to be there in time
                at = max(at, -(-ready // 5) * 5)
                done.append([at, name, cost, minutes, True])
                here, resting, ready = goal[1] if goal else None, back, at + minutes
                continue

            if MEAL_ROW.search(name):  # the ride has its own row
                name = re.sub(r"(?i),\s*(?:by |via )?public transport(?=\))", "", name)
            place = ("hotel", home) if AT_HOTEL.search(name) or night else spot(name, home)
            if closes(name) and max(at, ready) > LAST_ENTRY:
                if done and done[-1][4] and not FIXED.search(done[-1][1]) and not moves_city(done[-1][1], cities) and not TO_HOTEL.search(done[-1][1]):
                    done.pop()
                    here, resting, ready, out = stood
                continue
            meal = PAUSE.search(name) and not NAMED.search(name)
            if place and place[1] and not here and home and road_km(home, place[1]) > 15:
                here = home  # from somewhere unknown in the city, but this is far out
            trip = re.match(r"(?i)\W*day trip to ([^–—(|,:-]+)", name)
            if trip and not place and resting and not (done and done[-1][4]):
                # shortcut: a day trip with no position is taken to be 20 km away.
                mode, minutes, fare = way(20, taxi)
                leave = max(ready, (at - minutes) // 5 * 5)
                done.append([leave, f"{mode} to {trip[1].strip()}", "Included" if hired else f"{fare:.0f}", minutes, True])
                ready, resting = leave + minutes, False
                out = f"{mode} to {trip[1].strip()}", done[-1][2], None
                unplaced = True
            if place and place[1] and here:
                km = road_km(here, place[1])
                if km > (2.5 if on_foot else 1):
                    cab = taxi or not FIRST_TRAIN <= at < DAY - 30
                    mode, minutes, fare = way(km, cab)
                    leave = max(ready, (at - minutes) // 5 * 5)
                    where = "back to hotel" if place[0] == "hotel" else f"to {place[0]}"
                    cost_there = "Included" if hired else f"{fare:.0f}"
                    done.append([leave, f"{mode} {where}", cost_there, minutes, True])
                    out = (f"{mode} {where}", cost_there, km) if resting and mode != "Walk" else None
                    ready = leave + minutes
            if resting and meal and not place and re.search(r"\b(?:lunch|dinner)\b", name, re.I) and not re.search(r"\bhotel\b|\bon the way\b|\bairport\b", name, re.I):
                name = re.sub(r"(?=\s*(?:\(|$))", " near the hotel", name, count=1)
            at = max(at, -(-ready // 5) * 5)
            if night:
                at = min(at, DAY - 5)
            elif at > DAY - 30:
                continue  # the day is full
            following = next((row[0] for row in rows[i + 1 :] if not city_ride(row[1])), DAY)
            brief = 15 if SHORT.search(name) else 30 if MEALS["breakfast"].search(name) else 45
            need = min(brief, max(0, following - rows[i][0]))
            done.append([at, name, cost, need, False])
            ready = at + need
            if place:
                unplaced = False
                here = place[1]
                resting = place[0] == "hotel"
            elif not meal:
                resting = False  # with no ride to it, it is near the last place
        if hire:
            last_ride = next((row for row in reversed(done) if row[2] == "Included" and "back to hotel" in row[1]), None)
            if last_ride:
                last_ride[1] += " and return it"
        days[number] = write_rows(lines, first, last, [row[:3] for row in done])
        slept = any("hotel night" in row[1].lower() for row in rows)
        base = tonight if slept else None
    return "".join("\n".join(lines) for lines in days)
