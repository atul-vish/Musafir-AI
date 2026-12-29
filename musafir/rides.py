"""Airport and city rides. Models forget their fares, or guess them badly."""

import re
from statistics import median

from .checks import PASS, fare_rides, last_cell, moves_city, split_days
from .costs import read_cost
from .flights import AIRPORT, DAY, clock, join_row, read_time, split_row

# Roughly how much of each currency one US dollar buys.
# shortcut: fixed, and only used for estimates. Update it if they drift far.
PER_USD = {
    "USD": 1, "INR": 88, "EUR": 0.86, "GBP": 0.75, "JPY": 154, "SGD": 1.3, "AED": 3.67,
    "AUD": 1.52, "CAD": 1.4, "CHF": 0.8, "CNY": 7.1, "HKD": 7.8, "KRW": 1450,
    "THB": 32.5, "MYR": 4.15, "IDR": 16700, "VND": 26300, "PHP": 58.5, "LKR": 305,
    "NPR": 141, "BDT": 122, "PKR": 281, "SAR": 3.75, "QAR": 3.64, "OMR": 0.385,
    "KWD": 0.307, "BHD": 0.377, "NZD": 1.76, "ZAR": 17.2, "TRY": 42.3, "BRL": 5.35,
    "MXN": 18.4, "SEK": 9.5, "NOK": 10.1, "DKK": 6.45, "PLN": 3.65, "TWD": 31,
}
# To the city: by public transport, its fare and a taxi's in USD, and minutes.
AIRPORTS = {
    "NRT": ("Narita Express or Skyliner train", 19, 160, 90),
    "HND": ("Keikyu train or monorail", 4, 50, 45),
    "KIX": ("Haruka or Nankai train", 12, 120, 75),
    "SIN": ("MRT train", 2, 22, 50),
    "BKK": ("Airport Rail Link train", 2, 13, 45),
    "DMK": ("Red Line train", 2, 13, 45),
    "DXB": ("Metro", 2, 20, 45),
    "KUL": ("KLIA Ekspres train", 13, 22, 50),
    "HKG": ("Airport Express train", 14, 45, 45),
    "ICN": ("AREX train", 8, 55, 70),
    "LHR": ("Elizabeth line train", 18, 95, 60),
    "CDG": ("RER B train", 15, 70, 60),
    "FCO": ("Leonardo Express train", 16, 60, 50),
    "AMS": ("Train", 7, 60, 35),
    "JFK": ("AirTrain and subway", 12, 85, 75),
}
OTHER = ("Airport train or bus", 8, 35, 60)
# Rides cost much less here than the usual fares in this file.
LOW_COST = {"IN", "NP", "LK", "BD", "PK", "TH", "VN", "ID", "PH", "KH", "LA", "MM", "EG"}
# Closed by the evening, so not something to move there after a landing.
SIGHT = re.compile(r"\b(?:visit|palace|museum|temple|shrine|fort|castle|zoo|entry|tickets?)\b", re.I)
FIRST_TRAIN, LAST_TRAIN = 5 * 60, 23 * 60

HIRED = re.compile(r"\brickshaw|\btuk\W?tuk\b|^\W*drive\b", re.I)
CITY_RIDE = re.compile(
    r"\brickshaw|\btuk\W?tuk\b|\bsongthaew\b|\b(?:subway|metro|mrt|tram|train|bus|monorail|taxi|cab|transfer|public transport|ride (?:to|back)"
    r"|(?:return|back|travel|head|drive) to|(?:drive|scooter) from)\b", re.I
)
MODE = re.compile(r"\bdrive\b|\brickshaw|\btuk\W?tuk\b|\b(?:subway|metro|mrt|tram|train|bus|monorail|taxi|cab|public transport|via|by)\b", re.I)
TAXI = re.compile(r"\b(?:taxi|cab|private car|chauffeur)\b", re.I)
TO_HOTEL = re.compile(r"\b(?:return|back)\b.*\bhotel\b|(?:\bto|→|->)\s*(?:the |your )?hotel\b", re.I)
AT_HOTEL = re.compile(
    r"\b(?:at|in)\W+(?:the |your )?hotel\b(?! or)|\bhotel breakfast\b|check\W?(?:in|out)\b"
    r"|^\W*breakfast\W*(?:\(.*)?$", re.I
)
NEAR_HOTEL = re.compile(
    r"\b(?:near|nearby|around|by|next to)\W+(?:the |your )?hotel\b|\bhotel (?:or nearby|neighbou?rhood)", re.I
)
# A meal or a rest with no place named is wherever the traveller already is.
PAUSE = re.compile(
    r"^\W*(?:(?:early|late|light|quick|local|evening|night|morning) )?(?:breakfast|brunch|lunch|dinner"
    r"|snacks?|coffee|tea|walk|stroll|rest"
    r"|relax|free time|pack)\b", re.I
)
NAMED = re.compile(r"\b(?:in|at|near|around|inside)\s+(?:the\s+|an?\s+)?\**[A-Z]|\b(?:[Ww]alk|[Ss]troll)\s+\**[A-Z]")
MEAL_ROW = re.compile(r"^\W*(?:\w+ )?(?:breakfast|brunch|lunch|dinner|supper)\b(?! cruise)", re.I)
FETCHED = re.compile(r"\bpick\W?up\b|(?<!night )\bsafari\b|\btour\b|\bday trip\b", re.I)
WALK_TO = re.compile(r"^\W*(?:\w+ )?walk (?:to|back)\b", re.I)
WITH_TICKET = re.compile(r"\bticket|\bentry\b|\bentrance (?:fee|charge)|\badmission\b|\+", re.I)
# "Night Safari (entry + tram)" is a sight, not a ride.
TICKET_NOTE = re.compile(r"\([^)]*\b(?:tickets?|entry|entrance|admission)\b[^)]*\)", re.I)
# "Free" rows that are no paid ride. "Metro to Little India for a walk" is one.
NO_FARE = re.compile(
    r"\b(?:flight|breakfast|included|hotel night)\b"
    r"|^(?!\W*(?:public transport|metro|mrt|subway|tram|train|bus|monorail|taxi)(?: ride)? (?:to|from|back)\b)"
    r".*\b(?:walk\w*|stroll\w*|hike|foot)\b", re.I
)


HEADING = re.compile(r"^(\W*Day\s*\d+\s*)([–—:|-].*?)(\W*)$", re.I)


def trip_currency(itinerary: str) -> str:
    match = re.search(r"Cost\s*\(?\s*([A-Z]{3})", itinerary)
    return match[1] if match else ""


def minutes_to(airport: str) -> int:
    return AIRPORTS.get(airport, OTHER)[3]


def level(cities: list) -> float:
    """What rides cost in these countries, compared with the usual fares."""
    # A road trip adds the home city, which has no country code.
    countries = {city.rpartition(",")[2].strip().upper() for city in cities if "," in city}
    return 0.4 if countries and countries <= LOW_COST else 1


def city_ride(activity: str) -> bool:
    # "Dinner at a wharf (city branch, public transport)" is a meal.
    # And "Hotel night: Townhouse Bus Terminal" is a hotel.
    return not MEAL_ROW.search(activity) and "hotel night" not in activity.lower() and bool(CITY_RIDE.search(TICKET_NOTE.sub("", activity)))


def timed(line: str) -> int | None:
    cells = split_row(line)
    return read_time(cells[0]) if cells else None


def airport_rides(
    itinerary: str, home: str, shift: int | None, airports: tuple[str, str],
    adults: int = 1, taxi: bool = False, early: int = 180, ride: int = 0,
    cities: list = (), codes: dict | None = None, real: tuple = (None, None),
) -> str:
    """Write the rides from and to the airport: a real fare, and early enough.
    Runs after add_landings. airports: where the trip lands and flies home from.
    ride: minutes to the airport on the way home, if the last city is far from it.
    codes: the airports by city, for the flights in between.
    real: Google's minutes between the hotel and each of the two airports."""
    rate = PER_USD.get(trip_currency(itinerary))
    if not rate or not home:
        return itinerary
    days = [day.split("\n") for day in split_days(itinerary)]

    def flight_rows() -> list:
        return [
            (n, i)
            for n, lines in enumerate(days)
            for i, line in enumerate(lines)
            if timed(line) is not None and re.match(r"\W*flight\b", split_row(line)[1], re.I)
        ]

    flights = flight_rows()
    if not flights:
        return itinerary

    real = [None if code in AIRPORTS else way for code, way in zip(airports, real)]
    # Nobody spends 45 minutes more on the bus with luggage.
    by_cab = [bool(way) and (taxi or not way["public"] or way["public"] > way["taxi"] + 45) for way in real]
    lasts = [
        way["taxi" if cab else "public"] if way else max(minutes_to(code), extra)
        for way, cab, code, extra in zip(real, by_cab, airports, (0, ride))
    ]

    def row(code: str, at: int, route: str, minutes: int = 0, way: dict | None = None, cab_only: bool = False) -> str:
        train, fare, cab, usual = AIRPORTS.get(code, OTHER)
        if way:
            train, cab, minutes = "Public transport", cab * max(way["taxi"], 15) / usual, 0
        if code not in AIRPORTS:
            fare, cab = fare * level(cities), cab * level(cities)
        if minutes > usual * 1.5:  # from another city
            train, fare, cab = "Train or bus", fare * minutes / usual, cab * minutes / usual
        name = f"the airport ({code})" if code else "the airport"
        if taxi or cab_only or not FIRST_TRAIN <= at <= LAST_TRAIN:
            train, cost = "Taxi", cab * -(-adults // 4)
        else:
            cost = fare * adults
        return join_row([clock(at), f"{train} {route.format(name)}", f"{round(cost * rate, -1):.0f}"])

    def about_airport(line: str, code: str) -> bool:
        return bool(re.search(rf"(?i:\bairport\b|\bterminal\b)|\b{code or 'airport'}\b", line))

    for n, i in reversed(flights[1:-1]):  # between two cities of the trip
        line = days[n][i]
        origin = re.search(r"(?i)flight\W+(.+?)\s+to\s", line)
        code = (codes or {}).get(origin[1].strip().lower(), "").split(",")[0] if origin else ""
        # Only a flight to another country has its landing time.
        leave = (timed(line) - (180 if "lands at" in line else 120) - minutes_to(code)) // 5 * 5
        if not code or leave < 0 or any("airport" in row.lower() for row in days[n][:i]):
            continue
        before = [
            row for row in days[n][:i]
            if timed(row) is None or timed(row) <= leave - 15
        ]
        days[n] = [*before, row(code, leave, "to {}"), *days[n][i:]]
    flights = flight_rows()

    n, i = flights[-1]
    city = re.escape(re.sub(r"(?i)^new ", "", home))
    if re.search(rf"(?i)\bto (?:new )?{city}\b", split_row(days[n][i])[1]):
        flights.pop()
        code, leaves = airports[1], timed(days[n][i])
        leave = (leaves - early - lasts[1]) // 5 * 5
        before, flight = days[n][:i], days[n][i:]
        if leave < 0:  # already the evening before
            before = [line for line in before if timed(line) is None]
            days[n] = before + flight
            n, before, flight, leave = n - 1, days[n - 1], ["", ""], leave + DAY
        kept = []
        for line in before:
            at = timed(line)
            if at is not None:
                if about_airport(line, code) or (not flight[0] and "hotel night" in line.lower()):
                    continue
                if at > leave - 15:
                    if not re.search(r"check\W?out", line, re.I):
                        continue
                    line = join_row([clock(leave - 15), *split_row(line)[1:]])
            kept.append(line)
        while kept and not kept[-1].strip():
            kept.pop()
        days[n] = [*kept, row(code, leave, "to {}", ride, real[1], by_cab[1]), *flight]

    if flights and shift is not None:
        n, i = flights[0]
        code, lands = airports[0], timed(days[n][i]) + shift
        same_day = 0 <= lands < DAY
        if lands >= DAY:
            days[n][0] = re.sub(HEADING, rf"\g<1>– {home} – Departure\g<3>", days[n][0])
        n += lands // DAY
        if lands >= DAY and n < len(days) and not re.search("arriv", days[n][0], re.I):
            days[n][0] = re.sub(HEADING, r"\1\2 – Arrival\3", days[n][0])
        if lands >= 0 and n < len(days):
            lines = days[n]
            tables = [j for j, line in enumerate(lines) if split_row(line)]
            top = i + 1 if same_day else next(
                (j for j in tables if timed(lines[j]) is not None), tables[-1] + 1 if tables else 0
            )
            start = min(lands % DAY + AIRPORT, DAY - 1)
            free = start + lasts[0]
            rest = "\n".join(lines[top:]).lower()
            check_in = None
            if "hotel night" in rest and not re.search(r"check\W?in\b", rest):
                check_in = join_row([clock(min(free, DAY - 1)), "Check-in at hotel", "0"])
                free += 15
            kept, leading = [], True
            for line in lines[top:]:
                at = timed(line)
                if at is None or " to the airport (" in line:  # the ride written above
                    kept.append(line)
                    continue
                ride = CITY_RIDE.search(line) or re.search(r"\bexpress\b", line, re.I)
                if ride and about_airport(line, code) or leading and (
                    about_airport(line, code) or ride and re.search(r"\bhotel\b", line, re.I)
                ):
                    if not re.match(r"\W*flight\b", split_row(line)[1], re.I):
                        continue
                leading = False
                if at < free and free >= 17 * 60 and SIGHT.search(line):
                    continue
                if at < free:
                    line = join_row([clock(min(free, DAY - 1)), *split_row(line)[1:]])
                    free += 15
                kept.append(line)
            if top:
                days[n] = [*lines[:top], row(code, start, "from {} to the city", 0, real[0], by_cab[0]), *filter(None, [check_in]), *kept]
    return "".join("\n".join(lines) for lines in days)


def city_rides(itinerary: str, cities: list, taxi: bool = False) -> str:
    """Follow the traveller through each day: a ride wherever one is missing, none
    where they are already there, and no taxi while the trains run unless asked."""
    names = [city.split(",")[0].strip().lower() for city in cities]
    days = [day.split("\n") for day in split_days(itinerary)]
    twelve_hour = bool(re.search(r"(?m)^\|\s*\d+:\d+\s*[ap]m\b", itinerary, re.I))

    def ride(at: int, where: str) -> str:
        cab = taxi or not FIRST_TRAIN <= at < DAY - 30
        return join_row([clock(at, twelve_hour), f"{'Taxi' if cab else 'Public transport'} {where}", "0"])

    slept, name = False, re.compile(r"(?!)")
    for n, lines in enumerate(days):
        tonight = any("hotel night" in line.lower() for line in lines)
        staying, slept = slept or tonight, tonight
        # "Taxi to Gather House" is a return too. Two words of the name are enough.
        # The last day still goes back to the hotel of the night before.
        if hotel := re.search(r"(?i)hotel night\W+(\w+\W+\w+)", "\n".join(lines)):
            name = re.compile(rf"\bto (?:the )?{re.escape(hotel[1])}", re.I)
        place, last, kept = "hotel", None, []  # place: hotel, near or away
        for line in lines:
            cells = split_row(line)
            activity = cells[1] if cells else ""
            night = "hotel night" in activity.lower()
            at = timed(line)
            if at is None and not night:
                kept.append(line)
                continue
            if night and (at is None or at < (last or 0) or at < 12 * 60):  # the day ends with it
                at = min(max(last or 0, 22 * 60), DAY - 1)
                line = join_row([clock(at, twelve_hour), *cells[1:]])
            back = TO_HOTEL.search(activity) or name.search(activity)
            if back and staying and place == "hotel":
                continue  # already there
            if back and place != "away":
                line = join_row([cells[0], "Walk back to hotel", "0"])
            elif back and re.search(r"\bwalk", activity, re.I):  # models walk across whole cities
                line = ride(at, "back to hotel")
            elif place == "away" and staying and last is not None and (
                night or AT_HOTEL.search(activity) and not back
                and not re.search(r"check\W?in\b", activity, re.I)
            ):
                # Up to 90 minutes there, then back in time.
                kept.append(ride(max(last, min(last + 90, at - 15)), "back to hotel"))

            moved = moves_city(activity, cities)
            moving = moved or city_ride(activity) or re.search(r"\b(?:flight|express|shinkansen)\b", activity, re.I)
            # After a flight airport_rides has written the way to the hotel.
            if back or night or AT_HOTEL.search(activity) or re.match(r"\W*flight\b", activity, re.I):
                place = "hotel"
            elif NEAR_HOTEL.search(activity):
                place = "near"
            elif not PAUSE.search(activity) or NAMED.search(activity) or moving or WALK_TO.search(activity):
                if place != "away" and staying and not (
                    moving or WALK_TO.search(activity) or FETCHED.search(activity)
                ):
                    kept.append(ride(max(at - 30, min(last or 0, at)), "from the hotel"))
                place = "away"

            elsewhere = moved or any(c in line.lower() and c not in lines[0].lower() for c in names)
            if (
                not taxi
                and TAXI.search(activity)
                and "Walk back" not in line
                and "airport" not in line.lower()
                and not elsewhere
                and at is not None
                and FIRST_TRAIN <= at < DAY - 30
            ):
                activity = TAXI.sub("public transport", activity)
                # Without a fare, so that it gets the usual one. A ticket keeps its price.
                cost = cells[-1] if WITH_TICKET.search(activity) else "0"
                line = join_row([cells[0], activity[:1].upper() + activity[1:], cost])
            kept.append(line)
            if at is not None:  # "20:00-23:00" ends at 23:00
                last = read_time(re.split(r"[-‐‑–—]", cells[0])[-1]) or at
        days[n] = kept
    return "".join("\n".join(lines) for lines in days)


def price_rides(itinerary: str, cities: list, adults: int = 1, taxi: bool = False) -> str:
    """Only walking is free, so give every city ride without a fare the usual one."""
    rate = PER_USD.get(trip_currency(itinerary))
    if not rate:
        return itinerary
    itinerary = city_rides(itinerary, cities, taxi)
    between_cities = fare_rides(itinerary, cities)
    lines = itinerary.splitlines()
    rides = [
        i
        for i, line in enumerate(lines)
        if timed(line) is not None
        and city_ride(split_row(line)[1])
        and not NO_FARE.search(split_row(line)[1])
        and not PASS.search(line)
        and line not in between_cities
        and not moves_city(split_row(line)[1], cities)
    ]
    paid = [
        cost
        for i in rides
        if not TAXI.search(lines[i])
        and not HIRED.search(split_row(lines[i])[1])
        and not WITH_TICKET.search(lines[i])
        and "airport" not in lines[i].lower()
        and (cost := read_cost(last_cell(lines[i]), ""))
    ]
    # No city's usual fare is above 5 dollars: more is a tour bus or a day trip.
    usual = min(median(paid), 5 * rate * adults) if paid else 2 * rate * adults * level(cities)
    round_trip = False
    for i, line in enumerate(lines):
        if timed(line) is None:
            round_trip = round_trip and bool(line.strip())  # a new day starts after a gap
        elif re.search(r"\bround\W?trip\b", line, re.I) and read_cost(last_cell(line), ""):
            round_trip = True
        elif round_trip and re.search(r"\b(?:return|back)\b", line, re.I) and read_cost(last_cell(line), "") == 0:
            time, activity, *_ = split_row(line)
            if CITY_RIDE.search(activity) and not NO_FARE.search(activity) and "hotel" not in activity.lower():
                lines[i] = join_row([time, f"{activity}, included in the round trip", "0"])
    for i in rides:
        if "included in the round trip" in lines[i] or read_cost(last_cell(lines[i]), "") != 0:
            continue
        time, activity, *_ = split_row(lines[i])
        activity = re.sub(r"\s*\(free\)", "", activity, flags=re.I)
        if not MODE.search(activity):
            if "hotel" in activity.lower():
                activity = re.sub(r"(?i)\bhotel\b", r"\g<0> by public transport", activity, count=1)
            else:
                activity += " by public transport"
        cost = 8 * rate * level(cities) if TAXI.search(activity) else usual
        lines[i] = join_row([time, activity, str(round(cost))])
    return "\n".join(lines)
