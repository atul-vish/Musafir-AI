"""Road trips through several places: the stops, the drives between them and what
the car costs. The model names towns and where they are; the rest is worked out here."""

import re
from itertools import combinations

from .checks import last_cell, moves_city, split_days
from .costs import read_cost
from .flights import DAY, FLIGHT, as_hours, clock
from .land import ASKED_LONGEST
from .moves import HEADING
from .rides import PER_USD, city_ride, level
from .schedule import GIVE_BACK, HIRE, MEALS, day_rows, road_km, write_rows

A_DAY = 10.5  # hours of driving that are fine for one day
ANY_WAY = 2  # if there is no shorter one
DETOUR = 1.3  # stops that nobody asked for may make the way this much longer
LONGER = 2  # days that a trip may become longer to stay by car
TIRING = 9 * 60  # minutes of driving with nothing but dinner after it
FREE_DAYS = 2  # at the destination, if the user does not say how long the trip is
# Dollars per km: fuel and tolls, or a car with a driver.
OWN, WITH_DRIVER = 0.24, 0.35
DRIVER = re.compile(r"\b(?:cab|taxi|driver|chauffeur|hir\w+|rent\w*|private car)\b", re.I)

# Towns in India to sleep in on a long drive, with their positions. The model
# names towns that are far off the way, even when it is asked for nearer ones.
# shortcut: the model still names them for other countries.
TOWNS = """Agra 27.18 78.01, Ahmedabad 23.02 72.57, Ahmednagar 19.09 74.74, Ajmer 26.45 74.64, Akola 20.71 77.00,
Amritsar 31.63 74.87, Anantapur 14.68 77.60, Aurangabad 19.88 75.34, Belagavi 15.85 74.50, Bengaluru 12.97 77.59,
Bhopal 23.26 77.41, Bhubaneswar 20.30 85.82, Bikaner 28.02 73.31, Chandigarh 30.73 76.78, Chennai 13.08 80.27,
Chitradurga 14.23 76.40, Coimbatore 11.02 76.96, Dehradun 30.32 78.03, Delhi 28.61 77.21, Dhanbad 23.80 86.43,
Dhule 20.90 74.77, Guwahati 26.14 91.74, Gwalior 26.22 78.18, Hubballi 15.36 75.12, Hyderabad 17.39 78.49,
Indore 22.72 75.86, Jabalpur 23.18 79.99, Jaipur 26.91 75.79, Jalandhar 31.33 75.58, Jammu 32.73 74.86,
Jhansi 25.45 78.57, Jodhpur 26.24 73.02, Kanpur 26.45 80.33, Kochi 9.93 76.27, Kolhapur 16.70 74.24,
Kolkata 22.57 88.36, Kota 25.21 75.86, Kozhikode 11.26 75.78, Kurnool 15.83 78.04, Lucknow 26.85 80.95,
Ludhiana 30.90 75.86, Madurai 9.93 78.12, Mangaluru 12.91 74.86, Mumbai 19.08 72.88, Mysuru 12.30 76.64,
Nagpur 21.15 79.09, Nashik 20.00 73.79, Patna 25.59 85.14, Prayagraj 25.44 81.85, Pune 18.52 73.86,
Raipur 21.25 81.63, Rajkot 22.30 70.80, Ranchi 23.34 85.31, Ratnagiri 16.99 73.31, Salem 11.66 78.15,
Satara 17.69 74.00, Siliguri 26.73 88.40, Solapur 17.66 75.91, Surat 21.17 72.83, Tiruchirappalli 10.79 78.70,
Udaipur 24.59 73.71, Vadodara 22.31 73.18, Varanasi 25.32 82.97, Vijayawada 16.51 80.65, Visakhapatnam 17.69 83.22"""


def named(place: str, text: str) -> bool:
    return bool(re.search(rf"\b{re.escape(place)}\b", text, re.I))


def read_route(route) -> list:
    """[city, country, position] of each place the model gave one for."""
    points = []
    for point in route if isinstance(route, list) else []:
        try:
            place, lat, lon = point
            city, _, country = str(place).partition(",")
            at = [float(lat), float(lon)]
        except (TypeError, ValueError):
            continue
        if city.strip() and abs(at[0]) <= 90 and abs(at[1]) <= 180 and city.strip() not in [p[0] for p in points]:
            points.append([city.strip(), country.strip().upper(), at])
    return points


def choose_stops(start, middle: list, end, must: list, speed: float, longest: float, detour: float) -> list | None:
    """The fewest stops with no drive over the longest, and no big detour."""

    def legs(stops) -> list:
        way = [start, *stops, end]
        return [road_km(a[2], b[2]) for a, b in zip(way, way[1:])]

    direct = sum(legs([p for p in middle if p in must]))
    for count in range(len(must), len(middle) + 1):
        fitting = [
            stops for stops in combinations(middle, count)
            if all(p in stops for p in must)
            and max(legs(stops)) <= longest * speed and sum(legs(stops)) <= detour * direct
        ]
        if fitting:
            return list(min(fitting, key=lambda stops: max(legs(stops))))
    return None


def real_places(route, found: dict) -> list:
    """The route with the positions that were looked up. The model's own can be
    100 km off. Much farther apart it is another town of that name."""
    points = read_route(route)
    for point in points:
        at = found.get(f"{point[0]},{point[1]}")
        if at and road_km(at, point[2]) < 400:
            point[2] = at
    return [[f"{city},{country}", *at] for city, country, at in points]


def asked_for(home: str, message: str) -> str:
    """Goa in "a road trip from Indore to Goa"."""
    found = re.search(rf"(?i:\b{re.escape(home)}\s+to)\s+([A-Z]\w+)", message)
    return found[1] if found else ""


def far_from(at: list, route: list) -> bool:
    """Whether none of the route's places is near, so that it does not go there."""
    return all(road_km(at, point[1:]) > 260 for point in route)


def towns_between(start: list, end: list) -> list:
    """The Indian towns on the way, in the order of the drive."""
    towns = [[f"{name},IN", float(lat), float(lon)] for name, lat, lon in re.findall(r"(\w+) (\S+) ([\d.]+)", TOWNS)]
    direct = road_km(start[1:], end[1:])
    near = [
        t for t in towns
        if road_km(start[1:], t[1:]) + road_km(t[1:], end[1:]) <= DETOUR * direct
        and min(road_km(start[1:], t[1:]), road_km(t[1:], end[1:])) > 100
    ]
    return sorted(near, key=lambda t: road_km(start[1:], t[1:]))


def read_towns(reply: str) -> list:
    return list(dict.fromkeys(re.findall(r"(?m)^\W*(?:\d+[.)]\s*)?([A-Z][\w .'-]+,\s?[A-Z]{2})\b", reply)))[:10]


def is_easy(road: dict | None) -> bool:
    return bool(road) and road["detour"] <= DETOUR and max(leg["minutes"] for leg in road["legs"]) <= A_DAY * 60


def plan_road(route, home: str, message: str, days: int, currency: str, adults: int) -> tuple[dict | None, str]:
    """The trip there and back by car, or None and the reason. message: the user's words."""
    points = read_route(route)
    start = next((p for p in points if p[0].lower() == home.lower()), None)
    others = [p for p in points if p is not start]
    if not (start and others and PER_USD.get(currency)):
        return None, ""
    must = [p for p in others if named(p[0], message)]
    asked = next((p for p in must if re.search(rf"(?i)\b{re.escape(home)}\W+to\W+{re.escape(p[0])}\b", message)), None)
    end = asked or (must or others)[-1]
    middle = [p for p in others if p is not end and (p in must or others.index(p) < others.index(end))]
    rides = level([f"{p[0]},{p[1]}" for p in points])
    speed = 55 if rides < 1 else 80
    for longest, detour in ((A_DAY, DETOUR), (ASKED_LONGEST, DETOUR), (ASKED_LONGEST, ANY_WAY)):
        out = choose_stops(start, middle, end, [p for p in must if p is not end], speed, longest, detour)
        back = choose_stops(end, middle[::-1], start, [], speed, longest, detour)
        if out is None or back is None:
            continue
        drives = len(out) + len(back) + 2
        if not days or drives <= days:
            break
    if out is None or back is None:
        return None, f"One of the drives would take more than {ASKED_LONGEST} hours"
    if days and drives > days + LONGER:
        return None, f"Driving to {end[0]} and back takes at least {drives} days, and you asked for {days}"
    wanted = days
    days = max(days, drives) if days else drives + FREE_DAYS
    stays = [[p, 1] for p in [*out, end, *back]]
    # More time where the user wants to be, the destination first.
    longer = [stays[len(out)], *(s for s in stays[: len(out)] if s[0] in must)]
    for extra in range(days - 1 - len(stays)):
        longer[extra % len(longer)][1] += 1
    nights = [p for p, count in stays for _ in range(count)]
    own = not DRIVER.search(message)
    per_km = PER_USD[currency] * rides * -(-adults // 4)
    legs = []
    for day, (a, b) in enumerate(zip([start, *nights], [*nights, start]), 1):
        if a is not b:
            km = round(road_km(a[2], b[2]), -1)
            legs.append({
                "day": day, "from": a[0], "to": b[0], "km": int(km), "minutes": round(km / speed * 4) * 15,
                "fare": round(km * per_km * (OWN if own else WITH_DRIVER)),
            })
    return {
        "days": days, "wanted": wanted, "detour": detour, "must": [p[0] for p in must if p is not end], "home": home, "end": end[0], "nights": [p[0] for p in nights], "legs": legs, "own": own,
        "rate": per_km * (OWN if own else WITH_DRIVER), "driver_rate": per_km * WITH_DRIVER,
        "cities": list(dict.fromkeys(f"{p[0]},{p[1]}" for p in nights)),
    }, ""


def leave(leg: dict) -> int:
    return (7 if leg["minutes"] > 8 * 60 else 8) * 60


def road_section(road: dict, currency: str) -> str:
    legs = road["legs"]
    rows = "\n".join(
        f"- Day {leg['day']}: {leg['from']} to {leg['to']}, about {leg['km']:,} km, {as_hours(leg['minutes'])}, "
        f"{currency} {leg['fare']:,}"
        for leg in legs
    )
    km, fare = (sum(leg[key] for leg in legs) for key in ("km", "fare"))
    basis = (
        f"This counts fuel and tolls for your own car, about {currency} {road['rate']:.1f} per km. A car with a "
        f"driver costs more, about {currency} {km * road['driver_rate']:,.0f} for these drives."
        if road["own"] else f"This counts a car with a driver, about {currency} {road['rate']:.1f} per km."
    )
    longer = (
        f" You asked for {road['wanted']} days, but the drives need {road['days']}."
        if road["wanted"] and road["wanted"] < road["days"] else ""
    )
    return (
        f"**By car**, as you asked: {road['home']} to {road['end']} and back in {road['days']} days.{longer}\n\n{rows}\n\n"
        f"**All drives between cities:** about {km:,} km, {currency} {fare:,}. {basis}\n\n"
        "Distances, times and costs are estimates, so check a map before you leave."
    )


def road_rule(road: dict) -> str:
    drives = {leg["day"]: leg for leg in road["legs"]}
    rows = []
    for day, city in enumerate([*road["nights"], None], 1):
        leg = drives.get(day)
        if not city:
            rows.append(f"  Day {day}: the drive home. Write no rows except breakfast.")
        elif leg:
            rows.append(
                f"  Day {day}: {leg['from']} → {city}. The first row is at {clock(leave(leg) + leg['minutes'] + 30)} "
                f"or later, in {city}. Sleep in {city}."
            )
        else:
            rows.append(f"  Day {day}: the whole day in or near {city}. Sleep in {city}.")
    return (
        "- This is a road trip by car. Do NOT write the drives between cities, any flight, train or airport, "
        "because the app adds the drives. Follow this plan exactly:\n" + "\n".join(rows)
    )


def road_days(itinerary: str, road: dict) -> str:
    """Write the drives between the cities, and make each day fit around its own."""
    start, *days = [day.split("\n") for day in split_days(itinerary)]
    drives = {leg["day"]: leg for leg in road["legs"]}
    towns = [road["home"], *dict.fromkeys(road["nights"])]
    town = "|".join(map(re.escape, towns))
    journey = re.compile(rf"^\W*(?:arriv\w+|depart\w*|leave|drive|return|travel)\b.*\b(?:{town})\b", re.I)
    for number_, lines in enumerate(days[: road["days"]], 1):
        first, last, rows = day_rows(lines)
        tonight = road["nights"][number_ - 1] if number_ < road["days"] else None
        leg = drives.get(number_)
        rows = [
            row for row in rows
            if not (HIRE.search(row[1]) or GIVE_BACK.search(row[1])  # the car is there already
                    or FLIGHT.search(row[1]) or re.search(r"\bairport\b", row[1], re.I)
                    or moves_city(row[1], towns) or journey.search(row[1]))
            and (tonight or "hotel night" not in row[1].lower())
        ]
        for row in rows:  # by car, not by a hired scooter
            row[1] = re.sub(r"^\W*(?:ride (?:the )?)?(?:scooter|scooty|motorbike)(?= (?:to|back|from)\b)", "Drive", row[1], flags=re.I)
        if leg:
            sets_off = leave(leg)
            arrives = sets_off + leg["minutes"]
            name = f"Drive {leg['from']} → {leg['to']} (about {leg['km']} km, {as_hours(leg['minutes'])})"
            # add_meals puts lunch on the way.
            # Where you woke, whatever town the model put it in. add_meals knows the price.
            meal = [[sets_off - 45, "Breakfast at hotel", "0"]] if number_ > 1 else []
            if leg["minutes"] >= TIRING and tonight:  # only dinner after such a drive
                dinner = next((row for row in rows if MEALS["dinner"].search(row[1])), None)
                at = max(19 * 60, arrives + 45)
                rows = ([[at, "Dinner near the hotel", dinner[2]]] if dinner else []) + [
                    [max(at + 90, 21 * 60), *row[1:]] for row in rows if "hotel night" in row[1].lower()
                ]
            moved, free = [], arrives + 30
            for at, activity, cost in rows if tonight else []:
                if re.search(r"check\W?(?:in|out)\b|\bon the way\b|\b(?:breakfast|brunch)\b", activity, re.I):
                    continue
                if "hotel night" not in activity.lower():
                    at = max(at, free)
                    if MEALS["lunch"].search(activity) and at > 14 * 60 + 30 or at > 20 * 60 + 30:
                        continue
                    free = at + (20 if city_ride(activity) else 60)
                moved.append([at, activity, cost])
            rows = [*meal, [sets_off, name, str(leg["fare"])]]
            if tonight:
                bags = "Leave luggage at hotel" if arrives < 11 * 60 else "Check-in at hotel"
                rows.append([min(arrives, DAY - 60), bags, "0"])
            rows += sorted(moved, key=lambda row: row[0])
        if last:
            days[number_ - 1] = lines = write_rows(lines, first, last, rows)
        heading = HEADING.match(lines[0])
        if heading:
            theme = "".join(re.split(r"\s(?:[–—]|-)\s", heading[2], maxsplit=1)[1:])
            place = f"{leg['from']} → {leg['to']}" if leg else tonight or road["home"]
            if leg and leg["minutes"] >= TIRING:  # its sights were dropped above
                theme = "Long drive"
            theme = "Drive home" if not tonight else theme
            lines[0] = heading[1] + place + (f" – {theme}" if theme else "") + heading[3]
    return "".join("\n".join(lines) for lines in [start, *days[: road["days"]]])


def road_budget(road: dict, itinerary: str, hotels: list, budget: float | None, currency: str) -> str:
    """What the car costs of the total, and whether the budget can be kept at all."""
    car = round(sum(
        read_cost(last_cell(line), "") or 0 for line in itinerary.split("\n") if re.match(r"\|[^|]+\|\W*Drive\b", line)
    ))
    line = f"**Car:** {currency} {car:,} of the total is the car, with local drives."
    rates = [min((h["rate"] for h in hotels if h["city"] == city), default=None) for city in road["nights"]]
    if not budget or None in rates:
        return line
    fixed = round(sum(leg["fare"] for leg in road["legs"]) + sum(rates))
    left = budget - fixed
    if left < 0:
        return (
            f"{line} The drives between cities and the cheapest rooms found already cost {currency} {fixed:,}, so "
            f"{currency} {budget:,.0f} is not enough for this trip. A nearer destination or fewer days would help."
        )
    return (
        f"{line} The drives between cities and the cheapest rooms found cost {currency} {fixed:,}. That leaves "
        f"{currency} {left / road['days']:,.0f} a day for food, tickets and local drives within {currency} {budget:,.0f}."
    )
