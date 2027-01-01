"""The new planner keeps the rules for trips nobody thought of."""

import asyncio
import json
import os
import random
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

os.environ.setdefault("GROQ_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).parent.parent))

from musafir import facts, planner
from musafir.checker import check, check_summary

# City, country, position
CITIES = [("Goa", "IN", 15.49, 73.83), ("Pune", "IN", 18.52, 73.86), ("Jaipur", "IN", 26.91, 75.79),
          ("Tokyo", "JP", 35.68, 139.69), ("Kyoto", "JP", 35.01, 135.77), ("Dubai", "AE", 25.20, 55.27)]


def suggestions(random_, cities, count):
    places = []
    for i in range(count):
        name, country, lat, lon = random_.choice(cities)
        far = 0.5 if random_.random() < 0.1 else 0.08
        places.append({
            "name": f"Sight {'ABCDEFGHIJ'[i % 10]}{i} {name}ville", "city": name,
            "kind": random_.choice(list(planner.KINDS)), "minutes": random_.choice([30, 60, 90, 180, 240]),
            "price_usd": random_.choice([0, 0, 5, 20, 500]),
            "lat": lat + random_.uniform(-far, far), "lon": lon + random_.uniform(-far, far),
        })
    return json.dumps({"places": places})


def trip(seed):
    random_ = random.Random(seed)
    cities = [CITIES[5]] if seed % 7 == 0 else random_.sample(CITIES[:3] if seed % 2 else CITIES[3:5], random_.randint(1, 2))
    days = random_.randint(len(cities) + 1, 9)
    names = [f"{c[0]},{c[1]}" for c in cities]
    adults = random_.choice([1, 2, 5])
    currency = "INR"
    hotels = [{"name": f"{c[0]} Inn", "city": c[0], "rate": 2000, "at": [c[2], c[3]], "breakfast": random_.random() < 0.5, "airports": {}} for c in cities]
    state = {
        "trip_request": "A trip", "user_message": "We want a trip", "home": "Delhi", "cities": names, "days": days,
        "adults": adults, "currency": currency, "domestic": cities[0][1] == "IN", "live_hotels": hotels if seed % 3 else [],
        "live_flight": None, "land": None, "road": None, "landing_shifts": [random_.choice([90, 240]), 150],
        "start_date": "2027-03-01",
    }
    if seed % 3 == 1:  # real flights, at any hour
        start = date(2027, 3, 1)
        state["live_flight"] = {
            "price": 20000, "currency": currency, "adults": adults, "return_from": cities[-1][0],
            "out": {"time": f"{random_.randint(5, 23):02d}:30", "shift": random_.choice([60, 150, 600]), "from": "DEL", "to": "XXX", "date": f"{start:%d %b %Y}"},
            "back": {"time": f"{random_.randint(8, 23):02d}:15", "shift": 150, "from": "XXX", "to": "DEL", "date": f"{start + timedelta(days=days - 1):%d %b %Y}"},
        }
    elif seed % 3 == 2 and seed % 2:
        state["land"] = [{"mode": random_.choice(["train", "bus", "car"]), "minutes": random_.choice([240, 480]), "fare": 900}] * 2
    return random_, state, cities


@pytest.mark.parametrize("seed", range(300))
def test_a_generated_trip_breaks_no_rule(seed):
    random_, state, cities = trip(seed)
    places = planner.read(suggestions(random_, cities, state["days"] * 4), state["cities"])
    plan, positions = planner.build(state, places)
    assert check(state | {"places": positions}, plan) == [], plan


def test_the_same_input_gives_the_same_plan():
    random_, state, cities = trip(4)
    reply = suggestions(random_, cities, 20)
    first, second = (planner.build(state, planner.read(reply, state["cities"])) for _ in range(2))
    assert first == second


def test_unusable_suggestions_are_left_out():
    reply = json.dumps({"places": [
        {"name": "Fort Aguada (old)", "city": "Goa", "lat": 15.49, "lon": 73.77},
        {"name": "The Fort Aguada", "city": "Goa", "lat": 15.49, "lon": 73.77},
        {"name": "Desert Safari", "city": "Goa", "lat": 15.4, "lon": 73.8},
        {"name": "No position", "city": "Goa"}, "nonsense",
    ]})
    assert [p["name"] for p in planner.read(reply, ["Goa,IN"])] == ["Fort Aguada"]
    assert planner.read("Sorry, I cannot.", ["Goa,IN"]) == []


def test_a_place_is_not_visited_on_its_closed_day():
    state = trip(0)[1] | {"days": 4, "start_date": "2027-03-01"}  # a Monday
    places = planner.read(suggestions(random.Random(1), [CITIES[5]], 12), ["Dubai,AE"])
    places[0]["closed"] = [0, 1, 2, 3, 4, 5, 6]
    assert places[0]["name"] not in planner.build(state, places)[0]


@pytest.mark.parametrize("text, expected", [
    ("Tu-Su 09:00-17:00; Mo off", {"opens": 540, "closes": 1020, "closed": [0]}),
    ("09:30-18:00", {"opens": 570, "closes": 1080, "closed": []}),
    ("Mo-Sa 10:00-13:00,14:00-17:00; PH off", {"opens": 600, "closes": 780, "closed": [6]}),
    ("sunrise-sunset", None), ("", None),
])
def test_opening_hours_from_the_map(text, expected):
    assert facts.read_hours(text) == expected


def test_a_confirmed_place_takes_the_maps_position_and_hours(monkeypatch):
    asked = []

    async def look_up(client, name, city, at):
        asked.append(name)
        return {"at": [15.5, 73.8], "hours": {"opens": 600, "closes": 900, "closed": [0]}}

    monkeypatch.setenv("GEOAPIFY_API_KEY", "test")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(facts, "look_up", look_up)
    facts.memory.clear()
    place = {"name": "Fort", "city": "Goa,IN", "at": [15.49, 73.77], "source": "estimate"}
    for _ in range(2):  # the second time from the store
        found = asyncio.run(facts.confirm([place]))[0]
    assert found["at"] == [15.5, 73.8] and found["closes"] == 900 and found["source"] == "map" and asked == ["Fort"]
    facts.memory["place:fort|goa,in"] = ({}, datetime.now(timezone.utc) - timedelta(days=31))
    asyncio.run(facts.confirm([place]))
    assert asked == ["Fort", "Fort"]


def test_a_cheap_trip_has_no_long_outing():
    state = trip(0)[1] | {"cities": ["Goa,IN"], "days": 4, "trip_request": "cheap goa trip", "live_hotels": []}
    near = {"name": "Fort Aguada", "city": "Goa", "lat": 15.49, "lon": 73.77}
    far = {"name": "Cabo de Rama", "city": "Goa", "lat": 14.95, "lon": 73.92}
    places = planner.read(json.dumps({"places": [near, near | {"name": "Candolim Beach"}, far]}), ["Goa,IN"])
    plan = planner.build(state, places)[0]
    assert "Fort Aguada" in plan and "Cabo de Rama" not in plan


def goa(*places, **state):
    base = trip(0)[1] | {"cities": ["Goa,IN"], "days": 3, "live_hotels": [
        {"name": "Goa Inn", "city": "Goa", "rate": 900, "at": [15.54, 73.76], "breakfast": False, "airports": {}}]}
    listed = [{"name": n, "city": "Goa", "lat": lat, "lon": lon, "kind": kind} for n, lat, lon, kind in places]
    return planner.build(base | state, planner.read(json.dumps({"places": listed}), ["Goa,IN"]))[0]


def test_no_dinner_after_a_late_arrival():
    flight = {
        "price": 9000, "currency": "INR", "adults": 1, "return_from": "Goa",
        "out": {"time": "14:10", "shift": 460, "from": "IDR", "to": "GOI", "date": "01 Mar 2027"},
        "back": {"time": "11:20", "shift": 150, "from": "GOI", "to": "IDR", "date": "03 Mar 2027"},
    }
    first = goa(("Fort Aguada", 15.49, 73.77, "sight"), live_flight=flight).split("**Day 2")[0]
    assert "Dinner" not in first and "Hotel night" in first


def test_no_long_wait_and_no_dinner_far_from_the_hotel():
    plan = goa(
        ("Se Cathedral", 15.50, 73.91, "sight"), ("Old Goa Heritage Walk", 15.501, 73.912, "evening"),
    )
    day = plan.split("**Day 2")[1].split("**Day 3")[0]
    assert "restaurant nearby" not in day.split("Visit Se Cathedral")[1].split("Lunch")[0]
    assert "Heritage Walk" not in day and "Dinner near the hotel" in day


def test_the_old_dubai_museum_has_its_new_name():
    places = planner.read(json.dumps({"places": [{"name": "Dubai Museum", "city": "Dubai", "lat": 25.26, "lon": 55.3}]}), ["Dubai,AE"])
    assert places[0]["name"] == "Al Fahidi Fort Museum"


@pytest.mark.parametrize("city, expected", [("Dubai,AE", True), ("Goa,IN", False)])
def test_a_desert_city_gets_a_desert_safari(city, expected):
    state = trip(0)[1] | {"cities": [city], "days": 5, "live_hotels": [], "trip_request": "5 days"}
    plan, positions = planner.build(state, planner.read(suggestions(random.Random(2), [CITIES[5 if expected else 0]], 20), [city]))
    assert (plan.count("Desert safari with hotel pickup") == 1) == expected
    assert check(state | {"places": positions}, plan) == []


def test_the_fact_store_is_asked_in_one_go(monkeypatch):
    calls = []

    async def database(work):
        calls.append(work)

    async def look_up(client, name, city, at):
        return {"at": at, "hours": None}

    monkeypatch.setenv("GEOAPIFY_API_KEY", "test")
    monkeypatch.setattr(facts, "database", database)
    monkeypatch.setattr(facts, "look_up", look_up)
    facts.memory.clear()
    asyncio.run(facts.confirm([{"name": f"Place {i}", "city": "Goa,IN", "at": [15, 74]} for i in range(30)]))
    assert len(calls) == 2  # one read and one write, not one for each place


def test_a_free_looking_train_still_has_a_price():
    state = trip(3)[1] | {"cities": ["Goa,IN", "Pune,IN"], "days": 4, "live_hotels": [], "live_flight": None, "land": None}
    assert "Not priced" not in planner.build(state, [])[0]


def test_the_fountain_show_is_watched_in_the_evening():
    listed = [{"name": "The Dubai Fountain", "city": "Dubai", "lat": 25.195, "lon": 55.275},
              {"name": "Dubai Mall", "city": "Dubai", "lat": 25.198, "lon": 55.279, "kind": "market", "minutes": 240}]
    state = trip(0)[1] | {"cities": ["Dubai,AE"], "days": 2, "live_hotels": []}
    places = planner.read(json.dumps({"places": listed}), ["Dubai,AE"])
    assert places[0]["opens"] == 18 * 60 or places[0]["name"] == "Dubai Fountain"
    for line in planner.build(state, places)[0].split("\n"):
        assert "Visit Dubai Fountain" not in line or line[2:4] >= "18"


def test_a_town_is_not_a_sight():
    listed = [{"name": n, "city": "Goa", "lat": 15.49, "lon": 73.82} for n in ("Panjim", "Goa", "Old Goa", "Fort Aguada")]
    assert [p["name"] for p in planner.read(json.dumps({"places": listed}), ["Goa,IN"])] == ["Fort Aguada"]


def test_few_places_are_shared_out_and_an_early_end_is_free_time():
    places = [(f"Sight {c}", 15.50 + i / 200, 73.80, "sight") for i, c in enumerate("ABCDEF")]
    plan = goa(*places, days=5)
    days = re.split(r"\*\*Day \d+ –", plan)[2:5]
    assert [day.count("Visit Sight") for day in days] == [2, 2, 2]
    assert all("Free time near the hotel" in day for day in days)


def test_places_are_asked_for_where_there_is_time_to_see_them():
    road = {"nights": ["Pune", "Goa", "Goa", "Goa", "Pune"], "legs": [{"day": 1}, {"day": 2}, {"day": 5}, {"day": 6}]}
    text = planner.prompt("road trip", 6, ["Pune,IN", "Goa,IN"], "", road)
    assert "Cities: Goa\n" in text and "8 places" in text


def japan() -> str:
    def place(n, c, la, lo):
        return {"name": n, "city": c, "lat": la, "lon": lo}

    cities = ["Tokyo,JP", "Kyoto,JP", "Nara,JP", "Osaka,JP"]
    listed = [
        place("Senso-ji", "Tokyo", 35.71, 139.80), place("Meiji Shrine", "Tokyo", 35.68, 139.70),
        place("Skytree", "Tokyo", 35.71, 139.81), place("Ueno Park", "Tokyo", 35.72, 139.77),
        place("Kiyomizu-dera", "Kyoto", 34.99, 135.79), place("Fushimi Inari", "Kyoto", 34.97, 135.77),
        place("Kinkaku-ji", "Kyoto", 35.04, 135.73), place("Todai-ji", "Nara", 34.69, 135.84),
        place("Osaka Castle", "Osaka", 34.69, 135.53), place("Dotonbori", "Osaka", 34.67, 135.50),
    ]
    state = {
        "cities": cities, "days": 7, "adults": 1, "home": "Delhi", "currency": "INR",
        "trip_request": "7 days in Japan", "landing_shifts": [855], "live_hotels": [],
        "live_flight": {"price": 75000, "out": {"date": "29 Jan 2027", "time": "16:05", "shift": 855, "to": "NRT"},
                        "back": {"time": "10:30", "from": "KIX"}},
    }
    plan = planner.build(state, planner.read(json.dumps({"places": listed}), cities))[0]
    assert check(state, plan) == []
    return plan


def test_an_early_arrival_leaves_bags_instead_of_checking_in():
    day = re.split(r"\*\*Day \d+ –", japan())[2]
    assert "Leave your bags at the hotel" in day and "Check-in at hotel" not in day


def test_a_one_night_town_next_door_is_a_day_trip():
    plan = japan()
    assert "→ Nara" not in plan and "Visit Todai-ji" in plan
    assert plan.count("– Tokyo – Sights") == 2  # the night in the air is not a night in Tokyo


def test_fast_trains_are_timed_and_priced_as_fast_trains():
    row = next(line for line in japan().split("\n") if "Train Tokyo → Kyoto" in line)
    arrives = row.split("arrives about ")[1][:5]
    assert arrives <= "13:00" and int(row.split("|")[3]) > 5000


def test_the_summary_is_not_given_the_weather_of_other_dates():
    from musafir.agent import summary_prompt

    weather = "Current: 30°C warm\n\n*This is the forecast for the coming days. Your trip starts on 29 Jan 2027, so check again a few days before.*"
    text = summary_prompt("Japan", "", weather)
    assert "30°C" not in text and "29 Jan 2027" in text


def test_a_known_airport_ride_is_not_taken_from_the_hotel_listing():
    hotel = {"city": "Tokyo,JP", "name": "Inn", "rate": 1800, "airports": {"Haneda": {"taxi": 230, "public": 235}}}
    state = trip(0)[1] | {"cities": ["Tokyo,JP"], "live_hotels": [hotel]}
    assert planner.airport(planner.Trip(state), "Tokyo,JP", "NRT")[1] == 90
    assert planner.airport(planner.Trip(state), "Tokyo,JP", "XXX")[1] == 235


def test_the_hours_and_closed_days_the_ai_states_are_kept():
    listed = [{"name": "City Gallery", "city": "Goa", "lat": 15.5, "lon": 73.8,
               "opens": "10:00", "closes": "16:00", "closed": ["Monday", "Tue"]},
              {"name": "Old Fort", "city": "Goa", "lat": 15.5, "lon": 73.9, "opens": "late", "closed": "never"}]
    gallery, fort = planner.read(json.dumps({"places": listed}), ["Goa,IN"])
    assert (gallery["opens"], gallery["closes"], gallery["closed"]) == (600, 960, [0, 1])
    assert (fort["opens"], fort["closes"], fort["closed"]) == (*planner.KINDS["sight"], [])


@pytest.mark.parametrize("name, fields", [
    ("Tsukiji Outer Market", {"closes": 14 * 60, "closed": [6]}),
    ("Kyoto Railway Museum", {"closed": [2]}),
    ("teamLab Planets", {"usd": 25}),
    ("Meiji Jingu Shrine", {"closes": 17 * 60 + 20}),
    ("Shinjuku Gyoen National Garden", {"closes": 16 * 60 + 30, "closed": [0]}),
])
def test_known_hours_are_applied(name, fields):
    listed = [{"name": name, "city": "Tokyo", "lat": 35.68, "lon": 139.7}]
    state = trip(0)[1] | {"cities": ["Tokyo,JP"], "days": 3, "live_hotels": []}
    places = planner.read(json.dumps({"places": listed}), ["Tokyo,JP"])
    planner.build(state, places)
    assert {key: places[0][key] for key in fields} == fields


def tokyo(names: list, date_: str = "29 Jan 2027") -> str:
    listed = [{"name": n, "city": "Tokyo", "kind": k, "lat": 35.68 + i / 500, "lon": 139.76, "minutes": 120, "opens": "05:00", "closes": "23:00"} for i, (n, k) in enumerate(names)]
    state = {
        "cities": ["Tokyo,JP"], "days": 7, "adults": 1, "home": "Delhi", "currency": "INR",
        "trip_request": "7 days in Tokyo", "landing_shifts": [865], "live_hotels": [],
        "live_flight": {"price": 76000, "out": {"date": date_, "time": "22:45", "shift": 865, "to": "NRT"},
                        "back": {"time": "14:25", "from": "NRT"}},
    }
    return planner.build(state, planner.read(json.dumps({"places": listed}), ["Tokyo,JP"]))[0]


def test_a_museum_shut_for_refurbishment_is_left_out_until_it_reopens():
    miraikan = [("National Museum of Emerging Science and Innovation", "museum")]
    assert "Emerging Science" not in tokyo(miraikan)
    assert "Emerging Science" in tokyo(miraikan, "10 May 2027")


def test_no_lunch_in_the_late_afternoon_after_landing():
    day = re.split(r"\*\*Day \d+ –", tokyo([("Ameyoko", "market")]))[2]
    assert "Lunch" not in day


def test_a_park_is_not_visited_after_dark_in_winter():
    parks = [(f"Park {c}", "park") for c in "ABCDEFGHIJKLMNOPQR"]
    for line in tokyo(parks).split("\n"):
        assert "Explore" not in line or line[2:7] <= "15:00"  # two hours, out by 17:00


def test_an_information_centre_is_not_a_sight():
    listed = [{"name": "Asakusa Culture and Tourist Information Center", "city": "Tokyo", "lat": 35.7, "lon": 139.8}]
    assert planner.read(json.dumps({"places": listed}), ["Tokyo,JP"]) == []


def test_the_national_museum_is_not_visited_on_a_monday():
    plan = tokyo([("Tokyo National Museum", "museum")], "31 Jan 2027")  # day 2 is Monday 1 February
    day = next(d for d in re.split(r"\*\*Day ", plan) if d.startswith("2 "))
    assert "Visit Tokyo National Museum" not in day and "Visit Tokyo National Museum" in plan


def test_a_ride_across_town_allows_for_changes():
    state = trip(0)[1] | {"cities": ["Kyoto,JP"], "live_hotels": [], "road": None, "user_message": "", "trip_request": ""}
    row, minutes, _ = planner.ride(planner.Trip(state), [34.967, 135.773], [35.039, 135.729], "to Kinkaku-ji")
    assert row.startswith("Public transport") and minutes >= 45


SUMMARY = """**Trip Summary**
A week in Japan among historic temples.

**Final Recommendations**
- Carry cash.
- Arrive at the airport 2 hours early to clear security."""
PLAN = "**Day 1 – Tokyo – Arrival**\n**Day 2 – Tokyo → Kyoto – Sights**\n| 09:00 | Visit Kinkaku-ji | Free |\n"


def test_a_temple_known_by_its_name_keeps_the_sentence_about_temples():
    from musafir.checker import check_summary

    assert "historic temples" in check_summary(SUMMARY, PLAN, "temple")


def test_a_summary_with_nothing_left_names_the_cities():
    from musafir.checker import check_summary

    text = check_summary(SUMMARY, PLAN)
    assert "A trip to Tokyo and Kyoto." in text and "Your days" not in text


def test_no_tip_says_when_to_be_at_the_airport():
    from musafir.checker import check_summary

    text = check_summary(SUMMARY, PLAN, "temple")
    assert "airport" not in text and "Carry cash." in text


@pytest.mark.parametrize("message, expected", [
    ("swap Tokyo Skytree for teamLab Planets", True), ("please remove the museum", True), ("add Nijo Castle", True),
    ("add two days", False), ("make it cheaper", False), ("add a better hotel", False), ("go by train instead", False),
    ("plan a 3 day trip to Goa", False),
])
def test_which_follow_ups_only_change_places(message, expected):
    assert planner.is_edit(message) is expected


def test_a_swap_keeps_every_other_place_where_it_was():
    cities = ["Tokyo,JP", "Kyoto,JP"]
    listed = [{"name": n, "city": c, "lat": 35.6, "lon": 139.7} for n, c in (("Senso-ji", "Tokyo"), ("Tokyo Skytree", "Tokyo"), ("Nijo Castle", "Kyoto"))]
    places = planner.read(json.dumps({"places": listed}), cities)
    reply = json.dumps({"remove": ["Skytree"], "add": [{"name": "teamLab Planets", "city": "Tokyo", "lat": 35.65, "lon": 139.79}]})
    assert [p["name"] for p in planner.edit(places, reply, cities)] == ["Senso-ji", "teamLab Planets", "Nijo Castle"]
    assert [p["name"] for p in planner.edit(places, '{"remove": ["Nijo Castle"]}', cities)] == ["Senso-ji", "Tokyo Skytree"]
    assert planner.edit(places, "sorry", cities) is None
    assert planner.edit(places, '{"remove": ["Eiffel Tower"], "add": []}', cities) is None
    swapped = planner.edit(places, reply, cities)
    assert planner.edit(swapped, '{"remove": ["Eiffel Tower"], "add": []}', cities) is None


def test_two_places_the_ai_puts_far_apart_are_not_a_short_walk():
    state = trip(0)[1] | {"cities": ["Kyoto,JP"], "live_hotels": [], "road": None, "user_message": "", "trip_request": ""}
    at = [34.998, 135.779]  # the map found a namesake next door
    assert planner.ride(planner.Trip(state), at, at, "to Kiyomizu-dera", 4.0)[0].startswith("Public transport")
    assert planner.ride(planner.Trip(state), at, at, "to Kiyomizu-dera", 0.3)[0].startswith("Walk")


def test_the_flight_home_names_its_airport():
    assert "| Flight: Tokyo to Delhi, from NRT |" in tokyo([("Ueno Park", "park")])


# ---------- The fixes of the Japan runs, for every country ----------


def tour(cities: list, spots: list, rides: list = (), **more) -> tuple[dict, str]:
    """A week through these cities, with a sight or two in each."""
    listed = [{"name": f"Sight {'ABCDEFGH'[i]}ville", "city": c.split(",")[0], "lat": at[0], "lon": at[1]} for i, (c, at) in enumerate(zip(cities, spots))]
    reply = json.dumps({"places": listed, "rides": list(rides)})
    state = {
        "cities": cities, "days": 8, "adults": 2, "home": "Delhi", "currency": "INR", "trip_request": "8 days for two",
        "landing_shifts": [300], "live_hotels": [], "start_date": "2027-03-01", "rides": planner.read_rides(reply),
    } | more
    plan, places = planner.build(state, planner.read(reply, cities))
    assert check(state | {"places": places}, plan) == [], plan
    return state, plan


GREECE = ["Athens,GR", "Santorini,GR"], [[37.97, 23.73], [36.42, 25.43]]


def way(a, b, by, minutes, usd):
    return {"from": a, "to": b, "by": by, "minutes": minutes, "usd": usd}


def test_an_island_is_reached_by_ferry_or_by_air_and_never_by_train():
    ferry = tour(*GREECE, [way("Athens", "Santorini", "ferry", 300, 60)])[1]
    assert "| Ferry Athens → Santorini, arrives about 15:00 | 10560 |" in ferry and "Lunch on the way" in ferry
    assert "Flight: Athens to Santorini" in tour(*GREECE, [way("Athens", "Santorini", "flight", 50, 80)])[1]
    assert "Train" not in tour(*GREECE)[1]  # the AI did not say


def test_an_ordinary_train_takes_the_time_the_ai_gives():
    plan = tour(["London,GB", "Edinburgh,GB"], [[51.51, -0.13], [55.95, -3.19]], [way("London", "Edinburgh", "train", 270, 90)])[1]
    assert "Train London → Edinburgh, arrives about 14:10" in plan


@pytest.mark.parametrize("ride", [
    way("Athens", "Santorini", "train", 5, 60), way("Athens", "Santorini", "flight", 5000, 60), way("Athens", "Santorini", "teleport", 90, 60),
    way("Athens", "Paris", "ferry", 300, 60), "nonsense", {"by": ["train"]},
])
def test_an_impossible_ride_is_not_believed(ride):
    assert tour(*GREECE, [ride])[1] == tour(*GREECE)[1]


def test_a_one_night_island_next_door_is_not_a_day_trip():
    cities, spots = ["Phuket,TH", "Phi Phi,TH", "Krabi,TH"], [[7.89, 98.30], [7.74, 98.55], [8.03, 98.82]]
    rides = [way("Phuket", "Phi Phi", "ferry", 120, 20), way("Phi Phi", "Krabi", "ferry", 90, 15)]
    assert "→ Phi Phi" in tour(cities, spots, rides, days=5)[1]
    assert "day trip to Phi Phi" in tour(cities, spots, days=5)[1]


def test_a_flight_between_countries_lands_by_the_local_clock():
    cities, spots = ["Bangkok,TH", "Tokyo,JP"], [[13.75, 100.5], [35.68, 139.76]]
    plan = tour(cities, spots, [way("Bangkok", "Tokyo", "flight", 350, 250)], arrivals=cities, changes=[90, 210])[1]
    assert "| 13:00 | Flight: Bangkok to Tokyo, lands at 20:50 local time |" in plan


def test_the_ai_is_told_the_dates_and_asked_for_the_rides():
    text = planner.prompt("trip", 8, GREECE[0], "", None, date(2027, 3, 1))
    assert "01 Mar 2027 to 08 Mar 2027" in text and "Athens to Santorini" in text
    assert '"rides"' not in planner.prompt("trip", 3, ["Goa,IN"], "")


@pytest.mark.parametrize("latitude, day, earliest, latest", [
    (35.7, date(2027, 1, 29), 1000, 1030), (51.5, date(2026, 12, 20), 900, 955), (51.5, date(2027, 6, 20), 1140, 1282),
    (-33.9, date(2027, 6, 20), 960, 1015), (-33.9, date(2027, 1, 5), 1110, 1210), (69.6, date(2026, 12, 20), 720, 720),
])
def test_sunset_anywhere(latitude, day, earliest, latest):
    assert earliest <= planner.sunset(latitude, day) <= latest


def test_a_closing_day_that_only_one_source_knows_is_kept(monkeypatch):
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    listed = [{"name": "Louvre Museum", "city": "Paris", "lat": 48.86, "lon": 2.34, "opens": "09:00", "closes": "18:00", "closed": ["Tuesday"]}]
    place = planner.read(json.dumps({"places": listed}), ["Paris,FR"])[0]
    facts.memory.clear()
    fact = {"at": [48.86, 2.34], "hours": {"opens": 570, "closes": 1200, "closed": []}}
    facts.memory["place:louvre museum|paris,fr"] = (fact, datetime.now(timezone.utc))
    found = asyncio.run(facts.confirm([place]))[0]
    facts.memory.clear()
    assert (found["opens"], found["closes"], found["closed"]) == (570, 1080, [1])
    assert fact["hours"]["closed"] == []  # the stored fact stays as the map gave it


def test_the_airport_ride_is_the_one_of_the_flights_airport():
    listed = {"Orly Airport": {"taxi": 30, "public": 40}, "Beauvais Airport": {"taxi": 80, "public": 95}, "Far Airport": {"taxi": 40, "public": 0}}
    state = trip(0)[1] | {"cities": ["Paris,FR"], "live_hotels": [{"city": "Paris,FR", "name": "Inn", "rate": 1, "airports": listed}], "airport_ride": 85}
    ride = lambda full: planner.airport(planner.Trip(state), "Paris,FR", "BVA", full)[:2]
    assert ride("Beauvais Airport") == ("Public transport", 95)
    assert ride("Not Listed Airport") == ("Public transport", 85)  # as the AI says, not Orly's
    assert ride("Far Airport") == ("Taxi", 40)


def test_a_place_asked_for_is_visited_even_if_it_was_already_suggested():
    cities = ["Tokyo,JP"]
    listed = [{"name": f"Park {c}", "city": "Tokyo", "kind": "park", "lat": 35.68, "lon": 139.76, "minutes": 240} for c in "ABCDEFGHIJKL"]
    listed.append({"name": "Sky Building", "city": "Tokyo", "lat": 35.68, "lon": 139.76})
    places = planner.read(json.dumps({"places": listed}), cities)
    state = trip(0)[1] | {"cities": cities, "days": 3, "live_hotels": [], "live_flight": None, "land": None}
    reply = json.dumps({"remove": ["Park B"], "add": [{"name": "Sky Building", "city": "Tokyo", "lat": 35.68, "lon": 139.76}]})
    plan = planner.build(state, planner.edit(places, reply, cities))[0]
    assert "Sky Building" in plan and "Park B" not in plan


def test_the_plan_says_when_an_asked_place_does_not_fit():
    old = {"name": "Sky Building", "asked": True}
    state = {"kept_places": [{"name": "Sky Building"}], "candidates": [old], "not_changed": False}

    class State(dict):
        def to_dict(self):
            return dict(self)

    from types import SimpleNamespace
    from unittest.mock import patch

    from musafir import agent

    ctx = SimpleNamespace(state=State(state))
    with patch.object(agent, "NEW_PLANNER", True), patch.object(agent.planner, "build", lambda *_: ("**Day 1**", {})):
        assert "Sky Building did not fit" in asyncio.run(agent.corrected(ctx, False))


def test_the_edit_prompt_names_no_real_place():
    assert "teamLab" not in planner.edit_prompt("swap A for B", [], ["Tokyo,JP"])


def test_a_swap_that_brings_in_another_place_is_not_made():
    cities = ["Tokyo,JP", "Osaka,JP"]
    listed = [{"name": "Osaka Castle", "city": "Osaka", "lat": 34.68, "lon": 135.52}]
    places = planner.read(json.dumps({"places": listed}), cities)
    wrong = json.dumps({"remove": ["Osaka Castle"], "add": [{"name": "teamLab Planets", "city": "Tokyo", "lat": 35.65, "lon": 139.79}]})
    assert planner.edit(places, wrong, cities, "swap Osaka Castle for Umeda Sky Building") is None
    assert planner.edit(places, wrong, cities, "swap Osaka Castle for a digital art museum")
    assert planner.edit(places, wrong, cities, "swap Osaka Castle with teamlab")


def test_the_bullet_train_is_not_priced_below_its_fare():
    state = {"cities": ["Tokyo,JP", "Kyoto,JP"], "adults": 2, "rides": planner.read_rides(
        json.dumps({"rides": [{"from": "Tokyo", "to": "Kyoto", "by": "train", "minutes": 150, "usd": 40}]}))}
    assert planner.Trip(state).between("Tokyo,JP", "Kyoto,JP", 450) == ("train", 150, 180)


def test_a_swap_for_a_place_already_listed_works_when_the_ai_only_removes():
    cities = ["Osaka,JP"]
    listed = [{"name": n, "city": "Osaka", "lat": 34.7, "lon": 135.5} for n in ("Osaka Castle", "Umeda Sky Building – Observatory")]
    places = planner.read(json.dumps({"places": listed}), cities)
    changed = planner.edit(places, '{"remove": ["Osaka Castle"]}', cities, "swap Osaka Castle for Umeda Sky Building")
    assert [(p["name"], p.get("asked")) for p in changed] == [("Umeda Sky Building – Observatory", True)]


@pytest.mark.parametrize("change, city, new", [
    ("swap Osaka Castle for Umeda Sky Building", "Osaka", False),
    ("add Kyoto Tower", "Kyoto", False),
    ("add Nara", "Nara", True),
    ("add Nara and Todai-ji", "Nara", True),
    ("swap Nijo Castle for Nara.", "Nara", True),
    ("add Todai-ji in Nara too", "Nara", True),
])
def test_a_city_inside_a_place_name_is_not_a_new_city_to_go_to(change, city, new):
    assert planner.goes_to(change, city) is new


def test_the_summary_does_not_narrate_a_swap():
    summary = "Three days in Tokyo. A visit to the Sky Building replaces the old stop."
    assert check_summary(summary, "**Day 1 – Tokyo**") == "Three days in Tokyo."


def test_a_swap_leaves_the_other_sights_on_their_days():
    cities = ["Tokyo,JP"]
    listed = [{"name": f"Park {c}", "city": "Tokyo", "kind": "park", "lat": 35.68 + i / 300, "lon": 139.76, "minutes": 120} for i, c in enumerate("ABCDEFGHIJKL")]
    places = planner.read(json.dumps({"places": listed}), cities)
    state = trip(0)[1] | {"cities": cities, "days": 3, "live_hotels": [], "live_flight": None, "land": None}
    visits = lambda plan: [re.findall(r"Explore (Park \w|Sky Building)", day) for day in re.split(r"\*\*Day \d+ ", plan)[1:]]
    before = planner.build(state, [dict(p) for p in places])[0]
    old = next(day for day in visits(before) if day)[0]
    reply = json.dumps({"remove": [old], "add": [{"name": "Sky Building", "city": "Tokyo", "kind": "park", "lat": 35.68, "lon": 139.76, "minutes": 120}]})
    changed = planner.edit(planner.pin(places, before), reply, cities, f"swap {old} for Sky Building")
    after = visits(planner.build(state, changed)[0])
    assert [sorted(day) for day in after] == [sorted("Sky Building" if n == old else n for n in day) for day in visits(before)]


@pytest.mark.parametrize("name, fields", [
    ("Archaeological Museum of Thera", {"closes": 15 * 60 + 30}),
    ("Acropolis of Athens", {"usd": 33}),
])
def test_greek_hours_and_prices_are_applied(name, fields):
    places = planner.read(json.dumps({"places": [{"name": name, "city": "Athens", "lat": 37.97, "lon": 23.72}]}), ["Athens,GR"])
    planner.build(trip(0)[1] | {"cities": ["Athens,GR"], "days": 3, "live_hotels": []}, places)
    assert {key: places[0][key] for key in fields} == fields


def test_a_water_park_is_left_out_in_winter_and_a_sunset_is_seen_in_the_evening():
    listed = [{"name": "Santorini Water Park", "city": "Santorini", "kind": "activity", "lat": 36.4, "lon": 25.47},
              {"name": "Oia Sunset Viewpoint", "city": "Santorini", "lat": 36.46, "lon": 25.37, "opens": "00:00", "closes": "23:59"}]
    state = trip(0)[1] | {"cities": ["Santorini,GR"], "days": 3, "live_hotels": [], "live_flight": None, "land": None, "start_date": "2027-02-01"}
    plan = planner.build(state, planner.read(json.dumps({"places": listed}), ["Santorini,GR"]))[0]
    assert "Water Park" not in plan
    assert next(line for line in plan.split("\n") if "Visit Oia" in line)[2:7] >= "16:00"


def test_the_summary_does_not_count_full_days():
    summary = "A trip to Tokyo. Enjoy two full days of sights."
    assert check_summary(summary, "**Day 1 – Tokyo**") == "A trip to Tokyo."


def test_the_nights_are_near_the_sights_not_at_a_far_airport():
    listed = [{"name": n, "city": "Dubai", "lat": la, "lon": lo} for n, la, lo in
              (("Burj Khalifa", 25.197, 55.274), ("Dubai Frame", 25.235, 55.3), ("Al Fahidi Fort Museum", 25.263, 55.297))]
    far = {"name": "Al Maktoum Airport Inn", "city": "Dubai", "rate": 6000, "at": [24.93, 55.16], "airports": {}}
    near = {"name": "Creek Hotel", "city": "Dubai", "rate": 6200, "at": [25.26, 55.29], "airports": {}}
    state = trip(0)[1] | {"cities": ["Dubai,AE"], "days": 3, "live_hotels": [far, near], "live_flight": None, "land": None}
    plan = planner.build(state, planner.read(json.dumps({"places": listed}), ["Dubai,AE"]))[0]
    assert "Creek Hotel" in plan and "Al Maktoum" not in plan


# ---------- Later fixes, for other places than the one they came from ----------


def test_the_airport_taxi_costs_what_it_does_in_that_country():
    hotels = [{"city": c, "name": "Inn", "rate": 1, "airports": {f"{c} Airport": {"taxi": t, "public": 0}}} for c, t in (("Bangkok", 45), ("Chiang Mai", 13))]
    state = trip(0)[1] | {"cities": ["Bangkok,TH", "Chiang Mai,TH"], "live_hotels": hotels, "airports": {"bangkok": "BKK,DMK"}, "adults": 1}
    ride = lambda city, code: planner.airport(planner.Trip(state), city, code)
    assert ride("Bangkok,TH", "BKK")[2] == ride("Bangkok,TH", "")[2] == str(13 * 88)  # not cut twice for a cheap country
    assert ride("Chiang Mai,TH", "CNX") == ("Taxi", 13, "236")


def test_a_flight_between_two_stops_leaves_time_for_lunch():
    cities, spots = ["Bangkok,TH", "Phuket,TH"], [[13.75, 100.5], [7.89, 98.3]]
    plan = tour(cities, spots, [way("Bangkok", "Phuket", "flight", 80, 60)])[1]
    day = next(d for d in plan.split("**Day ") if "Bangkok → Phuket" in d)
    assert day.index("to the airport") < day.index("Lunch at the airport") < day.index("Flight: Bangkok")


@pytest.mark.parametrize("city, at, day, earliest, latest", [
    ("Phuket,TH", [7.8, 98.3], date(2027, 1, 30), 1080, 1115), ("Paris,FR", [48.86, 2.35], date(2027, 6, 20), 1290, 1320),
    ("Tokyo,JP", [35.68, 139.76], date(2027, 1, 29), 1000, 1030), ("Goa,IN", [15.5, 73.8], date(2027, 1, 5), 1065, 1100),
])
def test_sunset_by_the_clock_of_the_place(city, at, day, earliest, latest):
    assert earliest <= planner.sunset(at[0], day, planner.noon(city, at[1], day)) <= latest


@pytest.mark.parametrize("month, inside", [("01", True), ("07", False)])
def test_a_water_park_in_the_south_is_shut_in_its_own_winter(month, inside):
    listed = [{"name": "Adventure Water Park", "city": "Sydney", "kind": "activity", "lat": -33.8, "lon": 151.0}]
    state = trip(0)[1] | {"cities": ["Sydney,AU"], "days": 3, "live_hotels": [], "start_date": f"2027-{month}-10"}
    assert ("Water Park" in planner.build(state, planner.read(json.dumps({"places": listed}), ["Sydney,AU"]))[0]) == inside


@pytest.mark.parametrize("start, closes", [("2027-01-10", 980), ("2027-06-10", 1110)])
def test_known_closing_times_follow_the_month(start, closes):
    places = planner.read(json.dumps({"places": [{"name": "Meiji Jingu", "city": "Tokyo", "lat": 35.68, "lon": 139.7}]}), ["Tokyo,JP"])
    planner.build(trip(0)[1] | {"cities": ["Tokyo,JP"], "days": 3, "live_hotels": [], "live_flight": None, "start_date": start}, places)
    assert places[0]["closes"] == closes


def test_a_swap_does_not_put_a_new_place_in_tokyo():
    text = planner.edit_prompt("swap A for B", [{"name": "A", "city": "Phuket,TH"}], ["Phuket,TH"])
    assert "139." not in text and "35.6" not in text


def test_two_cities_swap_in_any_country_and_the_new_way_is_known():
    cities = ["Bangkok,TH", "Phuket,TH", "Chiang Mai,TH", "Krabi,TH"]
    assert planner.reorder("swap the order of Phuket and Chiang Mai", cities) == [cities[0], cities[2], cities[1], cities[3]]
    assert "Bangkok to Krabi" in planner.prompt("trip", 9, cities, "")


def test_the_tips_teach_no_language():
    from musafir.agent import summary_prompt

    assert "phrases of a language" in summary_prompt("Thailand", "", "")


def test_a_long_flight_between_two_stops_spends_the_night_in_the_air():
    cities, spots = ["Paris,FR", "Singapore,SG"], [[48.86, 2.35], [1.3, 103.85]]
    plan = tour(cities, spots, [way("Paris", "Singapore", "flight", 780, 500)], days=9, arrivals=cities, changes=[-270, 150])[1]
    assert "Flight: Paris to Singapore, lands at 09:00 next day local time" in plan
    day = next(d for d in plan.split("**Day ") if "Paris → Singapore" in d)
    assert "Hotel night" not in day and "Dinner" not in day


THAI = {"cities": ["Bangkok,TH", "Ayutthaya,TH", "Chiang Mai,TH"], "airports": {"bangkok": "BKK,DMK", "ayutthaya": "BKK", "chiang mai": "CNX"}}


def test_nobody_flies_between_towns_of_one_airport():
    fly = lambda a, b: {"ends": [a, b], "by": "flight", "minutes": 60, "usd": 60}
    way = planner.Trip(THAI | {"rides": [fly("bangkok", "ayutthaya"), fly("ayutthaya", "chiang mai")]})
    assert way.between("Bangkok,TH", "Ayutthaya,TH", 90)[0] != "flight"
    assert way.between("Ayutthaya,TH", "Chiang Mai,TH", 640)[0] == "flight"


def test_a_flight_from_a_town_without_an_airport_names_the_airport_and_the_long_ride():
    rides = [{"ends": ["ayutthaya", "chiang mai"], "by": "flight", "minutes": 75, "usd": 60}]
    hotel = {"city": "Ayutthaya,TH", "name": "Inn", "rate": 900, "airports": {"Suvarnabhumi": {"taxi": 89}}}
    state = THAI | {"rides": rides, "days": 7, "home": "Delhi", "currency": "INR", "live_hotels": [hotel], "landing_shifts": [330, 200]}
    places = planner.read(json.dumps({"places": [
        {"name": n, "city": c, "lat": lat, "lon": lon} for n, c, lat, lon in
        [("Grand Palace", "Bangkok", 13.75, 100.49), ("Wat Mahathat", "Ayutthaya", 14.357, 100.567), ("Wat Chedi Luang", "Chiang Mai", 18.787, 98.987)]
    ]}), THAI["cities"])
    text = planner.build(state, places)[0]
    assert "Flight: Ayutthaya to Chiang Mai, from BKK to CNX, lands at" in text
    trip_ = planner.Trip(state)
    assert planner.airport(trip_, "Ayutthaya,TH", "")[1] == 89 and planner.airport(trip_, "Bangkok,TH", "")[1] == 45


def test_a_place_inside_another_is_one_visit():
    def names(*items):
        return [p["name"] for p in planner.read(json.dumps({"places": [
            {"name": n, "city": "X", "lat": 1, "lon": 1, "inside": inside} for n, inside in items
        ]}), ["X,YY"])]

    assert names(("Grand Palace", ""), ("Wat Phra Kaew", "")) == ["Grand Palace"]
    assert names(("Wat Phra Kaew", "Grand Palace")) == ["Wat Phra Kaew"]  # the only one listed
    assert names(("Topkapi Palace", ""), ("Harem", "Topkapi Palace"), ("Hagia Sophia", "")) == ["Topkapi Palace", "Hagia Sophia"]
    assert names(("Fort", "Fort"), ("Gate", None)) == ["Fort", "Gate"]


def test_the_summary_still_names_the_first_city():
    plan_ = "### Day 1 – Bangkok – Arrival\n\n### Day 2 – Bangkok → Chiang Mai – Sights\n"
    text = "**Trip Summary**\nStart with the museums of Bangkok. The journey goes on to Chiang Mai.\n\n**Final Recommendations**\n- Pack light."
    said = check_summary(text, plan_)
    assert "A trip to Bangkok and Chiang Mai. The journey goes on to Chiang Mai." in said and said.endswith("- Pack light.")


def test_sights_too_long_together_do_not_leave_the_day_empty():
    spot = lambda name, minutes, km: {"name": name, "city": "Lisbon,PT", "lat": 38.71 + km / 111, "lon": -9.14, "minutes": minutes}
    places = planner.read(json.dumps({"places": [
        spot("Long Walk", 240, 0), spot("Big Zoo", 240, 0.3), spot("Big Park", 240, 0.6), spot("Great Hall", 240, 0.9),
        spot("Small Museum", 60, 3),
    ]}), ["Lisbon,PT"])
    state = trip(0)[1] | {"cities": ["Lisbon,PT"], "days": 2, "live_flight": None, "land": None, "live_hotels": []}
    day = planner.Day(1, "x", 1)
    done = planner.fill(planner.Trip(state), day, places, 9 * 60, [38.71, -9.14], 16 * 60, 4)[0]
    assert len(done) == 2 and "Small Museum" in [p["name"] for p in done]


def test_a_tip_does_not_say_when_to_arrive_and_the_summary_keeps_its_opening():
    plan_ = "### Day 1 – Rome – Arrival\n\n### Day 2 – Rome – Sights\n"
    text = ("**Trip Summary**\nSpend two full days among ruins. Rome is a joy.\n\n**Final Recommendations**\n"
            "- Arrive in the morning to see more.\n- Choose an evening flight.\n- Arrive early at the ruins.")
    assert check_summary(text, plan_) == (
        "**Trip Summary**\nA trip to Rome. Rome is a joy.\n\n**Final Recommendations**\n- Arrive early at the ruins."
    )


def test_a_red_eye_takes_a_taxi_and_waits_for_the_morning():
    for city, code, lat, lon in (("Singapore,SG", "SIN", 1.29, 103.85), ("London,GB", "LHR", 51.5, -0.12)):
        places = planner.read(json.dumps({"places": [{"name": "Old Hall", "city": city.split(",")[0], "lat": lat, "lon": lon}]}), [city])
        state = trip(0)[1] | {"cities": [city], "days": 4, "live_hotels": [], "land": None, "live_flight": {
            "price": 100, "currency": "INR", "adults": 1,
            "out": {"time": "19:15", "shift": 490, "to": code, "date": "31 Jan 2027"},
            "back": {"time": "06:00", "from": code, "date": "03 Feb 2027"}}}
        plan_ = planner.build(state, places)[0]
        assert "04:10 | Taxi from the airport" in plan_ and "08:00 | Breakfast near the hotel" in plan_
        assert "Taxi to the airport" in plan_


def test_a_map_hit_far_from_where_the_place_is_said_to_be_is_not_used(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    place = lambda name: {"name": name, "city": "Singapore,SG", "at": [1.2834, 103.8607], "source": "estimate", "closed": [], "minutes": 60}
    now = datetime.now(timezone.utc)
    facts.memory.update({
        "place:sky deck|singapore,sg": ({"at": [1.4438, 103.8199], "hours": None}, now),
        "place:near deck|singapore,sg": ({"at": [1.2840, 103.8600], "hours": None}, now),
    })
    far, near = asyncio.run(facts.confirm([place("Sky Deck"), place("Near Deck")]))
    assert far["at"] == [1.2834, 103.8607] and far["source"] == "estimate" and near["source"] == "map"


def test_packing_tips_are_not_repeated_and_fit_the_trip():
    from musafir.agent import hot_all_day

    plan_ = "### Day 1 – X – Arrival\n\n| 09:00 | Public transport to the city | 1 |"
    tips = ("**Final Recommendations**\n"
            "- Wear light, breathable clothing with a light jacket for cooler evenings.\n"
            "- Pack an umbrella or raincoat; showers are brief.\n"
            "- Bring a reusable water bottle.\n"
            "- Carry a compact umbrella for quick street‑car or bus rides.\n"
            "- Pack an umbrella and sunscreen.")
    hot = check_summary(tips, plan_, hot=True)
    assert "- Wear light, breathable clothing.\n" in hot and "jacket" not in hot
    assert hot.count("umbrella") == 2 and "street" not in hot and "sunscreen" in hot  # the last adds something
    assert "jacket for cooler evenings" in check_summary(tips, plan_)  # a cool place keeps it
    assert "rain jacket" in check_summary("**Final Recommendations**\n- Take a rain jacket.", plan_, hot=True)
    assert "tram" in check_summary("**Final Recommendations**\n- Ride the tram.", plan_ + " Take the tram")

    warm, mild = "Current: 30.8°C ... **28.02°C**", "Current: 30.8°C ... 17°C"
    at = lambda lat: [{"at": [lat, 100]}]
    assert hot_all_day(warm, ["Singapore,SG"], at(1.3))
    assert not hot_all_day(mild, ["Singapore,SG"], at(1.3))
    assert not hot_all_day(warm, ["Dubai,AE"], at(25.2))
    assert not hot_all_day(warm, ["Bangkok,TH", "Chiang Mai,TH"], at(13.7))
    assert not hot_all_day("", ["Singapore,SG"], at(1.3))


def test_no_bus_goes_up_to_a_hill_site():
    places = planner.read(json.dumps({"places": [
        {"name": "Ancient Thera", "city": "Santorini", "lat": 36.363, "lon": 25.479},
        {"name": "Hill Shrine", "city": "Santorini", "lat": 36.44, "lon": 25.43, "transit": False},
        {"name": "Village Museum", "city": "Santorini", "lat": 36.42, "lon": 25.43},
    ]}), ["Santorini,GR"])
    assert [p["taxi"] for p in places] == [True, True, False]
    state = trip(0)[1] | {"cities": ["Santorini,GR"], "days": 3, "live_flight": None, "land": None, "live_hotels": [], "user_message": "a trip", "trip_request": "a trip"}
    plan_ = planner.build(state, places)[0]
    assert "Taxi to Ancient Thera" in plan_ and "Taxi to Hill Shrine" in plan_
    assert "Public transport to Ancient Thera" not in plan_ and "Public transport to Hill Shrine" not in plan_


def test_no_tip_promises_warm_evenings_in_the_cool_months():
    from musafir.agent import cool_season

    plan_ = "### Day 1 – X – Arrival\n"
    tips = ("**Final Recommendations**\n- Pack layers; mornings can be cool, but evenings warm.\n"
            "- Enjoy the warm evenings outdoors.\n- Take a warm layer for the evenings.")
    said = check_summary(tips, plan_, cool=True)
    assert said == "**Final Recommendations**\n- Pack layers; mornings can be cool.\n- Take a warm layer for the evenings."
    assert check_summary(tips, plan_) == tips  # a summer or tropical trip

    at = lambda lat: [{"at": [lat, 20]}]
    assert cool_season("2027-03-01", at(37.9)) and cool_season("2027-07-01", at(-33.9))
    assert not cool_season("2027-07-01", at(37.9)) and not cool_season("2027-01-01", at(-33.9))
    assert not cool_season("2027-03-01", at(1.3)) and not cool_season("", at(37.9))


def greek(days=5, **state):
    base = trip(0)[1] | {"cities": ["Athens,GR", "Santorini,GR"], "days": days, "live_hotels": [], "live_flight": None,
                         "land": None, "home": "Delhi", "start_date": "2027-03-01", "user_message": "a trip", "trip_request": "a trip",
                         "rides": [{"ends": ["athens", "santorini"], "by": "ferry", "minutes": 300, "usd": 45}]}
    return base | state


def spots(*names):
    return planner.read(json.dumps({"places": [
        {"name": n, "city": c, "lat": 37.97 if c == "Athens" else 36.42, "lon": 23.73 if c == "Athens" else 25.43}
        for n, c in names]}), ["Athens,GR", "Santorini,GR"])


def test_a_ferry_has_a_ride_to_the_port_and_one_from_it():
    plan_ = planner.build(greek(), spots(("Old Fort", "Athens"), ("Hill Church", "Santorini")))[0]
    day = next(d for d in plan_.split("**Day ") if "Athens → Santorini" in d)
    assert 0 < day.find("to the port") < day.find("Ferry Athens") < day.find("from the port to the hotel") < day.find("Check-in at hotel")


def test_a_temple_keeps_winter_hours_and_a_shut_beach_is_left_out():
    places = spots(("Temple of Olympian Zeus", "Athens"), ("Red Beach", "Santorini"), ("Hill Church", "Santorini"))
    plan_ = planner.build(greek(), places)[0]
    assert "Red Beach" not in plan_ and "Olympian Zeus" in plan_
    assert next(p for p in places if "Zeus" in p["name"])["closes"] == 17 * 60
    # Another Red Beach stays.
    crimea = planner.read(json.dumps({"places": [{"name": "Red Beach", "city": "Panjin", "lat": 40.9, "lon": 121.8}]}), ["Panjin,CN"])
    assert "Red Beach" in planner.build(greek(cities=["Panjin,CN"], rides=[]), crimea)[0]


def test_one_village_is_one_outing():
    names = [p["name"] for p in spots(("Oia Village", "Santorini"), ("Santorini Sunset at Oia", "Santorini"),
                                      ("Oia Castle", "Santorini"), ("Plaka District", "Athens"), ("Plaka Neighborhood Walk", "Athens"))]
    assert names == ["Santorini Sunset at Oia", "Oia Castle", "Plaka District"]


def test_the_hotel_near_most_sights_is_chosen_also_when_none_is_far():
    # A live Dubai run: sights in two groups, with the middle of them near neither.
    spots = [(25.1972, 55.2744), (25.1995, 55.2797), (25.1951, 55.2752), (25.2634, 55.293), (25.2637, 55.297),
             (25.185, 55.2235), (25.1413, 55.1854), (25.0879, 55.146), (25.08, 55.1238), (25.2514, 55.3216),
             (25.118, 55.2004), (25.1174, 55.1981), (25.0597, 55.2446), (25.0725, 55.307), (25.0774, 55.1375),
             (25.1419, 55.2256), (25.2637, 55.3001), (25.2105, 55.274)]
    places = [{"city": "Dubai,AE", "at": list(at)} for at in spots]
    hotels = [{"name": name, "city": "Dubai", "at": at} for name, at in
              (("Far", [25.0376, 55.184]), ("Central", [25.2333, 55.321]))]
    assert planner.near_sights(hotels, places)[0]["name"] == "Central"
    # A little farther is not worth another hotel.
    close = [{"name": "First", "city": "Dubai", "at": [25.22, 55.28]}, {"name": "Second", "city": "Dubai", "at": [25.2, 55.275]}]
    assert planner.near_sights(close, places[:3])[0]["name"] == "First"


def test_ain_dubai_is_not_visited_before_it_opens():
    places = planner.read(json.dumps({"places": [{"name": "Ain Dubai", "city": "Dubai", "lat": 25.08, "lon": 55.124,
                                                   "opens": "09:00", "closes": "17:30"}]}), ["Dubai,AE"])
    planner.build(greek(cities=["Dubai,AE"], rides=[]), places)
    assert places[0]["opens"] == 10 * 60 and places[0]["closes"] == 21 * 60
