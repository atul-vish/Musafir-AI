"""The checker must pass a sound plan and catch each kind of mistake in a broken one."""

from datetime import date

import pytest

from musafir.checker import Day, Row, airport_time, check, check_summary, mark, money, fix_dates

HOTEL = {"name": "Creek Inn", "city": "Dubai", "rate": 5000, "at": [25.262, 55.300]}
STATE = {
    "trip_request": "Plan a 3 days trip from Delhi to Dubai under 1 lakh",
    "user_message": "3 days Delhi to Dubai under 1 lakh",
    "home": "Delhi",
    "cities": ["Dubai,AE"],
    "days": 3,
    "adults": 1,
    "currency": "INR",
    "domestic": False,
    "asked_mode": "",
    "live_flight": {
        "out": {"time": "07:00", "date": "28 Jan 2027", "from": "DEL", "to": "DXB"},
        "back": {"time": "18:00", "date": "30 Jan 2027", "from": "DXB", "to": "DEL"},
        "price": 40000, "currency": "INR", "adults": 1, "return_from": "Dubai",
    },
    "live_hotels": [HOTEL],
    "hotel_results": "**Google Hotels**, rates for 28 Jan to 30 Jan 2027:",
    "weather_results": "",
    "places": {
        "Dubai Museum": [[25.2637, 55.2985]],
        "Burj Khalifa": [[25.1972, 55.2744]],
        "Hatta Fort": [[24.80, 56.11]],
        "JBR Beach": [[25.0775, 55.1397]],
    },
    "land": None,
    "road": None,
}
PLAN = """**Day 1 – Dubai – Arrival**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 07:00 | Flight: Delhi to Dubai, lands at 09:00 local time | 40000 |
| 10:00 | Metro from the airport (DXB) to the city | 200 |
| 11:00 | Check-in at hotel | Included |
| 12:30 | Lunch near the hotel | 800 |
| 14:00 | Walk to Dubai Museum | Free |
| 14:15 | Visit Dubai Museum (entry) | 300 |
| 16:00 | Walk back to hotel | Free |
| 19:00 | Dinner near the hotel | 1000 |
| 22:00 | Hotel night: Creek Inn | 5000 |
| **Day 1 total** | | **INR 47,300** |

**Day 2 – Dubai – Towers**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 08:30 | Breakfast at hotel | 400 |
| 09:30 | Metro to Burj Khalifa | 200 |
| 10:15 | Visit Burj Khalifa (ticket) | 4000 |
| 13:00 | Lunch at a local restaurant nearby | 900 |
| 16:00 | Metro back to hotel | 200 |
| 19:00 | Dinner near the hotel | 1000 |
| 22:00 | Hotel night: Creek Inn | 5000 |
| **Day 2 total** | | **INR 11,700** |

**Day 3 – Dubai – Departure**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 08:30 | Breakfast at hotel | 400 |
| 12:15 | Lunch near the hotel | 800 |
| 13:30 | Metro to the airport (DXB) | 200 |
| 18:00 | Flight: Dubai to Delhi, lands at 23:00 local time | Included |
| **Day 3 total** | | **INR 1,400** |

**Trip total: INR 60,400** (days: 3, hotel nights: 2)"""


def broken(*changes: tuple, **state) -> set:
    """The rules that the sound plan breaks after these replacements. The totals
    are put right, unless a change is about them."""
    plan = PLAN
    for old, new in changes:
        assert old in plan, old
        plan = plan.replace(old, new, 1)
    if not any("total" in old or old.startswith("**INR") for old, _ in changes):
        plan = with_right_totals(plan)
    return {problem.rule for problem in check(STATE | state, plan)}


def with_right_totals(plan: str) -> str:
    from musafir.costs import with_totals

    return with_totals(plan.partition("**Trip total")[0])


def test_a_sound_plan_passes():
    assert check(STATE, PLAN) == []


@pytest.mark.parametrize(
    "rule, changes, state",
    [
        # R1: one currency
        ("R1", [("| 40000 |", "| 1567 |")],
         {"live_flight": STATE["live_flight"] | {"price": 1567, "currency": "AED"}, "currency": "AED"}),
        ("R1", [("Cost (INR)", "Cost"), ("Cost (INR)", "Cost"), ("Cost (INR)", "Cost")], {}),
        # R2: each cost once, and of its own kind
        ("R2", [("Check-in at hotel | Included", "Check-in at Creek Inn | 5000")], {}),
        ("R2", [("18:00 | Flight: Dubai to Delhi, lands at 23:00 local time | Included",
                 "18:00 | Flight: Dubai to Delhi, lands at 23:00 local time | 40000")], {}),
        ("R2", [("Lunch at a local restaurant nearby | 900", "Lunch at Zaroob (public transport) | 70")], {}),
        ("R2", [("| 09:30 | Metro to Burj", "| 09:10 | Public transport from the hotel | 70 |\n| 09:30 | Metro to Burj")], {}),
        # R3: totals and prices
        ("R3", [("Trip total: INR 60,400", "Trip total: INR 43,116")], {}),
        ("R3", [("**INR 11,700**", "**INR 1,700**")], {}),
        ("R3", [("Visit Burj Khalifa (ticket) | 4000", "Visit Burj Khalifa (ticket) | Not priced")], {}),
        ("R3", [("Hotel night: Creek Inn | 5000", "Hotel night: Creek Inn | 900")], {}),
        ("R3", [("08:30 | Breakfast at hotel | 400 |\n| 12:15", "08:30 | Breakfast at hotel | 400 |\n| 09:30 | Relax at hotel pool | 2500 |\n| 12:15")], {}),
        ("R3", [("Metro to Burj Khalifa | 200", "Metro to Burj Khalifa (fare about INR 300) | 2850")], {}),
        # R4: one thing at a time
        ("R4", [("13:00 | Lunch at a local", "10:00 | Lunch at a local")], {}),
        ("R4", [("10:15 | Visit Burj Khalifa (ticket) | 4000", "12:00 | Desert safari (dune bashing, BBQ, show) | 4000")], {}),
        ("R4", [("10:15 | Visit Burj Khalifa (ticket)", "12:00 | Visit Burj Khalifa (2-hour tour)")], {}),
        ("R4", [("10:00 | Metro from the airport", "08:30 | Metro from the airport")], {}),
        # R5: enough time for each move
        ("R5", [("Metro to Burj Khalifa", "Taxi to Hatta Fort"), ("Visit Burj Khalifa (ticket)", "Visit Hatta Fort")], {}),
        # R6: no jumps
        ("R6", [("| 16:00 | Metro back to hotel | 200 |\n", ""), ("Dinner near the hotel | 1000 |\n| 22:00 | Hotel night: Creek Inn | 5000 |\n| **Day 2",
                 "Dinner at Pierchic | 1000 |\n| 22:00 | Hotel night: Creek Inn | 5000 |\n| **Day 2")], {}),
        ("R6", [("13:00 | Lunch at a local restaurant nearby | 900", "13:00 | Lunch at a local restaurant nearby | 900 |\n| 14:30 | Public transport from the hotel to JBR Beach | 200 |\n| 15:15 | Relax at JBR Beach | Free")], {}),
        ("R6", [("| 09:30 | Metro to Burj Khalifa | 200 |\n", "")], {}),
        # R7: the same dates everywhere
        ("R7", [("| 22:00 | Hotel night: Creek Inn | 5000 |\n| **Day 2", "| **Day 2")], {}),
        ("R7", [], {"hotel_results": "rates for 28 Jan to 29 Jan 2027:"}),
        ("R7", [("18:00 | Flight: Dubai", "19:00 | Flight: Dubai")], {}),
        # R8: the way home
        ("R8", [("13:30 | Metro to the airport", "16:30 | Metro to the airport")], {}),
        # R9: open when visited
        ("R9", [("10:15 | Visit Burj Khalifa (ticket)", "10:15 | Explore the Saturday Market")], {}),
        ("R9", [("14:15 | Visit Dubai Museum (entry) | 300 |\n| 16:00 | Walk back to hotel | Free",
                 "18:10 | Visit Dubai Museum (entry) | 300 |\n| 18:50 | Walk back to hotel | Free")], {}),
        # R10: real places
        ("R10", [], {"places": STATE["places"] | {"Burj Khalifa": [[19.07, 72.87]]}}),
        ("R10", [("Visit Burj Khalifa (ticket)", "Visit Basilica of Bom Bom")], {}),
        ("R10", [("Visit Burj Khalifa (ticket)", "Desert Safari pick-up (transport)"), ("Dubai – Towers", "Goa – Desert Safari")],
         {"cities": ["Goa,IN"]}),
        ("R6", [("| 08:30 | Breakfast at hotel | 400 |\n| 12:15", "| 08:30 | Breakfast at a café in Delhi | 400 |\n| 09:00 | Drive Dubai → Delhi (about 10 km, 1 h) | 9 |\n| 12:15")], {}),
        ("R5", [("| 09:30 | Metro to Burj Khalifa | 200 |\n", ""), ("Visit Burj Khalifa (ticket)", "Day trip to Hatta")], {"places": {}}),
        # R11: a paid sight once
        ("R11", [("14:15 | Visit Dubai Museum (entry)", "14:15 | Burj Khalifa ticket")], {"places": {}}),
        ("R11", [("14:15 | Visit Dubai Museum (entry)", "14:15 | Short visit: Creek boat ride (30 min)"),
                 ("10:15 | Visit Burj Khalifa (ticket)", "10:15 | Boat ride on the Creek (full circuit)")], {}),
        # R12: meals
        ("R12", [("| 13:00 | Lunch at a local restaurant nearby | 900 |\n", "")], {}),
        ("R12", [("| 19:00 | Dinner near the hotel | 1000 |\n", "")], {}),
        # R13: rest after a long drive
        ("R13", [("08:30 | Breakfast at hotel | 400 |\n| 09:30 | Metro to Burj Khalifa | 200 |\n| 10:15",
                  "07:00 | Drive on the coast road (about 550 km, 10 h) | 400 |\n| 17:15"),
                 ("| 13:00 | Lunch at a local restaurant nearby | 900 |\n| 16:00 |", "| 18:00 |")], {}),
        # R14: what was asked for
        ("R14", [], {"days": 5}),
        ("R14", [], {"adults": 2, "live_flight": STATE["live_flight"] | {"adults": 2}}),
        ("R14", [], {"trip_request": "Plan a road trip from Delhi to Muscat"}),
        ("R14", [("07:00 | Flight: Delhi to Dubai, lands at 09:00 local time", "07:00 | Drive Delhi → Dubai (about 100 km, 2 h)")],
         {"live_flight": None}),
    ],
)
def test_each_mistake_is_caught(rule, changes, state):
    assert rule in broken(*changes, **state)


@pytest.mark.parametrize("changes, state", [
    # a landing after lunch, and a room whose price was converted
    ([("Lunch near the hotel | 800 |\n| 14:00", "Lunch near the hotel | 800 |\n| 13:59")], {}),
    ([("08:30 | Breakfast at hotel | 400 |\n| 09:30 | Metro to", "08:30 | Breakfast at hotel | 400 |\n| 09:00 | Check-out from the hotel | Included |\n| 09:30 | Metro from the hotel to")], {}),
    ([("| 1000 |\n| 22:00 | Hotel night: Creek Inn | 5000 |\n| **Day 2", "| 1000 |\n| 20:30 | Pack & relax | Free |\n| 22:00 | Hotel night: Creek Inn | 5000 |\n| **Day 2")], {}),
    ([("| 40000 |", "| 37608 |"), ("Creek Inn | 5000", "Creek Inn | 5640"), ("Creek Inn | 5000", "Creek Inn | 5640")],
     {"currency": "AED", "live_flight": STATE["live_flight"] | {"price": 1567, "currency": "AED"},
      "live_hotels": [HOTEL | {"rate": 235}]}),
    ([], {"adults": 2, "live_flight": STATE["live_flight"] | {"adults": 2},
          "trip_request": "Plan a 3 days trip for a couple from Delhi to Dubai"}),
    ([], {"trip_request": "Plan a trip from Delhi to Rajasthan"}),
    ([], {"weather_results": "**Day 1 — 2026-12-29**\n*This is the forecast for the coming days. Your trip "
          "starts on 28 Jan 2027, so check again a few days before.*"}),
])
def test_what_is_right_is_not_reported(changes, state):
    assert broken(*changes, **state) == set()


def test_a_flight_within_the_trip_has_its_own_fare_and_two_hours():
    state = STATE | {"cities": ["Bangkok,TH", "Phuket,TH"]}
    rows = [Row(0, 1, 540, "Train to the airport (BKK)", "100"), Row(1, 1, 670, "Flight: Bangkok to Phuket", "9000")]
    first = Row(2, 1, 60, "Flight: Delhi to Bangkok", "40000")
    day = Day(1, "", [first, *rows], "INR 49,100", 0, "INR")
    assert list(airport_time(state, [day._replace(rows=rows)])) == []
    assert not [p for p in money(state, [day], "") if p.rule == "R2"]


def test_overnight_flight_needs_no_lunch_before_it_lands():
    plan = with_right_totals("""**Day 1 – Delhi – Departure**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 22:45 | Flight: Delhi to Tokyo, lands at 13:10 the next day local time | 40000 |

**Day 2 – Tokyo – Arrival**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 14:10 | Train from the airport (NRT) to the city | 900 |
| 15:30 | Check-in at hotel | Included |
| 19:00 | Dinner near the hotel | 1000 |
| – | Hotel night: Creek Inn | 5000 |

**Day 3 – Tokyo – Departure**

| Time | Activity | Cost (INR) |
|------|----------|------------|
| 08:00 | Breakfast at hotel | 300 |
| 09:00 | Train to the airport (NRT) | 900 |
| 13:00 | Flight: Tokyo to Delhi, lands at 20:00 local time | Included |
""")
    state = STATE | {"cities": ["Tokyo,JP"], "live_flight": None, "live_hotels": [], "trip_request": "3 days in Tokyo from Delhi"}
    assert check(state, plan) == []


def test_weather_for_other_dates_is_caught():
    weather = "**Day 1 — 2026-12-29 at 4:00 PM**"
    assert broken(weather_results=weather) == {"R15"}
    assert broken(weather_results="**Day 1 — 2027-01-28 at 4:00 PM**") == set()


def test_summary_may_only_name_what_the_plan_has():
    text = "Two days of towers. You will also tour the art galleries and Hatta Fort.\n\n- Pack light."
    assert check_summary(text, PLAN) == "Two days of towers.\n\n- Pack light."
    assert check_summary("**Trip Summary**\nTour the galleries.", PLAN) == (
        "**Trip Summary**\nA trip to Dubai."
    )
    assert check_summary("See the Dubai Museum.", PLAN) == "See the Dubai Museum."


def test_a_faulty_plan_is_marked_and_not_called_final():
    plan = PLAN.replace("13:00 | Lunch at a local restaurant nearby", "10:00 | Lunch at a local restaurant nearby")
    problems = check(STATE, plan)
    text = mark(plan, problems)
    assert text.startswith("> **⚠ Not final:")
    assert "| 10:00 | ⚠ Lunch at a local restaurant nearby | 900 |" in text
    assert "Day 2, 10:00" in text
    assert mark(PLAN, []) == PLAN


def test_tea_bought_twice_is_not_a_sight_paid_twice():
    text = "".join(
        f"**Day {n} – Goa – Day**\n\n| Time | Activity | Cost (INR) |\n|---|---|---|\n"
        "| 13:45 | Afternoon tea – Café Coffee Day, Panaji | 150 |\n\n" for n in (1, 2)
    )
    assert not [p for p in check({"cities": ["Goa,IN"]}, text) if p.rule == "R11"]


@pytest.mark.parametrize("said, shown", [
    ("concludes with departure on 5 Feb 2027.", "concludes with departure on 4 Feb 2027."),
    ("from 31 Jan 2027 to February 5, 2027.", "from 31 Jan 2027 to February 4, 2027."),
    ("You fly out on 4 Feb and land back home on 5 Feb.", "You fly out on 4 Feb and land back home on 5 Feb."),
    ("You arrive on 30th January.", "You arrive on 31 January."),
    ("Leave on 9 February.", "Leave on 4 February."),
    ("Marching 5 kilometres is fine, and may 30 minutes do.", "Marching 5 kilometres is fine, and may 30 minutes do."),
])
def test_the_summary_gives_no_date_outside_the_trip(said, shown):
    assert fix_dates(said, date(2027, 1, 31), date(2027, 2, 4)) == shown


def test_a_trip_over_new_year_keeps_its_dates():
    text = "From 29 December 2027 to 3 January 2028, home on 4 Jan."
    assert fix_dates(text, date(2027, 12, 29), date(2028, 1, 3)) == text
    assert "3 Jan" in fix_dates("Departure on 5 Jan.", date(2027, 12, 29), date(2028, 1, 3))
