"""Runs the whole workflow with stand-in model replies and lookups.

    pip install pytest
    python -m pytest
"""

import asyncio
import json
import os

os.environ.setdefault("GROQ_API_KEY", "test")

import litellm
import pytest
from fastapi.testclient import TestClient
from google.adk.models.lite_llm import LiteLLMClient
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from litellm import ModelResponse
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool

import app
from app import run_travel_agent, saving, warm_up
from musafir import tools
from musafir.agent import root_agent, travel_days
from musafir.budget import check_budget, read_budget, remove_claims
from musafir.checks import (
    add_fares,
    drop_defunct_airlines,
    drop_repeated_hotels,
    insert_days,
    unpaid_pass,
)
from musafir.costs import with_totals
from musafir.flights import (
    add_landings,
    clock_changes,
    ensure_return,
    find_zone,
    fix_return_city,
    flight_minutes,
    landing,
    leg_minutes,
    outbound_rule,
    split_row,
)
from musafir.llm import INCOMPLETE, NOT_GENERATED, asked_wait
from musafir.weather import format_weather

NOON = 1798804800  # 2027-01-01 12:00 UTC


def forecast(*hours_from_noon, timezone=0):
    return {
        "city": {"timezone": timezone},
        "list": [
            {
                "dt": NOON + hours * 3600,
                "main": {"temp": 20},
                "weather": [{"description": "light rain"}],
            }
            for hours in hours_from_noon
        ],
    }



CURRENT = {"name": "Dubai", "main": {"temp": 36}, "weather": [{"description": "clear sky"}]}


@pytest.fixture
def replies(monkeypatch):
    """Model replies by agent, chosen by a phrase in its instruction."""
    replies = {
        "JSON": ['{"request": "3 day Dubai trip", "city": "Dubai,AE"}'],
        "flight planner": ["FLIGHTS"],
        "hotel recommendation": ["HOTELS"],
        "day-by-day": ["DAYS"],
        "booking assistant": ["SUMMARY"],
        "missing from": ["<error>"],
    }
    replies["prompts"] = []

    async def acompletion(self, model, messages, tools, **kwargs):
        system, user = messages[0]["content"], messages[-1]["content"]
        replies["prompts"].append(user)
        queue = next(v for k, v in replies.items() if k in system)
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        if text.startswith("<limit>"):
            raise litellm.RateLimitError(text, "groq", model)
        if text == "<error>":
            raise RuntimeError
        cut_off = text.endswith("<cut>")
        return ModelResponse(
            choices=[
                {
                    "finish_reason": "length" if cut_off else "stop",
                    "message": {"role": "assistant", "content": text.removesuffix("<cut>")},
                }
            ]
        )

    async def call_mcp(toolset, tool_name, args, ctx):
        return f"{tool_name} data"

    async def get_weather(city):
        return CURRENT, forecast(0)

    monkeypatch.setattr(LiteLLMClient, "acompletion", acompletion)
    monkeypatch.setattr(tools, "call_mcp", call_mcp)
    monkeypatch.setattr(tools, "get_weather", get_weather)
    return replies


def plan(*messages):
    """Send messages in one conversation and return its final state."""

    async def run():
        runner = InMemoryRunner(node=root_agent, app_name="musafir")
        runner.auto_create_session = True
        for message in messages:
            content = types.Content(role="user", parts=[types.Part(text=message)])
            async for _ in runner.run_async(
                user_id="u", session_id="s", new_message=content
            ):
                pass
        session = await runner.session_service.get_session(
            app_name="musafir", user_id="u", session_id="s"
        )
        return session.state

    return asyncio.run(run())


def test_plan_has_every_section(replies):
    answer = plan("3 days in Dubai")["answer"]
    sections = ["SUMMARY", "FLIGHTS", "HOTELS", "Weather in Dubai", "DAYS"]
    positions = [answer.index(section) for section in sections]
    assert positions == sorted(positions)


def test_agents_receive_the_looked_up_data(replies):
    plan("3 days in Dubai")
    assert "tavily_search data" in "\n".join(replies["prompts"])


def test_follow_up_sees_the_previous_trip(replies):
    replies["JSON"].append('{"request": "cheaper 3 day Dubai trip", "city": "Dubai,AE"}')
    state = plan("3 days in Dubai", "make it cheaper")
    follow_up = [p for p in replies["prompts"] if "New message:\nmake it cheaper" in p]
    assert "3 day Dubai trip" in follow_up[0]
    assert state["trip_request"] == "cheaper 3 day Dubai trip"


def test_unreadable_trip_falls_back_to_the_message(replies):
    replies["JSON"][:] = ["sorry, no"]
    state = plan("3 days in {Dubai}")
    assert state["trip_request"] == "3 days in {Dubai}"
    assert "isn't available right now" in state["weather_results"]


def test_cut_off_answers_are_continued(replies):
    replies["day-by-day"][:] = ["PART1 <cut>", "PART2 <cut>", "PART3"]
    assert plan("3 days in Dubai")["itinerary"] == "PART1 PART2 PART3"


def test_failed_continuation_keeps_the_text_so_far(replies):
    replies["day-by-day"][:] = ["PART1 <cut>", "<error>"]
    assert plan("3 days in Dubai")["itinerary"] == "PART1 " + INCOMPLETE


def test_null_city_skips_the_weather(replies):
    replies["JSON"][:] = ['{"request": "flight info", "city": null}']
    assert plan("flight info")["city"] == ""


def test_empty_answer_becomes_a_note(replies):
    replies["flight planner"][:] = ["<cut>"]
    assert plan("3 days in Dubai")["flight_results"] == NOT_GENERATED


def test_app_saves_only_the_finished_plan(replies):
    saved = InMemorySessionService()

    async def run():
        first = await run_travel_agent(saved, "3 days in Dubai", "t")
        await run_travel_agent(saved, "make it cheaper", "t")
        await asyncio.gather(*saving)
        session = await saved.get_session(
            app_name="musafir", user_id="web", session_id="t"
        )
        return first, session

    first, session = asyncio.run(run())
    assert "HOTELS" in first["answer"]
    assert session.state["answer"] == first["answer"]
    assert len(session.events) == 2
    follow_up = next(p for p in replies["prompts"] if "New message:\nmake it" in p)
    assert "3 day Dubai trip" in follow_up


def test_plan_is_returned_when_saving_fails(replies, monkeypatch):
    saved = InMemorySessionService()
    monkeypatch.setattr(saved, "append_event", None)

    async def run():
        result = await run_travel_agent(saved, "3 days in Dubai", "t")
        await asyncio.gather(*saving)
        return result

    assert asyncio.run(run())["answer"]


def test_plan_is_shown_before_it_is_saved(replies, monkeypatch):
    saved = InMemorySessionService()
    append = saved.append_event

    async def run():
        gate = asyncio.Event()

        async def slow_append(*args):
            await gate.wait()
            return await append(*args)

        async def no_history(**kwargs):
            raise AssertionError("a new conversation has no history")

        monkeypatch.setattr(saved, "append_event", slow_append)
        with monkeypatch.context() as patch:
            patch.setattr(saved, "get_session", no_history)
            first = await run_travel_agent(saved, "3 days in Dubai", None)
        assert saving  # shown, not saved yet

        follow_up = asyncio.create_task(
            run_travel_agent(saved, "make it cheaper", first["thread_id"])
        )
        await asyncio.sleep(0.05)
        assert not follow_up.done()  # waits for the save
        gate.set()
        await follow_up
        await asyncio.gather(*saving)

    asyncio.run(run())
    follow_up = next(p for p in replies["prompts"] if "New message:\nmake it" in p)
    assert "3 day Dubai trip" in follow_up


def test_failed_warm_up_does_not_raise(monkeypatch):
    async def down(*args):
        raise ConnectionError

    sessions = InMemorySessionService()
    sessions.prepare_tables = down
    monkeypatch.setattr("app.tavily.get_tools", down)
    asyncio.run(warm_up(sessions))


def test_failed_lookup_does_not_raise():
    class Down:
        async def get_tools(self):
            raise ConnectionError

    assert "unavailable" in asyncio.run(tools.call_mcp(Down(), "x", {}, None))


def test_forecast_uses_noon_at_the_destination():
    tokyo = 9 * 3600
    text = format_weather(CURRENT, forecast(-12, -9, 0, 15, timezone=tokyo), 5)
    assert "Day 1 — 2027-01-01 at 12:00 PM" in text
    assert "Day 2 — 2027-01-02 at 12:00 PM" in text
    assert "Day 3" not in text


def test_missing_forecast_keeps_the_current_weather():
    text = format_weather(CURRENT, {}, 5)
    assert "36°C" in text and "Forecast unavailable" in text


@pytest.mark.parametrize(
    "text, days", [("a 7 days trip", 7), ("4-day trip", 4), ("Paris", 5)]
)
def test_travel_days(text, days):
    assert travel_days(text) == days


def day(number, *rows, currency="INR"):
    table = "\n".join(f"| 9:00 AM | {activity} | {cost} |" for activity, cost in rows)
    return (
        f"## Day {number} – Dubai\n\n| Time | Activity | Cost ({currency}) |\n"
        f"|---|---|---|\n{table}\n"
    )


def test_app_adds_up_the_costs(replies):
    first = day(1, ("Flight", "14,500"), ("Hotel night: Sofitel", "₹9,500"), ("Walk", "–"))
    wrong = "| **Day 1 total** | | **99** |\n\n**Grand total: 99**\n"
    last = day(2, ("Total Wine shop", "1200"), ("Show", "included"))
    replies["day-by-day"][:] = [f"{first}{wrong}\n{last}"]
    state = plan("2 days in Dubai")
    assert "| **Day 1 total** | | **INR 24,000** |\n" in state["itinerary"]
    assert "| **Day 2 total** | | **INR 1,200** |" in state["itinerary"]
    assert "Trip total: INR 25,200** (days: 2, hotel nights: 1)" in state["answer"]
    assert "99" not in state["itinerary"]


@pytest.mark.parametrize("cost", ["1000–1500", "$30", "500 x 2", "ask"])
def test_unclear_costs_are_not_added_up(cost):
    result = with_totals(day(1, ("Tour", cost), ("Lunch", "500")))
    assert result.count("Not added up") == 2


def test_no_trip_total_when_it_would_be_wrong():
    mixed = day(1, ("Lunch", "5")) + "\n" + day(2, ("Lunch", "5"), currency="USD")
    assert "Trip total" not in with_totals(mixed)
    assert "Trip total" not in with_totals(day(1, ("Lunch", "5")) + INCOMPLETE)
    assert with_totals(NOT_GENERATED) == NOT_GENERATED


DUBAI = [120, 300]  # 3 h 30 min each way, Dubai 1 h 30 min behind Delhi


def rows(*activities):
    return "\n".join(f"| {time} | {what} | {cost} |" for time, what, cost in activities)


def test_clock_changes_follow_the_season():
    assert clock_changes("Asia/Kolkata", "Asia/Dubai", "") == -90
    assert clock_changes("Asia/Kolkata", "Europe/Paris", "2026-12-27") == -270
    assert clock_changes("Asia/Kolkata", "Europe/Paris", "2027-07-01") == -210
    for bad in ("", None, "Delhi", "../etc", 5):
        assert clock_changes(bad, "Asia/Dubai", None) is None


@pytest.mark.parametrize(
    "text, minutes",
    [
        ("Typical flight duration – about 3 h 30 m nonstop; 6 h with a stop", 210),
        ("4. **Typical flight duration**: 3 hours 45 minutes", 225),
        ("Typical flight duration: 6‑9 hours", 540),
        ("Duration: 3.5 hours", 210),
        ("4. Approx. 9 h 30 min (non‑stop) – 12 h 15 min (one‑stop)", 570),
        ("Airfare 300", None),
    ],
)
def test_flight_minutes(text, minutes):
    assert flight_minutes(text) == minutes


def test_country_decides_the_zone():
    assert find_zone("Delhi,IN", "Asia/Delhi") == "Asia/Kolkata"
    assert find_zone("Tokyo,jp", None) == "Asia/Tokyo"
    assert find_zone("Boston,US", "America/New_York") == "America/New_York"
    assert find_zone("", "") == "" and find_zone(None, None) is None


def test_landing_names_the_day():
    assert landing(22 * 60, 300) == "03:00 the next day"
    assert landing(22 * 60, 300, twelve_hour=True) == "03:00 AM the next day"
    assert landing(60, -240) == "21:00 the day before"
    assert landing(7 * 60, 120) == "09:00"


def test_landing_times_replace_the_models():
    plan_rows = rows(
        ("07:00", "OUTBOUND FLIGHT: Delhi to Dubai, lands 12:00", 20000),
        ("08:00", "Arrive in Dubai", 0),
        ("10:30", "Check-in", 0),
        ("12:00 PM", "RETURN FLIGHT: Dubai to Delhi", 0),
    )
    assert add_landings(plan_rows, DUBAI) == rows(
        ("07:00", "Flight: Delhi to Dubai, lands at 09:00 local time", 20000),
        ("10:30", "Check-in", 0),
        ("12:00 PM", "Flight: Dubai to Delhi, lands at 05:00 PM local time", 0),
    )
    assert "Arrive in Dubai" in add_landings(plan_rows, None)


def test_outbound_rule_gives_a_first_day_that_works():
    assert "leaves at 07:00" in outbound_rule(120) and "at 10:00 or" in outbound_rule(120)
    assert "lands at 20:00," in outbound_rule(13 * 60)  # Delhi to Tokyo
    assert "only this flight" in outbound_rule(18 * 60)
    assert "leaves at 11:00, unless" in outbound_rule(-4 * 60)  # Sydney to Los Angeles


def table(number, *activities):
    return f"## Day {number}\n\n| Time | Activity | Cost (INR) |\n|---|---|---|\n" + rows(*activities)


def fixed(shift, *days):
    """The rows left on each day, without their costs."""
    text = "\n\n".join(table(n, *day) for n, day in enumerate(days, 1))
    result = add_landings(text, [shift, shift])
    return [
        [" ".join(split_row(r)[:2]) for r in part.splitlines() if r[:3].startswith("| ") and r[2].isdigit()]
        for part in result.split("## Day")[1:]
    ]


def test_delhi_to_tokyo_drops_what_happens_before_landing():
    day_1 = [
        ("06:00", "OUTBOUND FLIGHT: Delhi to Tokyo", 80000),
        ("09:30", "Transfer to hotel (Narita Express)", 2500),
        ("11:30", "Check‑in Hotel Sunroute", 0),
        ("13:00", "Lunch (Ramen shop)", 1200),
        ("14:30", "Visit Shinjuku Gyoen (entry)", 500),
        ("17:00", "Explore Kabukichō (streets)", 0),
        ("19:30", "Dinner (Izakaya)", 2000),
        ("22:00", "Hotel night: Sunroute", 6200),
    ]
    day_2 = [("08:00", "Breakfast at hotel", 800)]
    assert fixed(780, day_1, day_2) == [
        [
            "06:00 Flight: Delhi to Tokyo, lands at 19:00 local time",
            "20:00 Transfer to hotel (Narita Express)",
            "20:30 Check‑in Hotel Sunroute",
            "21:00 Dinner (Izakaya)",
            "22:00 Hotel night: Sunroute",
        ],
        ["08:00 Breakfast at hotel"],
    ]
    total = with_totals(add_landings(table(1, *day_1), [780, 360]))
    assert "Day 1 total** | | **INR 90,700**" in total


def test_short_flight_only_delays_what_is_too_soon():
    day = [("07:00", "OUTBOUND FLIGHT: Delhi to Dubai", 5), ("09:30", "Check-in", 0), ("12:00", "Lunch", 9)]
    assert fixed(120, day)[0][1:] == ["10:00 Check-in", "12:00 Lunch"]


def test_overnight_flight_leaves_the_first_day_empty():
    day_1 = [
        ("18:00", "Taxi to airport", 500),
        ("22:30", "OUTBOUND FLIGHT: Delhi to Tokyo", 5),
        ("23:55", "Check-in", 0),
        ("00:30", "Hotel night: Sunroute", 7200),
        ("08:00", "Breakfast", 0),
    ]
    day_2 = [("09:00", "Temple", 5), ("13:00", "Lunch", 5), ("22:00", "Hotel night: Sunroute", 5)]
    day_3 = [("08:00", "Breakfast", 5)]
    assert fixed(780, day_1, day_2, day_3) == [
        ["18:00 Taxi to airport", "22:30 Flight: Delhi to Tokyo, lands at 11:30 the next day local time"],
        ["12:30 Check-in", "13:00 Lunch", "22:00 Hotel night: Sunroute"],
        ["08:00 Breakfast"],
    ]


def test_westbound_flights():
    # Delhi to New York: 15 h 30 min, 10 h 30 min behind.
    day = [("07:00", "OUTBOUND FLIGHT: Delhi to New York", 5), ("10:00", "Museum", 9), ("14:00", "Walk", 0)]
    assert fixed(300, day)[0][1:] == ["14:00 Walk"]
    # Tokyo to Los Angeles lands before it leaves, by the local clocks.
    day = [("17:00", "OUTBOUND FLIGHT: Tokyo to LA", 5), ("10:15", "Check-in", 0), ("14:00", "Beach", 0)]
    assert fixed(-420, day)[0][1:] == ["11:00 Check-in", "14:00 Beach"]
    # Auckland to Honolulu lands the day before, so nothing clashes.
    day = [("09:00", "OUTBOUND FLIGHT: Auckland to Honolulu", 5), ("10:00", "Beach", 0)]
    assert fixed(-840, day)[0][1:] == ["10:00 Beach"]


def test_nothing_is_planned_after_the_return_flight():
    day_7 = [
        ("08:00", "Breakfast", 5),
        ("16:00", "Museum", 5),
        ("15:00", "RETURN FLIGHT: Tokyo to Delhi", 0),
        ("18:00", "Dinner in Tokyo", 5),
        ("22:30", "Taxi home", 5),
    ]
    for shifts in ([360, 360], None):
        result = add_landings(table(1, *day_7) + "\n\n" + table(2, ("09:00", "More", 5)), shifts)
        assert result.splitlines()[-1].count("Tokyo to Delhi") == 1
        assert "Dinner" not in result and "Taxi" not in result and "More" not in result


# The end of a real plan.
LAST_DAYS = """## Day 6 – Osaka – Cultural & Shopping

| Time | Activity | Cost INR |
|---|---|---|
| 22:30 | Hotel night: Hotel Nikko Osaka | 6800 |

## Day 7 – Osaka – Full Day & Return Prep

| Time | Activity | Cost INR |
|---|---|---|
| 08:00 | Breakfast at hotel | 0 |
| 09:00 | Visit Osaka Aquarium Kaiyukan | 1500 |
| 12:00 | Lunch at Tempozan Marketplace | 1300 |
| 13:30 | Relax in Osaka Bay Area park | 0 |
| 15:00 | RETURN FLIGHT: Tokyo to Delhi | 0 |
| 22:00 | Transfer to Kansai International Airport (JR Pass) | 0 |
| 22:30 | Dinner at airport lounge | 2000 |
| 23:00 | Check‑in for departure | 0 |
| 23:30 | End of itinerary | 0 |"""


def test_real_last_day():
    result = with_totals(add_landings(fix_return_city(LAST_DAYS), [780, 360]))
    assert "Flight: Osaka to Delhi, lands at 21:00 local time" in result
    for gone in ("Kansai", "lounge", "departure", "End of itinerary", "Tokyo"):
        assert gone not in result
    assert "| **Day 7 total** | | **INR 2,800** |" in result


def test_return_city_is_kept_when_the_day_goes_there():
    moved = LAST_DAYS.replace("Relax in Osaka Bay Area park", "Shinkansen to Tokyo")
    assert fix_return_city(moved) == moved
    other = LAST_DAYS.replace("Day 7 – Osaka", "Day 7 – Departure")
    assert fix_return_city(other) == other


@pytest.mark.parametrize(
    "request_, budget",
    [
        ("7 days Japan under 2 lakhs", 200000),
        ("budget 1.5 lakh", 150000),
        ("under ₹50,000", 50000),
        ("a $3k budget", 3000),
        ("budget of 2000 USD", 2000),
        ("under 10 days", None),
        ("under 5000 per person", None),
        ("5 days in Dubai", None),
    ],
)
def test_read_budget(request_, budget):
    assert read_budget(request_) == budget


def test_budget_line_matches_the_total():
    line, fits = check_budget("under 2 lakhs", "**Trip total: INR 223,400** (days: 7)")
    assert "INR 23,400 over" in line and not fits
    assert check_budget("under 3 lakhs", "**Trip total: INR 223,400**")[1]
    assert not check_budget("under 2 lakhs", "no total")[1]
    assert check_budget("Japan", "**Trip total: INR 5**") == ("", True)


# Claims from real plans, and what should be left of them.
@pytest.mark.parametrize(
    "text, left",
    [
        (
            "Temples and nightlife—all while staying within a ₹2 lakh budget.",
            "Temples and nightlife.",
        ),
        ("Ryokan – adds flavor without breaking the ₹2 L budget.", "Ryokan – adds flavor."),
        ("Use a rail pass to stay within a ₹2,00,000 budget.", "Use a rail pass."),
        ("Offers 3‑star service within budget.", "Offers 3‑star service."),
        ("A budget‑friendly capsule hotel.", "A budget‑friendly capsule hotel."),
    ],
)
def test_remove_claims(text, left):
    assert remove_claims(text) == left


def test_summary_sentences_that_claim_the_budget_are_dropped():
    text = "All fees are planned to stay comfortably within a ₹2 lakh budget. Pack warm.\n- Carry cash."
    assert remove_claims(text, whole_sentences=True) == "Pack warm.\n- Carry cash."


def test_plan_over_budget_says_so(replies):
    replies["booking assistant"][:] = ["A fine trip, all within your 2 lakh budget."]
    replies["day-by-day"][:] = [day(1, ("Flight", "250000"))]
    answer = plan("1 day in Japan under 2 lakhs")["answer"]
    assert "INR 50,000 over" in answer and "within your 2 lakh" not in answer


def test_plan_uses_the_worked_out_times(replies):
    replies["JSON"][:] = [
        '{"request": "Delhi to Dubai", "city": "Dubai,AE", '
        '"from_city": "Delhi,IN", "from_zone": "", "to_zone": "", "start_date": ""}'
    ]
    replies["flight planner"][:] = ["4. Approx. 3 h 30 min (non-stop)"]
    replies["day-by-day"][:] = [day(1, ("OUTBOUND FLIGHT: Delhi to Dubai", 20000))]
    state = plan("Delhi to Dubai")
    assert "Dubai is 1 h 30 min behind the departure city" in state["answer"]
    assert "lands at 11:00 AM local time" in state["answer"]
    prompt = next(p for p in replies["prompts"] if "OUTBOUND" in p)
    assert "leaves at 07:00" in prompt and "lands at 09:00" in prompt and "15:00 lands at\n  20:00" in prompt


def test_missing_day_goes_before_the_flight_home():
    plan_6 = day(1, ("Arrive", "0")) + "\n" + day(2, ("RETURN FLIGHT: Tokyo to Delhi", "0"))
    fixed = insert_days(plan_6, "Sure!\n" + day(9, ("Extra", "5")) + day(10, ("Too many", "5")), 1)
    assert fixed.index("Arrive") < fixed.index("Extra") < fixed.index("RETURN")
    assert [fixed.count(f"## Day {n} ") for n in (1, 2, 3)] == [1, 1, 1]
    assert "Too many" not in fixed and "Sure" not in fixed


def test_rides_on_an_unbought_pass_get_their_own_fare():
    rides = day(
        1,
        ("Shinkansen to Osaka", "15,000"),
        ("Train to Nara using JR Pass", "0"),
        ("Back from Nara (JR Pass)", "0"),
    )
    fixed = add_fares(rides, "INR 500\n500.")
    assert "Train to Nara using JR Pass, single fare estimate | 500 |" in fixed
    assert "Buy" not in fixed and unpaid_pass(fixed) is None
    assert add_fares(rides, "about 500 each") == rides
    assert unpaid_pass(day(1, ("Waterpark day pass", "0"))) is None


@pytest.mark.parametrize(
    "text, left",
    [
        (
            "3. Airlines: IndiGo, Vistara (operating under Air India brand), "
            "GoAir (now Go First), Singapore Airlines.",
            "3. Airlines: IndiGo, Singapore Airlines.",
        ),
        ("Airlines: Vistara, GoAir and IndiGo", "Airlines: IndiGo"),
        ("IndiGo, Air India, and Vistara.", "IndiGo, Air India."),
        ("- IndiGo\n- Vistara\n- Scoot", "- IndiGo\n- Scoot"),
        ("Air India (formerly Vistara)", "Air India (formerly Vistara)"),
    ],
)
def test_defunct_airlines_are_dropped(text, left):
    assert drop_defunct_airlines(text) == left


def test_a_hotel_is_listed_once():
    hotels = "- **Hotel G** – INR 9,000\n- Hotel Boss: central\n- **Hotel G** – INR 9,500\n  Stylish."
    assert drop_repeated_hotels(hotels) == "- **Hotel G** – INR 9,000\n- Hotel Boss: central"


def test_plan_gets_the_missing_day_and_fare(replies):
    replies["JSON"][:] = ['{"request": "3 day Japan trip", "city": "", "days": 3}']
    replies["day-by-day"][:] = [
        day(1, ("Shinkansen (JR Pass)", "0")) + day(2, ("RETURN FLIGHT: Tokyo to Delhi", "0"))
    ]
    replies["missing from"][:] = [day(2, ("Temple", "500")), "800"]
    answer = plan("3 day Japan trip")["answer"]
    assert "Day 3 total" in answer and "Temple" in answer
    assert "Trip total: INR 1,300**" in answer and "covers only" not in answer


def test_plan_says_what_is_left_out_if_the_fix_fails(replies):
    replies["day-by-day"][:] = [day(1, ("Shinkansen (JR Pass)", "0"))]
    answer = plan("3 days in Japan")["answer"]
    assert "not including the rail pass" in answer
    assert "covers only 1 of your 3 days" in answer


@pytest.mark.parametrize(
    "text, seconds",
    [("4.3275s. Need more?", 4.3275), ("450ms.", 0.45), ("1m2.5s", 62.5), ("1h2m3s", None)],
)
def test_asked_wait(text, seconds):
    assert asked_wait(f"Please try again in {text}") == seconds


def test_rate_limit_waits_as_long_as_asked(replies, monkeypatch):
    waits, sleep = [], asyncio.sleep

    async def no_wait(seconds, *args):
        waits.append(seconds)
        await sleep(0)

    monkeypatch.setattr("musafir.llm.asyncio.sleep", no_wait)
    limit = "<limit> Please try again in 4.3s."
    replies["booking assistant"][:] = [limit, limit, "SUMMARY"]
    assert "SUMMARY" in plan("3 days in Dubai")["answer"]
    assert [w for w in waits if w] == [4.8, 4.8]


# Rows from a real 12-day Dubai and Japan plan.
def two_country_plan():
    day_5 = timed_day(
        5,
        ("07:00", "CONNECTING FLIGHT: Dubai to Tokyo", 60000),
        ("10:00", "Relax at Jumeirah Beach", 0),
        ("13:00", "Lunch at Beachside Café", 1300),
        ("15:00", "Transfer to airport", 0),
        ("22:00", "Hotel night: Tokyo Metropolitan Hotel", 8000),
    )
    day_6 = timed_day(
        6,
        ("07:00", "OUTBOUND FLIGHT: Dubai to Tokyo", 60000),
        ("10:00", "Transfer to hotel & check-in", 0),
    )
    day_11 = timed_day(11, ("22:00", "Hotel night: Hotel Mystays Premier Osaka", 7500))
    day_12 = timed_day(
        12,
        ("09:30", "Transfer to Kansai International Airport", 0),
        ("15:00", "RETURN FLIGHT: Tokyo to Delhi", 0),
    ).replace("Day 12 – Dubai", "Day 12 – Osaka → Tokyo → Delhi – Return")
    text = "\n".join([day_5, day_6, day_11, day_12])
    return text.replace("Day 11 – Dubai", "Day 11 – Osaka – Culture")


def timed_day(number, *activities):
    return (
        f"## Day {number} – Dubai\n\n| Time | Activity | Cost (INR) |\n"
        f"|---|---|---|\n{rows(*activities)}\n"
    )

def test_flight_between_two_countries():
    result = add_landings(
        fix_return_city(two_country_plan()), [120, 300], {"tokyo": 555 + 300}
    )
    assert result.count("Dubai to Tokyo") == 1 and result.count("60000") == 1
    assert "Flight: Dubai to Tokyo, lands at 21:15 local time" in result
    assert "Jumeirah Beach" not in result and "Beachside" not in result
    assert "Transfer to airport" not in result
    assert "| 22:15 | Hotel night: Tokyo Metropolitan Hotel | 8000 |" in result
    assert "Flight: Osaka to Delhi, lands at 20:00 local time" in result


def test_leg_minutes():
    text = "Delhi to Dubai: 3 h 30 min\nDubai to Tokyo: 9 h 15 min\nOsaka to Delhi: 9 h 0 min"
    assert leg_minutes(text, "Dubai", "Tokyo") == 555
    assert leg_minutes(text, "Osaka", "Delhi") == 540
    assert leg_minutes(text, "Tokyo", "Seoul") is None
    header = "**Dubai → Tokyo (Narita)**\n1. From DXB\n4. Typical flight duration: 9 h 15 min"
    assert leg_minutes(header, "Dubai", "Tokyo") == 555


def test_plan_for_two_countries(replies, monkeypatch):
    searched = []

    async def get_weather(city):
        return CURRENT | {"name": city}, {}

    async def call_mcp(toolset, tool_name, args, ctx):
        searched.append(args["query"])
        return "hotels"

    monkeypatch.setattr(tools, "get_weather", get_weather)
    monkeypatch.setattr(tools, "call_mcp", call_mcp)
    replies["JSON"][:] = [
        '{"request": "4 day Dubai and Japan trip", "city": "Dubai,AE", "days": 2, '
        '"cities": ["Dubai,AE", "Tokyo,JP", "Osaka,JP"], "from_city": "Delhi,IN"}'
    ]
    replies["flight planner"][:] = [
        "Delhi to Dubai: 3 h 30 min\nDubai to Tokyo: 9 h 15 min\nOsaka to Delhi: 9 h 0 min"
    ]
    replies["day-by-day"][:] = [
        timed_day(1, ("07:00", "OUTBOUND FLIGHT: Delhi to Dubai", 5))
        + timed_day(2, ("07:00", "CONNECTING FLIGHT: Dubai to Tokyo", 5))
    ]
    answer = plan("Dubai then Japan")["answer"]
    assert "Dubai is 1 h 30 min behind" in answer and "Tokyo is 3 h 30 min ahead" in answer
    assert "lands at 09:00 local" in answer and "lands at 9:15" not in answer
    assert "lands at 21:15 local" in answer
    assert "Weather in Dubai,AE" in answer and "Weather in Tokyo,JP" in answer
    assert searched[-1].startswith("Best hotels in Dubai, Tokyo, Osaka for")
    prompts = "\n".join(replies["prompts"])
    assert "Osaka to Delhi: <time>" in prompts
    assert 'CONNECTING FLIGHT: Dubai to Tokyo' in prompts
    assert "Day 2 – Dubai" in next(p for p in replies["prompts"] if "Days of the trip" in p)


# The model called the last day "Return Flight", and its whole table was cut.
@pytest.mark.parametrize(
    "last_day",
    [
        "## Day 3 – Osaka – Return Flight\n\n| Time | Activity | Cost (INR) |\n|---|---|---|\n"
        "| 09:00 | Breakfast | 500 |\n| 15:00 | RETURN FLIGHT: Osaka to Delhi | 0 |\n",
        "## Day 3 – Osaka – Return Flight\n\n| Time | Activity | Cost (INR) |\n|---|---|---|\n"
        "| 09:00 | Breakfast | 500 |\n",
        "**Day 3 – Osaka – Return Flight**\n",
    ],
)
def test_last_day_never_ends_up_empty(replies, last_day):
    replies["JSON"][:] = [
        '{"request": "3 day Japan trip", "city": "Tokyo,JP", "days": 3, '
        '"cities": ["Delhi,IN", "Tokyo,JP", "Osaka,JP"], "from_city": "Delhi,IN"}'
    ]
    replies["flight planner"][:] = ["Delhi to Delhi: 0 h 0 min\nTypical flight duration: 9 h"]
    replies["day-by-day"][:] = [
        timed_day(1, ("07:00", "OUTBOUND FLIGHT: Delhi to Tokyo", 5))
        + timed_day(2, ("09:00", "Temple", 5), ("22:00", "Hotel night: X", 5))
        + last_day
    ]
    replies["day-by-day"][0] = replies["day-by-day"][0].replace("– Dubai", "– Osaka")
    # Used only when the last day has no table at all.
    replies["missing from"][:] = [timed_day(3, ("10:00", "Castle", 5)).replace("Dubai", "Osaka")]
    state = plan("3 day Japan trip from Delhi")
    end = state["itinerary"].split("Day 3", 1)[1]
    assert "Flight: Osaka to Delhi, lands at" in end and "| **Day 3 total**" in end
    assert "days: 3" in state["answer"] and "covers only" not in state["answer"]
    assert state["cities"] == ["Tokyo,JP", "Osaka,JP"] and state["landing_shifts"]


def test_no_flight_is_added_to_a_trip_without_one():
    text = timed_day(1, ("09:00", "Museum", 5))
    assert ensure_return(text, "Pune", "Delhi") == text


def test_sections_are_shown_as_they_are_ready(replies):
    replies["day-by-day"][:] = [timed_day(1, ("09:00", "Museum", 5))]
    shown = []

    async def run():
        result = await run_travel_agent(
            InMemorySessionService(), "3 days in Dubai", None,
            lambda name, text: shown.append((name, text)),
        )
        await asyncio.gather(*saving)
        return result

    result = asyncio.run(run())
    names = [name for name, _ in shown]
    assert set(names[:-1]) == {"flight_results", "hotel_results", "weather_results"}
    # Only the corrected itinerary, with the app's totals.
    assert names[-1] == "itinerary" and names.count("itinerary") == 1
    assert shown[-1][1] == result["itinerary"] and "Day 1 total" in shown[-1][1]


def test_follow_up_does_not_read_the_history_again(replies, monkeypatch):
    saved = InMemorySessionService()

    async def no_read(**kwargs):
        raise AssertionError("read the history again")

    async def run():
        await run_travel_agent(saved, "3 days in Dubai", "t")
        await asyncio.gather(*saving)
        with monkeypatch.context() as patch:
            patch.setattr(saved, "get_session", no_read)
            await run_travel_agent(saved, "make it cheaper", "t")
            await run_travel_agent(saved, "add a day", "t")
            await asyncio.gather(*saving)
        return await saved.get_session(app_name="musafir", user_id="web", session_id="t")

    assert len(asyncio.run(run()).events) == 3
    follow_up = next(p for p in replies["prompts"] if "New message:\nadd a day" in p)
    assert "3 day Dubai trip" in follow_up


@pytest.mark.parametrize("found, searches", [("Hotels in Dubai", 1), ("Hotels", 2)])
def test_hotel_search_is_repeated_only_if_it_missed_a_city(
    replies, monkeypatch, found, searches
):
    queries = []

    async def call_mcp(toolset, tool_name, args, ctx):
        queries.append(args["query"])
        return found

    monkeypatch.setattr(tools, "call_mcp", call_mcp)
    assert "HOTELS" in plan("3 days in Dubai")["answer"]
    assert len(queries) == searches and queries[0] == "Best hotels for 3 days in Dubai"


def test_page_gets_one_line_per_section(replies, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: asyncio.sleep(0))
    with TestClient(app.app) as client:
        real, app.app.state.sessions = app.app.state.sessions, InMemorySessionService()
        response = client.post("/api/travel", json={"message": "3 days in Dubai"})
        app.app.state.sessions = real
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [line["section"] for line in lines[:-1]][-1] == "itinerary"
    assert lines[-1]["success"] and "HOTELS" in lines[-1]["answer"]


def test_public_site_limits_each_visitor(replies, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: asyncio.sleep(0))
    monkeypatch.setattr(app, "ON_VERCEL", True)
    sessions = InMemorySessionService()
    sessions.db_engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)

    with TestClient(app.app) as client:

        def send(address, message="3 days in Dubai"):
            return client.post(
                "/api/travel",
                json={"message": message},
                headers={"x-forwarded-for": address},
            )

        real, app.app.state.sessions = app.app.state.sessions, sessions
        codes = [send("1.1.1.1").status_code for _ in range(app.DAILY_PLANS + 1)]
        other = send("2.2.2.2").status_code
        too_long = send("3.3.3.3", "x" * (app.MAX_MESSAGE + 1)).status_code
        client.portal.call(sessions.db_engine.dispose)
        sessions.db_engine = None  # the count fails, the trip is still planned
        uncounted = send("1.1.1.1").status_code
        app.app.state.sessions = real
    assert codes == [200] * app.DAILY_PLANS + [429]
    assert (other, too_long, uncounted) == (200, 400, 200)
