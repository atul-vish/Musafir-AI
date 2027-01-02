"""Runs the whole workflow with stand-in model replies and lookups.

    pip install pytest
    python -m pytest
"""

import asyncio
import json
import re
import os
from datetime import date
from types import SimpleNamespace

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
from musafir import live, tools
from musafir import agent as agents
from musafir.agent import corrected, root_agent, travel_days, trip_money
from musafir.budget import check_budget, read_budget, remove_claims
from musafir.checks import (
    drop_pass_advice,
    moves_city,
    add_fares,
    drop_defunct_airlines,
    drop_repeated_hotels,
    fare_rides,
    fix_names,
    fix_places,
    insert_days,
    label_free,
    unpriced,
)
from musafir.costs import read_cost, with_totals
from musafir.flights import (
    add_landings,
    clock_changes,
    ensure_return,
    find_zone,
    fix_return_city,
    flight_minutes,
    landing,
    lands_much_earlier,
    leg_minutes,
    outbound_rule,
    split_row,
)
from musafir.land import asked_mode, choose_land
from musafir.llm import FAST_MODEL, INCOMPLETE, MAIN_MODEL, NOT_GENERATED, asked_wait
from musafir.moves import join_cities
from musafir.review import apply_corrections, numbered
from musafir.road import asked_for, is_easy, plan_road, read_towns, real_places, road_budget, road_days, towns_between
from musafir.schedule import stay_near, add_meals, follow, market_days, open_on, read_places, travel
from musafir.rides import airport_rides, price_rides
from musafir.tours import tour_hours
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
        "check travel": ["<error>"],
    }
    replies["prompts"] = []
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    live.cache.clear()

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
    async def locate(cities):
        return {}  # the model's positions stay

    monkeypatch.setattr(tools, "get_weather", get_weather)
    monkeypatch.setattr(tools, "locate", locate)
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


def test_an_unreadable_request_is_read_again_by_the_main_model(replies):
    replies["JSON"][:] = ["sorry, no", '{"request": "3 day Dubai trip", "city": "Dubai,AE"}']
    state = plan("3 days in Dubai")
    assert state["cities"] == ["Dubai,AE"] and not state["unread"]


def test_a_request_read_by_neither_model_is_called_out(replies):
    replies["JSON"][:] = ["sorry, no"]
    assert "could not read your request" in plan("3 days in Dubai")["answer"]


def test_cut_off_answers_are_continued(replies):
    replies["day-by-day"][:] = ["PART1 <cut>", "PART2 <cut>", "PART3"]
    assert plan("3 days in Dubai")["itinerary"].endswith("PART1 PART2 PART3")


def test_failed_continuation_keeps_the_text_so_far(replies):
    replies["day-by-day"][:] = ["PART1 <cut>", "<error>"]
    assert plan("3 days in Dubai")["itinerary"].endswith("PART1 " + INCOMPLETE)


def test_null_city_skips_the_weather(replies):
    replies["JSON"][:] = ['{"request": "flight info", "city": null}']
    assert plan("flight info")["city"] == ""


def test_empty_answer_becomes_a_note(replies):
    replies["flight planner"][:] = ["<cut>"]
    assert plan("3 days in Dubai")["flight_results"] == NOT_GENERATED


def test_app_saves_only_the_finished_plan(replies):
    saved = InMemorySessionService()

    async def run():
        first = await run_travel_agent(saved, "web", "3 days in Dubai", "t")
        await run_travel_agent(saved, "web", "make it cheaper", "t")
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
        result = await run_travel_agent(saved, "web", "3 days in Dubai", "t")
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
            first = await run_travel_agent(saved, "web", "3 days in Dubai", None)
        assert saving  # shown, not saved yet

        follow_up = asyncio.create_task(
            run_travel_agent(saved, "web", "make it cheaper", first["thread_id"])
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
    assert "| **Day 2 total** | | **INR 2,520** |" in state["itinerary"]  # with a ride there and breakfast
    assert "Trip total: INR 26,520** (days: 2, hotel nights: 1)" in state["answer"]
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


def test_train_fares_are_checked_and_multiplied_by_the_app():
    rides = day(
        1,
        ("Shinkansen Tokyo → Kyoto (JR Pass), single fare estimate", "910"),
        ("Bus to Lake Chuzenji (covered by JR Pass)", "0"),
        ("Metro to Asakusa", "200"),
        ("Flight: Delhi to Tokyo", "80000"),
    )
    found = fare_rides(rides, ["Tokyo,JP", "Kyoto,JP"])
    assert len(found) == 2
    fixed = add_fares(rides, found, "JPY 14,000 x 0.57\nJPY 1250 x 0.57")
    assert "Tokyo → Kyoto, single fare estimate (fare about JPY 14,000) | 7,980 |" in fixed
    assert "Lake Chuzenji (fare about JPY 1,250) | 712 |" in fixed and "Pass" not in fixed
    assert add_fares(rides, found, "about 8000 each") == rides
    bought = rides + day(2, ("Buy JR Pass", "30000"))
    assert fare_rides(bought, ["Tokyo,JP", "Kyoto,JP"]) == []


def test_meals_get_a_real_price():
    text = day(
        1,
        ("Breakfast at hotel", "0"),
        ("Dinner in Shibuya", "0"),
        ("Visit Gion", "0"),
    )
    rows = unpriced(text)
    assert [r.split("|")[2].strip() for r in rows] == ["Dinner in Shibuya", "Visit Gion"]
    fixed = add_fares(text, rows, "JPY 3000 x 0.5\nJPY 0 x 0.5")
    assert "| Dinner in Shibuya (about JPY 3,000) | 1,500 |" in fixed
    assert "| Visit Gion | 0 |" in fixed
    assert unpriced(day(1, ("Visit Gion", "0"))) == []


def test_zero_costs_say_why():
    text = day(
        1,
        ("Check‑in at hotel", "0"),
        ("Breakfast at hotel", "0"),
        ("Flight: Tokyo to Delhi", "0"),
        ("Stroll Gion", "0"),
        ("Lunch", "1,200"),
    )
    labelled = label_free(text)
    assert labelled.count("| Included |") == 3 and "| Stroll Gion | Free |" in labelled
    assert "1,200" in labelled and "| 0 |" not in labelled


def test_return_city_is_kept_when_an_arrow_goes_there():
    text = LAST_DAYS.replace("Relax in Osaka Bay Area park", "Train Osaka → Tokyo")
    assert fix_return_city(text) == text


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
    replies["missing from"][:] = [day(2, ("Temple", "500")), "JPY 1400 x 0.57"]
    answer = plan("3 day Japan trip")["answer"]
    assert "Day 3 total" in answer and "Temple" in answer
    assert "| 798 |" in answer and "Not added up" not in answer and "covers only" not in answer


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
            InMemorySessionService(), "web", "3 days in Dubai", None,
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
        await run_travel_agent(saved, "web", "3 days in Dubai", "t")
        await asyncio.gather(*saving)
        with monkeypatch.context() as patch:
            patch.setattr(saved, "get_session", no_read)
            await run_travel_agent(saved, "web", "make it cheaper", "t")
            await run_travel_agent(saved, "web", "add a day", "t")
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


def segment(leaves, lands, price, token=None):
    """One priced option, shaped like SerpApi's Google Flights answer."""
    option = {
        "price": price,
        "total_duration": 500,
        "flights": [
            {
                "airline": "Japan Airlines",
                "flight_number": "JL 30",
                "departure_airport": {"id": "DEL", "time": leaves},
                "arrival_airport": {"id": "HND", "time": lands},
            }
        ],
    }
    return option | ({"departure_token": token} if token else {})


@pytest.fixture
def serpapi(replies, monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "secret")
    searches = []

    async def search(**params):
        searches.append(params)
        if params["engine"] == "google_hotels":
            city = params["q"].removeprefix("hotels in ")
            return {
                "properties": [
                    {"name": f"Inn {city}", "type": "hotel", "overall_rating": 4.2,
                     "rate_per_night": {"extracted_lowest": 5200}},
                    {"name": f"Poor {city}", "type": "hotel", "overall_rating": 2.0,
                     "rate_per_night": {"extracted_lowest": 900}},
                ]
            }
        if "departure_token" in params:
            return {"best_flights": [segment("2027-03-03 11:00", "2027-03-03 17:30", 71000)]}
        return {"best_flights": [segment("2027-03-01 20:10", "2027-03-02 07:45", 68000, "t")]}

    monkeypatch.setattr(live, "search", search)
    replies["JSON"][:] = [
        '{"request": "3 day Japan trip", "city": "Tokyo,JP", "days": 3, '
        '"from_city": "Delhi,IN", "start_date": "2027-03-01", "currency": "INR", '
        '"airports": {"Delhi": "DEL", "Tokyo": "HND,NRT"}}'
    ]
    replies["day-by-day"][:] = [
        timed_day(1, ("07:00", "OUTBOUND FLIGHT: Delhi to Tokyo", 9), ("22:00", "Hotel night: Made Up", 1))
        + timed_day(2, ("09:00", "Temple", 5), ("22:00", "Hotel night: Inn Tokyo", 1))
        + timed_day(3, ("10:00", "Museum", 5), ("15:00", "RETURN FLIGHT: Tokyo to Delhi", 0))
    ]
    replies["day-by-day"][0] = replies["day-by-day"][0].replace("Dubai", "Tokyo")
    return searches


def test_real_flights_and_hotel_rates_replace_the_models(serpapi, replies):
    state = plan("3 day Japan trip from Delhi")
    itinerary, answer = state["itinerary"], state["answer"]
    assert "| 20:10 | Flight: Delhi to Tokyo, lands at 07:45 the next day local time | 71000 |" in itinerary
    assert "| 11:00 | Flight: Tokyo to Delhi, lands at 17:30 local time | Included |" in itinerary
    assert "Museum" not in itinerary  # too close to the flight
    assert itinerary.count("| Hotel night: Inn Tokyo | 5200 |") == 1  # night 1 is on the plane
    assert "Made Up" not in itinerary and "Poor" not in answer
    assert "JL 30" in answer and "INR 71,000 round trip" in answer
    assert "from Google Flights and hotel rates are from Google Hotels" in answer
    assert not any("flight planner" in p or "Give exactly these" in p for p in replies["prompts"])
    assert [s.get("departure_id") for s in serpapi if s["engine"] == "google_flights"] == ["DEL", "DEL"]
    assert "secret" not in str(state)


def test_estimates_are_used_when_the_search_fails(serpapi, monkeypatch):
    async def search(**params):
        return None

    monkeypatch.setattr(live, "search", search)
    answer = plan("3 day Japan trip from Delhi")["answer"]
    assert "FLIGHTS" in answer and "HOTELS" in answer
    assert "flight details are AI estimates" in answer


def flight_option(price, leaves, lands):
    return {
        "price": price,
        "flights": [
            {"departure_airport": {"time": f"2027-01-30 {leaves}"}, "arrival_airport": {"time": f"2027-01-30 {lands}"}}
        ],
    }


def test_flights_at_night_count_as_dearer():
    night, day_, dear = (
        flight_option(27434, "04:30", "07:55"),
        flight_option(27434, "19:40", "23:10"),
        flight_option(44096, "10:20", "14:00"),
    )
    assert live.options({"best_flights": [night, dear, day_]}) == [day_, night, dear]


def test_osaka_is_not_flown_to_through_its_domestic_airport():
    assert live.airports("ITM,ITM") == "KIX" and live.airports("NRT,HND") == "HND,NRT"


def test_a_missing_hotel_night_is_charged():
    hotels = [{"name": n, "city": "Osaka", "rate": r} for n, r in (("Other", 1), ("Inn - Namba", 2258))]
    days = (
        "Day 1 – Osaka – A\n| Time | Activity | Cost INR |\n|---|---|---|\n| 22:00 | Hotel night: Inn – Namba | 9 |\n\n"
        "Day 2 – Osaka – B\n| Time | Activity | Cost INR |\n|---|---|---|\n| 20:00 | Dinner | 5 |\n\n"
        "Day 3 – Osaka – C\n| Time | Activity | Cost INR |\n|---|---|---|\n| 09:00 | RETURN FLIGHT: Osaka to Delhi | 0 |\n"
    )
    fixed = live.apply_hotels(days, hotels)
    assert fixed.count("| Hotel night: Inn - Namba | 2258 |") == 2
    assert fixed.index("Dinner") < fixed.rindex("Hotel night") < fixed.index("Day 3")
    assert live.apply_hotels(days, []) == days
    twice = days.replace("| 22:00 |", "| 13:00 | Hotel night: Other | 1 |\n| 22:00 |")
    assert live.apply_hotels(twice, hotels) == fixed


FLYING = (
    timed_day(1, ("22:45", "Flight: Delhi to Tokyo, lands at 13:10 the next day local time", 76134))
    + timed_day(
        2,
        ("14:10", "Taxi from Narita Airport to hotel", 2000),
        ("15:00", "Check-in", 0),
        ("16:00", "Walk to Senso-ji", 0),
        ("21:00", "Return to hotel", 0),
        ("22:00", "Hotel night: Inn", 1896),
    )
    + timed_day(
        3,
        ("06:00", "Breakfast", 0),
        ("06:30", "Check-out", 0),
        ("07:00", "Taxi to Narita Airport", 3000),
        ("08:00", "Souvenirs", 500),
        ("11:15", "Flight: Tokyo to Delhi, lands at 19:50 local time", 0),
    )
)


def rides(text=FLYING, **options):
    return airport_rides(text, "Delhi", 865, ("NRT", "NRT"), **options)


def test_airport_rides_are_by_train_and_early_enough():
    fixed = rides()
    assert "| 14:10 | Narita Express or Skyliner train from the airport (NRT) to the city | 1670 |" in fixed
    assert "| 15:40 | Check-in |" in fixed and "| 16:00 | Walk" in fixed
    # 11:15 less 3 hours and the 90 minute ride.
    assert "| 06:45 | Narita Express or Skyliner train to the airport (NRT) | 1670 |" in fixed
    assert "| 06:30 | Check-out |" in fixed and "Souvenirs" not in fixed and "Taxi" not in fixed
    assert fixed.index("to the airport") < fixed.index("Flight: Tokyo")


def test_airport_rides_by_taxi_if_asked_or_before_the_first_train():
    assert "Taxi from the airport" in rides(taxi=True)
    assert "| 04:45 | Taxi to the airport (NRT) |" in rides(FLYING.replace("11:15", "09:15"))


def test_a_flight_after_midnight_means_leaving_the_evening_before():
    fixed = rides(FLYING.replace("11:15", "01:00"))
    assert "| 20:30 | Narita Express or Skyliner train to the airport (NRT)" in fixed.split("Day 3")[0]
    assert "Hotel night" not in fixed and "Souvenirs" not in fixed


def test_only_walking_back_to_the_hotel_is_free():
    text = day(1, ("Subway to Ginza", "300"), ("Return to hotel", "0"), ("Walk back to hotel", "0"), ("Stroll", "0"))
    fixed = price_rides(text, ["Tokyo,JP"])
    assert "| Return to hotel by public transport | 300 |" in fixed
    assert "| Walk back to hotel | 0 |" in fixed and "| Stroll | 0 |" in fixed


def test_the_plan_check_can_only_make_safe_corrections():
    text = timed_day(
        1,
        ("09:00", "Metro to Odaiba", 300),
        ("10:00", "Old Museum, Odaiba", 3500),
        ("13:00", "Lunch", 30),
        ("18:00", "Tower", 1000),
        ("22:00", "Hotel night: Inn", 1896),
    )
    row = {name: next(i for i, line in enumerate(text.splitlines()) if name in line) for name in ("Metro", "Old Museum", "Lunch", "Tower", "Hotel")}
    assert f"{row['Old Museum']} | 10:00 | Old Museum" in numbered(text) and "- | 22:00 | Hotel night" in numbered(text)
    reply = f"""Here you go:
{row['Old Museum']} | 10:30 | New Museum | 2100 | moved in 2024
{row['Lunch']} | 13:00 | Lunch | 800 | too cheap
{row['Tower']} | 23:30 | Tower | 1100 | small change, and after the hotel
{row['Metro']} | 09:00 | Metro to Odaiba | 9000000 | nonsense
{row['Hotel']} | 22:00 | Hotel night: Other | 5 | locked
999 | 10:00 | Nowhere | 5 | no such row"""
    fixed, changes = apply_corrections(text, reply)
    assert "| 10:30 | New Museum | 2100 |" in fixed and "| 13:00 | Lunch | 800 |" in fixed
    assert len(changes) == 2 and "Hotel night: Inn | 1896 |" in fixed and "| 18:00 | Tower | 1000 |" in fixed
    assert apply_corrections(text, "OK")[1] == []
    assert apply_corrections(text, f"{row['Tower']} | 18:00 | Lunch | 900 | already planned")[1] == []


def test_the_plan_check_is_applied_and_added_up(serpapi, replies):
    replies["check travel"][:] = ["OK"]
    plan("3 day Japan trip from Delhi")
    prompt = next(p for p in replies["prompts"] if "Check this itinerary" in p)
    number = next(line.split(" |")[0] for line in prompt.splitlines() if "| Temple |" in line)
    replies["check travel"][:] = [f"{number} | 09:00 | Open Temple | 700 | closed"]
    itinerary = plan("3 day Japan trip from Delhi")["itinerary"]
    assert "Open Temple | 700 |" in itinerary and "| Dinner at a local restaurant nearby | 1056 |" in itinerary


@pytest.mark.parametrize("reply", ["<limit>try again in 20s", "<error>", "Sorry, I cannot help"])
def test_the_plan_goes_out_at_once_if_the_check_fails(serpapi, replies, reply, monkeypatch):
    async def sleep(seconds):
        raise AssertionError("waited for the check")

    replies["check travel"][:] = [reply]
    monkeypatch.setattr("musafir.llm.asyncio.sleep", sleep)
    itinerary = plan("3 day Japan trip from Delhi")["itinerary"]
    assert "Temple | 5 |" in itinerary and "Trip total" in itinerary


def test_a_return_flight_too_early_for_the_train_counts_as_dearer():
    early, later = flight_option(76134, "09:15", "19:50"), flight_option(80000, "11:15", "17:55")
    for option in (early, later):
        option["flights"][0]["departure_airport"]["id"] = "NRT"
    assert live.options({"best_flights": [early, later]}, back=True) == [later, early]
    assert live.options({"best_flights": [early, later]}) == [early, later]


def test_known_closed_and_moved_places_are_fixed():
    text = day(1, ("Visit teamLab Borderless (Odaiba)", "3500"), ("Ride the Daikanransha Ferris wheel", "1200"))
    fixed = fix_places(text)
    assert "| Visit teamLab Borderless, Azabudai Hills | 3500 |" in fixed and "Daikanransha" not in fixed
    assert fix_places(fixed) == fixed
    row = next(i for i, line in enumerate(text.splitlines()) if "teamLab" in line)
    assert apply_corrections(text, f"{row} | 10:00 | Oedo Onsen Monogatari | 2500 | open")[1] == []


def test_the_way_back_on_a_round_trip_ticket_is_included():
    text = day(1, ("Express round-trip to Nikko", "5300"), ("Return to Tokyo (train)", "0"), ("Return to hotel", "0"))
    fixed = label_free(price_rides(text, ["Tokyo,JP"]))
    assert "Return to Tokyo (train), included in the round trip | Included |" in fixed
    assert "Return to hotel by public transport | 176 |" in fixed


def test_dates_and_travellers_are_not_made_up(serpapi, replies):
    replies["JSON"][:] = [replies["JSON"][0].replace('"days": 3', '"days": 3, "adults": 2')]
    state = plan("3 day Japan trip from Delhi")
    assert state["adults"] == 1 and state["start_date"] == ""
    state = plan("3 day Japan trip from Delhi for two in March")
    assert state["adults"] == 2 and state["start_date"] == "2027-03-01"


# Rows from a real plan.
UENO = timed_day(
    5,
    ("10:00", "Subway to Ueno Park", 200),
    ("13:00", "Lunch in Ueno", 1300),
    ("16:30", "Subway return to hotel", 200),
    ("18:00", "Dinner near hotel", 1500),
    ("20:00", "Taxi back to hotel", 2000),
    ("–", "Hotel night: HOTEL GRAPHY NEZU", 1896),
)
ROPPONGI = timed_day(
    4,
    ("15:30", "Subway to Tokyo Tower", 200),
    ("18:00", "Dinner in Roppongi", 1500),
    ("20:00", "Taxi back to hotel", 2000),
)


def test_no_ride_back_from_dinner_near_the_hotel():
    fixed = price_rides(UENO, ["Tokyo,JP"])
    assert "| 16:30 | Subway return to hotel | 200 |" in fixed
    assert "| 20:00 | Walk back to hotel | 0 |" in fixed and "Taxi" not in fixed
    walked = ROPPONGI.replace("Taxi back to hotel | 2000", "Return to hotel (walk) | 0")
    assert "| Public transport back to hotel | 200 |" in price_rides(walked, ["Tokyo,JP"])
    # Going out again after a rest does need a second ride.
    out = price_rides(UENO.replace("Dinner near hotel", "Dinner in Roppongi"), ["Tokyo,JP"])
    assert "| 20:00 | Public transport back to hotel | 200 |" in out


def test_city_rides_are_by_public_transport():
    assert "| 20:00 | Public transport back to hotel | 200 |" in price_rides(ROPPONGI, ["Tokyo,JP"])
    assert "Taxi back to hotel | 2000 |" in price_rides(ROPPONGI, ["Tokyo,JP"], taxi=True)
    late = ROPPONGI.replace("20:00", "23:45")
    assert "Taxi back to hotel | 2000 |" in price_rides(late, ["Tokyo,JP"])
    far = ROPPONGI.replace("Taxi back to hotel", "Taxi to Osaka")
    assert "Taxi to Osaka | 2000 |" in price_rides(far, ["Tokyo,JP", "Osaka,JP"])


def test_headings_say_when_the_traveller_arrives():
    text = FLYING.replace("## Day 1 – Dubai", "**Day 1 – Tokyo – Arrival**  ").replace(
        "## Day 2 – Dubai", "**Day 2 – Tokyo – First Evening**  "
    )
    fixed = rides(text)
    assert "**Day 1 – Delhi – Departure**  \n" in fixed
    assert "**Day 2 – Tokyo – First Evening – Arrival**  \n" in fixed
    same_day = airport_rides(text.replace("22:45", "07:00"), "Delhi", 600, ("NRT", "NRT"))
    assert "**Day 1 – Tokyo – Arrival**" in same_day and "First Evening**" in same_day


def test_missing_rides_are_added_and_needless_ones_dropped():
    text = timed_day(
        2,
        ("08:00", "Breakfast at hotel", 0),
        ("09:30", "Taxi to Burj Khalifa + At The Top ticket", 4500),
        ("13:00", "Lunch - food court", 800),
        ("16:30", "Return to hotel", 0),
        ("18:00", "Dinner - izakaya near hotel", 900),
        ("20:00-22:30", "Evening stroll in Asakusa", 0),
        ("23:00", "Hotel night: Inn", 1896),
    ) + timed_day(
        3,
        ("10:00", "Gardens by the Bay", 2500),
        ("18:30", "Light dinner at hotel lounge", 500),
        ("22:30", "Return to hotel", 0),
        ("23:00", "Hotel night: Inn", 1896),
    )
    fixed = price_rides(text, ["Dubai,AE"])
    assert "| Public transport to Burj Khalifa + At The Top ticket | 4500 |" in fixed
    second, third = fixed.split("## Day 3")
    assert "| 19:30 | Public transport from the hotel |" in second
    assert "| 22:45 | Public transport back to hotel |" in second
    assert "| 09:30 | Public transport from the hotel |" in third
    assert "22:30" not in third  # was at the hotel already


def test_check_in_is_added_after_landing():
    fixed = rides(FLYING.replace("| 15:00 | Check-in | 0 |\n", ""))
    assert fixed.count("| 15:40 | Check-in at hotel | 0 |") == 1 and "| 16:00 | Walk" in fixed


def test_a_long_journey_counts_as_dearer():
    kuwait, direct = flight_option(34317, "07:00", "17:55"), flight_option(38669, "07:40", "10:25")
    kuwait["total_duration"], direct["total_duration"] = 745, 255
    assert live.options({"best_flights": [kuwait, direct]}) == [direct, kuwait]


def test_the_plan_check_cannot_multiply_a_price_by_ten():
    text = timed_day(1, ("09:00", "Tower", 1500), ("12:00", "Lunch", 30))
    first = next(i for i, line in enumerate(text.splitlines()) if "Tower" in line)
    reply = f"{first} | 09:00 | Tower | 15000\n{first + 1} | 12:00 | Lunch | 900"
    fixed, _ = apply_corrections(text, reply)
    assert "| Tower | 1500 |" in fixed and "| Lunch | 900 |" in fixed


def test_hotels_in_the_next_city_are_left_out(monkeypatch):
    async def search(**params):
        rate = {"rate_per_night": {"extracted_lowest": 10}, "overall_rating": 4.5}
        return {"properties": [{"name": n, **rate} for n in ("Four Points Sharjah", "Creek Inn")]}

    monkeypatch.setattr(live, "search", search)
    found = asyncio.run(live.city_hotels("Dubai", None, None, "INR", 1, False))
    assert [hotel["name"] for hotel in found] == ["Creek Inn"]


@pytest.mark.parametrize("way", ["Ride to hotel (public transport)", "MRT to Gather House"])
def test_every_wording_of_the_way_back_counts_once(way):
    text = timed_day(
        2,
        ("09:30", "MRT to Chinatown", 158),
        ("19:30", "Dinner at Clarke Quay", 1900),
        ("20:30", way, 158),
        ("22:00", "Hotel night: Gather House on 65 South Bridge Road", 2557),
    )
    assert price_rides(text, ["Singapore,SG"]).count("158") == 2


def test_going_back_to_pack_needs_a_ride():
    text = timed_day(1, ("22:00", "Hotel night: Inn", 9)) + timed_day(
        2, ("10:00", "Metro to Dubai Mall", 180), ("14:30", "Free time / pack at hotel", 0)
    )
    fixed = price_rides(text, ["Dubai,AE"])
    assert fixed.index("back to hotel | 180 |") < fixed.index("pack at hotel")


def test_a_priced_meal_does_not_say_free():
    text = day(1, ("Dinner (free entry, meal cost omitted)", "0"))
    assert "| Dinner (about AED 60) | 1,440 |" in add_fares(text, unpriced(text), "AED 60 x 24")


def test_the_hotel_night_ends_the_day_and_its_name_counts_on_the_last_day():
    text = timed_day(
        1, ("10:00", "MRT to Chinatown", 200), ("22:30", "Tower", 9), ("00:00", "Hotel night: Gather House", 2557)
    ) + timed_day(
        2,
        ("10:00", "MRT to Orchard Road", 200),
        ("14:00", "Taxi back to Gather House & check-out", 900),
    )
    fixed = price_rides(text, ["Singapore,SG"])
    assert "| 23:59 | Hotel night" not in fixed and "| 22:30 | Hotel night: Gather House | 2557 |" in fixed
    assert fixed.split("## Day 2")[1].count("| 200 |") == 2  # there and back, once each


def test_the_plan_check_keeps_meals_and_adds_no_repeats():
    text = timed_day(
        1, ("17:00", "Visit Al\u2011Fahidi Fort", 100), ("19:00", "Dinner at Al Seef", 1300), ("21:00", "Souk", 0)
    )
    first = next(i for i, line in enumerate(text.splitlines()) if "Fort" in line)
    for reply in (f"{first + 1} | 19:00 | Dubai Frame | 350", f"{first + 2} | 21:00 | Visit Al-Fahidi Fort | 350"):
        assert apply_corrections(text, reply)[1] == []


def test_a_ticket_or_tour_bus_does_not_set_the_usual_fare():
    text = timed_day(
        1,
        ("10:00", "Gardens by the Bay", 1767),
        ("16:30", "Return to hotel", 0),
        ("18:30", "Night Safari (entry + tram)", 4370),
        ("22:30", "Return to hotel", 0),
        ("23:00", "Hotel night: Gather House", 2557),
    )
    fixed = price_rides(text, ["Singapore,SG"])
    assert fixed.count("| 176 |") == 4 and "| Night Safari (entry + tram) | 4370 |" in fixed
    bus = price_rides(text.replace("Gardens by the Bay", "Big Bus city loop"), ["Singapore,SG"])
    assert "| 440 |" in bus and bus.count("| 1767 |") == 1


def test_the_closed_pointe_in_dubai_is_dropped():
    text = timed_day(5, ("11:30", "Stroll at The Pointe", 0), ("13:00", "Lunch at Vantage Point", 900))
    assert "Pointe" not in fix_places(text) and "Vantage Point" in fix_places(text)


def test_a_meal_with_its_cost_not_included_gets_a_price():
    text = day(1, ("Dinner at Al Mahara (cost not included)", "0"))
    assert "| Dinner at Al Mahara (about AED 60) | 1,440 |" in add_fares(text, unpriced(text), "AED 60 x 24")
    assert unpriced(day(1, ("Lunch (included in the tour)", "0"))) == []


def test_a_ride_to_a_walk_or_an_entrance_costs_the_usual_fare():
    text = timed_day(
        1,
        ("09:30", "Public transport to Little India for a cultural walk", 0),
        ("11:00", "Walk to the metro museum", 0),
        ("16:00", "Taxi to Night Safari entrance", 1900),
        ("20:30", "Return to hotel", 0),
        ("22:00", "Hotel night: Gather House", 2557),
    )
    fixed = price_rides(text, ["Singapore,SG"])
    assert fixed.count("| 176 |") == 3 and "1900" not in fixed
    assert "| Walk to the metro museum | 0 |" in fixed


def test_a_hotel_breakfast_needs_no_ride():
    text = timed_day(1, ("09:00", "Morning leisure / hotel breakfast", 0), ("22:00", "Hotel night: Inn", 9))
    assert "transport" not in price_rides(text, ["Dubai,AE"])


def test_the_plan_check_cannot_multiply_a_price():
    text = timed_day(5, ("10:30", "Visit Dubai Frame", 1500))
    row = next(i for i, line in enumerate(text.splitlines()) if "Frame" in line)
    assert apply_corrections(text, f"{row} | 10:30 | Visit Dubai Frame | 7000")[1] == []
    assert len(apply_corrections(text, f"{row} | 10:30 | Visit Dubai Frame | 3000")[1]) == 1


@pytest.fixture
def slow(serpapi, replies, monkeypatch):
    """Live searches that take longer than the itinerary."""
    fast = live.search

    async def search(**params):
        await asyncio.sleep(0.3)
        return await fast(**params)

    monkeypatch.setattr(live, "search", search)
    monkeypatch.setattr(agents, "SOON", 0)
    replies["JSON"][0] = replies["JSON"][0].replace('"days"', '"flight_hours": 9, "days"')
    return replies


def shown(message, sessions=None):
    """What the page gets, in order, and the result."""
    sections = []

    async def run():
        service = sessions or InMemorySessionService()
        result = await run_travel_agent(service, "web", message, None, lambda *s: sections.append(s))
        await asyncio.gather(*saving)
        saved = await service.get_session(app_name="musafir", user_id="web", session_id=result["thread_id"])
        return result, saved.state

    return sections, *asyncio.run(run())


def test_the_plan_is_shown_before_the_live_prices_arrive(slow):
    sections, result, saved = shown("3 day Japan trip from Delhi")
    plans = [text for name, text in sections if name == "itinerary"]
    assert len(plans) == 2
    draft, final = plans
    assert "flight and hotel prices and the total are estimates" in draft
    assert "Museum" in draft and "71000" not in draft and "Trip total" in draft
    names = [name for name, _ in sections]
    assert names.index("itinerary") < max(i for i, n in enumerate(names) if n == "flight_results")
    # The same final plan as when the searches are fast.
    assert "20:10 | Flight: Delhi to Tokyo, lands at 07:45 the next day local time | 71000" in final
    assert "Museum" not in final and "Hotel night: Inn Tokyo | 5200" in final
    assert "First version" not in result["answer"] and "Looking up" not in result["answer"]
    assert saved["itinerary"] == result["itinerary"] == final and "draft" not in saved
    prompt = next(p for p in slow["prompts"] if "Create ONLY a day-by-day" in p)
    assert "leaves at 21:00 on the last day" in prompt and "your hotel" in prompt
    assert "lands at" in prompt  # from the usual flight time
    assert sum("Create ONLY a day-by-day" in p for p in slow["prompts"]) == 1
    assert not agents.searching


def test_the_estimates_stay_when_a_slow_search_fails(slow, monkeypatch):
    async def search(**params):
        await asyncio.sleep(0.2)
        raise RuntimeError

    monkeypatch.setattr(live, "search", search)
    sections, result, _ = shown("3 day Japan trip from Delhi")
    assert sum(name == "itinerary" for name, _ in sections) == 2
    assert "FLIGHTS" in result["answer"] and "HOTELS" in result["answer"]
    assert "flight details are AI estimates" in result["answer"]
    assert "First version" not in result["answer"] and "Looking up" not in result["answer"]


def test_a_draft_that_expected_a_much_later_landing_is_written_again(slow):
    slow["JSON"][0] = slow["JSON"][0].replace('"flight_hours": 9', '"flight_hours": 40')
    slow["day-by-day"].append(slow["day-by-day"][0].replace("Temple", "Palace"))
    _, result, _ = shown("3 day Japan trip from Delhi")
    assert "Palace" in result["itinerary"] and "Temple" not in result["itinerary"]
    prompts = [p for p in slow["prompts"] if "Create ONLY a day-by-day" in p]
    assert len(prompts) == 2 and "These are real flights" in prompts[1]
    assert "your hotel" not in prompts[1]


def test_only_a_much_earlier_landing_needs_a_new_draft():
    # The guess of 14 h 30 min (local clocks) lands at 21:30 on Day 1.
    assert not lands_much_earlier(14 * 60 + 25, 22 * 60 + 45, 14 * 60 + 30)  # the next day
    assert not lands_much_earlier(12 * 60, 8 * 60, 14 * 60 + 30)  # 20:00, an evening
    assert lands_much_earlier(5 * 60, 6 * 60, 14 * 60 + 30)  # 11:00, most of a day
    assert lands_much_earlier(5 * 60, 6 * 60, None)


# What Groq really answered.
DAILY = (
    "Rate limit reached for model `openai/gpt-oss-20b` on requests per day (RPD): "
    "Limit 100, Used 100, Requested 1. Please try again in 14m24s."
)


@pytest.fixture
def used_up(replies, monkeypatch):
    """Models in this set have no requests left today. Nothing may wait for them."""
    models, calls, answer = set(), [], LiteLLMClient.acompletion

    async def acompletion(self, model, messages, tools, **kwargs):
        calls.append(model)
        if model in models:
            raise litellm.RateLimitError(DAILY, "groq", model)
        return await answer(self, model, messages, tools, **kwargs)

    real_sleep = asyncio.sleep

    async def sleep(seconds, *args):
        assert seconds < 1, "waited for a daily limit"
        await real_sleep(seconds, *args)

    monkeypatch.setattr(LiteLLMClient, "acompletion", acompletion)
    monkeypatch.setattr("asyncio.sleep", sleep)
    return models, calls


def test_the_main_model_answers_when_the_fast_one_is_used_up(used_up):
    models, calls = used_up
    models.add(FAST_MODEL)
    assert "SUMMARY" in plan("3 days in Dubai")["answer"]
    assert calls[:2] == [FAST_MODEL, MAIN_MODEL]


def test_the_page_says_so_when_both_models_are_used_up(used_up, monkeypatch):
    models, calls = used_up
    models.update({FAST_MODEL, MAIN_MODEL})
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: asyncio.sleep(0))
    with TestClient(app.app) as client:
        real, app.app.state.sessions = app.app.state.sessions, InMemorySessionService()
        response = client.post("/api/travel", json={"message": "3 days in Dubai"})
        app.app.state.sessions = real
    last = json.loads(response.text.splitlines()[-1])
    assert not last["success"] and "Today's free AI requests are used up" in last["error"]
    assert calls == [FAST_MODEL, MAIN_MODEL]  # no retries


def test_the_page_says_so_when_a_nested_step_runs_out(used_up, replies, monkeypatch):
    async def fails(*args):
        from google.adk.workflow._errors import DynamicNodeFailError

        inner = DynamicNodeFailError(message="x", error=app.OutOfRequests("x"), error_node_path="a")
        raise DynamicNodeFailError(message="x", error=inner, error_node_path="b")

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: asyncio.sleep(0))
    monkeypatch.setattr(app, "run_travel_agent", fails)
    with TestClient(app.app) as client:
        response = client.post("/api/travel", json={"message": "3 days in Dubai"})
    assert "Today's free AI requests are used up" in response.text


JAPAN = ["Tokyo,JP", "Osaka,JP", "Kyoto,JP"]


def city_day(number, title, *rows):
    return timed_day(number, *rows).replace(timed_day(number).split("\n")[0], f"**Day {number} – {title}**")


def three_cities():
    """The moves of a real plan: Day 5 sleeps in the wrong city, and Day 6 starts there."""
    night = ("22:30", "Hotel night: your hotel", 3000)
    return (
        city_day(1, "Tokyo – Highlights", ("07:00", "OUTBOUND FLIGHT: Delhi to Tokyo", 9), night)
        + city_day(2, "Tokyo → Osaka – Arrival", ("09:30", "Shinkansen Tokyo → Osaka", 7980), night)
        + city_day(
            3, "Osaka → Kyoto – Day Trip",
            ("08:30", "Train Osaka → Kyoto", 1710), ("16:00", "Return train Kyoto → Osaka", 1710),
            ("18:30", "Dinner in Osaka", 1500), night,
        )
        + city_day(
            4, "Kyoto – Exploration", ("08:30", "Breakfast at hotel", 0),
            ("09:30", "Metro to Arashiyama", 200), ("18:00", "Dinner in Gion", 1500), night,
        )
        + city_day(5, "Kyoto – Departure", ("08:30", "Breakfast at hotel", 0),
                   ("21:00", "RETURN FLIGHT: Kyoto to Delhi", 0))
    )


def test_a_day_sleeps_where_its_rides_end():
    fixed = join_cities(three_cities(), JAPAN, "Kyoto")
    assert "Day 3 – Osaka – Day trip to Kyoto" in fixed
    assert "| 09:00 | Train Osaka → Kyoto | 0 |\n| 09:30 | Metro to Arashiyama" in fixed
    assert join_cities(fixed, JAPAN, "Kyoto") == fixed
    hotels = [{"name": f"Inn {c}", "city": c, "rate": 100} for c in ("Tokyo", "Osaka", "Kyoto")]
    nights = re.findall(r"Hotel night: Inn (\w+)", live.apply_hotels(fixed, hotels))
    assert nights == ["Tokyo", "Osaka", "Osaka", "Kyoto"]


def test_the_last_night_is_near_the_airport_of_the_flight_home():
    fixed = join_cities(three_cities(), JAPAN, "Tokyo")
    day_4 = fixed[fixed.index("Day 4") : fixed.index("Day 5")]
    assert day_4.startswith("Day 4 – Kyoto → Tokyo")
    assert "| 17:00 | Train Kyoto → Tokyo | 0 |" in day_4 and "Gion" not in day_4
    assert day_4.count("Hotel night") == 1
    assert "Day 5 – Tokyo – Departure" in fixed


@pytest.mark.parametrize("cities", [["Tokyo,JP"], []])
def test_a_trip_to_one_city_keeps_its_plan(cities):
    assert join_cities(three_cities(), cities, "Tokyo") == three_cities()


def test_a_flight_between_countries_is_not_made_a_train():
    text = city_day(1, "Dubai – Arrival", ("22:00", "Hotel night: A", 1)) + city_day(
        2, "Tokyo – Sights", ("10:00", "Temple", 1), ("22:00", "Hotel night: B", 1)
    )
    assert join_cities(text, ["Dubai,AE", "Tokyo,JP"], "Tokyo") == text


@pytest.mark.parametrize(
    "airports, city",
    [({"tokyo": "NRT", "osaka": "KIX", "kyoto": "KIX"}, "Kyoto"),
     ({"tokyo": "NRT", "osaka": "KIX"}, "Osaka"), ({"tokyo": "NRT"}, "Tokyo"), ({}, "Kyoto")],
)
def test_the_flight_home_leaves_from_the_last_city_with_an_airport(airports, city):
    assert agents.flies_from(JAPAN, airports) == city


def test_the_search_flies_home_from_osaka_after_tokyo_osaka_and_kyoto(serpapi, replies):
    replies["JSON"][:] = [
        '{"request": "5 day Japan trip", "city": "Tokyo,JP", "days": 5, "from_city": "Delhi,IN", '
        '"cities": ["Tokyo,JP", "Osaka,JP", "Kyoto,JP"], "start_date": "2027-03-01", '
        '"currency": "INR", "airports": {"Delhi": "DEL", "Tokyo": "HND,NRT", "Osaka": "KIX"}}'
    ]
    replies["day-by-day"][:] = [three_cities()]
    itinerary = plan("5 day Japan trip from Delhi")["itinerary"]
    legs = next(s["multi_city_json"] for s in serpapi if "multi_city_json" in s)
    assert json.loads(legs)[1]["departure_id"] == "KIX"
    assert "Flight: Osaka to Delhi" in itinerary and "Train Kyoto → Osaka" in itinerary


def test_a_long_ride_to_the_airport_starts_earlier():
    text = timed_day(1, ("08:00", "Breakfast at hotel", 0), ("18:00", "Flight: Tokyo to Delhi", 0))
    near = airport_rides(text, "Delhi", None, ("HND", "HND"))
    far = airport_rides(text, "Delhi", None, ("HND", "HND"), ride=120)
    assert "| 14:15 | Keikyu train or monorail to the airport (HND) |" in near
    assert "| 13:00 | Train or bus to the airport (HND) |" in far


def test_no_advice_to_buy_a_pass():
    summary = (
        "**Trip Summary**\nSee Tokyo. Buy a JR Pass. Then fly home.\n\n"
        "- Purchase a 7-day Japan Rail Pass online.\n- Pack a jacket for the mountain pass."
    )
    assert drop_pass_advice(summary) == (
        "**Trip Summary**\nSee Tokyo. Then fly home.\n\n- Pack a jacket for the mountain pass."
    )


def test_a_second_outbound_flight_keeps_its_own_fare(serpapi, replies):
    replies["JSON"][:] = [
        '{"request": "4 day Thailand trip", "city": "Bangkok,TH", "days": 4, "from_city": "Delhi,IN", '
        '"cities": ["Bangkok,TH", "Phuket,TH"], "start_date": "2027-03-01", "currency": "INR", '
        '"airports": {"Delhi": "DEL", "Bangkok": "BKK", "Phuket": "HKT"}}'
    ]
    night = ("22:00", "Hotel night: your hotel", 1)
    replies["day-by-day"][:] = [
        city_day(1, "Bangkok – Arrival", ("07:00", "OUTBOUND FLIGHT: Delhi to Bangkok", 9), night)
        + city_day(2, "Bangkok – Temples", ("09:00", "Wat Arun", 5), night)
        + city_day(3, "Bangkok → Phuket – Beach", ("08:00", "Breakfast at hotel", 0),
                   ("11:00", "OUTBOUND FLIGHT: Bangkok to Phuket", 12000), ("15:00", "Beach", 0), night)
        + city_day(4, "Phuket – Departure", ("21:00", "RETURN FLIGHT: Phuket to Delhi", 0))
    ]
    itinerary = plan("4 day Thailand trip from Delhi")["itinerary"]
    assert itinerary.count("71000") == 1
    assert "| 11:00 | Flight: Bangkok to Phuket | 12000 |" in itinerary
    assert "| 08:15 | Airport Rail Link train to the airport (BKK) | 180 |" in itinerary
    assert "Hotel night: Inn Phuket" in itinerary


RAJASTHAN = ["Jaipur,IN", "Udaipur,IN"]


@pytest.mark.parametrize("cost", [2500, 0])
def test_a_car_to_the_next_city_is_not_a_city_bus(cost):
    row = "Private car hire Jaipur → Udaipur (6 h)"
    text = city_day(1, "Jaipur → Udaipur – Journey", ("08:00", row, cost), ("14:30", "Check-in at hotel", 0),
                    ("22:00", "Hotel night: A B", 9)).replace("## ", "")
    assert f"| 08:00 | {row} | {cost} |" in price_rides(text, RAJASTHAN)
    assert "from the hotel" not in price_rides(text, RAJASTHAN)
    assert bool(fare_rides(text, RAJASTHAN)) == (cost == 0)  # then its fare is asked for


@pytest.mark.parametrize(
    "activity, moves",
    [("Taxi Jaipur → Udaipur", True), ("Drive to Udaipur (6 h)", True), ("Taxi to Udaipur City Palace", False),
     ("Taxi back to hotel", False)],
)
def test_moves_city(activity, moves):
    assert moves_city(activity, RAJASTHAN) == moves


def test_rides_cost_less_in_india_than_in_japan():
    text = timed_day(1, ("10:00", "Metro to the fort", 0), ("18:00", "Flight: Jaipur to Delhi", 0))
    assert "| 10:00 | Metro to the fort | 70 |" in price_rides(text, RAJASTHAN)
    assert "| 10:00 | Metro to the fort | 176 |" in price_rides(text, ["Tokyo,JP"])
    assert "(JAI) | 280 |" in airport_rides(text, "Delhi", None, ("JAI", "JAI"), cities=RAJASTHAN)


def test_a_sight_is_not_moved_into_the_evening_by_a_late_landing():
    text = timed_day(1, ("09:55", "Flight: Delhi to Bangkok", 9), ("16:50", "Visit Grand Palace", 500),
                     ("20:00", "Dinner in Chinatown", 400), ("22:00", "Hotel night: A", 9))
    ridden = airport_rides(text, "Delhi", 355, ("BKK", "BKK"))
    assert "Grand Palace" not in ridden and "Dinner in Chinatown" in ridden


def test_a_domestic_trip_has_no_time_difference(serpapi, replies):
    replies["JSON"][:] = [
        '{"request": "3 day Goa trip", "city": "Goa,IN", "days": 3, "from_city": "Mumbai,IN", '
        '"start_date": "2027-03-01", "currency": "INR", "flight_hours": 0, '
        '"airports": {"Mumbai": "BOM", "Goa": "GOI"}}'
    ]
    state = plan("3 day Goa trip from Mumbai")
    assert "Time difference" not in state["answer"] and state["flight_hours"] == 2


def way(hours=4.5, km=280, fare=800, mode="train"):
    return {"mode": mode, "km": km, "hours": hours, "fare": fare}


@pytest.fixture
def jaipur(serpapi, replies):
    """A short domestic trip that the model still plans with flights."""
    trip = {
        "request": "3 day Jaipur trip from Delhi", "city": "Jaipur,IN", "days": 3, "from_city": "Delhi,IN",
        "start_date": "2027-03-01", "currency": "INR", "airports": {"Delhi": "DEL", "Jaipur": "JAI"},
        "by_land": {"there": way(), "back": way()},
    }
    replies["JSON"][:] = [json.dumps(trip)]
    night = ("22:00", "Hotel night: your hotel", 1)
    replies["day-by-day"][:] = [
        city_day(1, "Jaipur – Arrival", ("07:00", "OUTBOUND FLIGHT: Delhi to Jaipur", 5000),
                 ("09:00", "Hawa Mahal", 200), ("10:00", "Check-in at hotel", 0), ("15:00", "City Palace", 700), night)
        + city_day(2, "Jaipur – Forts", ("09:00", "Amber Fort", 500), night)
        + city_day(3, "Jaipur – Departure", ("09:00", "Bapu Bazaar", 100), ("16:30", "Late tea", 90),
                   ("18:00", "Train Jaipur to Delhi", 5), ("21:00", "RETURN FLIGHT: Jaipur to Delhi", 0))
    ]
    return trip


def test_a_short_domestic_trip_goes_by_train(jaipur, serpapi, replies):
    state = plan("3 day Jaipur trip from Delhi")
    itinerary, answer = state["itinerary"], state["answer"]
    assert "| 07:00 | Train: Delhi → Jaipur, arrives about 11:30 | 800 |" in itinerary
    assert "| 17:00 | Train: Jaipur → Delhi, arrives about 21:30 | 800 |" in itinerary
    assert "FLIGHT" not in itinerary.upper() and "airport" not in itinerary.lower()
    assert "Hawa Mahal" not in itinerary and "Late tea" not in itinerary and "City Palace" in itinerary
    assert "| 12:15 | Check-in at hotel" in itinerary and "from the station to the hotel" in itinerary
    assert itinerary.count("Hotel night: Inn Jaipur") == 2
    assert not [s for s in serpapi if s["engine"] == "google_flights"]
    assert "**By train**" in answer and "Travel Information" in answer and "AI estimates" in answer
    assert "Google Flights" not in answer
    prompt = next(p for p in replies["prompts"] if "Create ONLY a day-by-day" in p)
    assert "not by air" in prompt and "OUTBOUND FLIGHT" not in prompt


@pytest.mark.parametrize("message", ["3 day Jaipur trip from Delhi by flight", "Fly me to Jaipur from Delhi for 3 days"])
def test_the_user_can_still_fly(jaipur, serpapi, message):
    assert "Flight: Delhi to Jaipur" in plan(message)["itinerary"]
    assert [s for s in serpapi if s["engine"] == "google_flights"]


def test_a_follow_up_can_change_to_flights(jaipur, serpapi):
    assert plan("3 day Jaipur trip from Delhi", "go by flight instead")["land"] is None


def test_a_train_that_takes_too_long_is_explained(jaipur, replies):
    jaipur["by_land"] = {"there": way(30, 2000), "back": way(30, 2000)}
    replies["JSON"][:] = [json.dumps(jaipur)]
    answer = plan("3 day trip from Delhi by train")["answer"]
    assert "You asked to go by train" in answer and "this plan flies" in answer


@pytest.mark.parametrize(
    "journey, asked, domestic, minutes",
    [
        (way(), "", True, 270),
        (way(11, 590), "", True, None),  # Mumbai to Goa
        (way(11, 590), "train", True, 660),
        (way(4, 590, mode="car"), "", True, None),  # too fast to be true
        (way(5, 350, mode="bus"), "", False, None),  # another country
        (way(), "flight", True, None),
        (way("soon"), "", True, None),
        (None, "train", True, None),
    ],
)
def test_choose_land(journey, asked, domestic, minutes):
    land = choose_land(journey, asked, domestic, 1, "INR", ["Jaipur,IN"])
    assert (land and land["minutes"]) == minutes


def test_land_fares_are_for_the_group_and_believable():
    assert choose_land(way(), "", True, 5, "INR", [])["fare"] == 4000
    assert choose_land(way(5, 280, 5000, "car"), "", True, 5, "INR", [])["fare"] == 10000
    assert choose_land(way(5, 280, 9), "", True, 1, "INR", ["Jaipur,IN"])["fare"] == 1760


@pytest.mark.parametrize(
    "messages, mode",
    [
        (("3 days in Jaipur by train",), "train"), (("a road trip to Agra",), "car"),
        (("take a bus to Jaipur",), "bus"), (("with flights and hotels",), "flight"),
        (("go by flight instead", "Jaipur by train"), "flight"), (("3 days in Jaipur",), ""),
        (("fly instead of taking the train",), "flight"), (("by train, no flights",), "train"),
    ],
)
def test_asked_mode(messages, mode):
    assert asked_mode(*messages) == mode


def test_the_models_own_station_rides_are_replaced(jaipur, replies):
    night = ("22:00", "Hotel night: your hotel", 1)
    replies["day-by-day"][:] = [
        city_day(1, "Jaipur – Arrival", ("12:15", "Arrive at Jaipur Railway Station, take auto-rickshaw", 150),
                 ("13:30", "Amber Fort", 550), night)
        + city_day(2, "Jaipur – Departure", ("10:00", "Jal Mahal", 0),
                   ("13:00", "Auto-rickshaw to Jaipur Railway Station for departure train", 150),
                   ("15:45", "End of planned activities", 0))
    ]
    itinerary = plan("2 day Jaipur trip from Delhi")["itinerary"]
    assert "Railway Station" not in itinerary and "End of planned" not in itinerary
    assert "| 12:15 | Check-in at hotel" in itinerary and "Jal Mahal" in itinerary


def test_a_fare_with_a_currency_sign_is_read():
    assert choose_land(way(fare="₹1,500"), "", True, 1, "INR", [])["fare"] == 1500



# ---------- Hostels, meals and rides by distance ----------


def test_a_hostel_is_only_booked_if_asked_for(monkeypatch):
    def place(name, rate, description=None):
        return {"name": name, "type": "hotel", "overall_rating": 4.6, "description": description,
                "rate_per_night": {"extracted_lowest": rate}}

    everything = [
        place("Whoopers Boutique Hotel", 1420, "Laid-back hostel offering a pool"), place("The Hosteller", 1610),
        place("goSTOPS Baga", 1458, "Bright dorms & private rooms"), place("Vibes Inn", 644), place("Sea Inn", 1967),
    ]

    async def search(**params):
        return {"properties": everything}

    def names(**options):
        found = asyncio.run(live.city_hotels("Goa", None, None, "INR", 1, False, **options))
        return [hotel["name"] for hotel in found]

    monkeypatch.setattr(live, "search", search)
    assert names() == ["Sea Inn"]
    assert "Whoopers Boutique Hotel" in names(hostel=True)
    everything.pop()
    assert len(names()) == 3  # better a hostel than nothing


@pytest.mark.parametrize("message, asked", [
    ("Goa trip in a hostel", True), ("backpacking in Goa", True), ("Goa trip, no hostels please", False), ("Goa trip", False),
])
def test_asks_for_a_hostel(message, asked):
    assert live.asks_hostel(message) == asked


def test_what_google_says_about_a_hotel():
    about = live.about({
        "gps_coordinates": {"latitude": 15.6, "longitude": 73.7}, "amenities": ["Free breakfast"],
        "nearby_places": [{"name": "Goa Dabolim International Airport", "transportations": [
            {"type": "Taxi", "duration": "1 hr 16 min"}, {"type": "Public transport", "duration": "2 hr"}]}],
    })
    assert about == {"at": [15.6, 73.7], "breakfast": True,
                     "airports": {"Goa Dabolim International Airport": {"taxi": 76, "public": 120}}}
    assert live.about({}) == {"at": None, "breakfast": False, "airports": {}}


GOA = ["Goa,IN"]
INN = [{"name": "Sea Inn", "city": "Goa", "at": [15.600, 73.745], "breakfast": False}]
SPOTS = {"Fort Aguada": [[15.492, 73.774]], "Colva Beach": [[15.277, 73.913]], "Chapora Fort": [[15.606, 73.738]],
         "Candolim Market": [[15.518, 73.763]]}
SLEEP = ("22:00", "Hotel night: Sea Inn", 967)


def goa_day(*rows):
    """A second day in Goa, after a night in the hotel."""
    return city_day(1, "Goa", ("15:00", "Check-in at hotel", 0), SLEEP) + city_day(2, "Goa", *rows)


def second(text):
    return text.split("**Day 2")[1]


def test_airport_rides_use_googles_time_from_the_hotel():
    text = city_day(1, "Goa", ("13:55", "Flight: Mumbai to Goa", 8476), ("17:10", "Check-in at hotel", 0), SLEEP) + city_day(
        2, "Goa", ("09:00", "Beach", 0), ("14:35", "Flight: Goa to Mumbai", 0))

    def rides(**ways):
        return airport_rides(text, "Mumbai", 75, ("GOI", "GOI"), early=120, cities=GOA, real=(ways, ways))

    far = rides(taxi=76, public=172)
    assert "| 16:10 | Taxi from the airport (GOI) to the city | 1560 |" in far
    assert "| 17:26 | Check-in at hotel" in far and "| 11:15 | Taxi to the airport (GOI) | 1560 |" in far
    assert "| 11:50 | Public transport to the airport (GOI) | 280 |" in rides(taxi=31, public=44)


def test_every_free_midday_and_evening_has_a_meal():
    text = goa_day(("09:00", "Fort", 200), ("16:00", "Beach", 0), SLEEP) + city_day(
        3, "Goa", ("09:00", "Lunch box class", 900), ("11:15", "Taxi to the airport (GOI)", 1500), ("16:35", "Flight: Goa to Mumbai", 0))
    fixed = add_meals(text.replace("Lunch box class", "Market"), GOA, 1, INN)
    assert "| 19:00 | Dinner near the hotel | 422 |" in fixed.split("**Day 2")[0]
    day = second(fixed).split("**Day 3")[0]
    assert "| 08:15 | Breakfast at hotel | 176 |" in day
    assert "| 12:30 | Lunch at a local restaurant nearby | 282 |" in day and "| 19:00 | Dinner" in day
    assert "| 12:30 | Lunch at the airport | 282 |" in fixed and fixed.count("Dinner") == 2
    assert add_meals(fixed, GOA, 1, INN) == fixed  # nothing twice


def test_no_meal_during_a_flight_or_train_but_a_car_can_stop():
    train = city_day(1, "Jaipur", ("07:00", "Train: Delhi → Jaipur, arrives about 14:45", 900), ("15:00", "Fort", 200), SLEEP)
    assert "Lunch" not in add_meals(train, ["Jaipur,IN"], 1, [])
    car = city_day(1, "Jaipur → Udaipur", ("08:00", "Private car Jaipur → Udaipur", 6000), ("14:30", "Check-in at hotel", 0), SLEEP)
    assert "| 12:30 | Lunch stop on the way |" in add_meals(car, RAJASTHAN, 1, [])


def test_added_meals_cost_what_the_others_do_and_breakfast_follows_the_hotel():
    text = goa_day(("08:00", "Breakfast at hotel (included)", 0), ("12:30", "Lunch at a café", 500), SLEEP) + city_day(
        3, "Goa", ("09:00", "Fort", 0), ("13:00", "Lunch at a shack", 5000), SLEEP)
    fixed = add_meals(text, GOA, 1, INN)
    assert "| Breakfast at hotel | 176 |" in second(fixed) and "(included)" not in fixed
    free = add_meals(text.replace("Hotel night: Sea Inn", "Hotel night: Free Inn"), GOA, 1, [INN[0] | {"name": "Free Inn", "breakfast": True}])
    assert free.count("| Breakfast at hotel (included) | 0 |") == 2
    odd = goa_day(("12:30", "Lunch at a café", 500), SLEEP) + city_day(3, "Goa", ("12:30", "Lunch", 480), SLEEP) + city_day(
        4, "Goa", ("12:30", "Lunch at a shack", 5000), SLEEP)
    assert "| Lunch at a shack | 500 |" in add_meals(odd, GOA, 1, INN)


def test_the_list_of_places_is_read_and_removed():
    text, places = read_places(goa_day(SLEEP) + "\n**PLACES**\n- Fort Aguada: 15.492, 73.774\nCity Palace: 26.9, 75.8\nCity Palace: 24.5, 73.6")
    assert places == {"Fort Aguada": [[15.492, 73.774]], "City Palace": [[26.9, 75.8], [24.5, 73.6]]}
    assert "PLACES" not in text and "15.492" not in text and "Hotel night" in text
    assert read_places("no list") == ("no list", {})


def test_travel_follows_the_distance():
    assert travel(0.8, 1, 1, False) == ("Walk", 15, 0)
    assert travel(5, 0.4, 2, False) == ("Public transport", 25, 1.6)
    assert travel(47, 0.4, 1, False)[:2] == ("Taxi", 85)  # not two hours on a bus
    assert travel(47, 1, 1, False)[0] == "Public transport"  # taxis are dear there


def test_a_long_ride_costs_and_takes_more():
    text = goa_day(("13:00", "Public transport to Colva Beach", 70), ("13:30", "Relax on Colva Beach", 0),
                   ("21:00", "Public transport back to hotel", 70), SLEEP)
    day = second(follow(text, SPOTS, INN, GOA))
    out = re.search(r"\| (\d+:\d+) \| Taxi to Colva Beach \| (\d+) \|", day)
    assert out[1] < "12:15" and 1500 < int(out[2]) < 2500
    assert "Taxi back to hotel" in day and "| 22:00 | Hotel night" not in day  # home later than planned


def test_a_missing_ride_between_two_places_is_added_once():
    text = goa_day(("09:00", "Public transport from the hotel", 70), ("09:15", "Auto-rickshaw to Fort Aguada", 300),
                   ("10:00", "Fort Aguada (entry)", 200), ("13:00", "Lunch at Candolim Market", 500),
                   ("15:00", "Public transport back to hotel", 70), SLEEP)
    day = second(follow(text, SPOTS, INN, GOA))
    assert "from the hotel" not in day and day.count("Fort Aguada |") == 1
    assert re.search(r"Public transport to Candolim Market \| 70 \|\n\| 13:00 \| Lunch at Candolim Market", day)


def test_a_place_with_the_same_name_in_another_city_is_not_visited():
    places = SPOTS | {"City Palace": [[24.576, 73.683]]}
    text = goa_day(("09:00", "Public transport to Fort Aguada", 70), ("10:00", "Fort Aguada", 0), ("12:00", "City Palace", 0), SLEEP)
    assert "to City Palace" not in follow(text, places, INN, GOA)


def test_what_no_longer_fits_before_the_flight_is_dropped():
    text = goa_day(("09:30", "Public transport to Colva Beach", 70), ("10:00", "Relax on Colva Beach", 0),
                   ("11:15", "Taxi to the airport (GOI)", 1500), ("14:35", "Flight: Goa to Mumbai", 0))
    day = second(follow(text.replace("09:30", "10:15").replace("10:00", "10:45"), SPOTS, INN, GOA))
    times = re.findall(r"(?m)^\| (\d+:\d+)", day)
    assert times == sorted(times) and "| 11:15 | Taxi to the airport" in day


def test_rides_stay_as_they_are_without_positions():
    text = goa_day(("09:00", "Public transport to Fort Aguada", 70), ("10:00", "Fort Aguada", 0),
                   ("20:00", "Public transport back to hotel", 70), SLEEP)
    assert follow(text, {}, [], GOA) == text


def test_the_plan_never_shows_the_coordinates(serpapi, replies):
    replies["day-by-day"][0] += "\nPLACES\nTemple: 35.71, 139.79"
    state = plan("3 day Japan trip from Delhi")
    assert state["places"] == {"Temple": [[35.71, 139.79]]} and "35.71" not in state["answer"]


def test_the_hotels_own_name_is_the_hotel():
    """Rows of a real plan: the model names the hotel and writes "site → Hotel"."""
    inn = {"name": "Ambay Villa, A Luxury Stay", "city": "Udaipur", "rate": 1541, "at": [24.58, 73.70], "breakfast": True}
    text = city_day(1, "Udaipur", ("13:30", "Check‑in Ambay Villa", 0), ("14:30", "Lunch at Ambay Villa", 350),
                    ("15:30", "Fort", 600), ("18:00", "Public transport site → Hotel", 70), ("18:30", "Dinner at Ambay Villa", 350),
                    ("22:00", "Hotel night: Ambay Villa", 1))
    text = live.apply_hotels(text, [inn])
    assert "| Check‑in at hotel |" in text and "Lunch at the hotel" in text and "Dinner at the hotel" in text
    assert "Hotel night: Ambay Villa, A Luxury Stay | 1541" in text
    fixed = follow(price_rides(text, ["Udaipur,IN"]), {"Fort": [[24.62, 73.70]]}, [inn], ["Udaipur,IN"])
    assert fixed.count("back to hotel") == 1 and "to the hotel" not in fixed and "→" not in fixed


@pytest.mark.parametrize("row, name", [
    ("Check‑in at Whoopers Hotel, Anjuna (free)", "Check‑in at hotel"), ("Check-out Ambay Villa", "Check-out from the hotel"),
    ("Check-in at Sea Inn, lunch", "Check-in at the hotel, lunch"), ("Check-in and walk to the fort", "Check-in and walk to the fort"),
    ("Check‑out, store luggage at hotel (free)", "Check‑out, store luggage at hotel (free)"),
])
def test_check_in_names_no_other_hotel(row, name):
    text = live.apply_hotels(goa_day(("09:00", row, 0), SLEEP), [INN[0] | {"rate": 967}])
    assert f"| 09:00 | {name} | 0 |" in text


def test_a_drive_is_a_ride():
    text = goa_day(("09:30", "Drive to Fort Aguada", 300), ("10:30", "Fort Aguada", 0), ("12:30", "Lunch", 300), SLEEP)
    day = second(follow(price_rides(text, GOA), SPOTS, INN, GOA))
    assert re.search(r"Drive to Fort Aguada \| 6\d\d", day) and "transport to Fort Aguada" not in day and "from the hotel" not in day


# ---------- One day's scooter, market days and trips past the hotel ----------


def test_a_meal_that_mentions_transport_keeps_its_price():
    row = "Dinner at The Wharf (Panaji branch, public transport)"
    text = goa_day(("13:00", "Lunch at Souza", 1000), ("20:00", row, 1400), ("22:00", "Hotel night: Sea Inn", 967))
    text = follow(price_rides(add_meals(text, ["Goa,IN"], 1, INN), ["Goa,IN"]), SPOTS, INN, ["Goa,IN"])
    assert "| Dinner at The Wharf (Panaji branch) | 1400 |" in text


def test_nobody_is_asked_what_shopping_or_a_pool_costs():
    text = day(1, ("Shopping at Central Mall", "0"), ("Relax at the pool", "0"), ("Dinner at Thalassa", "0"), ("Fort museum", "0"))
    assert [row.split("|")[2].strip() for row in unpriced(text)] == ["Dinner at Thalassa", "Fort museum"]


def test_bom_jesus_is_spelled_right():
    assert fix_names("Visit Basilica of Bom Bom (free)") == "Visit Basilica of Bom Jesus (free)"
    assert fix_names("Basilica of Bom Jesus: 15.5, 73.9") == "Basilica of Bom Jesus: 15.5, 73.9"


def test_a_hired_scooter_replaces_the_paid_rides():
    text = follow(goa_day(
        ("08:00", "Public transport from the hotel", 70), ("08:30", "Hire scooter for the day", 350),
        ("10:00", "Visit Fort Aguada", 0), ("13:00", "Return scooter", 0),
        ("15:00", "Public transport to Chapora Fort", 70), ("15:30", "Chapora Fort", 0),
        ("20:00", "Return scooter to rental point & public transport to hotel", 70), SLEEP,
    ), SPOTS, INN, ["Goa,IN"])
    rows = second(text)
    assert "Public transport" not in rows and "| Return scooter |" not in rows
    assert "| Scooter to Fort Aguada | Included |" in rows and "| Scooter to Chapora Fort | Included |" in rows
    assert "back to hotel and return it | Included |" in rows


def market_trip(*headings):
    nights = [(("10:00", name, 0), ("22:00", "Hotel night: Sea Inn", 967)) for name in headings]
    return "".join(city_day(n, "Goa", *rows) for n, rows in enumerate(nights, 1)) + city_day(len(nights) + 1, "Goa", ("10:00", "Pack", 0))


def test_a_weekly_market_moves_to_its_day():
    # 27 January 2027 is a Wednesday, so day 4 is the Saturday.
    text = market_trip("Beach", "Fort", "Church", "Palolem", "Arpora Saturday Night Market", "Museum")
    days = re.split(r"(?m)^(?=\W*Day \d+ )", market_days(text, ["Goa,IN"], date(2027, 1, 27)))
    assert "Arpora" in days[4] and "Palolem" in days[5]
    assert [re.search(r"Day (\d)", d)[1] for d in days[1:]] == list("1234567")
    fine = market_trip("Beach", "Fort", "Church", "Arpora Saturday Night Market", "Palolem")
    assert market_days(fine, ["Goa,IN"], date(2027, 1, 27)) == fine


def test_a_market_without_its_day_is_left_out():
    text = market_trip("Beach", "Anjuna Flea Market", "Fort")  # Thursday; no Wednesday to swap with
    assert "Flea" not in market_days(text, ["Goa,IN"], date(2027, 1, 27))
    assert open_on("Chatuchak Market") == {5, 6} and open_on("Flea market (Wednesdays)") == {2}
    assert not open_on("Shopping at Panaji market")


def test_no_trip_past_the_hotel_on_the_way_to_the_next_place():
    spots = SPOTS | {"Old Church": [[15.501, 73.912]], "Miramar Beach": [[15.480, 73.810]]}
    rows = second(follow(goa_day(
        ("10:00", "Visit Old Church", 0), ("16:30", "Return public transport to hotel", 70),
        ("17:20", "Taxi to Miramar Beach", 730), ("18:00", "Evening at Miramar Beach", 0),
        ("21:00", "Public transport back to hotel", 70), SLEEP,
    ), spots, INN, ["Goa,IN"]))
    assert rows.count("back to hotel") == 1 and rows.count("to Miramar Beach |") == 1


def test_a_far_dinner_is_on_the_way_back():
    spots = {"Palolem Beach": [[15.010, 74.023]], "Martin's Corner (Calangute)": [[15.541, 73.757]]}
    rows = second(follow(goa_day(
        ("11:00", "Swim at Palolem Beach", 0), ("17:30", "Taxi back to hotel", 2532),
        ("20:10", "Public transport from the hotel", 70), ("20:40", "Dinner at Martin's Corner (South Goa outlet)", 1300),
        ("22:15", "Public transport back to hotel", 70), ("22:30", "Hotel night: Sea Inn", 967),
    ), spots, INN, ["Goa,IN"]))
    assert "from the hotel |" not in rows and "| Taxi to Martin's Corner |" in rows
    assert int(re.search(r"Taxi back to hotel \| (\d+)", rows)[1]) > 1000


def test_both_ways_of_the_same_ride_cost_the_same():
    rows = second(follow(goa_day(
        ("19:00", "Public transport from the hotel", 70), ("19:30", "Dinner at Wharf House", 1500),
        ("21:30", "Return to hotel by auto-rickshaw", 250), SLEEP,
    ), SPOTS, INN, ["Goa,IN"]))
    assert "| Public transport back to hotel | 70 |" in rows


def test_places_with_their_area_in_brackets_are_found():
    spots = {"Mum's Kitchen (Panaji)": [[15.480, 73.810]]}
    rows = second(follow(goa_day(("13:00", "Lunch at Mum's Kitchen", 900), SLEEP), spots, INN, ["Goa,IN"]))
    assert "to Mum's Kitchen |" in rows


# ---------- Road trips ----------

TOWNS = {
    "Indore": (22.72, 75.86), "Ujjain": (23.18, 75.79), "Bhopal": (23.26, 77.41), "Nagpur": (21.15, 79.09),
    "Aurangabad": (19.88, 75.34), "Pune": (18.52, 73.86), "Goa": (15.49, 73.83),
}


def route(*names):
    return [[f"{name},IN", *TOWNS[name]] for name in names]


def road_trip(message="Indore to Goa road trip", days=0, stops=("Indore", "Ujjain", "Bhopal", "Nagpur", "Aurangabad", "Goa")):
    return plan_road(route(*stops), "Indore", message, days, "INR", 1)


def test_a_road_trip_goes_where_the_user_asked_without_detours():
    road, _ = road_trip()
    assert road["cities"] == ["Aurangabad,IN", "Goa,IN"] and road["end"] == "Goa"
    assert [(leg["from"], leg["to"]) for leg in road["legs"]] == [
        ("Indore", "Aurangabad"), ("Aurangabad", "Goa"), ("Goa", "Aurangabad"), ("Aurangabad", "Indore")]
    assert len(road["nights"]) == road["days"] - 1
    assert len({round(leg["fare"] / leg["km"], 1) for leg in road["legs"]}) == 1


def test_places_that_the_user_names_stay_in_the_road_trip():
    road, _ = road_trip("Road trip from Indore: Ujjain, Bhopal, Nagpur", stops=("Indore", "Ujjain", "Bhopal", "Nagpur"))
    assert road["nights"][:2] == ["Ujjain", "Ujjain"] or road["nights"][:2] == ["Ujjain", "Bhopal"]
    assert {"Ujjain", "Bhopal", "Nagpur"} <= set(road["nights"])


def test_a_road_trip_that_is_too_short_says_so():
    road, _ = road_trip(days=3)
    assert road["days"] == 4 and road["wanted"] == 3
    assert "at least 4 days, and you asked for 1" in road_trip(days=1)[1]
    assert "more than 14 hours" in road_trip(stops=("Indore", "Goa"))[1]
    assert plan_road(None, "Indore", "road trip", 0, "INR", 1) == (None, "")
    assert plan_road([["Goa"], "x", ["Goa,IN", "a", 1]], "Indore", "road trip", 0, "INR", 1) == (None, "")


def test_a_car_with_a_driver_costs_more():
    assert road_trip()[0]["own"] and not road_trip("Indore to Goa road trip with a driver")[0]["own"]
    assert road_trip("Indore to Goa road trip with a driver")[0]["rate"] > road_trip()[0]["rate"]


def test_the_app_writes_the_drives():
    road, _ = road_trip(days=4)
    text = city_day(1, "Indore → Ujjian", ("10:00", "Drive Indore → Aurangabad – private car", 70), ("12:00", "Ellora Caves", 40), SLEEP)
    text += city_day(2, "Goa", ("19:00", "Dinner at Wharf", 800), SLEEP) + city_day(3, "Goa", ("10:00", "Beach", 0), SLEEP)
    text += city_day(4, "Goa", ("10:00", "Beach", 0), ("21:00", "RETURN FLIGHT: Goa to Indore", 0))
    text = road_days(text, road)
    assert text.count("| Drive ") == 4 and "FLIGHT" not in text and "Ujjian" not in text
    assert "Day 1 – Indore → Aurangabad" in text and "Day 4 – Aurangabad → Indore – Drive home" in text
    ellora = next(line for line in text.split("\n") if "Ellora" in line)
    assert ellora > "| 15:30"


def test_the_budget_line_says_what_the_car_costs():
    road, _ = road_trip()
    hotels = [{"city": "Goa", "rate": 900}, {"city": "Aurangabad", "rate": 1200}]
    text = city_day(1, "Goa", ("08:00", "Drive Indore → Aurangabad (about 420 km)", 3500), ("12:00", "Drive to Fort", 100))
    assert "INR 3,600 of the total" in road_budget(road, text, hotels, 20000, "INR")
    assert "is not enough" in road_budget(road, text, hotels, 20000, "INR")
    assert "a day for food" in road_budget(road, text, hotels, 60000, "INR")
    assert "a day" not in road_budget(road, text, hotels, None, "INR")


def test_a_road_trip_from_request_to_answer(jaipur, serpapi, replies):
    replies["JSON"][:] = [json.dumps(jaipur | {
        "request": "Indore to Goa road trip under 20k", "city": "Ujjain,IN", "days": 0, "from_city": "Indore,IN",
        "cities": ["Ujjain,IN", "Bhopal,IN", "Nagpur,IN"], "route": route("Indore", "Ujjain", "Bhopal", "Nagpur", "Aurangabad", "Goa"),
    })]
    state = plan("indore to goa road trip under 20k")
    answer = state["answer"]
    assert state["cities"] == ["Ahmednagar,IN", "Goa,IN"] and state["days"] == 6
    assert "**By car**" in answer and "**Car:**" in answer and "airport" not in answer.lower()
    assert "FLIGHT" not in state["itinerary"].upper()
    assert not [s for s in serpapi if s["engine"] == "google_flights"]


def test_a_hotel_with_a_station_in_its_name_is_no_ride():
    text = goa_day(("10:00", "Fort Aguada", 0), ("22:00", "Hotel night: Townhouse Bus Terminal", 1804))
    assert "Hotel night: Townhouse Bus Terminal | 1804 |" in follow(text, SPOTS, INN, ["Goa,IN"], road=8.4)


def test_real_positions_replace_the_models():
    wrong = [["Indore,IN", 22.2, 76.8], ["Goa,IN", 15.49, 73.83], ["Paris,FR", 33.66, -95.55]]
    found = {"Indore,IN": [22.72, 75.83], "Paris,FR": [48.85, 2.35]}
    # A town of the same name far away is not the one that is meant.
    assert real_places(wrong, found) == [["Indore,IN", 22.72, 75.83], wrong[1], wrong[2]]


def test_a_long_way_round_is_not_an_easy_road_trip():
    points = {"Indore": (22.72, 75.83), "Nagpur": (21.15, 79.1), "Hyderabad": (17.38, 78.47), "Goa": (15.33, 74.08)}
    round_about, _ = plan_road([[f"{n},IN", *at] for n, at in points.items()], "Indore", "Indore to Goa road trip", 0, "INR", 1)
    assert round_about and not is_easy(round_about)  # better than no trip, but other towns are asked for
    assert read_towns("1. Dhule,IN\nPune, IN - big\n- Kolhapur,IN\nnothing") == ["Dhule,IN", "Pune, IN", "Kolhapur,IN"]
    assert asked_for("Indore", "road trip from Indore to Goa") == "Goa" and not asked_for("Indore", "Indore to see forts")


def test_better_towns_and_a_forgotten_destination(jaipur, replies, monkeypatch):
    real = {"Indore,IN": [22.72, 75.83], "Goa,IN": [15.33, 74.08], "Ahmednagar,IN": [19.08, 74.73]}

    async def locate(cities):
        return {c: real[c] for c in cities if c in real}

    monkeypatch.setattr(tools, "locate", locate)
    replies["JSON"][:] = [json.dumps(jaipur | {
        "request": "Road trip from Indore to Goa", "city": "Nagpur,IN", "days": 0, "from_city": "Indore,IN",
        "cities": ["Bhopal,IN", "Nagpur,IN"], "route": route("Indore", "Bhopal", "Nagpur"),
    })]
    state = plan("road trip from indore to goa")
    assert state["cities"] == ["Ahmednagar,IN", "Goa,IN"] and state["road"]["end"] == "Goa"


def test_the_night_market_is_found_in_other_words():
    assert open_on("Night market at Arpora (shopping)") == {5}
    text = market_trip("Beach", "Night market at Arpora", "Fort")
    text = text.replace("| 10:00 | Night market", "| 09:30 | Drive from the hotel | 50 |\n| 10:00 | Night market")
    left = market_days(text, ["Goa,IN"], date(2027, 1, 27))
    assert "Arpora" not in left and "Drive from the hotel" not in left


def test_a_fort_is_not_visited_at_night():
    rows = second(follow(goa_day(
        ("19:30", "Public transport to Fort Aguada", 70), ("20:05", "Visit Fort Aguada", 50), ("20:45", "Dinner at a local restaurant", 700),
        ("22:00", "Public transport back to hotel", 70), ("22:30", "Hotel night: Sea Inn", 967),
    ), SPOTS, INN, ["Goa,IN"]))
    assert "Aguada" not in rows and "Dinner" in rows
    assert "Sunset at Chapora Fort" in second(follow(goa_day(("18:00", "Sunset at Chapora Fort", 0), SLEEP), SPOTS, INN, ["Goa,IN"]))


def test_after_a_long_drive_there_is_only_dinner():
    road, _ = road_trip(days=4)
    text = city_day(1, "Aurangabad", ("16:00", "Caves", 40), SLEEP)
    text += city_day(2, "Goa", ("20:00", "Drive to Calangute Beach", 70), ("20:45", "Dinner at a shack", 700), ("23:30", "Hotel night: x", 9))
    text += city_day(3, "Aurangabad", SLEEP) + city_day(4, "Indore", ("10:00", "Rest", 0))
    second_day = re.split(r"(?m)^(?=\W*Day \d+ )", road_days(text, road))[2]
    assert "Calangute" not in second_day and "Dinner near the hotel | 700 |" in second_day and "Breakfast at hotel" in second_day


def test_a_road_trip_needs_no_scooter():
    road, _ = road_trip(days=6)
    day_two = city_day(3, "Goa", ("09:00", "Rent a scooter", 400), ("09:30", "Scooter to Fort Aguada", 0), SLEEP)
    text = city_day(1, "Goa", SLEEP) + city_day(2, "Goa", SLEEP) + day_two
    text = road_days(text, road)
    assert "cooter" not in text and "Drive to Fort Aguada" in text


def test_small_faults_from_older_trips():
    assert "Free" in label_free("| 18:00 | Evening relaxation at Marine Drive Raipur | 0 |")
    assert read_cost("0 (already covered)", "INR") == 0 and read_cost("120 (each)", "INR") is None
    # No lunch before the plane has landed.
    text = city_day(1, "Goa", ("13:10", "Taxi from the airport (GOI) to the city", 900), ("15:00", "Check-in at hotel", 0), SLEEP)
    assert "Lunch" not in add_meals(text + city_day(2, "Goa", ("09:00", "Beach", 0)), ["Goa,IN"], 1, INN).split("**Day 2")[0]
    rows = second(follow(goa_day(
        ("09:00", "Rent a scooter", 400), ("09:30", "Scooter / public transport to Old Mill", 0), ("10:00", "Old Mill", 50), SLEEP,
    ), {}, INN, ["Goa,IN"]))
    assert "Scooter to Old Mill" in rows and "public transport" not in rows
    rows = second(follow(goa_day(
        ("09:00", "Train: Goa to Mapusa", 70), ("11:20", "Public transport to Mapusa Market", 70), ("12:00", "Mapusa Market", 0), SLEEP,
    ), {}, INN, ["Goa,IN", "Mapusa,IN"]))
    assert "Walk to Mapusa Market | Free |" in rows or "Walk to Mapusa Market | 0 |" in rows


def test_towns_on_the_way():
    towns = [t[0] for t in towns_between(["Indore,IN", 22.72, 75.86], ["Goa,IN", 15.33, 74.08])]
    assert towns.index("Dhule,IN") < towns.index("Ahmednagar,IN") < towns.index("Kolhapur,IN")
    assert not {"Indore,IN", "Nagpur,IN", "Hyderabad,IN"} & set(towns)


def test_no_drive_home_to_freshen_up_before_a_dinner_on_the_way():
    places = SPOTS | {"Palolem Beach": [[15.01, 74.02]], "Margao": [[15.27, 73.96]]}
    rows = second(follow(goa_day(
        ("10:00", "Palolem Beach", 0), ("18:00", "Return to hotel by public transport, freshen up", 70),
        ("19:30", "Dinner at a local restaurant in Margao", 900), ("21:00", "Public transport back to hotel", 70), SLEEP,
    ), places, INN, ["Goa,IN"], road=8.4))
    assert rows.count("back to hotel") + rows.count("Return to hotel") == 1 and "Drive to Margao" in rows



def test_the_first_night_is_charged_once():
    row = ("14:00", "Check-in at The Park, Calangute (room ₹4500)", 4500)
    text = city_day(1, "Goa", row, ("22:00", "Hotel night: The Park", 4500)) + city_day(2, "Goa", ("10:00", "Pack", 0))
    fixed = live.apply_hotels(text, [])
    assert "Check-in at The Park, Calangute | 0 |" in fixed and "Hotel night: The Park | 4500 |" in fixed
    alone = city_day(1, "Goa", row, ("22:00", "Hotel night: The Park", 0)) + city_day(2, "Goa", ("10:00", "Pack", 0))
    assert "| 4500 |" in live.apply_hotels(alone, [])  # else nobody would pay for it


def test_a_stop_to_look_at_a_sight_stays():
    rows = second(follow(goa_day(
        ("09:30", "Auto-rickshaw to Chapora Fort (view from outside)", 300), ("11:00", "Fort Aguada", 0), SLEEP), SPOTS, INN, ["Goa,IN"]))
    assert "Chapora Fort (view from outside)" in rows


# ---------- Faults of a real 5-day Dubai plan ----------


def test_the_currency_is_the_travellers_unless_they_name_one():
    assert trip_money("AED", "Delhi,IN", "Plan a 5 days Dubai trip from Delhi") == "INR"
    assert trip_money("AED", "Delhi,IN", "5 days in Dubai under 4000 aed") == "AED"
    assert trip_money("USD", "Delhi,IN", "5 days in Dubai for 900 dollars") == "USD"
    assert trip_money("EUR", "Paris,FR", "5 days in Dubai") == "EUR"
    assert trip_money("AED", "", "5 days in Dubai") == "AED"


def test_live_prices_are_converted_to_the_currency_of_the_table():
    assert live.exchange("INR", "INR") == live.exchange("", "INR") == live.exchange("XXX", "INR") == 1
    assert round(1567 * live.exchange("AED", "INR")) == 37574


def test_a_plan_in_another_currency_than_the_searches_adds_up():
    text = city_day(1, "Dubai", ("19:00", "OUTBOUND FLIGHT: Delhi to Dubai", 9), ("22:00", "Hotel night: Tamr Inn", 9))
    text += city_day(2, "Dubai", ("11:25", "RETURN FLIGHT: Dubai to Delhi", 0))
    state = dict(
        itinerary=text, trip_request="Dubai", home="Delhi", cities=["Dubai,AE"], days=2, adults=1,
        landing_shifts=[145, 310], land=None, road=None, airports={"delhi": "DEL", "dubai": "DXB"}, airport_ride=0,
        connecting={}, domestic=False, start_date="", currency="AED", places={},
        live_flight={
            "price": 1567, "return_from": "Dubai", "out": {"time": "19:00", "to": "DXB", "to_name": "DXB"},
            "back": {"time": "11:25", "from": "DXB", "from_name": "DXB"},
        },
        live_hotels=[{"name": "Tamr Inn", "city": "Dubai", "rate": 235, "airports": {}}],
    )
    done = asyncio.run(corrected(SimpleNamespace(state=state), False))
    assert "| 37574 |" in done and "Tamr Inn | 5635 |" in done
    assert state["live_hotels"][0]["rate"] == 235  # the second pass converts it again


SAFARI_DAY = (
    ("09:00", "Breakfast at hotel", 440), ("10:30", "Public transport to desert pickup point (30 km)", 176),
    ("12:00", "Desert Safari (dune bashing, BBQ dinner, show)", 8500), ("18:00", "Return by public transport to hotel", 176),
    ("20:00", "Light snack at hotel lounge", 0), ("22:00", "Hotel night: Tamr Inn", 235),
)


def test_a_desert_safari_is_in_the_evening_with_nothing_inside_it():
    text = tour_hours(city_day(2, "Dubai", *SAFARI_DAY), ["Dubai,AE"])
    text = follow(price_rides(add_meals(text, ["Dubai,AE"], 1, []), ["Dubai,AE"]), {}, [], ["Dubai,AE"])
    assert [line[2:7] for line in text.split("\n") if line[2:3].isdigit()] == ["09:00", "12:30", "15:00", "21:00", "22:00"]
    assert "Public transport" not in text and "snack" not in text and "| 12:30 | Lunch" in text


def test_a_sight_before_the_safari_gets_a_ride_back_and_a_morning_safari_stays():
    sight = ("10:30", "Visit Dubai Frame", 1200)
    text = tour_hours(city_day(2, "Dubai", SAFARI_DAY[0], sight, *SAFARI_DAY[2:]), ["Dubai,AE"])
    assert "| 14:15 | Public transport back to hotel" in text
    early = city_day(2, "Dubai", ("06:00", "Morning desert safari", 5000), SAFARI_DAY[-1])
    assert tour_hours(early, ["Dubai,AE"]) == early


def test_afternoon_tea_is_not_in_the_morning():
    text = tour_hours(city_day(
        3, "Dubai", ("09:30", "Public transport to Burj Al Arab", 462), ("10:30", "Visit **Burj Al Arab** (Afternoon tea)", 7500),
        ("13:00", "Lunch at **Shakespeare and Co**", 900), ("15:00", "Relax at **Jumeirah Beach**", 0), SAFARI_DAY[-1],
    ), ["Dubai,AE"])
    assert "| 10:30 | Relax at" in text and "| 15:00 | Visit **Burj" in text and "Public transport" not in text


def test_a_far_too_high_meal_estimate_is_capped():
    text = city_day(2, "Dubai", ("13:00", "Lunch at **Al Mandi** (about AED 140)", "3,080"), SAFARI_DAY[-1])
    assert "Lunch at **Al Mandi** | 2112 |" in add_meals(text, ["Dubai,AE"], 1, [])
    assert "3,080" in add_meals(text, ["Dubai,AE"], 1, [], luxury=True)


def test_the_weather_says_when_it_is_not_for_the_trip(replies):
    assert "This is the forecast for the coming days" in plan("3 days in Dubai")["weather_results"]


def test_read_budget_in_thousands_written_out():
    assert read_budget("7 days road trip from indore to goa under 20 thousands") == 20000
    assert read_budget("Goa in 15 thousand budget") == 15000


def test_on_a_budget_meals_cost_what_is_usual_there():
    text = goa_day(("12:30", "Lunch in Candolim", 1200), ("19:00", "Dinner in Baga", 1500), SLEEP)
    assert "| Lunch in Candolim | 1200 |" in add_meals(text, GOA, 1, INN)
    tight = add_meals(text, GOA, 1, INN, tight=True)
    assert "| Lunch in Candolim | 282 |" in tight and "| Dinner in Baga | 422 |" in tight
    assert "| Lunch in Candolim | 1200 |" in add_meals(text, GOA, 1, INN, luxury=True)


def test_no_night_drive_to_a_far_place_for_a_stroll():
    places = {"Palolem Beach": [[15.01, 73.98]], "Baga Beach": [[15.556, 73.752]]}
    inn = [INN[0] | {"at": [15.60, 73.75]}]
    text = goa_day(
        ("14:00", "Fort", 200), ("17:00", "Relax at hotel pool", 0), ("19:30", "Dinner at a local restaurant in Palolem", 400),
        ("21:30", "Evening walk on Palolem Beach", 0), SLEEP,
    )
    fixed = stay_near(text, places, inn)
    assert "Palolem" not in fixed and "| Dinner near the hotel | 400 |" in fixed
    near = text.replace("Palolem", "Baga")
    assert stay_near(near, places, inn) == near
    all_day = text.replace("Relax at hotel pool", "Sunset at Palolem Beach")  # already there
    assert stay_near(all_day, places, inn) == all_day


def test_the_home_city_of_a_road_trip_does_not_raise_the_price_level():
    from musafir.rides import level
    assert level(["Goa,IN", "Indore"]) == 0.4 and level(["Tokyo,JP", "Delhi"]) == 1


ROAD_DAY = (
    ("08:00", "Breakfast at hotel", 0), ("09:30", "Taxi to Palolem Beach", 250), ("10:00", "Beach relaxation", 500),
    ("12:30", "Lunch at a restaurant in Palolem", 350), ("17:00", "Return to hotel by taxi", 250),
    ("18:30", "Dinner at a restaurant in Margao", 400), SLEEP,
)


def test_on_a_tight_road_trip_no_day_goes_far_from_the_hotel():
    places = {"Palolem Beach": [[14.98, 73.999]], "Fort Aguada": [[15.586, 73.750]]}
    text = goa_day(*ROAD_DAY)
    fixed = stay_near(text, places, INN, ["Goa,IN"], "Indore to Goa road trip", True)
    day = second(fixed)
    assert "Palolem" not in day and "Margao" not in day and "Beach relaxation" not in day
    assert "| 10:00 | Free time near the hotel | 0 |" in day and "| Dinner near the hotel | 400 |" in day
    for kept in (stay_near(text, places, INN, ["Goa,IN"], "Indore to Palolem road trip", True),
                 stay_near(text, places, INN, ["Goa,IN"], "Indore to Goa road trip", False)):
        assert kept == text


def test_no_desert_safari_where_there_is_no_desert():
    text = goa_day(
        ("16:30", "Prepare for desert\u2011style sunset safari (pick-up from hotel)", 0),
        ("21:00", "Return from safari to hotel (included)", 0), SLEEP,
    ).replace("Day 2 – Goa", "Day 2 – Goa – Cultural Day & Sunset Safari")
    fixed = stay_near(text, {}, INN, ["Goa,IN"])
    assert "afari" not in fixed and "Cultural Day" in fixed
    assert "| 16:30 | Free time near the hotel | 0 |" in fixed  # no hole in the day
    assert "afari" in stay_near(text, {}, INN, ["Dubai,AE"])


def test_a_trip_by_car_is_not_told_to_take_the_bus():
    summary = "- Choose public bus links from Indore; leave early.\n- Carry water. Take the train back.\n- Pack light."
    assert drop_pass_advice(summary, by_car=True) == "- Pack light."
    assert drop_pass_advice(summary) == summary


def test_a_day_of_long_driving_promises_nothing_it_dropped():
    road, _ = road_trip(days=6)
    road["legs"][0]["minutes"] = 600
    text = city_day(1, "Goa", SLEEP) + city_day(2, "Goa", SLEEP)
    text = road_days(text.replace("Day 1 – Goa", "Day 1 – Goa – Arrival & Night Market"), road)
    assert "Long drive" in text  # ten hours
    assert "Night Market" not in text and "Long drive" in text.split("\n")[0]


def test_breakfast_before_a_drive_is_where_you_woke():
    road, _ = road_trip(days=6)
    days = city_day(1, "Goa", SLEEP) + "".join(city_day(n, "Goa", SLEEP) for n in range(2, 6))
    text = road_days(days + city_day(6, "Indore", ("08:00", "Breakfast at a local café in Indore", 300)), road)
    assert "café in Indore" not in text and "Breakfast at hotel" in text.split("Day 6")[1]


def test_a_day_trip_to_an_unlisted_place_still_has_rides_both_ways():
    text = goa_day(
        ("08:00", "Breakfast at hotel", 0), ("10:00", "Day trip to Old Goa – Basilica", 0),
        ("13:00", "Lunch at a restaurant", 300), ("15:00", "Return to hotel, rest", 0), SLEEP,
    )
    day = second(follow(text, {}, INN, ["Goa,IN"], 1, False, 8.0))
    assert "Drive to Old Goa | 160 |" in day and "Drive back to hotel | 160 |" in day and "Walk" not in day


def test_a_trip_of_its_own_is_not_merged_with_the_last_one(replies):
    plan("Plan a 7 days Thailand trip from Delhi", "Plan a road trip from indore to goa. make it cheaper as it possible")
    second_reading = [p for p in replies["prompts"] if "New message:\nPlan a road trip" in p][0]
    assert "Thailand" not in second_reading


@pytest.mark.parametrize("message", ["make it cheaper", "add two days", "plan the same trip from Delhi to Dubai by train"])
def test_a_change_to_the_trip_still_sees_it(replies, message):
    plan("3 days in Dubai", message)
    assert "3 day Dubai trip" in [p for p in replies["prompts"] if f"New message:\n{message}" in p][0]


def test_tuk_tuk_and_songthaew_are_rides():
    from musafir.checker import RIDE
    from musafir.rides import city_ride
    for text in ("Tuk\u2011tuk to Chiang Mai Zoo (round-trip)", "Songthaew to Doi Suthep (round-trip)"):
        assert RIDE.match(text) and city_ride(text)


@pytest.mark.parametrize("asked, tight", [("road trip, make it cheaper as possible", True), ("goa under 20k", True), ("goa trip", False)])
def test_asking_for_cheap_counts_as_a_tight_budget(asked, tight):
    from musafir.agent import on_a_budget
    assert on_a_budget(asked) == tight


def test_a_road_trip_with_no_route_from_the_model_still_drives(jaipur, replies, monkeypatch):
    real = {"Indore,IN": [22.72, 75.83], "Goa,IN": [15.33, 74.08]}

    async def locate(cities):
        return {c: real[c] for c in cities if c in real}

    monkeypatch.setattr(tools, "locate", locate)
    replies["JSON"][:] = [json.dumps(jaipur | {
        "request": "Road trip from Indore to Goa", "city": "Goa,IN", "days": 0, "from_city": "Indore,IN",
        "cities": ["Goa,IN"], "route": [], "by_land": None,
    })]
    state = plan("plan a road trip from indore to goa. make it cheaper as possible as")
    assert state["road"] and state["road"]["end"] == "Goa"


def test_the_ride_home_comes_before_the_free_time_at_the_hotel():
    text = goa_day(("13:00", "Public transport to Fort Aguada", 70), ("13:30", "Visit Fort Aguada", 0),
                   ("15:00", "Free time near the hotel", 0), ("19:00", "Dinner at a local restaurant nearby", 400),
                   ("21:00", "Taxi back to hotel", 700), SLEEP)
    day = second(follow(text, SPOTS, INN, GOA))
    assert day.index("back to hotel") < day.index("Free time") and day.count("back to hotel") == 1


def test_afternoon_tea_is_not_before_lunch():
    text = tour_hours(city_day(3, "Goa", ("13:00", "Afternoon tea at a beach cafe", 150),
                               ("14:00", "Lunch at a local shack", 282), SAFARI_DAY[-1]), ["Goa,IN"])
    assert "| 13:00 | Lunch" in text and "| 14:00 | Afternoon tea" in text


def test_a_hotel_name_has_no_advert_and_no_second_city():
    from datetime import date
    assert live.short_name("Hotel Prabha Palace | Good Quality food | Lodging |") == "Hotel Prabha Palace"
    hotel = {"name": "Lemon Tree Hotel Candolim, Goa", "city": "Goa", "rate": 4317, "rating": 4.1}
    assert "Candolim, Goa**: INR" in live.hotel_section([hotel], "INR", date(2027, 1, 28), date(2027, 2, 1))


@pytest.mark.parametrize("message, days", [
    ("road trip from indore to goa. make it cheaper", 6), ("5 days road trip from indore to goa", 5),
])
def test_the_model_does_not_choose_how_long_a_road_trip_is(jaipur, replies, monkeypatch, message, days):
    real = {"Indore,IN": [22.72, 75.83], "Goa,IN": [15.33, 74.08]}

    async def locate(cities):
        return {c: real[c] for c in cities if c in real}

    monkeypatch.setattr(tools, "locate", locate)
    replies["JSON"][:] = [json.dumps(jaipur | {
        "request": message, "city": "Goa,IN", "days": 5, "from_city": "Indore,IN",
        "cities": ["Goa,IN"], "route": [], "by_land": None,
    })]
    assert plan(message)["days"] == days


def test_the_same_cafe_is_not_driven_to_twice():
    tea = (("13:15", "Drive to Cafe Coffee Day, Panaji", 105), ("13:45", "Afternoon tea - Cafe Coffee Day, Panaji", 150))
    text = tour_hours(city_day(3, "Goa", *tea, SAFARI_DAY[-1]) + city_day(4, "Goa", *tea, SAFARI_DAY[-1]), ["Goa,IN"])
    assert text.count("Drive to Cafe") == 1 and text.count("Afternoon tea") == 1


def test_an_indian_cathedral_has_no_entry_fee():
    text = tour_hours(city_day(4, "Goa", ("09:00", "Basilica of Bom Jesus (entry)", 30),
                               ("11:00", "Basilica museum ticket", 50), SAFARI_DAY[-1]), ["Goa,IN"])
    assert "| 09:00 | Basilica of Bom Jesus | Free |" in text and "museum ticket | 50" in text


def test_the_new_planner_builds_the_days_from_the_ais_places(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    replies["day-by-day"][:] = [json.dumps({"places": [
        {"name": "Burj Khalifa", "city": "Dubai", "lat": 25.197, "lon": 55.274, "price_usd": 45},
        {"name": "Dubai Mall", "city": "Dubai", "lat": 25.198, "lon": 55.279, "kind": "market"},
    ]})]
    state = plan("3 days in Dubai")
    assert "Visit Burj Khalifa" in state["itinerary"] and "Day 3" in state["itinerary"] and state["problems"] == []
    assert any("Suggest places" in p for p in replies["prompts"])


def test_the_new_planner_uses_approved_facts_and_records_its_faults(replies, monkeypatch):
    from musafir import agent, learn

    async def approved(cities):
        return [{"kind": "gone", "value": {}, "place": "Burj Khalifa", "city": "Dubai"}]

    recorded = []

    async def record(faults):
        recorded.append(faults)

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.setattr(learn, "approved", approved)
    monkeypatch.setattr(learn, "record", record)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    replies["day-by-day"][:] = [json.dumps({"places": [
        {"name": "Burj Khalifa", "city": "Dubai", "lat": 25.197, "lon": 55.274},
        {"name": "Dubai Mall", "city": "Dubai", "lat": 25.198, "lon": 55.279, "kind": "market"},
    ]})]
    state = plan("3 days in Dubai")
    assert "Burj Khalifa" not in state["itinerary"] and "Dubai Mall" in state["itinerary"]
    assert any("no longer exist: Burj Khalifa" in p for p in replies["prompts"])
    assert len(recorded) == 2  # from the build and from the last check


def test_the_new_planner_asks_again_and_says_so_when_there_are_no_places(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    replies["day-by-day"][:] = ["no idea"]
    replies["missing from"][:] = ["still no idea"]
    state = plan("3 days in Dubai")
    assert "could not get places to visit" in state["itinerary"]


def test_a_fault_in_the_new_planner_shows_a_message_not_an_error(replies, monkeypatch):
    from musafir import agent, planner

    def broken(*_):
        raise KeyError("boom")

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.setattr(planner, "build", broken)
    assert "could not build this plan" in plan("3 days in Dubai")["itinerary"]


def test_a_follow_up_about_places_keeps_the_rest_of_the_trip(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    place = lambda name, lat: {"name": name, "city": "Dubai", "lat": lat, "lon": 55.27}
    replies["JSON"][:] = [  # the second reading loses the length of the trip
        '{"request": "4 day Dubai trip", "city": "Dubai,AE", "days": 4}',
        '{"request": "trip with Dubai Frame", "city": "Abu Dhabi,AE", "days": 2}',
    ]
    replies["day-by-day"][:] = [
        json.dumps({"places": [place("Burj Khalifa", 25.197), place("Dubai Mall", 25.198)]}),
        json.dumps({"remove": ["Burj Khalifa"], "add": [place("Dubai Frame", 25.235)]}),
    ]
    state = plan("4 days in Dubai", "swap Burj Khalifa for Dubai Frame")
    assert state["days"] == 4 and state["cities"] == ["Dubai,AE"]
    assert "Dubai Frame" in state["itinerary"] and "Burj Khalifa" not in state["itinerary"] and "Dubai Mall" in state["itinerary"]


def test_a_change_typed_after_the_first_request_is_still_a_change(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    place = lambda name, lat: {"name": name, "city": "Dubai", "lat": lat, "lon": 55.27}
    replies["JSON"][:] = ['{"request": "4 day Dubai trip", "city": "Dubai,AE", "days": 4}']
    replies["day-by-day"][:] = [
        json.dumps({"places": [place("Burj Khalifa", 25.197), place("Dubai Mall", 25.198)]}),
        json.dumps({"remove": ["Burj Khalifa"], "add": [place("Dubai Frame", 25.235)]}),
    ]
    first = "Plan a complete 4 days Dubai trip under 2 lakhs."
    state = plan(first, f'{first} "swap Burj Khalifa for Dubai Frame"')
    assert "Dubai Frame" in state["itinerary"] and "Burj Khalifa" not in state["itinerary"] and "Dubai Mall" in state["itinerary"]
    assert "Change asked for: swap Burj Khalifa for Dubai Frame\n" in "\n".join(replies["prompts"])


def test_a_long_trip_to_a_country_is_not_kept_to_one_city():
    from musafir.agent import only_one_city as one

    japan = {"days": 7, "cities": ["Delhi,IN", "Tokyo,JP"], "from_city": "Delhi,IN"}
    assert one(japan, "Plan a 7 days Japan trip from Delhi")
    assert not one(japan, "Plan a 7 days Tokyo trip from Delhi")  # the user named it
    assert not one(japan | {"days": 4}, "Plan a 4 days Japan trip from Delhi")
    assert not one(japan | {"cities": ["Tokyo,JP", "Kyoto,JP"]}, "Plan a 7 days Japan trip from Delhi")


def test_a_swap_in_a_conversation_leaves_the_other_sights_on_their_days(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    place = lambda name, i: {"name": name, "city": "Dubai", "kind": "park", "lat": 25.19 + i / 300, "lon": 55.27, "minutes": 120}
    replies["JSON"][:] = ['{"request": "5 day Dubai trip", "city": "Dubai,AE", "days": 5}']
    listed = json.dumps({"places": [place(f"Park {c}", i) for i, c in enumerate("ABCDEFGHIJKLMNOP")]})
    visits = lambda state: [re.findall(r"Explore (Park \w|Sky Garden)", day) for day in re.split(r"\*\*Day \d+ ", state["itinerary"])[1:]]
    replies["day-by-day"][:] = [listed]
    before = visits(plan("5 days in Dubai"))
    old = [name for day in before for name in day][-1]
    replies["day-by-day"][:] = [listed, json.dumps({"remove": [old], "add": [place("Sky Garden", 8)]})]
    after = visits(plan("5 days in Dubai", f"swap {old} for Sky Garden"))
    assert [sorted(day) for day in after] == [sorted("Sky Garden" if n == old else n for n in day) for day in before]


def test_swapping_two_cities_changes_their_order_and_keeps_their_sights(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    place = lambda name, city, lat, lon: {"name": name, "city": city, "lat": lat, "lon": lon}
    replies["JSON"][:] = ['{"request": "5 days in Dubai and Abu Dhabi", "city": "Dubai,AE", "days": 5, "cities": ["Dubai,AE", "Abu Dhabi,AE"], "airport_ride": 50}']
    listed = json.dumps({"places": [place("Burj Khalifa", "Dubai", 25.197, 55.274), place("Louvre Abu Dhabi", "Abu Dhabi", 24.534, 54.398)]})
    replies["day-by-day"][:] = [listed, json.dumps({"remove": ["Louvre Abu Dhabi"]})]
    state = plan("5 days in Dubai and Abu Dhabi", "swap Dubai with Abu Dhabi.")
    assert state["cities"] == ["Abu Dhabi,AE", "Dubai,AE"]
    assert not state["airport_ride"]  # it was the ride from the old last city
    text = state["itinerary"]
    assert 0 < text.find("Louvre Abu Dhabi") < text.find("Burj Khalifa")
    assert "could not make" not in text


def test_place_and_city_swaps_on_a_trip_through_thailand(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    place = lambda name, city, lat, lon: {"name": name, "city": city, "lat": lat, "lon": lon}
    replies["JSON"][:] = ['{"request": "7 days in Thailand", "city": "Bangkok,TH", "days": 7, "cities": ["Bangkok,TH", "Phuket,TH", "Chiang Mai,TH"]}']
    ride = lambda a, b, minutes: {"from": a, "to": b, "by": "flight", "minutes": minutes, "usd": 60}
    listed = {"places": [
        place("Grand Palace", "Bangkok", 13.75, 100.49), place("Karon Viewpoint", "Phuket", 7.80, 98.30),
        place("Phuket Old Town", "Phuket", 7.88, 98.39), place("Wat Chedi Luang", "Chiang Mai", 18.787, 98.987),
    ], "rides": [ride("Bangkok", "Phuket", 80), ride("Phuket", "Chiang Mai", 120), ride("Bangkok", "Chiang Mai", 75)]}
    replies["day-by-day"][:] = [
        json.dumps(listed), json.dumps({"remove": ["Karon Viewpoint"], "add": [place("Promthep Cape", "Phuket", 7.76, 98.30)]}), "{}",
    ]
    state = plan("Plan a 7 days Thailand trip", "swap Karon Viewpoint for Promthep Cape", "swap Phuket and Chiang Mai")
    text = state["itinerary"]
    assert state["cities"] == ["Bangkok,TH", "Chiang Mai,TH", "Phuket,TH"]
    assert "Flight: Bangkok to Chiang Mai" in text and "Flight: Chiang Mai to Phuket" in text
    assert "Karon Viewpoint" not in text and 0 < text.find("Wat Chedi Luang") < text.find("Promthep Cape")
    assert "could not make" not in text and "did not fit" not in text and "Not final" not in text


THAI = {"bangkok": "BKK,DMK", "chiang mai": "CNX", "ayutthaya": "BKK"}


@pytest.mark.parametrize("cities, airports, message, order", [
    ("Bangkok,TH Chiang_Mai,TH Ayutthaya,TH", THAI, "7 days Thailand", "Bangkok,TH Ayutthaya,TH Chiang_Mai,TH"),
    ("Bangkok,TH Chiang_Mai,TH Ayutthaya,TH", THAI, "Bangkok, Chiang Mai, then Ayutthaya", None),
    ("Bangkok,TH Chiang_Mai,TH Ayutthaya,TH", THAI, "Thailand trip ending in Ayutthaya", None),
    ("London,GB Edinburgh,GB Oxford,GB", {"london": "LHR,LGW", "edinburgh": "EDI", "oxford": "LHR"}, "UK in July", "London,GB Oxford,GB Edinburgh,GB"),
    ("Tokyo,JP Kyoto,JP Osaka,JP", {"tokyo": "HND,NRT", "kyoto": "KIX", "osaka": "KIX"}, "Japan", None),
    ("Tokyo,JP Kyoto,JP Tokyo,JP", {"tokyo": "HND,NRT", "kyoto": "KIX"}, "Japan", None),
    ("Reykjavik,IS Vik,IS Akureyri,IS", {}, "Iceland", None),
])
def test_cities_that_share_an_airport_are_visited_together(cities, airports, message, order):
    from musafir.agent import by_airport

    listed = lambda text: text.replace("_", " ").replace(",TH ", ",TH;").replace(",GB ", ",GB;").replace(",JP ", ",JP;").replace(",IS ", ",IS;").split(";")
    assert by_airport(listed(cities), airports, message) == listed(order or cities)


@pytest.mark.parametrize("names, codes, answer, order, home_from", [
    # The first reading knew no airport for the last city, so the flight home left from the city before.
    (["Bangkok,TH", "Chiang Mai,TH", "Ayutthaya,TH"], {"Bangkok": "BKK", "Chiang Mai": "CNX"}, {"Ayutthaya": "BKK"}, ["Bangkok,TH", "Ayutthaya,TH", "Chiang Mai,TH"], "CNX"),
    (["Bangkok,TH", "Chiang Mai,TH", "Ayutthaya,TH"], {"Bangkok": "BKK", "Chiang Mai": "CNX"}, {}, ["Bangkok,TH", "Ayutthaya,TH", "Chiang Mai,TH"], "CNX"),
    (["Athens,GR", "Santorini,GR"], {"Athens": "ATH"}, {"Santorini": "JTR"}, ["Athens,GR", "Santorini,GR"], "JTR"),
    (["Zurich,CH", "Interlaken,CH"], {"Zurich": "ZRH"}, {}, ["Zurich,CH", "Interlaken,CH"], "ZRH"),
])
def test_the_trip_ends_where_the_flight_home_leaves(replies, monkeypatch, names, codes, answer, order, home_from):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    first = {"request": "a week away", "city": names[0], "days": 7, "from_city": "Delhi,IN", "cities": names, "airports": codes | {"Delhi": "DEL"}}
    replies["JSON"][:] = [json.dumps(first), json.dumps(answer)]
    replies["day-by-day"][:] = [json.dumps({"places": [
        {"name": f"Old Town {i}", "city": c.split(",")[0], "lat": 10 + 3 * i, "lon": 100} for i, c in enumerate(names)
    ]})]
    state = plan("Plan a 7 days trip from Delhi")
    assert state["cities"] == order and state["reading"][0]["cities"] == order
    assert agent.flies_from(order, state["airports"]) == order[-1].split(",")[0]
    assert state["airports"][order[-1].split(",")[0].lower()] == home_from
    assert f"Flight: {order[-1].split(',')[0]} to Delhi" in state["itinerary"]


def test_a_wrong_airport_code_is_asked_for_again(replies, monkeypatch):
    from musafir import agent

    monkeypatch.setattr(agent, "NEW_PLANNER", True)
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    asked = []

    async def flights(home, there, back, start, end, currency, adults, ride=0):
        asked.append(back)
        if back != "JTR":
            return None
        one = {"time": "09:00", "shift": 485, "duration": 600, "airlines": "A", "numbers": "A1", "stops": [], "from": "DEL", "to": "ATH",
               "from_name": "", "to_name": "", "date": f"{start:%d %b %Y}"}
        return {"price": 158000, "currency": currency, "adults": adults, "out": one, "back": one | {"from": "JTR", "to": "DEL", "date": f"{end:%d %b %Y}"}}

    async def hotels(*args, **kwargs):
        return []

    monkeypatch.setattr(agent.live, "enabled", lambda: True)
    monkeypatch.setattr(agent.live, "flights", flights)
    monkeypatch.setattr(agent.live, "hotels", hotels)
    first = {"request": "a week", "city": "Athens,GR", "days": 6, "from_city": "Delhi,IN", "cities": ["Athens,GR", "Santorini,GR"],
             "currency": "INR", "airports": {"Delhi": "DEL", "Athens": "ATH", "Santorini": "THR"}}
    replies["JSON"][:] = [json.dumps(first), json.dumps({"Delhi": "DEL", "Athens": "ATH", "Santorini": "JTR"})]
    replies["day-by-day"][:] = [json.dumps({"places": [{"name": "Old Fort", "city": "Athens", "lat": 37.97, "lon": 23.73}]})]
    state = plan("Plan a 6 days Greece trip from Delhi")
    assert asked == ["THR", "JTR"] and state["airports"]["santorini"] == "JTR"
    assert "Google Flights" in state["flight_results"]


def test_without_live_fares_the_flight_text_has_the_plans_figure():
    from musafir.agent import flight_prompt

    args = ("Greece", "Delhi", ["Athens,GR", "Santorini,GR"], ["Athens,GR"])
    text = flight_prompt(*args, "2027-03-01", "INR 84,480 for 2 adults, the figure the plan counts")
    assert 'write exactly "INR 84,480' in text and "no flight, train or ferry between them" in text and "2027-03-01" in text
    assert "Estimated airfare range" in flight_prompt(*args)


def test_the_summary_is_told_the_days_of_the_trip():
    from musafir.agent import summary_prompt

    itinerary = "Plan\n\n" + "\n\n".join(f"**Day {n} – Dubai – Sights**\n\n| 09:00 | Walk | Free |" for n in range(1, 6))
    text = summary_prompt("Dubai", itinerary, "", "2027-01-31")
    assert "31 January 2027" in text and "04 February 2027" in text
