"""Runs the whole workflow with stand-in model replies and lookups.

    pip install pytest
    python -m pytest
"""

import asyncio
import json
import re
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
from musafir import live, tools
from musafir import agent as agents
from musafir.agent import root_agent, travel_days
from musafir.budget import check_budget, read_budget, remove_claims
from musafir.checks import (
    drop_pass_advice,
    moves_city,
    add_fares,
    drop_defunct_airlines,
    drop_repeated_hotels,
    fare_rides,
    fix_places,
    insert_days,
    label_free,
    unpaid_pass,
    unpriced,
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
    lands_much_earlier,
    leg_minutes,
    outbound_rule,
    split_row,
)
from musafir.land import asked_mode, choose_land
from musafir.llm import FAST_MODEL, INCOMPLETE, MAIN_MODEL, NOT_GENERATED, asked_wait
from musafir.moves import join_cities
from musafir.review import apply_corrections, numbered
from musafir.rides import airport_rides, price_rides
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
    assert "| **Day 2 total** | | **INR 1,376** |" in state["itinerary"]  # with a ride there
    assert "Trip total: INR 25,376** (days: 2, hotel nights: 1)" in state["answer"]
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
        ("Stroll Gion", "0"),
    )
    rows = unpriced(text)
    assert [r.split("|")[2].strip() for r in rows] == ["Dinner in Shibuya", "Stroll Gion"]
    fixed = add_fares(text, rows, "JPY 3000 x 0.5\nJPY 0 x 0.5")
    assert "| Dinner in Shibuya (about JPY 3,000) | 1,500 |" in fixed
    assert "| Stroll Gion | 0 |" in fixed
    assert unpriced(day(1, ("Stroll Gion", "0"))) == []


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
    assert "Trip total: INR 1,298**" in answer and "covers only" not in answer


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
    assert "Open Temple | 700 |" in itinerary and "INR 6,602" in itinerary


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
        result = await run_travel_agent(service, message, None, lambda *s: sections.append(s))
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

