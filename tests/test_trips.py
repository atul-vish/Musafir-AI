"""Trips that were really planned, with their mistakes, so that none comes back.

expected.json lists two things for each trip:
  "plan": the mistakes that the checker must find in the plan as it was shown
  "now":  those left when today's code puts the same plan together again

A new entry in "now" is a step back. After an improvement, or for a new trip, run
    python tests/test_trips.py
and read the difference before keeping it.

A saved trip is the state of a plan (see musafir/agent.py) as a JSON file. Plans made
since the checker was added also have "written": the itinerary as the model wrote it.
"""

import asyncio
import json
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).parent.parent))

from musafir import agent, live
from musafir.checker import check, hotel_dates

FOLDER = Path(__file__).parent / "trips"
EXPECTED = FOLDER / "expected.json"
TRIPS = sorted(path.stem for path in FOLDER.glob("*.json") if path != EXPECTED)
BEFORE = dict(  # what the first plans did not save yet
    home="Delhi", cities=[], adults=1, currency="INR", start_date="", domestic=False, airports={}, airport_ride=0,
    landing_shifts=None, connecting={}, live_flight=None, live_hotels=[], land=None, road=None, places={},
)


def load(name: str) -> dict:
    trip = BEFORE | json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))
    trip["live_hotels"] = [{"airports": {}} | hotel for hotel in trip["live_hotels"]]
    for way in ("out", "back") if trip["live_flight"] else ():
        leg = trip["live_flight"][way]
        trip["live_flight"][way] = {"from_name": leg["from"], "to_name": leg["to"]} | leg
    return trip


def broken_rules(trip: dict, itinerary: str) -> list[str]:
    return sorted({f"{problem.rule} day {problem.day}" for problem in check(trip, itinerary)})


def as_written(trip: dict) -> str:
    """The itinerary before the app worked on it, as far as the finished one still shows it."""
    if trip.get("written"):
        return agent.read_places(agent.fix_names(trip["written"]))[0]
    home = re.escape(trip["home"])
    rows = [
        line for line in trip["itinerary"].partition("**Trip total")[0].split("\n")
        if not re.search(r"^\W*Day \d+ total|\b(?:to|from) the airport\b", line)
    ]
    text = re.sub(r", lands at[^|]*", " ", "\n".join(rows))
    text = re.sub(rf"\bFlight: (?=[^|]* to {home}\b)", "RETURN FLIGHT: ", text)
    text = re.sub(rf"(?<!RETURN )\bFlight: (?={home} to)", "OUTBOUND FLIGHT: ", text)
    return re.sub(r"\|\s*(?:Free|Included|Not priced)\s*\|\s*$", "| 0 |", text, flags=re.M)


def planned_again(trip: dict) -> list[str]:
    """What is wrong after today's code has corrected the plan. The second look by
    an AI is left out, because it answers differently each time."""
    start = (hotel_dates(trip) or (date(2027, 1, 28),))[0]
    state = trip | {"itinerary": as_written(trip), "weather_results": ""}
    usual, live.trip_dates = live.trip_dates, lambda _, days: (start, start + timedelta(days=max(1, (days or 5) - 1)), True)
    try:
        itinerary = asyncio.run(agent.corrected(SimpleNamespace(state=state), review=False))
    finally:
        live.trip_dates = usual
    return broken_rules(state, itinerary)


@pytest.mark.parametrize("name", TRIPS)
def test_the_checker_finds_the_known_mistakes(name):
    trip = load(name)
    assert broken_rules(trip, trip["itinerary"]) == json.loads(EXPECTED.read_text())[name]["plan"]


@pytest.mark.parametrize("name", TRIPS)
def test_no_mistake_comes_back(name):
    assert set(planned_again(load(name))) <= set(json.loads(EXPECTED.read_text())[name]["now"])


if __name__ == "__main__":
    found = {}
    for name in TRIPS:
        trip = load(name)
        found[name] = {"plan": broken_rules(trip, trip["itinerary"]), "now": planned_again(trip)}
    lines = (f"  {json.dumps(name)}: {json.dumps(both)}" for name, both in found.items())
    EXPECTED.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    for kind in ("plan", "now"):
        print(kind, "- broken rules:", sum(len(both[kind]) for both in found.values()),
              "in", sum(bool(both[kind]) for both in found.values()), "of", len(found), "trips")
