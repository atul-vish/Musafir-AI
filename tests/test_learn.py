"""What the app learns is used only as the owner approved it."""

import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from test_planner import trip  # noqa: F401 - also sets up the path
import app
from musafir import learn, planner

TRIPS = [  # country and season differ
    ("Tokyo,JP", "Sensoji Temple", (35.714, 139.796), "2027-01-11"),
    ("Athens,GR", "Acropolis Museum", (37.968, 23.728), "2027-07-05"),
    ("Goa,IN", "Fort Aguada", (15.492, 73.773), "2027-10-18"),
]


def built(city, name, at, start, facts, faults=None):
    state = {"trip_request": "A trip", "user_message": "A trip", "home": "Delhi", "cities": [city], "days": 3,
             "adults": 2, "currency": "INR", "live_hotels": [], "live_flight": None, "land": None, "road": None,
             "landing_shifts": [120, 150], "start_date": start, "corrections": facts}
    reply = json.dumps({"places": [
        {"name": name, "city": city.split(",")[0], "lat": at[0], "lon": at[1], "price_usd": 5},
        {"name": "Other Garden", "city": city.split(",")[0], "lat": at[0] + 0.01, "lon": at[1], "kind": "park"},
    ]})
    return planner.build(state, planner.read(reply, [city]), faults)[0]


def fact(kind, value, place, city):
    return {"kind": kind, "value": value, "place": place, "city": city.split(",")[0]}


@pytest.mark.parametrize("city,name,at,start", TRIPS)
def test_an_approved_fact_changes_later_plans(city, name, at, start):
    assert f"Visit {name}" in built(city, name, at, start, [])
    for gone in (fact("gone", {}, f"The {name}", city), fact("shut", {"first": start, "last": "2027-12-31"}, name, city)):
        assert name not in built(city, name, at, start, [gone])
    assert "Visit New Name" in built(city, name, at, start, [fact("renamed", {"name": "New Name"}, name, city)])
    assert f"Visit {name}" in built(city, name, at, start, [fact("gone", {}, name, "Paris,FR")])
    plan = built(city, name, at, start, [fact("hours", {"opens": 840, "closes": 960}, name, city)])
    assert "14:" in next(row for row in plan.splitlines() if f"Visit {name}" in row)


def test_a_closure_outside_the_trip_changes_nothing():
    city, name, at, start = TRIPS[0]
    over = fact("shut", {"first": "2026-01-01", "last": "2026-02-01"}, name, city)
    assert f"Visit {name}" in built(city, name, at, start, [over])
    assert learn.unavailable([over], date(2027, 1, 11), 3) == ""
    assert name in learn.unavailable([fact("gone", {}, name, city)], date(2027, 1, 11), 3)


def test_a_place_the_checker_rejects_is_noted(monkeypatch):
    from musafir import checker

    city, name, at, start = TRIPS[1]
    real = checker.check

    def rejecting(state, plan):
        row = next((i for i, line in enumerate(plan.splitlines()) if name in line), None)
        bad = [checker.Problem("R5", 1, "10:00: shut today", row)] if row is not None else []
        return bad + real(state, plan)

    monkeypatch.setattr(checker, "check", rejecting)
    faults = []
    built(city, name, at, start, [], faults)
    assert faults == [("R5", name, city, "shut today")]


@pytest.mark.parametrize("kind,text", [
    ("hours", "9 to 5"), ("hours", "18:00-09:00"), ("closed_days", "Funday"), ("shut", "2027-03-01 to 2027-01-01"),
    ("shut", "2027-02-30 to 2027-03-01"), ("price", "free"), ("renamed", ""), ("magic", "1"),
])
def test_a_fact_that_cannot_be_read_is_refused(kind, text):
    with pytest.raises(ValueError):
        learn.read_value(kind, text)


def test_facts_are_read():
    assert learn.read_value("hours", "09:00-17:30") == {"opens": 540, "closes": 1050}
    assert learn.read_value("closed_days", "Monday and Tuesday") == {"closed": [0, 1]}
    assert learn.read_value("renamed", "A | B\n") == {"name": "A B"}


@pytest.fixture
def client(monkeypatch):
    from google.adk.sessions import InMemorySessionService
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import StaticPool

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: __import__("asyncio").sleep(0))
    monkeypatch.setattr(app.asyncio, "sleep", lambda seconds, real=app.asyncio.sleep: real(0))
    with TestClient(app.app) as client:
        real, app.app.state.sessions = app.app.state.sessions, InMemorySessionService()
        engine = app.app.state.sessions.db_engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
        yield client
        client.portal.call(engine.dispose)
        app.app.state.sessions = real


def test_only_the_owner_can_see_or_change_what_is_learned(client, monkeypatch):
    async def lists():
        return {"faults": [], "facts": []}

    monkeypatch.setattr(learn, "everything", lists)
    monkeypatch.delenv("MUSAFIR_ADMIN_PASSWORD", raising=False)
    assert client.get("/api/review").status_code == 404
    monkeypatch.setenv("MUSAFIR_ADMIN_PASSWORD", "correct horse battery")
    new = {"place": "X", "city": "Y", "kind": "gone"}
    for headers in ({}, {"X-Review-Password": "wrong"}):
        assert client.get("/api/review", headers=headers).status_code == 401
        assert client.post("/api/review/fact", json=new, headers=headers).status_code == 401
        assert client.post("/api/review/delete", json={"table": "fact", "key": "k"}, headers=headers).status_code == 401
    right = {"X-Review-Password": "correct%20horse%20battery"}
    assert client.get("/api/review", headers=right).json() == {"faults": [], "facts": []}
    assert client.post("/api/review/fact", json=new | {"kind": "price", "value": "lots"}, headers=right).status_code == 400
    assert client.get("/review").status_code == 200


def test_a_report_is_checked_before_it_is_kept(client, monkeypatch):
    kept = []

    async def report(note, cities, plan_id):
        kept.append(note)
        return True

    monkeypatch.setattr(learn, "report", report)
    plan_id = "user_" + "a" * 32
    client.cookies.set(app.COOKIE, "mine")
    client.portal.call(lambda: app.app.state.sessions.create_session(
        app_name=app.APP_NAME, user_id=app.visitor_id("mine"), session_id=plan_id))
    for bad in ({"thread_id": "x", "note": "closed"}, {"thread_id": plan_id, "note": "a"},
                {"thread_id": plan_id, "note": "a" * 501}):
        assert client.post("/api/report", json=bad).status_code == 422
    assert client.post("/api/report", json={"thread_id": plan_id, "note": "The museum is shut"}).json() == {"success": True}
    assert kept == ["The museum is shut"]
