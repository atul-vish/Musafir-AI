"""Visitors only reach their own trips, and errors and logs give nothing away."""

import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient
from google.adk.sessions import DatabaseSessionService
from sqlalchemy import text

from test_musafir import replies  # noqa: F401 - also sets up the path
import app
from musafir import learn, tools

SECRET = "/srv/app/secret.py: password for database neondb"


@pytest.fixture
def visitors(monkeypatch, tmp_path):
    """Two browsers, on one server with a real database."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    monkeypatch.setattr(app, "warm_up", lambda sessions: asyncio.sleep(0))
    with TestClient(app.app, raise_server_exceptions=False) as first:
        second = TestClient(app.app, raise_server_exceptions=False)
        second.portal = first.portal  # the same event loop
        real = app.app.state.sessions
        app.app.state.sessions = DatabaseSessionService(f"sqlite+aiosqlite:///{tmp_path}/trips.db")
        yield first, second
        first.portal.call(app.app.state.sessions.close)
        app.app.state.sessions = real


def ask(client, message, **more):
    response = client.post("/api/travel", json={"message": message} | more)
    return response, json.loads(response.text.splitlines()[-1])


@pytest.mark.parametrize("cached", [True, False])  # not cached is how Vercel runs
def test_a_visitor_cannot_reach_another_visitors_trip(visitors, replies, monkeypatch, cached):  # noqa: F811
    monkeypatch.setattr(app, "RECENT", 100 if cached else 0)
    reports = []

    async def report(note, cities, plan_id):
        reports.append(note)
        return True

    monkeypatch.setattr(learn, "report", report)
    asha, ben = visitors
    asha.get("/")
    ben.get("/")
    trip = ask(asha, "3 days in Dubai")[1]["thread_id"]
    ask(ben, "3 days in Dubai")
    asked = len(replies["prompts"])

    stranger = TestClient(app.app)  # no cookie at all
    stranger.portal = asha.portal
    for other in (ben, stranger):
        response, answer = ask(other, "make it cheaper", thread_id=trip)
        assert response.status_code == 403 and not answer["success"] and "HOTELS" not in response.text
        assert other.post("/api/report", json={"thread_id": trip, "note": "closed"}).status_code == 403
    missing = ask(ben, "make it cheaper", thread_id="user_" + "0" * 32)[0]
    assert (missing.status_code, missing.text) == (403, response.text)  # does not say which trips exist
    assert len(replies["prompts"]) == asked and reports == []

    response, answer = ask(asha, "make it cheaper", thread_id=trip)
    assert response.status_code == 200 and answer["success"] and answer["thread_id"] == trip
    assert any("New message:\nmake it" in p and "3 day Dubai trip" in p for p in replies["prompts"])
    assert asha.post("/api/report", json={"thread_id": trip, "note": "closed"}).status_code == 200


def test_the_cookie_is_kept_from_scripts_and_out_of_the_database(visitors, replies):  # noqa: F811
    asha = visitors[0]
    cookie = asha.get("/").headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie
    ask(asha, "3 days in Dubai")

    async def owners():
        async with app.app.state.sessions.db_engine.connect() as db:
            return [row[0] for row in await db.execute(text("SELECT user_id FROM sessions"))]

    assert asha.portal.call(owners) == [app.visitor_id(asha.cookies[app.COOKIE])]


def test_prices_sent_by_the_browser_are_ignored(visitors, replies):  # noqa: F811
    honest = ask(visitors[0], "3 days in Dubai")[1]
    forged = ask(visitors[1], "3 days in Dubai", price=1, total=1, discount=99, itinerary="INR 1")[1]
    assert forged["answer"] == honest["answer"] and forged["itinerary"] == honest["itinerary"]


def test_a_crash_shows_only_a_simple_error(visitors, monkeypatch):
    async def fails(*args, **kwargs):
        raise RuntimeError(SECRET)

    asha = visitors[0]
    monkeypatch.setattr(app, "run_travel_agent", fails)
    shown = ask(asha, "3 days in Dubai")[1]
    assert shown == {"success": False, "error": "Sorry, the plan could not be created. Please try again."}
    monkeypatch.setattr(app.app.state.sessions, "get_session", fails)
    trip = "user_" + "0" * 32
    for response in (
        ask(asha, "make it cheaper", thread_id=trip)[0],
        asha.post("/api/report", json={"thread_id": trip, "note": "closed"}),
    ):
        assert response.status_code == 500
        assert response.json() == {"success": False, "error": "Something went wrong. Please try again."}


def test_password_guesses_are_limited(visitors, monkeypatch):
    async def lists():
        return {"faults": [], "facts": []}

    monkeypatch.setattr(learn, "everything", lists)
    monkeypatch.setattr(app.asyncio, "sleep", lambda seconds, real=asyncio.sleep: real(0))
    monkeypatch.setenv("MUSAFIR_ADMIN_PASSWORD", "right")
    monkeypatch.setattr(app, "ON_VERCEL", True)

    def guess(password, address="1.1.1.1"):
        return visitors[0].get(
            "/api/review", headers={"X-Review-Password": password, "x-forwarded-for": address}
        ).status_code

    assert [guess("wrong"), guess("right")] == [401, 200]  # the right one clears the count
    assert [guess("wrong") for _ in range(app.WRONG_PASSWORDS)] == [401] * app.WRONG_PASSWORDS
    assert [guess("wrong"), guess("right"), guess("right", "2.2.2.2")] == [429, 429, 200]


def test_logs_leave_out_what_the_visitor_wrote(caplog):
    class Down:
        async def get_tools(self):
            raise ConnectionError("quota used up for: Best hotels for Asha, 98765 43210")

    args = {"query": "Best hotels for Asha, 98765 43210"}
    with caplog.at_level(logging.DEBUG):
        asyncio.run(tools.call_mcp(Down(), "tavily_search", args, None))
    assert "quota used up" in caplog.text and "98765" not in caplog.text


def test_database_errors_leave_out_the_trip(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    assert app.session_service().db_engine.sync_engine.hide_parameters
