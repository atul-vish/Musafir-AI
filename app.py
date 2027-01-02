import asyncio
import hashlib
import json
import logging
import os
import secrets
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import unquote
from weakref import WeakValueDictionary

import litellm  # noqa: F401 - slow to load, and ADK would wait for the first trip
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.adk.sessions import DatabaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.genai import types
from pydantic import BaseModel, Field
from sqlalchemy import text as sql
from sqlalchemy.engine import make_url

from musafir import learn
from musafir.agent import root_agent
from musafir.llm import OutOfRequests
from musafir.tools import tavily

logger = logging.getLogger("musafir")

BASE_DIR = Path(__file__).resolve().parent
APP_NAME = "musafir"
# The app has no logins. This cookie says which browser a trip belongs to.
COOKIE = "musafir_visitor"

# ADK rejects two runs at once in one conversation, e.g. from two browser tabs.
# shortcut: only covers one server process, use a database lock for more.
conversation_locks = WeakValueDictionary()
saving = set()  # plans already shown that are still being saved
planning = set()  # keeps a plan running if the browser goes away
# Conversations saved by this process, so a follow-up need not read them again.
# Vercel can run several processes, so there each follow-up reads the database.
ON_VERCEL = bool(os.getenv("VERCEL"))
recent = {}
RECENT = 0 if ON_VERCEL else 100
DAILY_PLANS = 5  # per visitor on the public site, to protect the free API quotas
WRONG_PASSWORDS = 10  # per visitor and day, on the review page
MAX_MESSAGE = 2000  # characters
SECTIONS = ("flight_results", "hotel_results", "weather_results")


def session_service() -> DatabaseSessionService:
    """Saved plans, in the PostgreSQL database that DATABASE_URL points to."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is missing. Please add it to your .env file.")

    # ADK needs the asyncpg driver, which takes the SSL mode as "ssl" and
    # rejects libpq-only settings such as channel_binding.
    url = make_url(database_url)
    ssl = url.query.get("sslmode", "require")
    url = url.set(drivername="postgresql+asyncpg", query={"ssl": ssl})
    # Database errors are logged, and would list the visitor's whole trip.
    return DatabaseSessionService(
        url.render_as_string(hide_password=False), hide_parameters=True
    )


async def warm_up(sessions: DatabaseSessionService) -> None:
    """Connect to the database and Tavily before the first trip needs them."""
    results = await asyncio.gather(
        sessions.prepare_tables(), tavily.get_tools(), return_exceptions=True
    )
    for error in results:
        if isinstance(error, Exception):  # the first trip will try again
            logger.warning("Warm-up failed: %s", type(error).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sessions = session_service()
    warming = asyncio.create_task(warm_up(app.state.sessions))
    yield
    warming.cancel()
    await asyncio.gather(*saving)
    await tavily.close()
    await app.state.sessions.close()


app = FastAPI(
    title="Musafir AI",
    description="Google ADK Multi-Agent Travel Planner with FastAPI Frontend",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.exception_handler(Exception)
async def crashed(request: Request, error: Exception):
    """The details go to the server's log, never to the visitor."""
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Something went wrong. Please try again."},
    )


def visitor_id(cookie: str) -> str:
    """Whose trips these are. Hashed, so the database does not hold working cookies."""
    return hashlib.sha256(cookie.encode()).hexdigest()


def set_visitor(response, cookie: str) -> None:
    response.set_cookie(
        COOKIE, cookie, max_age=365 * 86400, httponly=True, secure=ON_VERCEL, samesite="lax"
    )


async def owns(sessions, visitor: str, thread_id: str) -> bool:
    """Whether this trip was saved for this visitor."""
    async with conversation_locks.setdefault(thread_id, asyncio.Lock()):  # it may still be saving
        return (sessions, visitor, thread_id) in recent or bool(
            await sessions.get_session(
                app_name=APP_NAME, user_id=visitor, session_id=thread_id,
                config=GetSessionConfig(num_recent_events=0),
            )
        )


def not_yours() -> JSONResponse:
    # Also for a trip that does not exist, so that nobody can find out which do.
    return JSONResponse(
        status_code=403,
        content={
            "success": False,
            "error": "That trip can't be continued from this browser. "
            "Press Generate plan again to start a new one.",
        },
    )


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


def address(request: Request) -> str:
    # Vercel overwrites this header, so a visitor cannot fake it. Elsewhere they could.
    if ON_VERCEL:
        return request.headers.get("x-forwarded-for", "")
    return request.client.host if request.client else ""


def hashed(address: str) -> str:
    # Salted, so that the table does not hold readable IP addresses.
    return hashlib.sha256(f"{os.getenv('DATABASE_URL')} {address}".encode()).hexdigest()


async def over_daily_limit(engine, address: str, most: int) -> bool:
    """Count one more try for this visitor today. Kept in the database, because
    each server process on Vercel has its own memory."""
    async with engine.begin() as db:
        await db.execute(
            sql(
                "CREATE TABLE IF NOT EXISTS daily_plans (visitor TEXT, day DATE, "
                "plans INTEGER, PRIMARY KEY (visitor, day))"
            )
        )
        await db.execute(sql("DELETE FROM daily_plans WHERE day < CURRENT_DATE"))
        plans = await db.scalar(
            sql(
                "INSERT INTO daily_plans VALUES (:visitor, CURRENT_DATE, 1) "
                "ON CONFLICT (visitor, day) DO UPDATE "
                "SET plans = daily_plans.plans + 1 RETURNING plans"
            ),
            {"visitor": hashed(address)},
        )
    return plans > most


async def run_travel_agent(
    sessions: DatabaseSessionService,
    visitor: str,
    message: str,
    thread_id: str | None,
    on_section: Callable[[str, str], None] = lambda name, text: None,
) -> dict:
    """Plan a trip. The plan is returned first and saved afterwards."""
    new = not thread_id
    thread_id = thread_id or f"user_{uuid.uuid4().hex}"
    # Held until the plan is saved, so that a follow-up sees it.
    lock = conversation_locks.setdefault(thread_id, asyncio.Lock())
    await lock.acquire()
    try:
        result, save = await build_plan(
            sessions, visitor, message, thread_id, new, on_section
        )
    except BaseException:
        lock.release()
        raise
    task = asyncio.create_task(save)
    saving.add(task)
    task.add_done_callback(lambda done: (saving.discard(done), lock.release()))
    return result


async def build_plan(
    sessions, visitor: str, message: str, thread_id: str, new: bool, on_section
):
    """The plan, and a coroutine that saves it."""
    start = time.perf_counter()
    timings = []
    key = {"app_name": APP_NAME, "user_id": visitor, "session_id": thread_id}
    # Taken out until this plan is saved, so a failed save is read again.
    saved = recent.pop((sessions, visitor, thread_id), None)
    if saved is None and not new:  # a new conversation has no history to read
        saved = await sessions.get_session(
            **key, config=GetSessionConfig(num_recent_events=0)
        )
        timings.append(f"history {time.perf_counter() - start:.1f}s")

    # Run in memory and save once, because saving every step is slow.
    runner = InMemoryRunner(node=root_agent, app_name=APP_NAME)
    await runner.session_service.create_session(**key, state=saved and saved.state)
    llm_calls = 0
    state = {}
    async for event in runner.run_async(
        user_id=visitor, session_id=thread_id, new_message=types.UserContent(message)
    ):
        if event.usage_metadata:
            llm_calls += 1
            timings.append(f"{event.author} {time.perf_counter() - start:.1f}s")
        state.update(event.actions.state_delta)
        for name, text in event.actions.state_delta.items():
            # The itinerary is only shown once the app has corrected it.
            if name in SECTIONS or (
                name == "itinerary" and event.node_info.name == "check_itinerary"
            ):
                on_section(name, text)
            elif name == "draft":  # estimates, until the live prices are in
                timings.append(f"draft {time.perf_counter() - start:.1f}s")
                on_section("itinerary", text)

    state.pop("draft", None)
    timings.append(f"shown {time.perf_counter() - start:.1f}s")

    async def save():
        try:
            session = saved or await sessions.create_session(**key)
            await sessions.append_event(
                session,
                Event(author=APP_NAME, actions=EventActions(state_delta=state)),
            )
            session.events.clear()  # only the state is needed again
            recent[sessions, visitor, thread_id] = session
            if len(recent) > RECENT:
                del recent[next(iter(recent))]
            timings.append(f"saved {time.perf_counter() - start:.1f}s")
        except Exception:
            logger.exception("Could not save the plan")  # it is already shown
        print("Plan finished. Time since the request:", ", ".join(timings))

    result = {
        "thread_id": thread_id,
        "answer": state["answer"],
        "flight_results": state["flight_results"],
        "hotel_results": state["hotel_results"],
        "weather_results": state["weather_results"],
        "itinerary": state["itinerary"],
        "llm_calls": llm_calls,
    }
    return result, save()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    response = templates.TemplateResponse(request=request, name="index.html")
    # Set again on each visit, so that it does not run out for a regular visitor.
    set_visitor(response, request.cookies.get(COOKIE) or secrets.token_urlsafe(32))
    return response


@app.post("/api/travel")
async def travel_planner(request: Request, body: TravelRequest):
    message = body.message.strip()
    if not message:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Message cannot be empty."},
        )
    if len(message) > MAX_MESSAGE:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Please write a shorter request."},
        )

    sessions = request.app.state.sessions
    cookie = request.cookies.get(COOKIE) or secrets.token_urlsafe(32)
    visitor = visitor_id(cookie)
    if body.thread_id and not await owns(sessions, visitor, body.thread_id):
        return not_yours()

    if ON_VERCEL:
        try:
            limited = await over_daily_limit(sessions.db_engine, address(request), DAILY_PLANS)
        except Exception:
            logger.exception("Could not count the plan")  # still plan the trip
            limited = False
        if limited:
            return JSONResponse(
                status_code=429,
                content={
                    "success": False,
                    "error": f"You have used today's {DAILY_PLANS} free plans. "
                    "Please come back tomorrow.",
                },
            )

    lines = asyncio.Queue()  # one JSON object per line, the plan itself last

    async def plan():
        try:
            result = await run_travel_agent(
                sessions,
                visitor,
                message,
                body.thread_id,
                lambda name, text: lines.put_nowait({"section": name, "text": text}),
            )
            lines.put_nowait({"success": True, **result})
        except Exception as error:
            logger.exception("Could not build the plan")
            text = "Sorry, the plan could not be created. Please try again."
            while error:  # ADK wraps the errors of nested steps
                if isinstance(error, OutOfRequests):
                    text = (
                        "Today's free AI requests are used up. They come back "
                        "slowly, so please try again in a few hours."
                    )
                error = getattr(error, "error", None)
            lines.put_nowait({"success": False, "error": text})

    task = asyncio.create_task(plan())
    planning.add(task)
    task.add_done_callback(planning.discard)

    async def stream():
        line = {}
        while "success" not in line:
            line = await lines.get()
            yield json.dumps(line) + "\n"
        # The page already has the plan. Vercel may pause the server once the
        # response ends, so end it after the plan is saved.
        await asyncio.gather(*saving)

    response = StreamingResponse(stream(), media_type="application/x-ndjson")
    set_visitor(response, cookie)
    return response


class Report(BaseModel):
    thread_id: str = Field(pattern=r"^user_[0-9a-f]{32}$")
    note: str = Field(min_length=3, max_length=500)


@app.post("/api/report")
async def report_problem(request: Request, body: Report):
    session = await request.app.state.sessions.get_session(
        app_name=APP_NAME, user_id=visitor_id(request.cookies.get(COOKIE, "")),
        session_id=body.thread_id, config=GetSessionConfig(num_recent_events=0),
    )
    if not session:
        return not_yours()
    cities = session.state.get("cities") or []
    if not await learn.report(body.note, cities, body.thread_id):
        return JSONResponse(
            status_code=503, content={"error": "The report could not be saved. Please try again later."}
        )
    return {"success": True}


async def owner(request: Request, x_review_password: str = Header("")):
    """Only the owner may read or change what the app has learned."""
    password = os.getenv("MUSAFIR_ADMIN_PASSWORD")
    if not password:
        raise HTTPException(404, "The review page is off.")
    # Counted before the check, so that guesses sent at the same moment all count.
    engine, tries = request.app.state.sessions.db_engine, f"review {address(request)}"
    if await over_daily_limit(engine, tries, WRONG_PASSWORDS):
        raise HTTPException(429, "Too many wrong passwords. Please try again tomorrow.")
    if not secrets.compare_digest(unquote(x_review_password).encode(), password.encode()):
        await asyncio.sleep(1)  # slows down guessing
        raise HTTPException(401, "Wrong password.")
    async with engine.begin() as db:  # the right password clears the count
        await db.execute(sql("DELETE FROM daily_plans WHERE visitor = :visitor"), {"visitor": hashed(tries)})


class Fact(BaseModel):
    place: str
    city: str
    kind: str
    value: str = ""
    fault: str = ""


class Removal(BaseModel):
    table: Literal["fault", "fact"]
    key: str


def done(saved):
    if saved is None or saved is False:
        raise HTTPException(503, "The database could not be reached. Please try again.")
    return saved


@app.get("/review", response_class=HTMLResponse)
async def review_page(request: Request):
    return templates.TemplateResponse(request=request, name="review.html")


@app.get("/api/review", dependencies=[Depends(owner)])
async def review_lists():
    return done(await learn.everything())


@app.post("/api/review/fact", dependencies=[Depends(owner)])
async def review_approve(body: Fact):
    try:
        done(await learn.approve(body.place, body.city, body.kind, body.value, body.fault))
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"success": True}


@app.post("/api/review/delete", dependencies=[Depends(owner)])
async def review_delete(body: Removal):
    done(await learn.delete(body.table, body.key))
    return {"success": True}


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "AI Travel Planner API is running"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
