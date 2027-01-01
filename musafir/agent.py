"""Musafir AI as a Google ADK workflow.

    trip_agent -> flight_agent  \
               -> hotel_agent    } -> itinerary_agent -> final_agent
               -> weather_agent /

The hotel search starts alongside trip_agent.

Live prices can take longer than the itinerary. Then show_draft shows the plan
with estimates, and live_results puts the real flights and hotels into it.

Each LLM agent is preceded by a small function that writes its prompt, and
the function's return value becomes the agent's user message.
"""

import os

import certifi
from dotenv import load_dotenv

# Both must run before the imports below. load_dotenv() finds the .env file
# here or in a parent folder.
load_dotenv()
os.environ["SSL_CERT_FILE"] = os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import asyncio
import json
import logging
import re
from datetime import date, datetime, timedelta

from google.adk import Agent, Context, Workflow
from google.adk.workflow import JoinNode, RetryConfig, node
from google.genai import types

from . import facts, learn, live, planner, tools
from .budget import check_budget, read_budget, remove_claims
from .checker import check, check_summary, fix_dates, mark
from .checks import (
    add_fares,
    drop_pass_advice,
    drop_defunct_airlines,
    drop_repeated_hotels,
    fare_rides,
    fix_names,
    fix_places,
    insert_days,
    label_free,
    split_days,
    unpaid_pass,
    unpriced,
)
from .costs import with_totals
from .flights import (
    add_landings,
    as_hours,
    clock_changes,
    ensure_return,
    find_zone,
    fix_return_city,
    flight_minutes,
    landing,
    lands_much_earlier,
    leg_minutes,
    one_outbound,
    outbound_rule,
    read_time,
)
from .land import ASKED_LONGEST, asked_mode, choose_land, land_journey, land_rule, travel_section
from .llm import FAST_MODEL, MAIN_MODEL, ContinuingLlm
from .moves import join_cities
from .review import apply_corrections, review_prompt
from .road import (
    asked_for, far_from, is_easy, plan_road, read_towns, real_places, road_budget, road_days, road_rule,
    road_section, towns_between,
)
from .rides import PER_USD, airport_rides, price_rides, trip_currency
from .schedule import add_meals, follow, market_days, read_places, stay_near
from .tours import tour_hours
from .weather import format_weather

logger = logging.getLogger(__name__)

# The new planner: the AI only suggests places, and code builds the days.
NEW_PLANNER = os.getenv("MUSAFIR_PLANNER") == "new"

# Groq's per-minute limits are easy to hit, so wait and try again.
RETRY = RetryConfig(
    max_attempts=4,
    initial_delay=6,
    jitter=0.2,
    exceptions=[
        "RateLimitError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
        "Timeout",
    ],
)


def llm_agent(
    name,
    instruction,
    max_tokens,
    output_key=None,
    model=MAIN_MODEL,
    max_continuations=1,
    patient=True,
):
    return node(
        Agent(
            name=name,
            model=ContinuingLlm(model, max_continuations, patient),
            instruction=instruction,
            include_contents="none",
            output_key=output_key,
            generate_content_config=types.GenerateContentConfig(
                max_output_tokens=max_tokens
            ),
        ),
        retry_config=RETRY if patient else None,
    )


# ---------- Live searches that the draft does not wait for ----------

LUXURY = re.compile(r"(?i)luxur|5.star|five.star")
SOON = 0.5  # seconds. A repeated search is answered from memory well within it.
# By kind and conversation, until live_results picks them up.
# shortcut: a plan that fails in between leaves its small result here.
searching = {}


async def soon(ctx: Context, kind: str, search):
    """The result of a live search, or None and state["<kind>_loading"] set if
    it needs longer."""

    async def safely():
        try:
            return await search
        except Exception as error:  # the estimates still make a plan
            logger.warning("Live %s failed: %s", kind, type(error).__name__)

    task = asyncio.create_task(safely())
    done, _ = await asyncio.wait({task}, timeout=SOON)
    if not done:
        searching[kind, ctx.session.id] = task
        ctx.state[f"{kind}_loading"] = True
        return None
    return task.result()


# ---------- A head start on the hotel search ----------


async def search_hotels(ctx: Context, names: str, trip_request: str) -> str:
    query = f"Best hotels in {names} for {trip_request}" if names else f"Best hotels for {trip_request}"
    return await tools.call_mcp(tools.tavily, "tavily_search", {"query": query}, ctx)


async def early_hotel_search(ctx: Context, node_input: str) -> None:
    """Search for hotels while trip_agent is still reading the request."""
    if live.enabled():  # Google Hotels is asked instead, once the cities are known
        ctx.state["early_hotels"] = ""
        return
    names = ", ".join(map(name_of, ctx.state.get("cities") or []))  # previous trip
    ctx.state["early_hotels"] = await search_hotels(ctx, names, node_input)


# ---------- Trip: what is being asked, including follow-ups ----------


# Words that say how long a trip is.
LENGTH = re.compile(r"(?i)\b(?:days?|nights?|weeks?|weekend|fortnight|till|until)\b|\d\s*(?:-|to)\s*\d|\d[dn]\b")

# A message that plans a trip of its own starts fresh. The model tends to glue it to the last one.
OWN_TRIP = re.compile(r"(?i)\bplan\b[^.!?]*\btrip\b|\bfrom [a-z]+ to [a-z]+\b")
CHANGE = re.compile(r"(?i)\b(?:same|previous|above|again|instead)\b")


def previous_trip(state, message: str) -> str:
    if OWN_TRIP.search(message) and not CHANGE.search(message):
        return ""
    return state.get("trip_request") or ""


def on_a_budget(asked: str) -> bool:
    return bool(read_budget(asked) or re.search(r"(?i)\bcheap|\blow.?cost|\bbudget\b", asked))


def trip_prompt(ctx: Context, node_input: str) -> str:
    ctx.state["user_message"] = node_input
    return f"""
Previous trip request in this conversation:
{previous_trip(ctx.state, node_input) or "(none)"}

New message:
{node_input}

If the new message changes the previous trip (for example "make it cheaper"
or "add two days"), merge both into one complete trip request. If it
describes a new trip, or there is no previous one, use the new message
unchanged.

Today is {date.today()}. Reply with ONLY this JSON object:
{{"request": "<the complete trip request>",
  "city": "<the single main or first destination city as City,CountryCode,
           e.g. Tokyo,JP, or an empty string if there is no destination>",
  "days": <the total number of days of the trip, or 0 if not said>,
  "cities": ["<every city to stay overnight in, in the order of the trip, each
              as City,CountryCode. For a country with no city named, use one
              city up to 4 days and two to four cities for longer>"],
  "from_city": "<the departure city as City,CountryCode, or an empty string if
                none is given>",
  "from_zone": "<IANA time zone of from_city, e.g. America/New_York>",
  "to_zone": "<IANA time zone of city, e.g. Asia/Tokyo>",
  "start_date": "<first day as YYYY-MM-DD, estimated if only a month or season
                 is given, or an empty string if nothing is given>",
  "airports": {{"<from_city and every one of the cities, without the country
                  code>": "<its main international IATA airport codes, comma
                  separated, e.g. HND,NRT for Tokyo. For a city without one the
                  nearest one, e.g. KIX for Kyoto>"}},
  "airport_ride": <minutes by public transport from the last of the cities to
                  its airport above>,
  "currency": "<ISO code of the currency the user mentions, otherwise of the
               departure country>",
  "adults": <number of travellers, 1 if not said>,
  "flight_hours": <usual hours in total from from_city to city by air, with a
                  stop if there is no direct flight, or 0 if unknown>,
  "by_land": {{"there": {{"mode": "<train, bus or car: what most people take from
              from_city to city if they do not fly, or what the user asks for>",
              "km": <distance>, "hours": <usual hours>, "fare": <one ticket, or
              one private car, in that currency>}},
              "back": {{<the same from the last of the cities to from_city>}}}},
              or null if there is no land route>,
  "route": <only for a road trip or a trip by car, otherwise []:
            [["<City,CountryCode>", <latitude>, <longitude>], ...] with from_city first,
            then towns to sleep in along the most direct main road to the
            destination, at most 350 km apart, with every place the user names,
            and the destination that the user names last. Nothing that leads
            away from the destination>}}
"""


trip_agent = llm_agent(
    "trip_agent",
    "You read travel requests and reply only with JSON.",
    max_tokens=1500,
    model=FAST_MODEL,
)


# The fast model sometimes makes up a date or a second traveller.
SAYS_WHEN = re.compile(
    r"\d(?:st|nd|rd|th)\b|\d[/.-]\d|\b20\d\d\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|\b(?:today|tomorrow|next|this|weekend|week|month|spring|summer|autumn|fall|winter|monsoon"
    r"|christmas|new year|diwali|holi|eid|easter|season|blossom|holidays?)\b", re.I
)
SAYS_WHO = re.compile(
    r"\b(?:we|us|our|couple|honeymoon|famil(?:y|ies)|wife|husband|partner|friends?|adults?|people"
    r"|persons?|pax|travell?ers?|group|parents?|mother|father|mom|dad|brother|sister|kids?|children"
    r"|son|daughter|girlfriend|boyfriend|colleagues?|(?:for|of) (?:two|three|four|five|six|[2-9])"
    r"|hum|log|parivar|dost)\b(?! ?-?days?)", re.I
)
SAYS_MONEY = re.compile(
    r"[₹$€£¥]|\b(?:rs|rupees?|dollars?|euros?|pounds?|dirhams?|yen|baht|ringgit|rupiah|francs?|yuan|won|riyals?|lira)\b", re.I
)


def trip_money(guess: str, from_city: str | None, said: str) -> str:
    """The user's currency, or the one of the departure country if they named none.
    The fast model sometimes takes the destination's."""
    if not said.isascii() or SAYS_MONEY.search(said) or guess and re.search(rf"\b{guess}\b", said, re.I):
        return guess
    # The first two letters of a currency are its country, except for the euro.
    return next((code for code in PER_USD if code[:2] == country(from_city or "")), guess)


towns_agent = llm_agent(
    "towns_agent",
    "You know the main roads of every country and reply only with a list of towns.",
    max_tokens=1000,  # with its thinking; the small model names towns off the way
    max_continuations=0,
    patient=False,  # the first route still makes a plan
)


async def find_road(ctx: Context, route, home: str, message: str, days: int, currency: str, adults: int, ends: list) -> tuple:
    """plan_road with real positions, and with better stops if the first ones are poor."""

    async def placed(points: list) -> list:
        return real_places(points, await tools.locate([str(p[0]) for p in points if isinstance(p, list) and p]))

    route = await placed(route if isinstance(route, list) else [])
    named = {name_of(p[0]).lower() for p in route}
    if home.lower() not in named or len(named) < 2:  # the model left the route out
        missing = [c for c in ends if c and name_of(c).lower() not in named]
        found = await tools.locate(missing)
        route += [[c, *found[c]] for c in missing if c in found]
    if not route:
        return None, ""
    end = asked_for(home, message)
    if end and not any(name_of(p[0]).lower() == end.lower() for p in route):
        place = f"{end},{country(route[0][0])}"
        at = (await tools.locate([place])).get(place)
        if at and far_from(at, route):  # the model forgot where the trip goes
            route.append([place, *at])
    road, problem = plan_road(route, home, message, days, currency, adults)
    if is_easy(road) or road and road["must"]:
        return road, problem
    end = next((p for p in route if road and name_of(p[0]) == road["end"]), route[-1])
    start = next((p for p in route if name_of(p[0]).lower() == home.lower()), None)
    if not start:
        return road, problem

    async def other_towns() -> list:
        if country(start[0]) == country(end[0]) == "IN":
            return towns_between(start, end)
        reply = await ctx.run_node(
            towns_agent,
            node_input=f"Name the 8 largest towns with hotels on the shortest main road from {home} to "
            f"{name_of(end[0])}, spread evenly over the way, in the order of the drive. Leave out any town "
            "that needs a detour. One per line, only the name and the country code, such as:\nLyon,FR",
        )
        towns = read_towns(reply)
        found = await tools.locate(towns)
        return [[town, *found[town]] for town in towns if town in found]

    try:
        better, _ = plan_road([start, *await other_towns(), end], home, message, days, currency, adults)
    except Exception as error:
        logger.warning("No other towns: %s", type(error).__name__)
        better = None

    def length(plan: dict) -> tuple:
        return plan["detour"], sum(leg["km"] for leg in plan["legs"])

    if better and (not road or is_easy(better) or length(better) < length(road)):
        return better, ""
    return road, problem


def parse_trip(reply: str) -> tuple | None:
    """(trip, request, city) from the model's JSON, or None if it is unusable."""
    try:
        trip = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group())
        return trip, trip["request"].strip(), (trip["city"] or "").strip()
    except (AttributeError, ValueError, KeyError, TypeError):
        return None


# The fast model now and then answers with something that is not the JSON asked for.
trip_retry = llm_agent(
    "trip_retry",
    "You read travel requests and reply only with JSON.",
    max_tokens=3000,
    max_continuations=0,
)


def only_one_city(trip: dict, message: str) -> bool:
    """Six days or more in one city that the user did not name, as when "Japan"
    is read as Tokyo alone."""
    cities = trip.get("cities") if isinstance(trip.get("cities"), list) else []
    home = name_of(trip.get("from_city")).lower()
    stops = [c for c in cities if isinstance(c, str) and name_of(c).lower() != home]
    days = trip.get("days")
    return len(stops) == 1 and isinstance(days, int) and days >= 6 and name_of(stops[0]).lower() not in message.lower()


async def read_trip(ctx: Context, node_input: str, user_message: str) -> str:
    """Save the trip. An unusable reply is asked for again from the main model;
    after that, plan from the raw message and say so."""
    found = parse_trip(node_input)
    if not found:
        print(f"The request could not be read, so {MAIN_MODEL} reads it again. The reply began: {node_input[:200]!r}")
        try:
            found = parse_trip(await ctx.run_node(trip_retry, node_input=trip_prompt(ctx, user_message)))
        except Exception as error:
            logger.warning("No second reading: %s", type(error).__name__)
    ctx.state["unread"] = not found
    before = ctx.state.get("reading")
    first = before[3] if before and len(before) > 3 else ""
    change = planner.typed_after(user_message, first)
    kept = []
    if NEW_PLANNER and before and planner.is_edit(change) and previous_trip(ctx.state, change):
        # Now, as the reply of the itinerary agent takes the place of the old plan.
        kept = planner.pin(ctx.state.get("candidates") or [], ctx.state.get("itinerary") or "")
        towns = found[0].get("cities") if found else None
        known = {name_of(c).lower() for c in before[0].get("cities") or []}
        if any(name_of(c).lower() not in known and planner.goes_to(change, name_of(c)) for c in towns or []):
            kept = []  # a new city to go to
    order = None
    if NEW_PLANNER and before and previous_trip(ctx.state, change):
        order = planner.reorder(change, before[0].get("cities") or [])
    if order:  # the same places, with two cities visited the other way round
        kept = ctx.state.get("candidates") or []
    if kept:  # only the places change, so the trip is the one already read
        found = tuple(before[:3])
    if order and kept:
        moved = {"airport_ride": 0} if order[-1] != found[0]["cities"][-1] else {}  # the old last city's
        found = ({**found[0], "cities": order, **moved}, *found[1:])
    ctx.state["reordered"] = bool(order and kept)
    ctx.state["kept_places"] = kept
    ctx.state["change"] = change if kept else ""
    ctx.state["no_safari"] = bool(kept) and (
        ctx.state.get("no_safari", False) or bool(re.search(r"(?i)\b(?:remove|skip|drop|take out)\b.*\bsafari", user_message))
    )
    if not kept and found and only_one_city(found[0], user_message):
        note = (
            "\nIf the message names a country or region and no city in it, list the two to four cities "
            "that a trip of this length usually visits. If it means one city or a small area, keep one."
        )
        try:
            again = parse_trip(await ctx.run_node(trip_retry, node_input=trip_prompt(ctx, user_message) + note))
            found = again or found
        except Exception as error:
            logger.warning("No second reading: %s", type(error).__name__)
    trip, request, city = found or ({}, "", "")
    said = f"{previous_trip(ctx.state, user_message)} {user_message}"
    if said.isascii() and not kept:  # the words below are English
        if not SAYS_WHEN.search(said):
            trip["start_date"] = ""
        if not SAYS_WHO.search(said):
            trip["adults"] = 1
    ctx.state["trip_request"] = request or user_message
    ctx.state["reading"] = [dict(trip), request, city, first if kept else user_message] if found else None
    cities = trip.get("cities")
    cities = [c.strip() for c in cities if isinstance(c, str) and c.strip()][:6] if isinstance(cities, list) else []
    cities = cities or ([city] if city else [])
    home = name_of(trip.get("from_city"))
    # The departure city is not somewhere to fly to.
    cities = [c for c in cities if name_of(c).lower() != home.lower()]
    city = cities[0] if cities else ""
    ctx.state["city"] = city
    ctx.state["domestic"] = bool(city) and country(cities[-1]) == country(trip.get("from_city") or "")
    ctx.state["cities"] = cities
    ctx.state["home"] = home
    stated = re.findall(r"(\d+)\s*-?\s*day", ctx.state["trip_request"].lower())
    days = trip.get("days")
    if not (isinstance(days, int) and 0 < days <= 30):
        days = int(stated[0]) if len(stated) == 1 else 0
    ctx.state["days"] = days
    ctx.state["start_date"] = str(trip.get("start_date") or "")
    codes = trip.get("airports")
    ctx.state["airports"] = {
        name_of(name).lower(): code.replace(" ", "")
        for name, code in (codes.items() if isinstance(codes, dict) else [])
        if re.fullmatch(r"[A-Z]{3}(, ?[A-Z]{3})*", str(code))
    }
    ride = trip.get("airport_ride")
    ctx.state["airport_ride"] = ride if isinstance(ride, int) and 0 < ride <= 300 else 0
    currency = str(trip.get("currency") or "")
    currency = currency if re.fullmatch(r"[A-Z]{3}", currency) else ""
    ctx.state["currency"] = trip_money(currency, trip.get("from_city"), said)
    adults = trip.get("adults")
    ctx.state["adults"] = adults if isinstance(adults, int) and 0 < adults <= 9 else 1
    asked = asked_mode(user_message, request)
    ways = trip.get("by_land")
    ways = ways if isinstance(ways, dict) else {}
    legs = [
        choose_land(
            ways.get(way), asked, ctx.state["domestic"], ctx.state["adults"],
            ctx.state["currency"], cities,
        )
        for way in ("there", "back")
    ]
    # shortcut: a trip that is short one way only flies both ways. Mixing them
    # needs one-way fares.
    ctx.state["land"] = legs if home and cities and all(legs) else None
    ctx.state["road"], ctx.state["road_problem"] = None, ""
    if asked == "car" and home and not (ctx.state["land"] and len(cities) == 1):
        said = f"{user_message}\n{request}"
        if not LENGTH.search(said):  # the model's own guess leaves too little time there
            days = 0
        road, ctx.state["road_problem"] = await find_road(
            ctx, trip.get("route"), home, said, days, ctx.state["currency"], ctx.state["adults"],
            [str(trip.get("from_city") or ""), *cities],
        )
        if road:
            ctx.state["road"] = road
            ctx.state["land"] = [{"mode": "car"} | road["legs"][i] for i in (0, -1)]
            cities, days = road["cities"], road["days"]
            city = cities[0]
            ctx.state["cities"], ctx.state["city"] = cities, city
    if not ctx.state["land"]:
        order, ctx.state["airports"] = await fix_order(ctx, cities, ctx.state["airports"], user_message, bool(kept))
        if order[-1:] != cities[-1:]:
            ctx.state["airport_ride"] = 0  # the old last city's
        cities, city = order, order[0] if order else ""
        ctx.state["cities"], ctx.state["city"] = cities, city
        ctx.state["domestic"] = bool(city) and country(cities[-1]) == country(trip.get("from_city") or "")
        if ctx.state["reading"]:  # a later change starts from this
            now = {"cities": cities, "airports": ctx.state["airports"], "airport_ride": ctx.state["airport_ride"]}
            ctx.state["reading"] = [ctx.state["reading"][0] | now, *ctx.state["reading"][1:]]
    # The hotel dates and the itinerary must agree on it.
    ctx.state["days"] = days or (max(5, len(cities) + 1) if cities else 0)
    ctx.state["asked_mode"] = asked
    # Set again by the flight and hotel steps, so nothing old is left over.
    ctx.state["live_flight"] = None
    ctx.state["live_hotels"] = []
    ctx.state["flights_loading"] = ctx.state["hotels_loading"] = False
    hours = trip.get("flight_hours")
    # Without it the itinerary is written again once the real flight is known.
    unknown = 2 if ctx.state["domestic"] else 0
    ctx.state["flight_hours"] = hours if isinstance(hours, (int, float)) and 0 < hours < 48 else unknown

    # The first city in each country is the one flown to.
    arrivals = [
        c for i, c in enumerate(cities) if i == 0 or country(c) != country(cities[i - 1])
    ]
    if road := ctx.state["road"]:  # the weather is for where the trip goes
        arrivals = [c for c in cities if name_of(c) == road["end"]]
    home_zone = find_zone(trip.get("from_city"), trip.get("from_zone"))

    def change(place: str) -> int | None:
        """Minutes that place's clock is ahead of home."""
        guess = trip.get("to_zone") if country(place) == country(city) else None
        return clock_changes(home_zone, find_zone(place, guess), trip.get("start_date"))

    ctx.state["arrivals"] = arrivals
    ctx.state["changes"] = [change(c) for c in arrivals]
    ctx.state["clock_change"] = change(city) if city else None
    ctx.state["last_change"] = change(cities[-1]) if cities else None
    if trip.get("from_city") and ctx.state["clock_change"] is None:
        logger.warning("No landing times, because a time zone is unknown: %s", trip)
    return ctx.state["trip_request"]


def name_of(city: str | None) -> str:
    return city.split(",")[0].strip() if isinstance(city, str) else ""


def country(city: str) -> str:
    return city.rpartition(",")[2].strip().upper()


def flies_from(cities: list, airports: dict) -> str:
    """The last city with an airport, for the flight home."""
    names = [name_of(city) for city in cities]
    return next((n for n in reversed(names) if n.lower() in airports), names[-1] if names else "")


def shares_airport(a: str, b: str, airports: dict) -> bool:
    codes = [set(filter(None, airports.get(name_of(city).lower(), "").split(","))) for city in (a, b)]
    return bool(codes[0] & codes[1])


def by_airport(cities: list, airports: dict, message: str) -> list:
    """The cities with those that share an airport next to each other, so that
    nobody flies back to where they have been. An order the user gave is kept."""
    said = [message.lower().find(name_of(city).lower()) for city in cities]
    ending = re.search(rf"(?i)\b(?:end|finish|last|final)\w*\b[^.!?]*\b{re.escape(name_of(cities[-1]))}\b", message)
    if ending or len(set(cities)) < len(cities) or -1 not in said and said == sorted(said):
        return cities
    order = []
    for city in cities:
        near = [i for i, c in enumerate(order) if country(c) == country(city) and shares_airport(c, city, airports)]
        order.insert(near[-1] + 1 if near else len(order), city)
    return order


async def ask_airports(ctx: Context, places: list) -> dict:
    """{"name in lower case": IATA code} for the places the model knows one of."""
    try:
        reply = await ctx.run_node(
            trip_retry,
            node_input="Which airport with many flights do people use for each of these places? Take the nearest "
            f"one where a place has none of its own.\n{'; '.join(places)}\n"
            'Reply with ONLY a JSON object of the names without the country code and IATA codes, such as {"Kyoto": "KIX"}.',
        )
        found = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group())
        return {name_of(town).lower(): code for town, code in found.items() if re.fullmatch(r"[A-Z]{3}", str(code))}
    except Exception as error:
        logger.warning("No airports for %s: %s", places, type(error).__name__)
        return {}


async def fix_order(ctx: Context, cities: list, airports: dict, message: str, keep: bool) -> tuple[list, dict]:
    """The cities so that the trip ends where the flight home leaves, and the
    airport of each. The fast model leaves out cities that have none of their own."""
    missing = [name_of(c) for c in cities if name_of(c).lower() not in airports]
    if missing and len(cities) > 1:
        found = await ask_airports(ctx, [c for c in cities if name_of(c) in missing])
        airports = airports | {town.lower(): found[town.lower()] for town in missing if town.lower() in found}
    if len(cities) > 1 and not keep:
        cities = by_airport(cities, airports, message)
    if cities and airports and name_of(cities[-1]).lower() not in airports:  # still unknown
        at = next((i for i in reversed(range(len(cities))) if name_of(cities[i]).lower() in airports), None)
        if at:
            cities = [*cities[:at], *cities[at + 1 :], cities[at]]
        elif at == 0:  # in and out by the same airport
            airports = airports | {name_of(cities[-1]).lower(): airports[name_of(cities[0]).lower()]}
    return cities, airports


def ride_home(cities: list, airports: dict, airport_ride: int) -> int:
    """Minutes from the last city to the airport, or 0 to use the usual ones."""
    return airport_ride if cities and flies_from(cities, airports) == name_of(cities[-1]) else 0


# ---------- Flights ----------


def flight_prompt(trip_request: str, home: str, cities: list, arrivals: list, start: str = "", fare: str = "") -> str:
    legs = ""
    if home and len(arrivals) > 1:
        stops = [home, *map(name_of, arrivals)]
        pairs = [*zip(stops, stops[1:]), (name_of(cities[-1]), home)]
        legs = (
            "\nThis trip has several flights. Start with the flight time of each, "
            "one line each, like this:\n"
            + "\n".join(f"{a} to {b}: <time> h <minutes> min" for a, b in pairs)
            + "\n"
        )
    prompt = f"""
User Query:
{trip_request}

Today is {date.today():%d %B %Y}. Give exactly these 7 points, briefly,
each starting with its label:
{legs}
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration, written like "3 h 30 min"
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Strict rules:
- Do NOT include flight numbers, because no live flight data is available.
- Name only airlines that still operate. Vistara, for example, merged into Air
  India in 2024.
- Do NOT mention events that are already over.
- Do NOT mention the time difference, because the app adds it.
- Do NOT include hotel recommendations.
- Do NOT include a day-by-day itinerary.
- Do NOT include a budget/cost summary table for the whole trip.
- Do NOT include a checklist, packing list, or visa/currency tips.
- Keep the whole answer under 200 words, plain text or a short table — no
  extra sections beyond the 7 points above.
"""
    if not fare:
        return prompt
    # The plan has its own fare and its own way between the cities.
    prompt = prompt.replace("5. Estimated airfare range", f"5. Estimated airfare: write exactly \"{fare}\"")
    return prompt + (
        "Write only about the flight from home and the flight back. The app plans how to get between the "
        "cities, so name no flight, train or ferry between them."
        + (f"\nThe trip starts on {start}: judge the season and peak prices by that date." if start else "")
    )


flight_agent = llm_agent(
    "flight_agent",
    "You are an expert travel flight planner. You only ever answer with "
    "flight-route information — never hotels, itineraries, or budget tables.",
    max_tokens=900,
    output_key="flight_results",
)


async def flights(
    ctx: Context,
    trip_request: str,
    home: str,
    cities: list,
    arrivals: list,
    airports: dict,
    currency: str,
    adults: int,
    start_date: str,
    days: int,
    flight_hours: float,
    airport_ride: int,
    land: list | None,
    road: dict | None,
    asked_mode: str,
) -> None:
    """Real flights from Google Flights, or the model's estimate without them.
    A short trip by land needs none."""
    if land:
        ctx.state["flight_results"] = road_section(road, currency) if road else travel_section(
            land, asked_mode, home, name_of(cities[0]), name_of(cities[-1]), currency
        )
        return
    if live.enabled() and home and arrivals and currency:
        first, last = name_of(arrivals[0]), flies_from(cities, airports)
        codes = [airports.get(name.lower()) for name in (home, first, last)]
        if all(codes):
            start, end, assumed = live.trip_dates(start_date, days)
            found = searching.pop(("flights", ctx.session.id), None)
            if found:  # the draft has been shown, so now wait for it
                ctx.state["flights_loading"] = False
                found = await found
            else:
                found = await soon(
                    ctx, "flights", live.flights(
                        *codes, start, end, currency, adults,
                        ride=ride_home(cities, airports, airport_ride),
                    )
                )
                if ctx.state["flights_loading"]:
                    hours = as_hours(round(flight_hours * 60))
                    ctx.state["flight_results"] = "*Looking up live fares and times...*" + (
                        f"\n\n{home} to {first}: about {hours}" if hours else ""
                    )
                    return
            if not found:  # one wrong code is enough for no fare at all
                right = await ask_airports(ctx, [home, *dict.fromkeys([name_of(arrivals[0]), last])])
                again = [right.get(name.lower()) for name in (home, first, last)]
                if all(again) and again != codes:
                    airports.update({name.lower(): code for name, code in zip((home, first, last), again)})
                    ctx.state["airports"] = dict(airports)
                    found = await live.flights(
                        *again, start, end, currency, adults, ride=ride_home(cities, airports, airport_ride),
                    )
            if found:
                ctx.state["live_flight"] = found | {"return_from": last}
                ctx.state["flight_results"] = live.flight_section(
                    found, home, first, last, assumed
                )
                return
    ctx.state["flight_results"] = await ctx.run_node(
        flight_agent,
        node_input=flight_prompt(
            trip_request, home, cities, arrivals, start_date,
            f"{currency} {round(2 * planner.FARE * 2000 * planner.PER_USD[currency] * adults):,} for "
            f"{adults} adult{'s' * (adults > 1)}, the figure the plan counts"
            if NEW_PLANNER and home and currency in planner.PER_USD else "",
        ),
    )


def time_difference(city: str, change: int) -> str:
    direction = "ahead of" if change > 0 else "behind"
    difference = f"{as_hours(abs(change))} {direction}" if change else "the same as"
    return f"the time in {city or 'the destination'} is {difference} the departure city"


def flight_times(
    ctx: Context,
    flight_results: str,
    home: str,
    cities: list,
    arrivals: list,
    changes: list,
    clock_change: int | None,
    last_change: int | None,
    live_flight: dict | None,
    land: list | None,
) -> None:
    """Work out how much later each flight lands, by the local clocks."""
    if land:  # no flights
        ctx.state["landing_shifts"], ctx.state["connecting"] = None, {}
        return
    several = len(arrivals) > 1
    first = name_of(arrivals[0]) if arrivals else ""
    out = leg_minutes(flight_results, home, first) if several else None
    out = out or flight_minutes(flight_results)
    back = leg_minutes(flight_results, name_of(cities[-1]), home) if several else out

    ctx.state["landing_shifts"] = None
    if clock_change is not None and out:
        ctx.state["landing_shifts"] = [
            out + clock_change,
            None if back is None or last_change is None else back - last_change,
        ]
    elif clock_change is not None:
        logger.warning("No landing times, because the flight section has no duration")

    if live_flight:  # the real departure and arrival times
        ctx.state["landing_shifts"] = [
            live_flight["out"]["shift"],
            live_flight["back"]["shift"],
        ]

    connecting = {}
    for i in range(1, len(arrivals)):
        origin, destination = name_of(arrivals[i - 1]), name_of(arrivals[i])
        minutes = leg_minutes(flight_results, origin, destination)
        known = minutes and None not in (changes[i], changes[i - 1])
        connecting[destination.lower()] = (
            minutes + changes[i] - changes[i - 1] if known else None
        )
    ctx.state["connecting"] = connecting

    flight_results = drop_defunct_airlines(flight_results)
    ctx.state["flight_results"] = flight_results
    differences = [
        time_difference(name_of(city), change)
        for city, change in zip(arrivals, changes)
        if change is not None and (change or not ctx.state["domestic"])
    ]
    if differences:
        ctx.state["flight_results"] = (
            f"{flight_results}\n\n**Time difference:** {'; '.join(differences)}."
        )


# ---------- Hotels ----------


async def hotel_search(
    ctx: Context, trip_request: str, cities: list, early_hotels: str
) -> str:
    names = ", ".join(map(name_of, cities))
    results = early_hotels
    # Search again if the early search missed one of the cities.
    if not all(name_of(city).lower() in results.lower() for city in cities):
        results = await search_hotels(ctx, names, trip_request)
    only = (
        f"\nOnly list hotels that are in these cities, at least one for each, and "
        f"say which city each is in: {names}.\n"
        if names
        else ""
    )
    return f"""
Based on the raw search results below, list 3-5 specific hotel or
accommodation recommendations for this trip.
{only}
User Query:
{trip_request}

Raw search results (may include JSON, ignore the formatting):
{results}

For each recommendation give: name, approximate price per night, and one
short line on why it fits. Return ONLY a clean bullet list of hotels —
no JSON, no raw text, no other sections, no day-by-day itinerary, no
overall budget table.
"""


hotel_agent = llm_agent(
    "hotel_agent",
    "You are a hotel recommendation expert. You only ever answer with a short "
    "hotel list — never raw data, flights, or itineraries.",
    max_tokens=700,
    output_key="hotel_results",
    model=FAST_MODEL,  # its own per-minute limit, so the main model waits less
)


async def hotels(
    ctx: Context,
    trip_request: str,
    cities: list,
    early_hotels: str,
    currency: str,
    adults: int,
    start_date: str,
    days: int,
) -> None:
    """Real rates from Google Hotels, or the model's list from a web search."""
    if live.enabled() and cities and currency:
        start, end, _ = live.trip_dates(start_date, days)
        luxury = bool(LUXURY.search(trip_request))
        names = [name_of(city) for city in cities]
        found = searching.pop(("hotels", ctx.session.id), None)
        if found:  # the draft has been shown, so now wait for it
            ctx.state["hotels_loading"] = False
            found = await found
        else:
            found = await soon(
                ctx, "hotels", live.hotels(
                    names, start, end, currency, adults, luxury,
                    hostel=live.asks_hostel(trip_request),
                )
            )
            if ctx.state["hotels_loading"]:
                ctx.state["hotel_results"] = "*Looking up live hotel rates...*"
                return
        if found:
            ctx.state["live_hotels"] = found
            ctx.state["hotel_results"] = live.hotel_section(found, currency, start, end)
            return
    prompt = await hotel_search(ctx, trip_request, cities, early_hotels)
    ctx.state["hotel_results"] = await ctx.run_node(hotel_agent, node_input=prompt)


def tidy_hotels(ctx: Context, hotel_results: str) -> None:
    ctx.state["hotel_results"] = drop_repeated_hotels(hotel_results)


# ---------- Weather (no LLM needed) ----------


def travel_days(trip_request: str) -> int:
    match = re.search(r"(\d+)\s*-?\s*day", trip_request.lower())
    return max(1, int(match.group(1))) if match else 5


async def weather_agent(
    ctx: Context, trip_request: str, city: str, arrivals: list, start_date: str
) -> str:
    places = arrivals or [city]
    found = await asyncio.gather(
        *(tools.get_weather(place) for place in places if place)
    )
    # Several countries get a shorter forecast each.
    days = travel_days(trip_request) if len(places) == 1 else 3
    sections = []
    for place, weather in zip(places, found or [None]):
        if weather:
            sections.append(format_weather(*weather, days))
        else:
            name = f" for '{place}'" if place else ""
            sections.append(
                f"Live weather data isn't available{name} right now. "
                "Check a forecast site closer to your travel dates."
            )
    start = live.trip_dates(start_date, days)[0]
    if any(found) and (start - date.today()).days > 5:
        sections.append(
            f"*This is the forecast for the coming days. Your trip starts on {start:%d %b %Y}, "
            "so check again a few days before.*"
        )
    result = "\n\n".join(sections)
    ctx.state["weather_results"] = result
    return result


# ---------- Itinerary ----------


async def itinerary_prompt(
    ctx: Context,
    trip_request: str,
    flight_results: str,
    hotel_results: str,
    weather_results: str,
    landing_shifts: list | None,
    days: int,
    cities: list,
    arrivals: list,
    connecting: dict,
    airports: dict,
    live_flight: dict | None,
    currency: str,
    flights_loading: bool,
    hotels_loading: bool,
    land: list | None,
    road: dict | None,
    home: str,
    change: str = "",
    kept_places: list | None = None,
    start_date: str = "",
) -> str:
    start = live.trip_dates(start_date, days)[0]
    if NEW_PLANNER:
        ctx.state["corrections"] = await learn.approved(cities)  # read once for each plan
        shut = learn.unavailable(ctx.state["corrections"], start, days or 5)
        if kept_places:
            return planner.edit_prompt(change, kept_places, cities, start, days) + shut
        return planner.prompt(trip_request, days, cities, weather_results, road, start) + shut
    length = (
        f"\nThe trip is exactly {days} days: write Day 1 to Day {days}, "
        f"with the {'journey' if land else 'flight'} home on Day {days}."
        if days
        else ""
    )
    landings = ""
    if live_flight:
        landings = f"""
- These are real flights, so use exactly these times. {outbound_rule(
            live_flight["out"]["shift"], read_time(live_flight["out"]["time"])
        )}
- The flight home leaves at {live_flight["back"]["time"]} on the last day.
- Use {live_flight["price"]} {live_flight["currency"]} as the outbound fare.
- The app deletes activities planned before a landing."""
    elif landing_shifts:
        out, back = landing_shifts
        landings = f"""
- {outbound_rule(out)}"""
        if back is not None:
            landings += """
- The flight home leaves at 21:00 on the last day.""" if flights_loading else f"""
- By the local clocks, a return flight leaving at 15:00 lands at
  {landing(15 * 60, back)}. Other departure times shift by the same amount."""
        landings += "\n- The app deletes activities planned before a landing."
    stays = (
        f"\nStay overnight only in these cities, in this order: "
        f"{', '.join(map(name_of, cities))}."
        if cities
        else ""
    )
    if road:
        stays = ""  # each night is in the plan below
    elif len(cities) > 1:
        last = name_of(cities[-1]) if land else flies_from(cities, airports)
        stays += (
            f" The last night is in {last}, because the journey home starts there. Write every move between cities as its own ride row, "
            'under the heading "Day N – A → B – theme", and sleep in B. If it is a flight, '
            'write "CONNECTING FLIGHT: A to B" with its own fare, leaving after 10:00. A day trip goes there '
            "and back the same day, and its heading names only the city slept in."
        )
    if hotels_loading:
        stays += (
            '\nThe hotels are not known yet. Name none, write "Hotel night: your hotel", '
            "and use the usual price of a cheap but well-rated room, unless the user wants luxury."
        )
    for origin, destination in zip(arrivals, arrivals[1:]):
        shift = connecting.get(name_of(destination).lower())
        lands = "" if shift is None else f" Leaving at 07:00 it lands at {landing(7 * 60, shift)}, local time."
        stays += (
            f'\nWrite the flight between them exactly once, as "CONNECTING FLIGHT: '
            f'{name_of(origin)} to {name_of(destination)}" with its own fare.{lands}'
        )
    if land:
        fares = ""
        journeys = road_rule(road) if road else land_rule(land, home, name_of(cities[0]), name_of(cities[-1]))
    else:
        fares = """
- The flight home leaves from the airport of the city of the last night, or the
  nearest one. Nothing is listed after the flight.
- The return flight fare is charged once, on the outbound flight. The return
  flight row then costs 0."""
        journeys = f"""- Write the flight to the destination as one row, "OUTBOUND FLIGHT: Delhi to
  Tokyo" with the real cities and the departure time, and the flight home as
  one row, "RETURN FLIGHT: Tokyo to Delhi".
- Do NOT write landing times, arrival rows or time zones, because the app adds
  the landing times.{landings}
- Do NOT write rides from or to an airport, because the app adds them. Allow 3
  hours after a landing, and plan nothing in the 5 hours before the flight home. No day trip to another city on the last day."""
    money = f"Cost ({currency}). Every cost is in {currency}." if currency else (
        "Cost (XXX), where XXX is a currency\n  code. Use the same currency for the whole trip: "
        "the one the user mentions,\n  otherwise the one of the departure country."
    )
    return f"""
Create ONLY a day-by-day travel itinerary for this trip — nothing else.
Cover every single day from Day 1 through the final day — do not stop
early, do not summarize remaining days, and do not skip any day.{length}{stays}

User Query:
{trip_request}

Flight Results (for context only — do not repeat these):
{flight_results}

Hotel Results (for context only — do not repeat these):
{hotel_results}

Weather Results (for context only — do not repeat this):
{weather_results}

For each day, output:
- A short heading: "Day N – [City] – [theme]"
- A table with columns Time | Activity | {money}

Costs:
- Do not use rail passes. Price every ride as an ordinary single ticket.
- Every cost is one plain number for the whole group, such as 1200. No
  symbols, words or ranges. Convert local prices: a SGD 30 taxi is 1900 in INR,
  not 30. Write 0 only for what is
  truly free: meals, tickets and local rides always have a price, also if they
  are paid on the spot.
- Every day with an overnight stay, so normally every day except the last,
  ends with exactly one row "Hotel night: <hotel name>" with that night's price.
  Check-in and check-out rows cost 0.{fares}

Times:
- Every time is the local time of the place where it happens. The rows of a day
  are in time order and end before midnight.
{journeys}
- A desert safari with dinner fetches people from the hotel at about 15:00 and
  brings them back at about 21:00. Write no rides, lunch or dinner for it, and
  plan a sight and lunch before it. Afternoon tea is served from 13:00 on.
- Say how each ride back to the hotel is made, with its fare.
- Name a restaurant only if you are sure of it and of its place. Otherwise write "a local restaurant".
- Plan only places that are still open and where they are now. teamLab Borderless,
  for example, moved from Odaiba to Azabudai Hills in 2024.

Strict rules — do NOT include any of the following, even briefly:
- A trip overview or introduction
- A restated flight plan or airline list
- Flight numbers
- A restated hotel list
- Totals of any kind, because the app adds them up
- A budget summary table
- A packing list, checklist, or visa/currency tips
- A "quick summary" table or a closing "final word" section

After the last day's table write the word PLACES, then one line for every place
named in the tables: every sight, beach, market and area, and also every restaurant
and café with a name. Write its name exactly as in the table, a colon, and its
latitude and longitude with 4 decimals, such as
Senso-ji Temple: 35.7148, 139.7967
Ichiran Asakusa: 35.7108, 139.7976
Nothing after that.
"""


itinerary_agent = llm_agent(
    "itinerary_agent",
    "You suggest places to visit and reply only with JSON." if NEW_PLANNER else
    "You are an expert travel planner who writes ONLY day-by-day itinerary "
    "tables — never overviews, budget summaries, checklists, or wrap-ups.",
    max_tokens=6000,
    output_key="itinerary",
    max_continuations=3,
)


# Small extra requests, made only when the itinerary left something out. Writing
# it all again would be slow and could hit Groq's per-minute limit.
fixer_agent = llm_agent(
    "fixer_agent",
    "You supply only what is missing from a travel itinerary.",
    max_tokens=2000,
)


async def candidates(ctx: Context, reply: str, trip_request: str, days: int, cities: list) -> list:
    """The suggested places, confirmed on the map. Asked for once more if the reply is unusable."""
    ctx.state["not_changed"] = False
    if kept := ctx.state.get("kept_places"):
        if ctx.state.get("reordered"):  # nothing to add or remove
            return await facts.confirm([{k: v for k, v in p.items() if k != "day"} for p in kept])
        places = planner.edit(kept, reply, cities, ctx.state.get("change") or "")
        ctx.state["not_changed"] = places is None
        return await facts.confirm(places or kept)
    places = planner.read(reply, cities)
    ctx.state["rides"] = planner.read_rides(reply)
    if not places:
        try:
            start = live.trip_dates(ctx.state.get("start_date"), days)[0]
            again = planner.prompt(trip_request, days, cities, "", ctx.state.get("road"), start)
            reply = await ctx.run_node(fixer_agent, node_input=again)
            places = planner.read(reply, cities)
            ctx.state["rides"] = planner.read_rides(reply) or ctx.state["rides"]
        except Exception:
            logger.exception("Could not get places")
    return await facts.confirm(places)


async def complete_itinerary(
    ctx: Context, itinerary: str, trip_request: str, days: int, cities: list, airports: dict
) -> None:
    """Add the days and the train fares that the itinerary left out."""
    ctx.state["written"] = itinerary  # as the model wrote it, to replay this trip in a test
    if NEW_PLANNER:
        ctx.state["candidates"] = await candidates(ctx, itinerary, trip_request, days, cities)
        return
    itinerary, ctx.state["places"] = read_places(fix_names(itinerary))
    ctx.state["itinerary"] = itinerary
    # A heading with no table is a missing day.
    start, *parts = split_days(itinerary)
    if any("|" in part for part in parts):
        itinerary = "".join([start, *(part for part in parts if "|" in part)])
    written = len(split_days(itinerary)) - 1
    if written < 1:  # nothing to add to
        return
    try:
        if written < days:
            missing = days - written
            extra = await ctx.run_node(
                fixer_agent,
                node_input=f"""
This itinerary is {missing} day(s) too short for: {trip_request}

{itinerary}

Write only the {missing} missing sightseeing day(s), to go just before the last
day, in the same city as the day before it. Do not repeat activities. Use the
same "Day N – City – theme" heading and table columns, with one plain number as
each cost and one "Hotel night: <hotel name>" row at the end of each day.
""",
            )
            itinerary = insert_days(itinerary, extra, missing)
        if not ctx.state["road"]:
            itinerary = join_cities(itinerary, cities, flies_from(cities, airports))
        if rides := fare_rides(itinerary, cities):
            currency = re.search(r"Cost\s*\(?\s*([A-Z]{3})", itinerary)
            currency = currency[1] if currency else "the trip's currency"
            listed = "\n".join(rides)
            fares = await ctx.run_node(
                fixer_agent,
                node_input=f"""
Trip: {trip_request}
Check the fares of these rides:
{listed}
For each row, give the ordinary ticket fare for all the travellers in the local
currency of that country, without any pass, then how many {currency} one unit of
that currency is worth (1 if it is {currency}). A long high-speed train ride
costs far more than a city ride, but a short ordinary train ride costs little:
Tokyo to Kyoto by Shinkansen is about JPY 14000, Kyoto to Osaka JPY 1500 by
Shinkansen or JPY 600 by ordinary train.
Reply with exactly one line per row, in the same order, such as:
JPY 14000 x 0.57
""",
            )
            itinerary = add_fares(itinerary, rides, fares)
        if rows := unpriced(itinerary):
            currency = re.search(r"Cost\s*\(?\s*([A-Z]{3})", itinerary)
            currency = currency[1] if currency else "the trip's currency"
            listed = "\n".join(rows)
            prices = await ctx.run_node(
                fixer_agent,
                node_input=f"""
Trip: {trip_request}
These rows have no price yet:
{listed}
For each row, give the usual price for all the travellers in the local currency
of that country: a normal meal, the entry ticket, or the city ride. Give 0 if it
is truly free, such as a walk or a free temple. Then give how many {currency} one
unit of that currency is worth (1 if it is {currency}).
Reply with exactly one line per row, in the same order, such as:
JPY 1500 x 0.57
""",
            )
            itinerary = add_fares(itinerary, rows, prices)
    except Exception:
        logger.exception("Could not complete the itinerary")  # keep what we have
    ctx.state["itinerary"] = itinerary


review_agent = llm_agent(
    "review_agent",
    "You check travel itineraries and reply only with corrected rows.",
    max_tokens=900,
    model=FAST_MODEL,
    max_continuations=0,
    patient=False,  # the plan is fine without it, so never wait for it
)


async def reviewed(ctx: Context, itinerary: str, trip_request: str, adults: int) -> str:
    """The itinerary with the second check's corrections, or as it was."""
    if len(split_days(itinerary)) < 2:
        return itinerary
    try:
        reply = await ctx.run_node(review_agent, node_input=review_prompt(trip_request, itinerary))
        itinerary, changes = apply_corrections(itinerary, reply, adults)
        print(f"Plan check: {len(changes)} correction(s)", *changes, sep="\n  ")
    except Exception as error:
        print(f"Plan check skipped: {type(error).__name__}")
    return itinerary


async def corrected(ctx: Context, review: bool) -> str:
    """The itinerary with the flights, hotels, rides and totals put right."""
    if NEW_PLANNER:
        try:
            faults = []
            itinerary, ctx.state["places"] = planner.build(ctx.state.to_dict(), ctx.state.get("candidates") or [], faults)
            await learn.record(faults)
        except Exception:  # never an error page for the visitor
            logger.exception("The new planner failed")
            return "> **⚠ The app could not build this plan.** Please send your request again."
        if ctx.state.get("not_changed"):
            itinerary = f"> **⚠ The app could not make that change.** This is your earlier plan.\n\n{itinerary}"
        elif kept := ctx.state.get("kept_places"):
            old = {p["name"] for p in kept}
            left_out = [
                p["name"] for p in ctx.state["candidates"]
                if (p.get("asked") or p["name"] not in old) and p["name"] not in itinerary
            ]
            if left_out:
                itinerary = f"> **⚠ {', '.join(left_out)} did not fit into the days,** or is too far from the cities in this plan, so it is not in it.\n\n{itinerary}"
        if not ctx.state.get("candidates"):
            itinerary = f"> **⚠ The app could not get places to visit.** Please send your request again.\n\n{itinerary}"
        elif any(p.get("source") == "map" for p in ctx.state["candidates"]):
            itinerary += "\n\n*Place data © OpenStreetMap contributors, Powered by Geoapify.*"
        return itinerary
    itinerary, trip_request, home, cities, days, adults, landing_shifts, live_flight = (
        ctx.state[name]
        for name in (
            "itinerary", "trip_request", "home", "cities", "days", "adults",
            "landing_shifts", "live_flight",
        )
    )
    unpaid = bool(unpaid_pass(itinerary))
    land, road = ctx.state["land"], ctx.state["road"]
    if road:  # the way home is a move between cities too
        itinerary = road_days(itinerary, road)
        cities = [*cities, home]
    elif land:
        itinerary = land_journey(itinerary, land, home, name_of(cities[0]), name_of(cities[-1]))
    airports = ctx.state["airports"]
    origin = flies_from(cities, airports)
    itinerary = ensure_return(itinerary, origin, home)
    itinerary = one_outbound(fix_return_city(itinerary))
    hotels_found = ctx.state["live_hotels"]
    # The itinerary model may have used another currency than the searches did.
    rate = live.exchange(ctx.state["currency"], trip_currency(itinerary))
    if rate != 1:
        hotels_found = [h | {"rate": round(h["rate"] * rate)} for h in hotels_found]
        live_flight = live_flight and live_flight | {"price": round(live_flight["price"] * rate)}
    if live_flight:
        itinerary = live.apply_flights(
            itinerary, live_flight, live_flight["return_from"], home
        )
    itinerary = live.apply_hotels(itinerary, hotels_found)
    itinerary = add_landings(itinerary, landing_shifts, ctx.state["connecting"])
    if live_flight:
        used = live_flight["out"]["to"], live_flight["back"]["from"]
    else:
        first = name_of(cities[0]) if cities else ""
        used = tuple(airports.get(c.lower(), "").split(",")[0] for c in (first, origin))
    taxi = bool(re.search(r"(?i)\b(?:taxi|cab|private car|chauffeur)", trip_request))
    itinerary = airport_rides(
        itinerary,
        home,
        landing_shifts[0] if landing_shifts else None,
        used,
        adults,
        taxi=taxi,
        early=120 if ctx.state["domestic"] else 180,
        ride=ride_home(cities, airports, ctx.state["airport_ride"]),
        cities=cities,
        codes=airports,
        real=live.airport_ways(itinerary, hotels_found, live_flight),
    )
    itinerary = fix_places(itinerary)
    if review:
        itinerary = await reviewed(ctx, itinerary, trip_request, adults)
    start = live.trip_dates(ctx.state["start_date"], days)[0]
    if live_flight and live_flight["out"].get("date"):
        start = datetime.strptime(live_flight["out"]["date"], "%d %b %Y").date()
    itinerary = tour_hours(itinerary, cities)
    itinerary = market_days(itinerary, cities, start)
    asked = f"{ctx.state.get('user_message') or ''}\n{trip_request}"
    tight = on_a_budget(asked)
    itinerary = stay_near(itinerary, ctx.state["places"], hotels_found, cities, asked, bool(road) and tight)
    itinerary = add_meals(itinerary, cities, adults, hotels_found, bool(LUXURY.search(trip_request)), tight)
    itinerary = price_rides(itinerary, cities, adults, taxi)
    itinerary = follow(itinerary, ctx.state["places"], hotels_found, cities, adults, taxi, road and road["rate"])
    written = len(split_days(itinerary)) - 1
    itinerary = label_free(with_totals(itinerary, unpaid))
    if 0 < written < days:
        itinerary += f"\n\n*This plan covers only {written} of your {days} days.*"
    return itinerary


async def show_draft(ctx: Context, flights_loading: bool, hotels_loading: bool) -> None:
    """Show the plan with estimates while the live searches are still running."""
    if not (flights_loading or hotels_loading):
        return
    waiting = " and ".join(["flight"] * flights_loading + ["hotel"] * hotels_loading)
    ctx.state["draft"] = (
        f"**First version: the {waiting} prices and the total are estimates.** Live "
        "prices are still loading, and times can change with them.\n\n"
        + await corrected(ctx, review=False)
    )


async def live_results(ctx: Context, flights_loading: bool, hotels_loading: bool) -> None:
    """Wait for the live searches, or get the model's estimates if they failed."""
    guess = (ctx.state["landing_shifts"] or [None])[0]
    steps = [flights] * flights_loading + [hotels] * hotels_loading
    await asyncio.gather(*(ctx.run_node(node(step, rerun_on_resume=True)) for step in steps))
    if hotels_loading:
        await ctx.run_node(tidy_hotels)
    if not flights_loading:
        return
    await ctx.run_node(flight_times)
    found = ctx.state["live_flight"]
    if found and lands_much_earlier(found["out"]["shift"], read_time(found["out"]["time"]), guess):
        # Rare: the draft has no plans for those hours, so write it again.
        prompt = await ctx.run_node(itinerary_prompt)
        await ctx.run_node(itinerary_agent, node_input=prompt)
        await ctx.run_node(node(complete_itinerary, rerun_on_resume=True))


async def check_itinerary(ctx: Context) -> None:
    itinerary = await corrected(ctx, review=True)
    faults = []
    try:
        problems = check(ctx.state.to_dict(), itinerary)
        faults = learn.found(problems, itinerary, ctx.state.get("candidates") or [], ctx.state.get("cities") or [])
        itinerary = mark(itinerary, problems)
        print(f"Rule check: {len(problems)} problem(s)", *(f"{p.rule} day {p.day}: {p.text}" for p in problems), sep="\n  ")
        ctx.state["problems"] = [[p.rule, p.day, p.text] for p in problems]
    except Exception:  # a plan is still worth showing, but not as checked
        logger.exception("Could not check the plan")
        itinerary = f"> **⚠ The app could not check this plan.** Look at its times and prices yourself.\n\n{itinerary}"
        ctx.state["problems"] = None
    ctx.state["itinerary"] = itinerary
    if NEW_PLANNER:
        await learn.record(faults)


# ---------- Final answer ----------


def day_headings(itinerary: str) -> str:
    return "\n".join(part.split("\n")[0].strip(" #*") for part in split_days(itinerary)[1:])


def hot_all_day(weather_results: str, cities: list, places: list) -> bool:
    """One city in the tropics where it is warm now. The seasons change little there."""
    temps = [float(t) for t in re.findall(r"(-?\d+(?:\.\d+)?)\s*°C", weather_results)]
    latitudes = [abs(p["at"][0]) for p in places if p.get("at")]
    return len(cities) == 1 and bool(temps and latitudes) and min(temps) >= 24 and max(latitudes) < 23.5


def cool_season(start_date: str, places: list) -> bool:
    """Outside the tropics and outside summer, where no evening is sure to be warm."""
    month = re.match(r"\d{4}-(\d\d)", start_date or "")
    latitudes = [p["at"][0] for p in places if p.get("at")]
    if not (month and latitudes) or min(map(abs, latitudes)) < 30:
        return False
    return int(month[1]) not in ((6, 7, 8, 9) if latitudes[0] > 0 else (12, 1, 2, 3))


def trip_span(start_date: str, itinerary: str) -> tuple[date, date]:
    """The plan's first day and the day the traveller leaves for home."""
    days = len(day_headings(itinerary).splitlines()) or 1
    first = live.trip_dates(start_date, days)[0]
    return first, first + timedelta(days=days - 1)


def summary_prompt(trip_request: str, itinerary: str, weather_results: str, start_date: str = "") -> str:
    first, last = trip_span(start_date, itinerary)
    later = re.search(r"Your trip starts on (\d+ \w+ \d+)", weather_results)
    if later:  # today's forecast says nothing about those dates
        weather_results = f"No forecast yet. The trip starts on {later[1]}, so go by the usual season then."
    return f"""
Based on the details below, write exactly two short sections and nothing
else:

1. "Trip Summary" — 2-3 sentences overview of the trip.
2. "Final Recommendations" — 3-4 concise bullet points of practical tips.

User Request:
{trip_request}

Days of the trip. These are the only places it visits, so name no other city
or region:
{day_headings(itinerary)}

The first day is {first:%d %B %Y}. The last day, when the traveller leaves, is
{last:%d %B %Y}. Give no other date.

Weather (for context only — do NOT repeat it):
{weather_results}

Strict rules: do not include flight info, hotel info, a budget table, a
checklist, or the day-by-day itinerary — those are added separately by
the app. Do not mention the budget or whether the trip fits it, because the
app states that. Do not recommend rail or travel passes, because the plan pays
for single tickets. Do not say how early to be at the airport,
or when to arrive or fly, because the flights are already chosen.
Do not teach words or phrases of a language, because they are often wrong.
Give each piece of advice once. Advise warm clothes only where the days or nights
are cool on those dates, and name no kind of vehicle. Total output under 120 words.
"""


final_agent = llm_agent(
    "final_agent",
    "You are a professional AI travel booking assistant.",
    max_tokens=600,
    model=FAST_MODEL,
)


def assemble_plan(
    ctx: Context,
    node_input: str,
    flight_results: str,
    hotel_results: str,
    weather_results: str,
    itinerary: str,
    trip_request: str,
    user_message: str,
    live_flight: dict | None,
    live_hotels: list,
    land: list | None,
    road: dict | None,
    road_problem: str,
    asked_mode: str,
    domestic: bool,
    currency: str,
) -> str:
    """Join the finished sections as they are, so nothing is written twice."""
    kinds = " ".join(p["kind"] for p in ctx.state.get("candidates") or [] if p["name"] in itinerary)
    node_input = check_summary(drop_pass_advice(node_input, bool(road and road["own"])), itinerary, kinds,
                               hot_all_day(weather_results, ctx.state.get("cities") or [], ctx.state.get("candidates") or []),
                               cool_season(ctx.state.get("start_date"), ctx.state.get("candidates") or []))
    node_input = fix_dates(node_input, *trip_span(ctx.state.get("start_date"), itinerary))
    # The rewritten request can drop the budget, so look at the message too.
    stated = user_message if read_budget(user_message) else trip_request
    budget, fits = check_budget(stated, itinerary)
    if road:
        budget = f"{budget}\n\n{road_budget(road, itinerary, live_hotels, read_budget(stated), currency)}".strip()
    if not fits:  # the model may have said otherwise
        node_input = remove_claims(node_input, whole_sentences=True)
        flight_results, hotel_results = map(
            remove_claims, (flight_results, hotel_results)
        )
    real = [
        name
        for name, found in (
            ("flight fare and times are from Google Flights", live_flight),
            ("hotel rates are from Google Hotels", live_hotels),
        )
        if found
    ]
    note = " and ".join(real)
    note = (
        f"{note[:1].upper()}{note[1:]}; "
        "prices change, so check before booking. Train, food and ticket costs are "
        "AI estimates."
        if real
        else "flight details are AI estimates, not live data. Check airlines, times "
        "and fares before booking."
    )
    if land:
        note = (
            ("Hotel rates are from Google Hotels; prices change, so check before booking. "
             if live_hotels else "Hotel prices are estimates. ")
            + "Travel times, fares, food and ticket costs are AI estimates."
        )
    elif domestic and asked_mode not in ("", "flight"):
        flight_results = (
            f"*You asked to go by {asked_mode}. " + (
                road_problem or f"The app found no such journey of up to {ASKED_LONGEST} hours each way"
            ) + f", so this plan flies.*\n\n{flight_results}"
        )
    if real and not live_flight and not land:
        note += " Flight details are AI estimates too."
    if real and not live_hotels and not land:
        note += " Hotel prices are estimates too."
    answer = f"""{node_input}

{budget}

## Travel Information
{flight_results}

## Hotel Suggestions
{hotel_results}

## Weather Information
{weather_results}

## Day-by-Day Itinerary
{itinerary}

*Note: {note}*
"""
    ctx.state["answer"] = answer
    return answer


# ---------- Workflow ----------

research = JoinNode(name="research")
hotel_inputs = JoinNode(name="hotel_inputs")

trip_reader = node(read_trip, rerun_on_resume=True)

root_agent = Workflow(
    name="musafir",
    description="Plans a trip: flights, hotels, weather and a day-by-day itinerary.",
    edges=[
        ("START", trip_prompt, trip_agent, trip_reader),
        (trip_reader, node(flights, rerun_on_resume=True), flight_times, research),
        ("START", early_hotel_search, hotel_inputs),
        (trip_reader, hotel_inputs, node(hotels, rerun_on_resume=True), tidy_hotels, research),
        (trip_reader, weather_agent, research),
        (research, itinerary_prompt, itinerary_agent),
        (itinerary_agent, node(complete_itinerary, rerun_on_resume=True), node(show_draft, rerun_on_resume=True), node(live_results, rerun_on_resume=True), node(check_itinerary, rerun_on_resume=True), summary_prompt, final_agent, assemble_plan),
    ],
)
