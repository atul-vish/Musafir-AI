<h1 align="center">Musafir AI</h1>

<p align="center">
<strong>A multi-agent travel planner where the LLM suggests places and ordinary code plans the trip.</strong><br>
Describe a trip in one sentence and it finds flights and hotels, checks the weather and writes a priced plan for each day.
</p>

<p align="center">
<a href="https://github.com/atul-vish/Musafir-AI/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/atul-vish/Musafir-AI/actions/workflows/tests.yml/badge.svg?branch=main"></a>
<img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white">
<img alt="Google ADK 2" src="https://img.shields.io/badge/Google_ADK-2-4285F4?logo=google&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white">
<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

<p align="center">
<a href="https://musafir-ai-gamma.vercel.app/"><strong>Live app</strong></a> ·
<a href="https://cdn.jsdelivr.net/gh/atul-vish/Musafir-AI@main/docs/demo.mp4">Demo video</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#architecture">Architecture</a> ·
<a href="#api">API</a> ·
<a href="#limitations">Limitations</a>
</p>

[![The Musafir AI home page. Click to watch the demo video.](docs/home.png)](https://cdn.jsdelivr.net/gh/atul-vish/Musafir-AI@main/docs/demo.mp4)

## Why this exists

LLM itineraries read well until you check the details. Earlier versions of this
app added up costs wrongly and sent people to museums on closing day. Once the
model gave Tehran's airport code for Santorini, so the flight search found
nothing. Better prompts helped a little, but the same kinds of mistakes kept
coming back.

So the model now has a smaller job. It reads the request, suggests places and
writes the summary. Python works out the order of the days, the travel times and
what everything costs. When the plan is finished, a separate checker tests it
against 16 rules and marks any row that breaks one.

## Features

- Reads the cities, dates, budget and number of travellers from a plain sentence,
  along with how you want to travel.
- Gets flight fares and hotel rates from Google Flights and Google Hotels through
  SerpApi. If there is no key or a search fails, the plan uses estimates and
  says so.
- Looks up places and their opening hours in OpenStreetMap data through Geoapify,
  and keeps the answers for 30 days.
- Handles trips with several cities or countries. Short domestic trips can go by
  train or bus, and road trips get overnight stops.
- Takes follow-ups. "Swap Ueno Park for Shinjuku Gyoen" changes that one place,
  while "make it cheaper" plans the trip again.
- Shows each section as soon as it is ready. You can copy the finished plan or
  save it as a PDF.
- Collects mistakes on a review page. The owner decides which corrections later
  trips should use.

## Architecture

Everything runs in one Google ADK `Workflow`, defined in
[`musafir/agent.py`](musafir/agent.py).

```mermaid
flowchart TD
    U([Request]) --> T["trip_agent<br/>reads the request"]
    U --> S[/"Early hotel search"/]
    T --> F["Flights<br/>SerpApi, or flight_agent"]
    T --> H["Hotels<br/>SerpApi, or hotel_agent"]
    T --> W[/"Weather<br/>OpenWeather"/]
    S --> H
    F --> I["itinerary_agent<br/>suggests places"]
    H --> I
    W --> I
    I --> M[/"Fact store<br/>positions and opening hours"/]
    M --> P[/"Planner<br/>days, rides, meals, prices"/]
    P --> C[/"Checker<br/>rules R1 to R16"/]
    C --> A["final_agent<br/>writes the summary"]
    A --> O([Plan])
    C -. faults .-> R[("Review list<br/>PostgreSQL")]
    R -. approved facts .-> P

    classDef llm fill:#2f6fed,stroke:#1b4bb0,color:#fff
    class T,F,H,I,A llm
```

The blue boxes can call an LLM and the slanted ones are plain code. This is how
the app runs with `MUSAFIR_PLANNER=new` (see [Planner modes](#planner-modes)).

| Step | Model | What it does |
|---|---|---|
| `trip_agent` | `gpt-oss-20b` | Turns the message into structured trip data. If its reply is unusable, the main model reads the message again. |
| Flights | `gpt-oss-120b`, only without live fares | Finds the fare and times. Code works out the landing times across time zones. |
| Hotels | `gpt-oss-20b`, only without live rates | Finds places to stay. The fallback uses a Tavily web search over MCP. |
| Weather | None | Formats the OpenWeather forecast. |
| `itinerary_agent` | `gpt-oss-120b` | Suggests places as JSON. It does not write the itinerary. |
| Fact store | None | Confirms each place on the map. A place the map does not know keeps the model's details. |
| Planner | None | Builds the days and prices every row. The same input always gives the same plan. |
| Checker | None | Tests the finished plan and marks the rows that fail. |
| `final_agent` | `gpt-oss-20b` | Writes the summary. Code removes sentences about sights the plan does not have. |

### Design decisions

The checker shares no code with the planner. It reads the finished plan the way a
traveller would, so a bug in the planner is not repeated in the check. These are
the rules:

| Rules | Subject |
|---|---|
| R1 to R3 | One currency, nothing charged twice, totals that add up |
| R4 to R6, R8 | No overlaps, enough travel time, a continuous route, time to check in for flights |
| R7 | Dates and hotel nights that match the trip |
| R9 to R11 | Opening hours, places that fit the city, no ticket paid twice |
| R12, R13 | Meals, and rest after long drives |
| R14 to R16 | The plan matches the request, the forecast and its own summary |

A plan that breaks a rule is still shown, with the bad rows marked. I would rather
show a warning than hide a plan that is mostly fine.

If a flight, hotel, weather or map lookup fails, the plan carries on without it.
When the fast model's daily quota runs out, the main model takes over. Groq's
per-minute limits only mean a wait, and the app waits as long as Groq asks.

The app does not learn by itself. Someone has to approve a correction on the
review page before any trip uses it.

### Planner modes

| `MUSAFIR_PLANNER` | Behaviour |
|---|---|
| `new` (recommended) | The model suggests places and code builds the plan, as above. |
| Not set (default) | The older way: the model writes the itinerary, then code and a second model correct it. |

You need `new` to swap places in a saved plan or to use the fact store.

### Tech stack

| Layer | Technology |
|---|---|
| Agents | [Google ADK 2](https://adk.dev/) `Workflow`, [LiteLLM](https://docs.litellm.ai/) |
| Models | `gpt-oss-120b` and `gpt-oss-20b` on [Groq](https://groq.com/) |
| Data | SerpApi, Tavily (MCP), OpenWeather, Geoapify |
| Server | FastAPI, Uvicorn |
| Storage | PostgreSQL through ADK's session service and asyncpg |
| Web page | HTML, CSS and JavaScript, with no build step |
| Hosting | Vercel or Docker |

## Quick start

You need Python 3.11 or newer, a PostgreSQL database that accepts SSL
connections (a free [Neon](https://neon.com/) database works), and the four
required keys listed under [Configuration](#configuration).

**1. Get the code and install it**

```bash
git clone https://github.com/atul-vish/Musafir-AI.git
cd Musafir-AI
python -m venv .venv      # python3 on macOS and Linux
```

Activate the environment with `.venv\Scripts\activate` on Windows, or
`source .venv/bin/activate` on macOS and Linux. Then:

```bash
pip install -r requirements.txt
```

**2. Create a file named `.env` in the project folder**

```ini
# Required
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
OPENWEATHER_API_KEY=your_key
DATABASE_URL=postgresql://user:password@host/dbname

# Recommended
MUSAFIR_PLANNER=new
GEOAPIFY_API_KEY=your_key
SERPAPI_API_KEY=your_key
```

Git ignores `.env`. Never commit it.

**3. Start the app**

```bash
python app.py
```

Open http://127.0.0.1:8002 and try:

> Plan a 5-day trip to Dubai from Delhi

Whatever you type next continues the same trip, until you press **New trip**.

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | Language models. [Get a key](https://console.groq.com/keys) |
| `TAVILY_API_KEY` | Yes | Hotel web search. [Get a key](https://app.tavily.com/) |
| `OPENWEATHER_API_KEY` | Yes | Weather. [Get a key](https://openweathermap.org/api) |
| `DATABASE_URL` | Yes | Saved trips, cached facts and the review list. Tables are created on first use. |
| `MUSAFIR_PLANNER` | No | `new` turns on the code-built planner. |
| `GEOAPIFY_API_KEY` | No | Map positions and opening hours, used by the new planner. [Get a key](https://www.geoapify.com/) |
| `SERPAPI_API_KEY` | No | Live flight fares and hotel rates. One trip uses about five searches. [Get a key](https://serpapi.com/) |
| `MUSAFIR_ADMIN_PASSWORD` | No | Turns on the `/review` page. Use a long one. |
| `MUSAFIR_MODEL` | No | Main model, as a [LiteLLM name](https://docs.litellm.ai/docs/providers). Default: `groq/openai/gpt-oss-120b` |
| `MUSAFIR_FAST_MODEL` | No | Fast model. Default: `groq/openai/gpt-oss-20b` |

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/travel` | Plans a trip, or continues one |
| `POST /api/report` | Saves a visitor's report about a plan |
| `GET /review` | The owner's review page. Its data needs `MUSAFIR_ADMIN_PASSWORD`. |
| `GET /health` | Health check |
| `GET /docs` | Interactive API reference, generated by FastAPI |

```bash
curl -N -b cookies.txt -c cookies.txt http://127.0.0.1:8002/api/travel \
  -H "Content-Type: application/json" \
  -d '{"message": "Plan a 5-day trip to Dubai from Delhi", "thread_id": null}'
```

The response has one JSON object per line. Each section is sent when it is
finished, and the last line has the whole plan. Shortened, it looks like this:

```json
{"section": "weather_results", "text": "..."}
{"section": "flight_results", "text": "..."}
{"section": "hotel_results", "text": "..."}
{"section": "itinerary", "text": "..."}
{"success": true, "thread_id": "user_...", "answer": "...", "itinerary": "...", "llm_calls": 3}
```

Send the returned `thread_id` with the next message to continue the trip, along
with the cookie from the first reply. Without that cookie the trip counts as
someone else's, and you get a `403`. If
planning fails, the last line has `"success": false` and an `error` message. An
empty message or one over 2,000 characters gets a `400`.

## Reviewing what the app learns

1. The new planner saves what its checker rejects, and visitors can press
   **Report a problem** on a plan.
2. Open `/review` and enter `MUSAFIR_ADMIN_PASSWORD`. After 10 wrong passwords in
   a day, that address is locked out until the next day.
3. Approve a correction, such as opening hours, a closing day or a ticket price.

Later trips to that city will use it. Faults and reports are deleted after 90 days.
Approved hours and prices come back for review after about six months.

## Deployment

### Docker

```bash
docker build -t musafir-ai .
docker run --env-file .env -p 8002:8002 musafir-ai
```

With `--env-file`, write plain `KEY=value` lines, without quotes or spaces
around `=`. The container runs as a non-root user and respects `PORT`.

### Vercel

1. [Import the repository](https://vercel.com/new).
2. Add the variables from [Configuration](#configuration) under
   **Environment Variables**. They stay on the server.
3. Press **Deploy**.

[`vercel.json`](vercel.json) runs the server in Singapore. Change `regions` to
the [Vercel region](https://vercel.com/docs/regions) closest to your database.
On Vercel, each visitor gets 5 plans a day, counted by a salted hash of their IP
address. Change `DAILY_PLANS` in `app.py` to adjust this.

## Testing

```bash
pip install pytest
python -m pytest tests
```

You can run the tests without API keys or a database.
[GitHub Actions](.github/workflows/tests.yml) also runs them on every push and
pull request.

## Project structure

```text
Musafir-AI/
├── app.py               FastAPI server, streaming, saved trips, review API
├── musafir/
│   ├── agent.py         Agents, prompts and the ADK workflow
│   ├── planner.py       Builds the plan from suggested places
│   ├── facts.py         Fact store: map positions and opening hours
│   ├── checker.py       Rules R1 to R16
│   ├── learn.py         Faults, reports and approved facts
│   ├── live.py          Google Flights and Google Hotels through SerpApi
│   ├── llm.py           Model settings, rate limits, cut-off answers
│   ├── tools.py         Tavily and OpenWeather lookups
│   ├── weather.py       The weather section
│   ├── flights.py       Time zones and landing times
│   ├── land.py          Trains, buses and cars for short trips
│   ├── road.py          Road trips: stops, drives and the car's cost
│   ├── moves.py         Moves between cities
│   ├── rides.py         Airport and city rides
│   ├── schedule.py      Distances, local rides, meals and market days
│   ├── costs.py         Trip totals
│   ├── budget.py        Budget check
│   ├── checks.py        Missing days and fares
│   ├── tours.py         Tours at impossible times
│   └── review.py        Second model check, older pipeline only
├── templates/, static/  Web pages
├── tests/               Test suite
├── docs/                Demo video and images
├── Dockerfile
└── vercel.json
```

## Limitations

- It does not book anything, and prices change, so check them before you pay.
- Train, food and ticket prices are estimates. So are flights between the cities
  of a trip.
- Opening hours can be wrong. Where the map has none, the app falls back on the
  model or on usual hours for that kind of place.
- The forecast only covers the next few days, which often won't reach your
  travel dates.
- Road distances are rough: 1.3 times the straight line.
- I have not load tested it, and Groq's free limits can slow a plan down.
- There are no user accounts. A trip belongs to the browser that made it, so you
  can't continue it on another device or after clearing your cookies.

## Contributing

Issues and pull requests are welcome. If a plan came out wrong, paste the exact
request and the row that is wrong. If you change code, add a test that fails
without your change, and try the fix on another country and season too. A fix for
Tokyo in January can easily break Athens in July.

## Acknowledgements

Place data © [OpenStreetMap](https://www.openstreetmap.org/copyright)
contributors, powered by [Geoapify](https://www.geoapify.com/).

## License

[MIT](LICENSE)
