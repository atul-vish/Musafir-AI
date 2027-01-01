<h1 align="center">✈️ Musafir AI</h1>

<p align="center">A multi-agent travel planner built with <a href="https://adk.dev/">Google ADK</a>.<br>
Type one sentence and get flights, hotels, weather and a priced day-by-day plan.</p>

<p align="center">
<img alt="Google ADK 2" src="https://img.shields.io/badge/Google_ADK-2-4285F4?logo=google&logoColor=white">
<img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="Groq" src="https://img.shields.io/badge/LLMs-Groq-F55036">
<img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white">
<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

[![Watch the demo video](docs/demo.jpg)](https://cdn.jsdelivr.net/gh/atul-vish/Musafir-AI@main/docs/demo.mp4)

<p align="center"><a href="https://cdn.jsdelivr.net/gh/atul-vish/Musafir-AI@main/docs/demo.mp4">▶️ Watch the 48-second demo</a> (with voice-over)</p>

The demo replays a real run in which the full plan took 6.76 seconds. Other
trips take longer, especially when Groq's rate limits apply.

## How it works

```mermaid
flowchart LR
    U([Your request]) --> T[trip_agent]
    U --> S[/Early hotel search/]
    T --> F[flight_agent]
    T --> H[hotel_agent]
    T --> W[weather_agent]
    S --> H
    F --> I[itinerary_agent]
    H --> I
    W --> I
    I --> C[/Checks and totals/]
    C --> A[final_agent]
    A --> P([Your plan])
```

The agents form one ADK `Workflow`, defined in
[`musafir/agent.py`](musafir/agent.py).

| Step | What it does |
|---|---|
| **trip_agent** | Reads the request. Merges follow-ups such as "make it cheaper" into the previous trip. |
| **flights** | Real fares and times from Google Flights through SerpApi, or an estimate by **flight_agent** without it. |
| **hotels** | Real nightly rates from Google Hotels through SerpApi, or a list by **hotel_agent** from a Tavily web search over MCP. |
| **weather_agent** | Formats OpenWeather data. Plain code, no LLM. |
| **itinerary_agent** | Writes the day-by-day plan with costs. |
| **Checks and totals** | Plain code. Works out landing times across time zones, adds up the costs, fills in missing days, rechecks fares between cities, and compares the total with your budget. |
| **final_agent** | Writes the summary. |

The flight, hotel and weather steps run at the same time. Each section appears
on the page as soon as it is ready. Finished plans are saved in PostgreSQL, so
a conversation can continue later.

## Setup

You need Python 3.11 or newer, a PostgreSQL database, and API keys for
[Groq](https://console.groq.com/keys), [Tavily](https://app.tavily.com/) and
[OpenWeather](https://openweathermap.org/api).

**1. Get the code**

```
git clone https://github.com/atul-vish/Musafir-AI.git
cd Musafir-AI
```

**2. Install**

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Add your keys**

Create a file named `.env` in the project folder, with one `KEY=value` line for each of these:

| Variable | Needed for |
|---|---|
| `GROQ_API_KEY` | The language models |
| `TAVILY_API_KEY` | Hotel search |
| `SERPAPI_API_KEY` | Optional. Real flight fares and hotel rates ([serpapi.com](https://serpapi.com), 250 free searches a month) |
| `OPENWEATHER_API_KEY` | Weather |
| `DATABASE_URL` | Saved plans. ADK creates its own tables on first use. |
| `MUSAFIR_ADMIN_PASSWORD` | Optional. Turns on the `/review` page, see below. Use a long one. |
| `MUSAFIR_MODEL`, `MUSAFIR_FAST_MODEL` | Optional. Other models, as [LiteLLM names](https://docs.litellm.ai/docs/providers). |

**4. Run**

```
python app.py
```

Open http://127.0.0.1:8002 and try "Plan a 5-day trip to Dubai from Delhi".
Messages continue the same trip until you press **New trip**.

### Docker

```
docker build -t musafir-ai .
docker run --env-file .env -p 8002:8002 musafir-ai
```

`--env-file` needs plain `KEY=value` lines, without spaces around `=` or quotes.

### Deploy to Vercel

The page and the FastAPI server run together as one Vercel project.

1. [Import the repository](https://vercel.com/new) in Vercel. Set the project
   name to `musafir-ai`, because Vercel only accepts lowercase names.
2. Under **Environment Variables**, add the four required variables from the
   table above. They stay on the server and never reach the browser.
3. Press **Deploy**.

`vercel.json` runs the server in Singapore. Change `regions` to the
[Vercel region](https://vercel.com/docs/regions) closest to your database.
On Vercel, each visitor gets 5 plans a day (`DAILY_PLANS` in `app.py`),
counted in the database by a hash of their IP address.

### Tests

```
pip install pytest
python -m pytest tests
```

## API

| Endpoint | What it does |
|---|---|
| `POST /api/travel` | Plans a trip. Body: `{"message": "...", "thread_id": null}`. Send back the returned `thread_id` to continue a trip. |
| `GET /health` | Health check |

`/api/travel` streams one JSON object per line: each section as it is ready,
then the complete plan.

## Known limits

- **Train, food and ticket costs are AI estimates.** Without `SERPAPI_API_KEY`,
  or when a search fails, flights and hotel rates are estimates too, and the
  plan says which. One trip uses about five SerpApi searches. On trips to
  several countries, flights between them are estimated.
- **The models run on Groq, not Gemini.** The agents use Google ADK, with
  `gpt-oss-120b` and `gpt-oss-20b` reached through LiteLLM.
- **It has not been load tested.** Groq's rate limits can slow a plan down.
- **There are no user accounts.** The daily limit on Vercel is per IP address,
  so it slows down heavy use but does not stop someone determined.
- The forecast covers the next few days, not future travel dates.
- On trips to several countries, the app flies into the first city of each
  country. Flights within one country get no landing time.
- Trips within one country go by train, bus or car if that takes up to 6 hours
  each way, or up to 14 if you ask for it. Those times and fares are AI
  estimates. A trip that is short in only one direction flies both ways.
- **Local rides:** their distances come from positions that the AI lists, so they are rough.
  A place it does not list gets no ride of its own.
- **Road trips** drive there and back. Distances are 1.3 times the straight line, and
  the car costs a fixed amount per km.
  Stops in India come from a list of towns in `musafir/road.py`; elsewhere the AI names them.
- **Opening hours** are not looked up. Forts, museums and similar sights are just not
  visited after 17:30.
- **Weekly markets** move to their weekday, or are left out if no day of the stay fits.
  The app only knows the day if the name says so, or for a few well-known markets.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | FastAPI server, streaming and saved plans |
| `musafir/agent.py` | The agents, their prompts and the workflow |
| `musafir/live.py` | Real flight fares and hotel rates |
| `musafir/tools.py` | Hotel search and weather lookups |
| `musafir/weather.py` | The weather section |
| `musafir/flights.py` | Time differences and landing times |
| `musafir/land.py` | Trains, buses and cars for short trips |
| `musafir/road.py` | Road trips: stops, drives and the car's cost |
| `musafir/moves.py` | Rides and hotel nights between cities |
| `musafir/schedule.py` | Local rides by distance, meals and market days |
| `musafir/costs.py`, `musafir/budget.py` | Trip totals and the budget check |
| `musafir/checks.py` | Missing days, train fares, repeated hotels, defunct airlines |
| `musafir/checker.py` | The last check: marks every row of a finished plan that breaks a rule |
| `musafir/llm.py` | Model settings, rate-limit waits, cut-off answers |
| `vercel.json` | Vercel settings |
| `templates/`, `static/` | The web page |
| `tests/` | Tests |

## License

[MIT](LICENSE)

## The new planner (being built)

Set `MUSAFIR_PLANNER=new` in `.env` to try it. The AI only suggests places; code
orders them, adds rides and meals, prices and checks the plan. With a free
[Geoapify](https://www.geoapify.com/) key in `GEOAPIFY_API_KEY`, positions and
opening hours come from the map and are kept in the database for 30 days.
Without the setting, the app plans as before.

## How the app learns

The new planner (`MUSAFIR_PLANNER=new`) keeps the places its checker rejects, and
visitors can send a note with **Report a problem**. Open `/review`, enter
`MUSAFIR_ADMIN_PASSWORD`, and approve a fact such as a closing day. Every later
trip to that city uses it. Nothing is used without your approval. Faults and
reports are deleted after 90 days; hours and prices come back for review after
six months.
