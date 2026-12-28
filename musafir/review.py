"""A second AI check of the finished itinerary. The code decides what it may change."""

import re

from .checks import CLOSED
from .costs import read_cost
from .flights import clock, join_row, read_time, split_row
from .rides import NO_FARE, PER_USD, city_ride, timed, trip_currency

# Set by the app from real data or its own rules, so the check may not touch them.
LOCKED = re.compile(
    r"\bflight\b|\bhotel night\b|\bairport\b|check\W?(?:in|out)\b|\(fare about|\bteamlab\b", re.I
)
CORRECTION = re.compile(
    r"(?m)^\W*(\d+)\s*\|\s*(\d{1,2}:\d{2})\s*\|\s*([^|\n<>\[\]]{3,140}?)\s*\|\s*(\d[\d,]*)\s*(?:\||$)"
)
MOST = 6  # corrections. More means that the model is rewriting the plan.


MEAL = re.compile(r"\b(?:breakfast|brunch|lunch|dinner)\b", re.I)


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def numbered(itinerary: str) -> str:
    """The plan for the reviewer: rows it may correct have their line number."""
    rows = []
    for number, line in enumerate(itinerary.splitlines()):
        if timed(line) is not None:
            mark = "-" if LOCKED.search(line) else number
            rows.append(f"{mark} | {' | '.join(split_row(line))}")
        elif re.match(r"\W*Day\s*\d+", line):
            rows.append(line.strip(" #*"))
    return "\n".join(rows)


def review_prompt(trip_request: str, itinerary: str) -> str:
    return f"""
Trip: {trip_request}
Costs are in {trip_currency(itinerary)}, for all travellers.

{numbered(itinerary)}

Check this itinerary for clear mistakes:
- a place that has closed for good, moved, or is not in that city or area
- a time at which the place is closed, or that cannot work
- a price that is at least twice or at most half of what it really costs
Correct only what you are sure of, at most {MOST} rows. Rows marked "-" are fixed.
Replace a closed place with an open one nearby. Reply with one line per corrected
row and nothing else, using its number:
number | HH:MM | activity | cost as a plain number | reason in a few words
If nothing is wrong, reply OK.
"""


def apply_corrections(itinerary: str, reply: str, adults: int = 1) -> tuple[str, list[str]]:
    """The corrected itinerary, and what changed. Anything doubtful is ignored."""
    lines, changes = itinerary.splitlines(), []
    highest = 250 * PER_USD.get(trip_currency(itinerary), 0) * adults
    for number, time, activity, cost in CORRECTION.findall(reply)[:MOST]:
        i, cost = int(number), float(cost.replace(",", ""))
        if i >= len(lines) or timed(lines[i]) is None:
            continue
        if LOCKED.search(lines[i]) or LOCKED.search(activity) or CLOSED.search(activity):
            continue
        old_time, old_activity, *_, old_cell = split_row(lines[i])
        old_cost = read_cost(old_cell, "")
        same_place = plain(activity) == plain(old_activity)

        if not same_place and plain(activity) in plain(itinerary):
            continue  # already in the plan
        if bool(MEAL.search(activity)) != bool(MEAL.search(old_activity)):
            continue  # a meal stays a meal

        # A row stays between its neighbours.
        at = read_time(time)
        before, after = (timed(lines[j]) if 0 <= j < len(lines) else None for j in (i - 1, i + 1))
        landed = "from the airport" in lines[i - 1]  # that ride takes a while
        if (before or 0) < at < (after or 24 * 60) and not landed:
            time = clock(at, bool(re.search("[ap]m", old_time, re.I)))
        else:
            time = old_time

        ride = city_ride(activity) and not NO_FARE.search(activity)
        if cost > highest or (cost == 0 and (ride or same_place)):
            cost = old_cost
        elif same_place and old_cost and (old_cost / 2 < cost < old_cost * 2 or cost < old_cost / 10 or (
            cost > old_cost * 3 and old_cost > highest / adults / 80  # about 3 dollars
        )):
            cost = old_cost  # too small a difference, or not believable
        cost = old_cell if cost in (None, old_cost) else f"{cost:.0f}"
        new = join_row([time, old_activity if same_place else activity, cost])
        if new != join_row([old_time, old_activity, old_cell]):
            changes.append(f"{lines[i].strip()} -> {new}")
            lines[i] = new
    return "\n".join(lines), changes
