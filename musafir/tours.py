"""Things that models put at impossible times of the day."""

import re

from .checks import moves_city, split_days
from .rides import AT_HOTEL, MEAL_ROW, city_ride
from .schedule import FIXED, SHORT, day_rows, write_rows

SAFARI = re.compile(r"\bdesert safari\b", re.I)
OTHER_SAFARI = re.compile(r"\b(?:morning|sunrise|overnight)\b", re.I)
FREE = re.compile(r"\b(?:basilica|cathedral|church|gurudwara)\b", re.I)
PAID = re.compile(r"\b(?:museum|gallery|tour|guide|lunch|dinner|tea)\b", re.I)
TEA = re.compile(r"\b(?:afternoon|high) tea\b", re.I)


def is_night(row: list) -> bool:
    return "hotel night" in row[1].lower()


def safari_day(rows: list) -> list:
    """The usual safari fetches people from the hotel at about 15:00, and brings
    them back at about 21:00 after dinner and a show."""
    i = next((i for i, row in enumerate(rows) if SAFARI.search(row[1]) and not OTHER_SAFARI.search(row[1])), None)
    if i is None:
        return rows
    at, name, cost = rows[i]
    start = at if 14 * 60 <= at <= 16 * 60 + 30 else 15 * 60
    end = start + 6 * 60
    first = i  # the way to it is part of the tour
    while first and city_ride(rows[first - 1][1]):
        first -= 1
    before = [
        row for row in [*rows[:first], *(row for row in rows[i + 1 :] if not city_ride(row[1]))]
        if row[0] <= start - 90 and not is_night(row)
    ]
    if any(not AT_HOTEL.search(row[1]) for row in before):  # dropped again if already there
        before.append([start - 45, "Public transport back to hotel", "0"])
    night = [[max(row[0], end + 30), *row[1:]] for row in rows if is_night(row)]
    return [*before, [start, name, cost], [end, "Back to hotel with the tour (included)", "0"], *night]


def tea_day(rows: list) -> list:
    """Afternoon tea is not served in the morning: swap it with an afternoon row.
    Just before lunch, it changes places with the lunch."""
    tea = next((row for row in rows if TEA.search(row[1])), None)
    lunch = next((row for row in rows if re.match(r"\W*lunch\b", row[1], re.I)), None)
    if tea and lunch and 12 * 60 <= tea[0] < lunch[0]:
        tea[0], lunch[0] = lunch[0], tea[0]
        return sorted(rows, key=lambda row: row[0])
    i = next((i for i, row in enumerate(rows) if TEA.search(row[1]) and row[0] < 13 * 60), None)
    if i is None:
        return rows
    j = next((
        j for j in range(i + 1, len(rows))
        if 14 * 60 <= rows[j][0] <= 17 * 60 and not city_ride(rows[j][1])
        and not MEAL_ROW.search(rows[j][1]) and not SHORT.search(rows[j][1]) and not is_night(rows[j])
    ), None)
    tea = [15 * 60, *rows[i][1:]]
    swapped = [rows[i][0], *rows[j][1:]] if j else None
    # The rides are for the old order. follow() writes the new ones.
    last = rows[j][0] if j else tea[0]
    kept = [
        row for n, row in enumerate(rows)
        if n not in (i, j) and not (city_ride(row[1]) and row[0] <= last + 120)
    ]
    return sorted([*kept, tea, *filter(None, [swapped])], key=lambda row: row[0])


def once(rows: list, had: set) -> list:
    """No second ride to the same place for tea."""
    drop = set()
    for i, row in enumerate(rows):
        if TEA.search(row[1]):
            if row[1] in had and i and city_ride(rows[i - 1][1]):
                drop |= {i - 1, i}
            had.add(row[1])
    return [row for i, row in enumerate(rows) if i not in drop]


def free_entry(rows: list, cities: list) -> list:
    """Indian churches and gurudwaras charge nothing, whatever the model says."""
    if not (cities and all(city.endswith(",IN") for city in cities)):
        return rows
    return [
        [row[0], re.sub(r"(?i)\s*\((?:entry|ticket)[^)]*\)", "", row[1]), "Free"]
        if FREE.search(row[1]) and not city_ride(row[1]) and not PAID.search(row[1]) else row
        for row in rows
    ]


def tour_hours(itinerary: str, cities: list) -> str:
    days = split_days(itinerary)
    had = set()  # the teas of earlier days
    for number, day in enumerate(days):
        lines = day.split("\n")
        first, last, rows = day_rows(lines)
        checked = free_entry(once(rows, had), cities)
        if checked != rows:
            rows = checked
            days[number] = "\n".join(write_rows(lines, first, last, rows))
            lines = days[number].split("\n")
            first, last, rows = day_rows(lines)
        if any(FIXED.search(row[1]) or moves_city(row[1], cities) for row in rows):
            continue  # flights and trains decide the times of that day
        new = tea_day(safari_day(rows))
        if new != rows:
            days[number] = "\n".join(write_rows(lines, first, last, new))
    return "".join(days)
