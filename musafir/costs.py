"""Adds up the itinerary's costs. No LLM involved, because they misadd."""

import re

from .llm import INCOMPLETE

SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}
# A whole line or cell such as "**Day 1 total: INR 500**", but not "Total Wine shop".
TOTAL = re.compile(
    r"\W*((day\s*\d+|trip|grand|overall|sub)[\s-]*)?total( cost)?"
    r"\W*(approx\W*)?([a-z]{2,3}\b)?[\W\d]*$",
    re.I,
)


def read_cost(cell: str, currency: str) -> float | None:
    """The cell's amount, or None if it is not one clear amount."""
    if re.match(r"([-–—]*|n/a|(free|included)\b.*|0\s*\(.*\))$", cell, re.I):
        return 0
    for unit in (currency, SYMBOLS.get(currency)):
        cell = cell.replace(unit or "", "")
    cell = cell.replace(",", "").strip(" ~≈")
    return float(cell) if re.fullmatch(r"\d+(\.\d+)?", cell) else None


def add_up(costs: list[float | None], currency: str) -> str:
    if None in costs:
        return "Not added up, because a cost is unclear"
    return f"{currency} {round(sum(costs)):,}".strip()


def with_totals(itinerary: str, unpaid: bool = False) -> str:
    """Replace the model's totals with a total per day and for the trip."""
    lines, days, nights, currencies = [], [], 0, set()
    number, costs = "", None  # costs is a list while inside a day's table
    for line in [*itinerary.splitlines(), ""]:
        row = line.strip().removeprefix("|").removesuffix("|")
        cells = [cell.strip(" *") for cell in row.split("|")]
        if costs is not None and "|" not in line:
            total = add_up(costs, currency)
            lines.append(f"| **Day {number} total** |{' |' * (width - 2)} **{total}** |")
            days.append(costs)
            costs = None
        if TOTAL.match(line) or any(TOTAL.match(cell) for cell in cells[:-1]):
            continue
        lines.append(line)
        if costs is None:
            if heading := re.match(r"\W*Day\s*(\d+)", line, re.I):
                number = heading.group(1)
            elif len(cells) > 1 and cells[-1].lower().startswith("cost"):
                currency = cells[-1][4:].strip(" ()")
                currencies.add(currency)
                costs, width = [], len(cells)
        elif row.strip("|-: "):
            clear = len(cells) == width
            costs.append(read_cost(cells[-1], currency) if clear else None)
            nights += any(cell.lower().startswith("hotel night") for cell in cells)

    text = "\n".join(lines).strip()
    if not days or len(currencies) > 1 or INCOMPLETE.strip() in itinerary:
        return text
    total = add_up([cost for day in days for cost in day], currency)
    if unpaid:
        total += ", not including the rail pass"
    return f"{text}\n\n**Trip total: {total}** (days: {len(days)}, hotel nights: {nights})"
