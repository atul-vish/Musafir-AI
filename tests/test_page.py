"""script.js lays out the plan by its headings and hotel lines, so they must match."""

import re
from datetime import date
from pathlib import Path

from musafir import live

ROOT = Path(__file__).parent.parent
SCRIPT = (ROOT / "static/script.js").read_text(encoding="utf-8")


def test_page_knows_the_plan_headings():
    agent = (ROOT / "musafir/agent.py").read_text(encoding="utf-8")
    titles = re.findall(r'(?m)^    \["\w+", "([^"]+)"\]', SCRIPT)
    assert len(titles) == 4
    assert all(f"\n## {title}\n" in agent for title in titles)
    assert "Upcoming Forecast" in (ROOT / "musafir/weather.py").read_text(encoding="utf-8")


def test_page_reads_live_hotel_lines():
    pattern = re.search(r"LIVE_HOTEL = /(.+)/;", SCRIPT)[1]
    found = [
        {"name": "Hotel Graphy", "city": "Tokyo", "rate": 1896, "rating": 4.3},
        {"name": "Rove, Dubai", "city": "Dubai", "rate": 900, "rating": None},
    ]
    lines = re.findall(r"- \*\*.+?\*\*(.*)", live.hotel_section(found, "INR", date(2027, 1, 1), date(2027, 1, 3)))
    assert [re.match(pattern, line).groups() for line in lines] == [
        ("Tokyo", "INR 1,896 per night", "rated 4.3"),
        (None, "INR 900 per night", None),
    ]
