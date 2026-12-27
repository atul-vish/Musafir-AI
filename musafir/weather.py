"""Turns OpenWeather data into the weather section. No LLM involved."""

from datetime import datetime, timedelta, timezone


def advice(condition: str, temperature: float) -> str:
    condition = condition.lower()
    if "storm" in condition or "thunder" in condition:
        return "⛈️ Keep outdoor plans flexible."
    if "rain" in condition:
        return "🌧️ Keep an umbrella handy."
    if temperature >= 35:
        return "🥵 Start sightseeing early to avoid the heat."
    if "clear" in condition:
        return "😎 Clear skies — great for exploring!"
    if "cloud" in condition:
        return "☁️ Nice conditions for sightseeing."
    return "👍 Comfortable weather for exploring."


def daily_forecast(forecast: dict) -> list[tuple[datetime, dict]]:
    """The entry closest to noon, destination time, for each date."""
    if not forecast:
        return []
    zone = timezone(timedelta(seconds=forecast["city"]["timezone"]))
    entries = [(datetime.fromtimestamp(e["dt"], zone), e) for e in forecast["list"]]
    days = {}
    for when, entry in sorted(entries, key=lambda e: abs(e[0].hour - 12)):
        days.setdefault(when.date(), (when, entry))
    return [days[date] for date in sorted(days)]


def format_weather(current: dict, forecast: dict, travel_days: int) -> str:
    temperature = current["main"]["temp"]
    condition = current["weather"][0]["description"]

    days = []
    for number, (when, entry) in enumerate(daily_forecast(forecast)[:travel_days], 1):
        day_temperature = entry["main"]["temp"]
        day_condition = entry["weather"][0]["description"]
        days.append(
            f"**Day {number} — {when:%Y-%m-%d} at {when.strftime('%I:%M %p').lstrip('0')}**  \n"
            f"🌡️ **{day_temperature}°C** | ☁️ **{day_condition.title()}**  \n"
            f"💡 {advice(day_condition, day_temperature)}"
        )
    upcoming = "\n\n".join(days) or "Forecast unavailable."

    return f"""### 🌤️ Weather in {current['name']}

**Current:** 🌡️ {temperature}°C | ☁️ {condition.title()}

**Recommendation:** {advice(condition, temperature)}

### 📅 Upcoming Forecast

{upcoming}
"""
