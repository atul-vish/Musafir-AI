"""Outside data: hotel search and weather."""

import asyncio
import logging
import os

import httpx
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

logger = logging.getLogger(__name__)

tavily = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://mcp.tavily.com/mcp/",
        # Not in the URL, because URLs end up in error logs.
        headers={"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
        timeout=30,
    ),
    tool_list_cache_ttl_seconds=86400,
)


async def call_mcp(toolset, tool_name: str, args: dict, ctx) -> str:
    """Call one MCP tool. A failed lookup must not fail the whole plan."""
    try:
        tools = {tool.name: tool for tool in await toolset.get_tools()}
        result = await tools[tool_name].run_async(args=args, tool_context=ctx)
        text = "\n".join(c.get("text", "") for c in result.get("content", []))
        if result.get("isError") or not text:
            raise RuntimeError(text or str(result))
        return text[:3000]
    except Exception as error:
        reason = str(error)
        for value in args.values():  # the search words are the visitor's request
            reason = reason.replace(str(value), "***")
        logger.warning("%s lookup failed: %s %s", tool_name, type(error).__name__, reason[:200])
        return "(Lookup unavailable. Use general knowledge and say prices are estimates.)"


async def get_weather(city: str) -> tuple[dict, dict] | None:
    """Current weather and forecast (empty if missing), or None if unavailable."""
    params = {"q": city, "appid": os.getenv("OPENWEATHER_API_KEY"), "units": "metric"}
    try:
        async with httpx.AsyncClient(
            base_url="https://api.openweathermap.org/data/2.5/", timeout=10
        ) as client:
            current, forecast = await asyncio.gather(
                client.get("weather", params=params),
                client.get("forecast", params=params),
            )
        if current.status_code != 200:
            logger.warning("No weather for %s: HTTP %s", city, current.status_code)
            return None
        return current.json(), forecast.json() if forecast.is_success else {}
    except (httpx.HTTPError, ValueError) as error:
        # The error text can contain the API key, so log only its type.
        logger.warning("Weather lookup failed: %s", type(error).__name__)
        return None


async def locate(cities: list) -> dict:
    """[latitude, longitude] of each "City,CountryCode" that the weather service knows."""

    async def find(client, city: str):
        try:
            reply = await client.get("weather", params={"q": city, "appid": os.getenv("OPENWEATHER_API_KEY")})
            at = reply.json()["coord"]
            return [float(at["lat"]), float(at["lon"])]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None  # the error text can contain the API key

    async with httpx.AsyncClient(base_url="https://api.openweathermap.org/data/2.5/", timeout=5) as client:
        found = await asyncio.gather(*(find(client, city) for city in cities))
    return {city: at for city, at in zip(cities, found) if at}
