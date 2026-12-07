"""Quick CLI test runner for the EuroTransit FastMCP tools server.

Connects to `src.tools_server.mcp` via FastMCP's in-memory MCP `Client` so it
exercises real MCP tool discovery (`list_tools`) and JSON-RPC tool calls
(`call_tool`).

Usage:
    uv run python scripts/test_tools_cli.py --offline
    uv run python scripts/test_tools_cli.py --city Amsterdam --origin "Paris Gare du Nord"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from fastmcp import Client

# Ensure repo root is importable when invoked directly as `python scripts/test_tools_cli.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tools_server import mcp  # noqa: E402


def _pretty(label: str, payload: object) -> None:
    print(f"\n=== {label} ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _extract_result(call_result: object) -> object:
    """Extract structured JSON data from a FastMCP CallToolResult."""
    data = getattr(call_result, "data", None)
    if data is not None:
        return data
    content = getattr(call_result, "content", [])
    if content and hasattr(content[0], "text"):
        return json.loads(content[0].text)
    return str(call_result)


async def run_cli(args: argparse.Namespace) -> None:
    tomorrow = date.today() + timedelta(days=1)
    day_after = tomorrow + timedelta(days=1)
    departure_iso = (
        datetime.combine(tomorrow, datetime.min.time(), tzinfo=UTC)
        .replace(hour=8)
        .isoformat()
        .replace("+00:00", "Z")
    )

    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("Discovered MCP tools:")
        for tool in tools:
            print(f"  - {tool.name}: {(tool.description or '').splitlines()[0]}")

        budget = await client.call_tool(
            "estimate_trip_budget",
            {
                "nights": args.nights,
                "transit_cost_eur": args.transit_cost,
                "city_tier": args.tier,
            },
        )
        _pretty("estimate_trip_budget", _extract_result(budget))

        if args.offline:
            print("\n(--offline enabled: skipping live Open-Meteo and Transitous API calls)")
            return

        weather = await client.call_tool(
            "get_weather_forecast",
            {
                "city": args.city,
                "dates": [tomorrow.isoformat(), day_after.isoformat()],
            },
        )
        _pretty(f"get_weather_forecast ({args.city})", _extract_result(weather))

        routes = await client.call_tool(
            "get_transit_routes",
            {
                "origin": args.origin,
                "destination": args.destination,
                "departure_iso": departure_iso,
            },
        )
        _pretty(
            f"get_transit_routes ({args.origin} -> {args.destination})",
            _extract_result(routes),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test EuroTransit FastMCP tools.")
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP API calls.")
    parser.add_argument("--city", default="Amsterdam", help="City for weather forecast.")
    parser.add_argument("--origin", default="Paris Gare du Nord", help="Transit origin.")
    parser.add_argument(
        "--destination",
        default="Amsterdam Centraal",
        help="Transit destination.",
    )
    parser.add_argument("--nights", type=int, default=2, help="Number of nights.")
    parser.add_argument(
        "--transit-cost",
        type=float,
        default=120.0,
        help="Round-trip transit cost in EUR.",
    )
    parser.add_argument(
        "--tier",
        default="mid",
        choices=["budget", "mid", "premium"],
        help="City cost tier.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_cli(parse_args()))
