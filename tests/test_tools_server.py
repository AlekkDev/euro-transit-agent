"""Offline unit tests for the FastMCP tools server (`src/tools_server.py`)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from src import tools_server
from src.tools_server import mcp


def _extract_json(call_result: Any) -> dict[str, Any]:
    if getattr(call_result, "data", None) is not None:
        return call_result.data
    return json.loads(call_result.content[0].text)


def _mock_http_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> None:
    """Patch `tools_server._create_http_client` to route requests through MockTransport."""
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        tools_server,
        "_create_http_client",
        lambda: httpx.AsyncClient(transport=transport),
    )


@pytest.mark.asyncio
async def test_mcp_exposes_all_three_tools() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "get_weather_forecast",
        "get_transit_routes",
        "estimate_trip_budget",
    }


@pytest.mark.asyncio
async def test_get_weather_forecast_parses_open_meteo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Amsterdam",
                            "country": "Netherlands",
                            "latitude": 52.374,
                            "longitude": 4.8897,
                        }
                    ]
                },
            )
        if "api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "timezone": "Europe/Amsterdam",
                    "daily": {
                        "time": ["2026-12-12", "2026-12-13"],
                        "weather_code": [2, 61],
                        "temperature_2m_min": [3.5, 4.0],
                        "temperature_2m_max": [8.2, 7.1],
                        "precipitation_probability_max": [15, 70],
                    },
                },
            )
        return httpx.Response(404)

    _mock_http_client(monkeypatch, handler)

    async with Client(mcp) as client:
        res = await client.call_tool(
            "get_weather_forecast",
            {"city": "Amsterdam", "dates": ["2026-12-12", "2026-12-13"]},
        )

    payload = _extract_json(res)
    assert payload["city"] == "Amsterdam"
    assert payload["country"] == "Netherlands"
    assert len(payload["daily_forecast"]) == 2
    assert payload["daily_forecast"][0]["condition"] == "Partly cloudy"
    assert payload["daily_forecast"][1]["condition"] == "Slight rain"
    assert payload["daily_forecast"][1]["precipitation_probability_pct"] == 70


@pytest.mark.asyncio
async def test_get_weather_forecast_rejects_bad_date() -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="Invalid date"):
            await client.call_tool(
                "get_weather_forecast",
                {"city": "Amsterdam", "dates": ["12-12-2026"]},
            )


@pytest.mark.asyncio
async def test_get_transit_routes_parses_transitous_motis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/v1/geocode" in url:
            query = request.url.params.get("text", "")
            if "Paris" in query:
                return httpx.Response(
                    200,
                    json=[{"name": "Paris Gare du Nord", "lat": 48.8809, "lon": 2.3553}],
                )
            return httpx.Response(
                200,
                json=[{"name": "Amsterdam Centraal", "lat": 52.3791, "lon": 4.9003}],
            )
        if "/api/v1/plan" in url:
            return httpx.Response(
                200,
                json={
                    "itineraries": [
                        {
                            "startTime": "2026-12-12T08:25:00Z",
                            "endTime": "2026-12-12T11:44:00Z",
                            "duration": 11940,
                            "transfers": 0,
                            "legs": [
                                {
                                    "mode": "HIGHSPEED_RAIL",
                                    "routeShortName": "EST 9315",
                                    "from": {"name": "Paris Gare du Nord"},
                                    "to": {"name": "Amsterdam Centraal"},
                                    "startTime": "2026-12-12T08:25:00Z",
                                    "endTime": "2026-12-12T11:44:00Z",
                                    "duration": 11940,
                                }
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    _mock_http_client(monkeypatch, handler)

    async with Client(mcp) as client:
        res = await client.call_tool(
            "get_transit_routes",
            {
                "origin": "Paris Gare du Nord",
                "destination": "Amsterdam Centraal",
                "departure_iso": "2026-12-12T08:00:00Z",
            },
        )

    payload = _extract_json(res)
    assert payload["origin"]["name"] == "Paris Gare du Nord"
    assert payload["destination"]["name"] == "Amsterdam Centraal"
    assert len(payload["itineraries"]) == 1
    itin = payload["itineraries"][0]
    assert itin["transfers"] == 0
    assert itin["duration_minutes"] == 199.0
    assert itin["legs"][0]["route"] == "EST 9315"


@pytest.mark.asyncio
async def test_estimate_trip_budget_is_deterministic() -> None:
    async with Client(mcp) as client:
        res = await client.call_tool(
            "estimate_trip_budget",
            {"nights": 2, "transit_cost_eur": 120.0, "city_tier": "mid"},
        )

    payload = _extract_json(res)
    # 2 nights * 135 = 270 lodging
    # 3 days * 60 = 180 food
    # 3 days * 35 = 105 activities
    # 120 transit => subtotal = 675.0, 10% contingency = 67.5, total = 742.5
    assert payload["days"] == 3
    assert payload["breakdown"]["lodging_eur"] == 270.0
    assert payload["breakdown"]["food_eur"] == 180.0
    assert payload["breakdown"]["local_activities_eur"] == 105.0
    assert payload["breakdown"]["subtotal_eur"] == 675.0
    assert payload["breakdown"]["contingency_10pct_eur"] == 67.5
    assert payload["total_eur"] == 742.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "error_fragment"),
    [
        ({"nights": 0, "transit_cost_eur": 50.0, "city_tier": "mid"}, "nights"),
        ({"nights": 2, "transit_cost_eur": -10.0, "city_tier": "mid"}, "negative"),
        ({"nights": 2, "transit_cost_eur": 50.0, "city_tier": "luxury"}, "Unsupported city_tier"),
    ],
)
async def test_estimate_trip_budget_validates_inputs(
    kwargs: dict[str, Any],
    error_fragment: str,
) -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match=error_fragment):
            await client.call_tool("estimate_trip_budget", kwargs)
