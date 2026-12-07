"""FastMCP tool server for EuroTransit Agent.

Exposes three async tools over the Model Context Protocol (MCP):
1. `get_weather_forecast`: Live daily weather via Open-Meteo (free, no API key).
2. `get_transit_routes`: European public-transit routing via Transitous / MOTIS.
3. `estimate_trip_budget`: Deterministic Python budget calculator in EUR.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from typing import Any

import httpx
from fastmcp import FastMCP

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TRANSITOUS_GEOCODE_URL = "https://api.transitous.org/api/v1/geocode"
TRANSITOUS_PLAN_URL = "https://api.transitous.org/api/v1/plan"

USER_AGENT = "EuroTransitAgent/0.1.0 (https://github.com/euro-transit-agent)"
DEFAULT_HTTP_TIMEOUT = 15.0

# WMO Weather Interpretation Codes (https://open-meteo.com/en/docs)
WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

# Deterministic daily rates (EUR) by European city cost tier
CITY_TIER_RATES_EUR: dict[str, dict[str, float]] = {
    "budget": {
        "lodging_per_night": 65.0,
        "food_per_day": 35.0,
        "local_activities_per_day": 20.0,
    },
    "mid": {
        "lodging_per_night": 135.0,
        "food_per_day": 60.0,
        "local_activities_per_day": 35.0,
    },
    "premium": {
        "lodging_per_night": 260.0,
        "food_per_day": 110.0,
        "local_activities_per_day": 65.0,
    },
}

mcp = FastMCP(
    name="euro-transit-tools",
    instructions=(
        "Tools for planning European weekend trips: live weather forecasts, "
        "public-transit routing via Transitous/MOTIS, and deterministic EUR budgets."
    ),
)


def _create_http_client() -> httpx.AsyncClient:
    """Create a configured async HTTP client (easily monkeypatched in unit tests)."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(DEFAULT_HTTP_TIMEOUT),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def _parse_iso_dates(dates: list[str]) -> list[str]:
    """Validate and sort YYYY-MM-DD date strings."""
    if not dates:
        raise ValueError("dates must contain at least one YYYY-MM-DD date string.")
    normalized: list[str] = []
    for raw in dates:
        try:
            parsed = date.fromisoformat(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid date '{raw}'. Expected ISO format YYYY-MM-DD."
            ) from exc
        normalized.append(parsed.isoformat())
    return sorted(set(normalized))


async def _geocode_transitous_place(
    client: httpx.AsyncClient,
    query: str,
) -> dict[str, Any]:
    """Resolve a city or station name to coordinates via Transitous geocoding."""
    response = await client.get(
        TRANSITOUS_GEOCODE_URL,
        params={"text": query.strip()},
    )
    response.raise_for_status()
    matches = response.json()
    if not isinstance(matches, list) or not matches:
        raise ValueError(f"Could not find transit location matching '{query}'.")

    top = matches[0]
    return {
        "name": top.get("name", query),
        "lat": float(top["lat"]),
        "lon": float(top["lon"]),
        "type": top.get("type", "UNKNOWN"),
    }


@mcp.tool
async def get_weather_forecast(city: str, dates: list[str]) -> dict[str, Any]:
    """Fetch a daily weather forecast for a European city on specific dates via Open-Meteo.

    Args:
        city: City name (e.g., "Amsterdam", "Vienna").
        dates: List of target dates in YYYY-MM-DD format (e.g., ["2026-12-12", "2026-12-13"]).
    """
    city_clean = city.strip()
    if not city_clean:
        raise ValueError("city must be a non-empty string.")
    target_dates = _parse_iso_dates(dates)

    async with _create_http_client() as client:
        geo_resp = await client.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": city_clean, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            raise ValueError(f"City '{city_clean}' not found in Open-Meteo geocoder.")

        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]

        forecast_resp = await client.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "timezone": "auto",
                "start_date": target_dates[0],
                "end_date": target_dates[-1],
            },
        )
        forecast_resp.raise_for_status()
        forecast_data = forecast_resp.json()

    daily = forecast_data.get("daily", {})
    returned_times = daily.get("time", [])
    weather_codes = daily.get("weather_code", [])
    temp_max = daily.get("temperature_2m_max", [])
    temp_min = daily.get("temperature_2m_min", [])
    precip_prob = daily.get("precipitation_probability_max", [])

    target_set = set(target_dates)
    days: list[dict[str, Any]] = []
    for idx, day_str in enumerate(returned_times):
        if day_str not in target_set:
            continue
        code = int(weather_codes[idx]) if idx < len(weather_codes) else -1
        days.append(
            {
                "date": day_str,
                "condition": WMO_WEATHER_CODES.get(code, f"WMO code {code}"),
                "weather_code": code,
                "temp_min_c": temp_min[idx] if idx < len(temp_min) else None,
                "temp_max_c": temp_max[idx] if idx < len(temp_max) else None,
                "precipitation_probability_pct": (
                    precip_prob[idx] if idx < len(precip_prob) else None
                ),
            }
        )

    return {
        "city": place.get("name", city_clean),
        "country": place.get("country", ""),
        "latitude": lat,
        "longitude": lon,
        "timezone": forecast_data.get("timezone", "UTC"),
        "daily_forecast": days,
    }


@mcp.tool
async def get_transit_routes(
    origin: str,
    destination: str,
    departure_iso: str,
) -> dict[str, Any]:
    """Find European public-transit routes between two places using Transitous / MOTIS.

    Args:
        origin: Departure city or station name (e.g., "Paris Gare du Nord").
        destination: Arrival city or station name (e.g., "Amsterdam Centraal").
        departure_iso: Desired departure time in ISO-8601 format (e.g., "2026-12-12T08:00:00Z").
    """
    if not origin.strip() or not destination.strip():
        raise ValueError("origin and destination must be non-empty strings.")

    try:
        parsed_dt = datetime.fromisoformat(departure_iso.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"Invalid departure_iso '{departure_iso}'. Expected ISO-8601 datetime."
        ) from exc

    async with _create_http_client() as client:
        orig_place, dest_place = await asyncio.gather(
            _geocode_transitous_place(client, origin),
            _geocode_transitous_place(client, destination),
        )

        plan_resp = await client.get(
            TRANSITOUS_PLAN_URL,
            params={
                "fromPlace": f"{orig_place['lat']},{orig_place['lon']}",
                "toPlace": f"{dest_place['lat']},{dest_place['lon']}",
                "time": parsed_dt.isoformat(),
                "numItineraries": 3,
            },
        )
        plan_resp.raise_for_status()
        plan_data = plan_resp.json()

    itineraries_out: list[dict[str, Any]] = []
    for itin in plan_data.get("itineraries", [])[:3]:
        legs_out: list[dict[str, Any]] = []
        for leg in itin.get("legs", []):
            legs_out.append(
                {
                    "mode": leg.get("mode", "UNKNOWN"),
                    "route": leg.get("routeShortName") or leg.get("routeLongName") or "",
                    "from": leg.get("from", {}).get("name", ""),
                    "to": leg.get("to", {}).get("name", ""),
                    "departure": leg.get("startTime", ""),
                    "arrival": leg.get("endTime", ""),
                    "duration_minutes": round(float(leg.get("duration", 0)) / 60.0, 1),
                }
            )

        itineraries_out.append(
            {
                "departure": itin.get("startTime", ""),
                "arrival": itin.get("endTime", ""),
                "duration_minutes": round(float(itin.get("duration", 0)) / 60.0, 1),
                "transfers": int(itin.get("transfers", max(len(legs_out) - 1, 0))),
                "legs": legs_out,
            }
        )

    return {
        "origin": orig_place,
        "destination": dest_place,
        "requested_departure": parsed_dt.isoformat(),
        "itineraries": itineraries_out,
        "attribution": "Routing data provided by Transitous (https://transitous.org/sources/)",
    }


@mcp.tool
async def estimate_trip_budget(
    nights: int,
    transit_cost_eur: float,
    city_tier: str,
) -> dict[str, Any]:
    """Calculate a deterministic European weekend trip budget in EUR.

    Args:
        nights: Number of overnight stays (must be >= 1).
        transit_cost_eur: Total round-trip transit cost in EUR (must be >= 0).
        city_tier: Cost tier of destination city: "budget", "mid", or "premium".
    """
    if nights < 1:
        raise ValueError("nights must be at least 1.")
    if transit_cost_eur < 0:
        raise ValueError("transit_cost_eur cannot be negative.")

    tier = city_tier.strip().lower()
    if tier not in CITY_TIER_RATES_EUR:
        valid = ", ".join(sorted(CITY_TIER_RATES_EUR))
        raise ValueError(f"Unsupported city_tier '{city_tier}'. Choose from: {valid}.")

    rates = CITY_TIER_RATES_EUR[tier]
    days = nights + 1

    lodging_eur = round(nights * rates["lodging_per_night"], 2)
    food_eur = round(days * rates["food_per_day"], 2)
    local_activities_eur = round(days * rates["local_activities_per_day"], 2)
    transit_eur = round(float(transit_cost_eur), 2)

    subtotal_eur = round(
        lodging_eur + food_eur + local_activities_eur + transit_eur,
        2,
    )
    contingency_eur = round(subtotal_eur * 0.10, 2)
    total_eur = round(subtotal_eur + contingency_eur, 2)

    return {
        "currency": "EUR",
        "city_tier": tier,
        "nights": nights,
        "days": days,
        "breakdown": {
            "transit_eur": transit_eur,
            "lodging_eur": lodging_eur,
            "food_eur": food_eur,
            "local_activities_eur": local_activities_eur,
            "subtotal_eur": subtotal_eur,
            "contingency_10pct_eur": contingency_eur,
        },
        "total_eur": total_eur,
    }


if __name__ == "__main__":
    mcp.run()
