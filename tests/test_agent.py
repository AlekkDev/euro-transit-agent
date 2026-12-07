"""Offline unit tests for the LangGraph agent (`src/agent.py`).

Tests the full StateGraph + MemorySaver checkpointer + FastMCP tool integration
using a deterministic fake LLM and `httpx.MockTransport` (zero live API calls).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src import tools_server
from src.agent import TripConstraints, build_agent_graph


class _FakeStructuredLLM:
    """Stub returned by `_FakeLLM.with_structured_output(...)`."""

    def __init__(self, constraints: TripConstraints) -> None:
        self._constraints = constraints

    async def ainvoke(self, messages: Any) -> TripConstraints:
        return self._constraints


class _FakeLLM:
    """Deterministic fake LLM supporting both structured output and text generation."""

    def __init__(
        self,
        constraints: TripConstraints,
        itinerary_reply: str = "Day 1: Take EST 9321 to your destination. Total: verified EUR.",
    ) -> None:
        self._constraints = constraints
        self._itinerary_reply = itinerary_reply
        self.itinerary_calls = 0

    def with_structured_output(self, schema: Any) -> _FakeStructuredLLM:
        assert schema is TripConstraints
        return _FakeStructuredLLM(self._constraints)

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.itinerary_calls += 1
        return AIMessage(content=self._itinerary_reply)


def _install_mock_apis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rain_by_city: dict[str, int],
) -> None:
    """Mock Open-Meteo and Transitous HTTP responses for deterministic testing."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)

        if "geocoding-api.open-meteo.com" in url:
            city = request.url.params.get("name", "Amsterdam")
            lat_map = {"Amsterdam": 52.37, "Brussels": 50.85, "Lyon": 45.76}
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": city,
                            "country": "Europe",
                            "latitude": lat_map.get(city, 50.0),
                            "longitude": 4.5,
                        }
                    ]
                },
            )

        if "api.open-meteo.com" in url:
            lat = float(request.url.params.get("latitude", "52.37"))
            if abs(lat - 52.37) < 0.1:
                rain = rain_by_city.get("Amsterdam", 20)
            elif abs(lat - 50.85) < 0.1:
                rain = rain_by_city.get("Brussels", 20)
            else:
                rain = rain_by_city.get("Lyon", 20)

            return httpx.Response(
                200,
                json={
                    "timezone": "Europe/Paris",
                    "daily": {
                        "time": ["2026-12-12", "2026-12-13", "2026-12-14"],
                        "weather_code": [2, 2, 1],
                        "temperature_2m_min": [4.0, 5.0, 4.5],
                        "temperature_2m_max": [10.0, 11.0, 9.5],
                        "precipitation_probability_max": [rain, rain, rain],
                    },
                },
            )

        if "/api/v1/geocode" in url:
            text = request.url.params.get("text", "Paris")
            return httpx.Response(
                200,
                json=[{"name": text, "lat": 48.88, "lon": 2.35, "type": "STOP"}],
            )

        if "/api/v1/plan" in url:
            return httpx.Response(
                200,
                json={
                    "itineraries": [
                        {
                            "startTime": "2026-12-12T08:21:00Z",
                            "endTime": "2026-12-12T10:21:00Z",
                            "duration": 7200,
                            "transfers": 0,
                            "legs": [
                                {
                                    "mode": "HIGHSPEED_RAIL",
                                    "routeShortName": "EST 9321",
                                    "from": {"name": "Paris Gare du Nord"},
                                    "to": {"name": "Destination Station"},
                                    "startTime": "2026-12-12T08:21:00Z",
                                    "endTime": "2026-12-12T10:21:00Z",
                                    "duration": 7200,
                                }
                            ],
                        }
                    ]
                },
            )

        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        tools_server,
        "_create_http_client",
        lambda: httpx.AsyncClient(transport=transport),
    )


@pytest.mark.asyncio
async def test_agent_happy_path_pauses_at_interrupt_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_mock_apis(monkeypatch, rain_by_city={"Amsterdam": 20})

    constraints = TripConstraints(
        origin="Paris Gare du Nord",
        candidate_cities=["Amsterdam"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=900.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    fake_llm = _FakeLLM(constraints)
    graph = build_agent_graph(checkpointer=MemorySaver(), llm=fake_llm)
    config = {"configurable": {"thread_id": "thread-happy"}}

    # First invoke runs until `interrupt()` inside `human_approval`.
    paused_state = await graph.ainvoke(
        {"user_request": "2-night weekend from Paris to Amsterdam under €900"},
        config=config,
    )
    assert "__interrupt__" in paused_state
    interrupt_payload = paused_state["__interrupt__"][0].value
    assert interrupt_payload["selected_city"] == "Amsterdam"
    assert fake_llm.itinerary_calls == 0

    # Resume with approval -> generates final itinerary.
    final_state = await graph.ainvoke(
        Command(resume={"approved": True, "notes": "Include a museum!"}),
        config=config,
    )
    assert final_state["status"] == "completed"
    assert final_state["human_decision"]["approved"] is True
    assert "EST 9321" in final_state["final_itinerary"]
    assert fake_llm.itinerary_calls == 1


@pytest.mark.asyncio
async def test_agent_loops_back_to_backup_city_when_primary_fails_weather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Amsterdam is too rainy (90% > 50%); Brussels is dry (15% <= 50%).
    _install_mock_apis(monkeypatch, rain_by_city={"Amsterdam": 90, "Brussels": 15})

    constraints = TripConstraints(
        origin="Paris Gare du Nord",
        candidate_cities=["Amsterdam"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=900.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    fake_llm = _FakeLLM(constraints)
    graph = build_agent_graph(checkpointer=MemorySaver(), llm=fake_llm)
    config = {"configurable": {"thread_id": "thread-retry"}}

    paused_state = await graph.ainvoke(
        {"user_request": "Dry weekend trip from Paris, try Amsterdam first"},
        config=config,
    )

    assert "__interrupt__" in paused_state
    assert paused_state["tried_cities"] == ["Amsterdam", "Brussels"]
    assert paused_state["attempt"] == 2
    assert paused_state["selected_option"]["city"] == "Brussels"
    assert paused_state["evaluation_status"] == "approved_candidate"


@pytest.mark.asyncio
async def test_agent_handles_human_rejection_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_mock_apis(monkeypatch, rain_by_city={"Amsterdam": 10})

    constraints = TripConstraints(
        origin="Paris Gare du Nord",
        candidate_cities=["Amsterdam"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=900.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    fake_llm = _FakeLLM(constraints)
    graph = build_agent_graph(checkpointer=MemorySaver(), llm=fake_llm)
    config = {"configurable": {"thread_id": "thread-reject"}}

    await graph.ainvoke(
        {"user_request": "Weekend in Amsterdam"},
        config=config,
    )
    rejected_state = await graph.ainvoke(
        Command(resume={"approved": False, "notes": "Changed my mind"}),
        config=config,
    )

    assert rejected_state["status"] == "rejected"
    assert "Changed my mind" in rejected_state["final_itinerary"]
    assert fake_llm.itinerary_calls == 0
