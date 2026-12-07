"""Behavioral evaluation suite (5 pytest evals) for EuroTransit Agent.

Verifies:
1. Budget guardrails reject over-budget primary cities and switch to cheaper backups.
2. Tight-budget fallback never silently passes and surfaces explicit warnings.
3. Zero hallucinated transit times / train codes in generated itineraries.
4. End-to-end FastAPI /plan -> /approve roundtrip preserves verified numbers.
5. FastAPI rejection halts itinerary generation and preserves checkpoint state.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src import tools_server
from src.agent import TripConstraints, build_agent_graph
from src.api import create_app

TIME_HHMM_RE = re.compile(r"(?<!\d)(?:[01]\d|2[0-3]):[0-5]\d(?!\d)")


def _extract_verified_times(selected_option: dict[str, Any]) -> set[str]:
    """Collect every verified HH:MM timestamp returned by Transitous/MOTIS."""
    verified: set[str] = set()
    for itin in (selected_option.get("transit") or {}).get("itineraries") or []:
        for key in ("departure", "arrival"):
            verified.update(TIME_HHMM_RE.findall(str(itin.get(key, ""))))
        for leg in itin.get("legs") or []:
            for key in ("departure", "arrival"):
                verified.update(TIME_HHMM_RE.findall(str(leg.get(key, ""))))
    return verified


def _find_hallucinated_times(
    itinerary_text: str,
    selected_option: dict[str, Any],
) -> set[str]:
    """Return any HH:MM timestamps in the itinerary that are absent from tool data."""
    mentioned = set(TIME_HHMM_RE.findall(itinerary_text))
    verified = _extract_verified_times(selected_option)
    return mentioned - verified


class _EvalStructuredLLM:
    def __init__(self, constraints: TripConstraints) -> None:
        self._constraints = constraints

    async def ainvoke(self, messages: Any) -> TripConstraints:
        return self._constraints


class _EvalLLM:
    """Fake LLM that returns deterministic constraints and a grounded itinerary."""

    def __init__(
        self,
        constraints: TripConstraints,
        itinerary_text: str,
    ) -> None:
        self._constraints = constraints
        self._itinerary_text = itinerary_text
        self.generation_calls = 0

    def with_structured_output(self, schema: Any) -> _EvalStructuredLLM:
        return _EvalStructuredLLM(self._constraints)

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.generation_calls += 1
        return AIMessage(content=self._itinerary_text)


def _mock_european_apis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    duration_by_city_sec: dict[str, int] | None = None,
) -> None:
    """Install deterministic Open-Meteo & Transitous mocks."""
    durations = duration_by_city_sec or {"Zurich": 24000, "Lyon": 7200, "Brussels": 4800}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)

        if "geocoding-api.open-meteo.com" in url:
            city = request.url.params.get("name", "Lyon")
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": city,
                            "country": "Europe",
                            "latitude": 45.76,
                            "longitude": 4.83,
                        }
                    ]
                },
            )

        if "api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "timezone": "Europe/Paris",
                    "daily": {
                        "time": ["2026-12-12", "2026-12-13", "2026-12-14"],
                        "weather_code": [1, 2, 1],
                        "temperature_2m_min": [5.0, 6.0, 5.5],
                        "temperature_2m_max": [11.0, 12.0, 10.5],
                        "precipitation_probability_max": [10, 15, 10],
                    },
                },
            )

        if "/api/v1/geocode" in url:
            text = request.url.params.get("text", "Paris")
            lat_map = {"Zurich": 47.37, "Lyon": 45.76, "Brussels": 50.85}
            return httpx.Response(
                200,
                json=[
                    {
                        "name": text,
                        "lat": lat_map.get(text, 48.88),
                        "lon": 2.35,
                        "type": "STOP",
                    }
                ],
            )

        if "/api/v1/plan" in url:
            to_place = request.url.params.get("toPlace", "")
            if to_place.startswith("47.37"):
                city = "Zurich"
            elif to_place.startswith("50.85"):
                city = "Brussels"
            else:
                city = "Lyon"
            dur = durations.get(city, 7200)
            return httpx.Response(
                200,
                json={
                    "itineraries": [
                        {
                            "startTime": "2026-12-12T08:21:00Z",
                            "endTime": "2026-12-12T10:21:00Z",
                            "duration": dur,
                            "transfers": 0,
                            "legs": [
                                {
                                    "mode": "HIGHSPEED_RAIL",
                                    "routeShortName": "TGV 6607",
                                    "from": {"name": "Paris Gare de Lyon"},
                                    "to": {"name": f"{city} Central"},
                                    "startTime": "2026-12-12T08:21:00Z",
                                    "endTime": "2026-12-12T10:21:00Z",
                                    "duration": dur,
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
async def test_eval_budget_guardrail_rejects_over_budget_primary_and_picks_cheaper_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval 1: Primary city exceeds budget -> critic loops back to cheaper backup."""
    # Zurich takes 400 min (high fare -> over €520), Lyon takes 90 min (under €520).
    _mock_european_apis(
        monkeypatch,
        duration_by_city_sec={"Zurich": 24000, "Lyon": 5400},
    )

    constraints = TripConstraints(
        origin="Paris Gare de Lyon",
        candidate_cities=["Zurich"],
        backup_cities=["Lyon"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=520.0,
        max_rain_probability_pct=50,
        preferred_tier="budget",
    )
    graph = build_agent_graph(
        checkpointer=MemorySaver(),
        llm=_EvalLLM(constraints, "Take TGV 6607 at 08:21 arriving 10:21."),
    )

    paused = await graph.ainvoke(
        {"user_request": "Budget trip from Paris under 520 EUR"},
        config={"configurable": {"thread_id": "eval-budget-1"}},
    )

    assert paused["tried_cities"] == ["Zurich", "Lyon"]
    assert paused["selected_option"]["city"] == "Lyon"
    assert paused["selected_option"]["budget"]["total_eur"] <= 520.0
    assert paused["evaluation_status"] == "approved_candidate"


@pytest.mark.asyncio
async def test_eval_budget_guardrail_flags_warning_when_all_options_exceed_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval 2: Impossible budget never silently passes; interrupt payload warns user."""
    _mock_european_apis(monkeypatch)

    constraints = TripConstraints(
        origin="Paris Gare de Lyon",
        candidate_cities=["Zurich"],
        backup_cities=["Lyon"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=150.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    graph = build_agent_graph(
        checkpointer=MemorySaver(),
        llm=_EvalLLM(constraints, "Fallback itinerary"),
    )

    paused = await graph.ainvoke(
        {"user_request": "2-night trip from Paris under 150 EUR"},
        config={"configurable": {"thread_id": "eval-budget-2"}},
    )

    assert paused["evaluation_status"] == "fallback_only"
    interrupt_payload = paused["__interrupt__"][0].value
    assert any("Over budget" in w for w in interrupt_payload["warnings"])


@pytest.mark.asyncio
async def test_eval_zero_hallucinated_transit_times_in_final_itinerary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval 3: Final itinerary timestamps must match verified MOTIS tool output."""
    _mock_european_apis(monkeypatch)

    constraints = TripConstraints(
        origin="Paris Gare de Lyon",
        candidate_cities=["Lyon"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=800.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    grounded_reply = (
        "Day 1: Board TGV 6607 departing Paris Gare de Lyon at 08:21, "
        "arriving Lyon Central at 10:21."
    )
    graph = build_agent_graph(
        checkpointer=MemorySaver(),
        llm=_EvalLLM(constraints, grounded_reply),
    )
    cfg = {"configurable": {"thread_id": "eval-hallucination-3"}}

    await graph.ainvoke({"user_request": "Weekend in Lyon"}, config=cfg)
    final_state = await graph.ainvoke(
        Command(resume={"approved": True, "notes": ""}),
        config=cfg,
    )

    selected = final_state["selected_option"]
    hallucinated = _find_hallucinated_times(final_state["final_itinerary"], selected)
    assert hallucinated == set()
    assert "TGV 6607" in final_state["final_itinerary"]

    # Sanity-check that our detector actually catches an invented timestamp.
    fake_hallucination = _find_hallucinated_times(
        "Board TGV 6607 at 08:21 and catch a mythical 14:37 train.",
        selected,
    )
    assert fake_hallucination == {"14:37"}


@pytest.mark.asyncio
async def test_eval_api_plan_and_approve_roundtrip_preserves_verified_budget_and_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval 4: FastAPI /plan -> /approve preserves trace, budget, and grounded times."""
    _mock_european_apis(monkeypatch)

    constraints = TripConstraints(
        origin="Paris Gare de Lyon",
        candidate_cities=["Lyon"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=850.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    fake_llm = _EvalLLM(
        constraints,
        "Confirmed: TGV 6607 departs 08:21 and arrives 10:21 in Lyon.",
    )
    graph = build_agent_graph(checkpointer=MemorySaver(), llm=fake_llm)
    app = create_app(agent_graph=graph)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        plan_resp = await client.post(
            "/api/trips/plan",
            json={"user_request": "2-night weekend in Lyon from Paris under 850 EUR"},
        )
        assert plan_resp.status_code == 200
        plan_data = plan_resp.json()
        assert plan_data["status"] == "awaiting_approval"
        assert [step["node"] for step in plan_data["trace"]] == [
            "parse_request",
            "gather_data",
            "evaluate_options",
        ]
        assert plan_data["interrupt_payload"]["estimated_total_eur"] <= 850.0

        thread_id = plan_data["thread_id"]
        approve_resp = await client.post(
            f"/api/trips/{thread_id}/approve",
            json={"approved": True, "notes": "Window seat"},
        )
        assert approve_resp.status_code == 200
        approved_data = approve_resp.json()
        assert approved_data["status"] == "completed"
        assert (
            _find_hallucinated_times(
                approved_data["final_itinerary"],
                approved_data["selected_option"],
            )
            == set()
        )


@pytest.mark.asyncio
async def test_eval_api_reject_prevents_itinerary_generation_and_preserves_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval 5: Rejecting via FastAPI skips LLM generation and saves rejected state."""
    _mock_european_apis(monkeypatch)

    constraints = TripConstraints(
        origin="Paris Gare de Lyon",
        candidate_cities=["Lyon"],
        backup_cities=["Brussels"],
        departure_date="2026-12-12",
        nights=2,
        max_budget_eur=850.0,
        max_rain_probability_pct=50,
        preferred_tier="mid",
    )
    fake_llm = _EvalLLM(constraints, "Should never be generated")
    graph = build_agent_graph(checkpointer=MemorySaver(), llm=fake_llm)
    app = create_app(agent_graph=graph)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        plan_resp = await client.post(
            "/api/trips/plan",
            json={"user_request": "Weekend in Lyon from Paris"},
        )
        thread_id = plan_resp.json()["thread_id"]

        reject_resp = await client.post(
            f"/api/trips/{thread_id}/approve",
            json={"approved": False, "notes": "Prefer warmer weather"},
        )
        assert reject_resp.status_code == 200
        reject_data = reject_resp.json()
        assert reject_data["status"] == "rejected"
        assert "Prefer warmer weather" in reject_data["final_itinerary"]
        assert fake_llm.generation_calls == 0

        state_resp = await client.get(f"/api/trips/{thread_id}")
        assert state_resp.status_code == 200
        assert state_resp.json()["status"] == "rejected"
