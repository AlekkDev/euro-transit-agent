"""LangGraph stateful workflow for EuroTransit Agent.

Graph topology:
    START -> parse_request -> gather_data -> evaluate_options
                  ^                               |   |
                  |________ (retry backup) _______|   |
                                                      v (proceed)
                                               human_approval (interrupt) -> END
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Literal, TypedDict

from fastmcp import Client, FastMCP
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.config import get_llm
from src.tools_server import mcp as default_mcp_server


class TripConstraints(BaseModel):
    """Structured travel constraints extracted from a free-form user request."""

    origin: str = Field(
        description="Origin city or main train station (e.g., 'Paris Gare du Nord')."
    )
    candidate_cities: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 primary European destination cities to evaluate first.",
    )
    backup_cities: list[str] = Field(
        default_factory=lambda: ["Brussels", "Lyon"],
        max_length=3,
        description="1 to 3 backup European cities to try if primary candidates fail.",
    )
    departure_date: str = Field(
        description="Trip start date in ISO format YYYY-MM-DD.",
    )
    nights: int = Field(default=2, ge=1, le=7, description="Number of overnight stays.")
    max_budget_eur: float = Field(
        default=650.0,
        gt=0.0,
        description="Maximum total weekend budget in EUR.",
    )
    max_rain_probability_pct: int = Field(
        default=65,
        ge=0,
        le=100,
        description="Maximum acceptable average precipitation probability (%).",
    )
    preferred_tier: Literal["budget", "mid", "premium"] = Field(
        default="mid",
        description="Preferred accommodation/dining cost tier.",
    )
    interests: list[str] = Field(
        default_factory=list,
        description="Optional traveler interests (e.g., museums, food, architecture).",
    )


class AgentState(TypedDict, total=False):
    """Shared graph state persisted across nodes and interrupt() checkpoints."""

    user_request: str
    constraints: dict[str, Any]
    active_cities: list[str]
    remaining_backup_cities: list[str]
    tried_cities: list[str]
    attempt: int
    max_retries: int
    options: list[dict[str, Any]]
    evaluated_options: list[dict[str, Any]]
    selected_option: dict[str, Any] | None
    evaluation_status: Literal["approved_candidate", "retry", "fallback_only"]
    warnings: list[str]
    human_decision: dict[str, Any] | None
    final_itinerary: str | None
    status: Literal["running", "completed", "rejected"]


def _extract_mcp_json(call_result: Any) -> dict[str, Any]:
    """Extract a Python dict from a FastMCP CallToolResult."""
    data = getattr(call_result, "data", None)
    if isinstance(data, dict):
        return data
    content = getattr(call_result, "content", [])
    if content and hasattr(content[0], "text"):
        return json.loads(content[0].text)
    raise ValueError(f"Unexpected MCP tool response format: {call_result!r}")


def _trip_dates(departure_date: str, nights: int) -> list[str]:
    """Generate the list of YYYY-MM-DD dates spanning the trip."""
    start = date.fromisoformat(departure_date)
    return [(start + timedelta(days=offset)).isoformat() for offset in range(nights + 1)]


def _estimate_transit_fare_eur(transit_data: dict[str, Any]) -> float:
    """Deterministic round-trip rail fare heuristic when MOTIS omits ticket prices."""
    itineraries = transit_data.get("itineraries") or []
    if not itineraries:
        return 140.0
    duration_min = float(itineraries[0].get("duration_minutes") or 180.0)
    one_way = max(25.0, min(140.0, 20.0 + duration_min * 0.28))
    return round(one_way * 2.0, 2)


def _evaluate_single_option(
    option: dict[str, Any],
    constraints: TripConstraints,
) -> dict[str, Any]:
    """Deterministically score one candidate city against budget & weather rules."""
    reasons: list[str] = []
    if option.get("error"):
        return {
            **option,
            "passed": False,
            "failure_reasons": [f"Data lookup failed: {option['error']}"],
            "score": float("inf"),
        }

    budget = option.get("budget") or {}
    total_eur = float(budget.get("total_eur", float("inf")))
    if total_eur > constraints.max_budget_eur:
        reasons.append(
            f"Over budget: €{total_eur:.2f} exceeds max €{constraints.max_budget_eur:.2f}"
        )

    forecast_days = (option.get("weather") or {}).get("daily_forecast") or []
    rain_probs = [
        float(day["precipitation_probability_pct"])
        for day in forecast_days
        if day.get("precipitation_probability_pct") is not None
    ]
    avg_rain = round(sum(rain_probs) / len(rain_probs), 1) if rain_probs else 0.0
    if avg_rain > constraints.max_rain_probability_pct:
        reasons.append(
            f"Too rainy: {avg_rain:.1f}% avg rain exceeds max "
            f"{constraints.max_rain_probability_pct}%"
        )

    itineraries = (option.get("transit") or {}).get("itineraries") or []
    if not itineraries:
        reasons.append("No public-transit itineraries found for the requested departure.")
        transfers = 99
    else:
        transfers = int(itineraries[0].get("transfers", 0))

    passed = len(reasons) == 0
    # Lower score is better: prioritize budget efficiency, dry weather, fewer transfers.
    score = round(total_eur + (avg_rain * 3.0) + (transfers * 25.0), 2)

    return {
        **option,
        "avg_rain_probability_pct": avg_rain,
        "passed": passed,
        "failure_reasons": reasons,
        "score": score,
    }


def _format_fallback_itinerary(
    selected: dict[str, Any],
    constraints: TripConstraints,
    notes: str,
) -> str:
    """Deterministic itinerary formatter if LLM text generation returns empty."""
    city = selected["city"]
    budget = selected.get("budget") or {}
    total = budget.get("total_eur", 0.0)
    itineraries = (selected.get("transit") or {}).get("itineraries") or []
    first_route = itineraries[0] if itineraries else {}
    note_line = f"\nTraveler notes: {notes}" if notes else ""
    return (
        f"Weekend Trip Plan: {constraints.origin} -> {city}\n"
        f"Dates: {constraints.departure_date} ({constraints.nights} nights)\n"
        f"Estimated Total Budget: €{total:.2f}\n"
        f"Suggested Departure: {first_route.get('departure', 'TBD')} "
        f"(Duration: {first_route.get('duration_minutes', 'TBD')} min, "
        f"Transfers: {first_route.get('transfers', 'TBD')})"
        f"{note_line}"
    )


def route_after_evaluation(
    state: AgentState,
) -> Literal["gather_data", "human_approval"]:
    """Conditional edge router after `evaluate_options`."""
    if state.get("evaluation_status") == "retry":
        return "gather_data"
    return "human_approval"


def build_agent_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    llm: Any | None = None,
    mcp_server: FastMCP | None = None,
) -> Any:
    """Compile the EuroTransit LangGraph StateGraph with checkpointing enabled.

    Args:
        checkpointer: LangGraph checkpointer (defaults to `MemorySaver()`).
        llm: Optional pre-built LangChain chat model (defaults to `get_llm()`).
        mcp_server: Optional FastMCP server instance (defaults to `src.tools_server.mcp`).
    """
    server = mcp_server or default_mcp_server
    saver = checkpointer or MemorySaver()

    def _resolve_llm() -> Any:
        return llm if llm is not None else get_llm()

    async def parse_request(state: AgentState) -> dict[str, Any]:
        """Node 1: Extract structured Pydantic TripConstraints from user text."""
        model = _resolve_llm()
        structured_llm = model.with_structured_output(TripConstraints)
        today_iso = date.today().isoformat()
        system_prompt = (
            "You are a European weekend transit trip planner. "
            f"Today's date is {today_iso}. Extract structured travel constraints "
            "from the user's request, choosing 1-3 primary European candidate cities "
            "and 1-3 distinct backup European cities reachable by train."
        )
        extracted = await structured_llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=state["user_request"]),
            ]
        )
        constraints = (
            extracted
            if isinstance(extracted, TripConstraints)
            else TripConstraints.model_validate(extracted)
        )

        # Avoid retrying a backup city that is already in primary candidates.
        primary_lower = {c.lower() for c in constraints.candidate_cities}
        backups = [
            city
            for city in constraints.backup_cities
            if city.lower() not in primary_lower
        ]

        return {
            "constraints": constraints.model_dump(),
            "active_cities": list(constraints.candidate_cities),
            "remaining_backup_cities": backups,
            "tried_cities": [],
            "attempt": 0,
            "max_retries": 2,
            "options": [],
            "evaluated_options": [],
            "selected_option": None,
            "warnings": [],
            "status": "running",
        }

    async def gather_data(state: AgentState) -> dict[str, Any]:
        """Node 2: Invoke FastMCP tools for each active candidate city."""
        constraints = TripConstraints.model_validate(state["constraints"])
        dates = _trip_dates(constraints.departure_date, constraints.nights)
        departure_iso = f"{constraints.departure_date}T08:00:00Z"

        existing_options = list(state.get("options") or [])
        tried = list(state.get("tried_cities") or [])
        new_options: list[dict[str, Any]] = []

        async with Client(server) as client:
            for city in state.get("active_cities") or []:
                tried.append(city)
                try:
                    weather_res = await client.call_tool(
                        "get_weather_forecast",
                        {"city": city, "dates": dates},
                    )
                    weather_data = _extract_mcp_json(weather_res)

                    transit_res = await client.call_tool(
                        "get_transit_routes",
                        {
                            "origin": constraints.origin,
                            "destination": city,
                            "departure_iso": departure_iso,
                        },
                    )
                    transit_data = _extract_mcp_json(transit_res)

                    fare_eur = _estimate_transit_fare_eur(transit_data)
                    budget_res = await client.call_tool(
                        "estimate_trip_budget",
                        {
                            "nights": constraints.nights,
                            "transit_cost_eur": fare_eur,
                            "city_tier": constraints.preferred_tier,
                        },
                    )
                    budget_data = _extract_mcp_json(budget_res)

                    new_options.append(
                        {
                            "city": city,
                            "weather": weather_data,
                            "transit": transit_data,
                            "budget": budget_data,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    new_options.append(
                        {
                            "city": city,
                            "weather": None,
                            "transit": None,
                            "budget": None,
                            "error": str(exc),
                        }
                    )

        return {
            "options": existing_options + new_options,
            "tried_cities": tried,
            "attempt": int(state.get("attempt", 0)) + 1,
        }

    async def evaluate_options(state: AgentState) -> dict[str, Any]:
        """Node 3: Deterministic critic checking budget, weather, and transit."""
        constraints = TripConstraints.model_validate(state["constraints"])
        evaluated = [
            _evaluate_single_option(opt, constraints)
            for opt in (state.get("options") or [])
        ]
        passing = sorted(
            [opt for opt in evaluated if opt["passed"]],
            key=lambda item: item["score"],
        )

        if passing:
            return {
                "evaluated_options": evaluated,
                "selected_option": passing[0],
                "evaluation_status": "approved_candidate",
                "warnings": [],
            }

        backups = list(state.get("remaining_backup_cities") or [])
        attempt = int(state.get("attempt", 1))
        max_retries = int(state.get("max_retries", 2))

        if backups and attempt <= max_retries:
            next_city = backups.pop(0)
            return {
                "evaluated_options": evaluated,
                "active_cities": [next_city],
                "remaining_backup_cities": backups,
                "evaluation_status": "retry",
            }

        # All candidates and backups failed: pick the best-scoring fallback with warnings.
        ranked_all = sorted(evaluated, key=lambda item: item["score"])
        best_fallback = ranked_all[0] if ranked_all else None
        warnings = [
            "No city satisfied all constraints; presenting the closest fallback option."
        ]
        if best_fallback and best_fallback.get("failure_reasons"):
            warnings.extend(best_fallback["failure_reasons"])

        return {
            "evaluated_options": evaluated,
            "selected_option": best_fallback,
            "evaluation_status": "fallback_only",
            "warnings": warnings,
        }

    async def human_approval(state: AgentState) -> dict[str, Any]:
        """Node 4: Pause via interrupt() for human review before final itinerary."""
        constraints = TripConstraints.model_validate(state["constraints"])
        selected = state.get("selected_option")

        approval_payload = {
            "question": "Approve this weekend trip proposal to generate the final itinerary?",
            "selected_city": selected["city"] if selected else None,
            "estimated_total_eur": (
                (selected.get("budget") or {}).get("total_eur") if selected else None
            ),
            "avg_rain_probability_pct": (
                selected.get("avg_rain_probability_pct") if selected else None
            ),
            "warnings": state.get("warnings") or [],
            "tried_cities": state.get("tried_cities") or [],
        }

        # Pauses execution and checkpoints state until resumed with Command(resume=...).
        raw_decision = interrupt(approval_payload)

        if isinstance(raw_decision, bool):
            decision = {"approved": raw_decision, "notes": ""}
        elif isinstance(raw_decision, dict):
            decision = {
                "approved": bool(raw_decision.get("approved", False)),
                "notes": str(raw_decision.get("notes", "")).strip(),
            }
        else:
            decision = {"approved": False, "notes": str(raw_decision)}

        if not decision["approved"] or selected is None:
            note_suffix = f" Reason: {decision['notes']}" if decision["notes"] else ""
            return {
                "human_decision": decision,
                "final_itinerary": f"Trip proposal was not approved.{note_suffix}",
                "status": "rejected",
            }

        model = _resolve_llm()
        prompt = (
            "Write a concise, practical European weekend itinerary grounded strictly in "
            "the verified transit, weather, and budget JSON below. Do not invent train "
            "numbers, prices, or temperatures.\n\n"
            f"User request: {state['user_request']}\n"
            f"Traveler approval notes: {decision['notes'] or 'None'}\n"
            f"Verified trip data:\n{json.dumps(selected, indent=2)}"
        )
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "You are EuroTransit Agent. Produce a clear day-by-day itinerary "
                        "citing the exact transit legs, weather forecast, and EUR budget."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )
        content = getattr(response, "content", "")
        itinerary_text = (
            content.strip()
            if isinstance(content, str) and content.strip()
            else _format_fallback_itinerary(selected, constraints, decision["notes"])
        )

        return {
            "human_decision": decision,
            "final_itinerary": itinerary_text,
            "status": "completed",
        }

    graph = StateGraph(AgentState)
    graph.add_node("parse_request", parse_request)
    graph.add_node("gather_data", gather_data)
    graph.add_node("evaluate_options", evaluate_options)
    graph.add_node("human_approval", human_approval)

    graph.add_edge(START, "parse_request")
    graph.add_edge("parse_request", "gather_data")
    graph.add_edge("gather_data", "evaluate_options")
    graph.add_conditional_edges(
        "evaluate_options",
        route_after_evaluation,
        {
            "gather_data": "gather_data",
            "human_approval": "human_approval",
        },
    )
    graph.add_edge("human_approval", END)

    return graph.compile(checkpointer=saver)
