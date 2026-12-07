"""FastAPI backend + single-page web UI for EuroTransit Agent.

Connects the browser UI to the LangGraph checkpointed workflow (`src/agent.py`)
via Server-Sent Events (SSE) for live step tracing and REST endpoints for
human-in-the-loop approval/rejection.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agent import build_agent_graph


class TripPlanRequest(BaseModel):
    """Payload to start a new weekend trip planning run."""

    user_request: str = Field(
        min_length=5,
        max_length=1500,
        description="Natural-language European weekend trip request.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Optional custom thread_id; auto-generated UUID if omitted.",
    )


class ApprovalRequest(BaseModel):
    """Payload to resume a paused LangGraph checkpoint."""

    approved: bool
    notes: str = Field(default="", max_length=500)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _summarize_node_update(node_name: str, update: Any) -> dict[str, Any]:
    """Produce a compact, UI-friendly summary for one LangGraph node transition."""
    if not isinstance(update, dict):
        return {
            "node": node_name,
            "timestamp": _utc_now_iso(),
            "summary": "State updated.",
        }

    if node_name == "parse_request":
        constraints = update.get("constraints") or {}
        cities = ", ".join(constraints.get("candidate_cities") or [])
        backups = ", ".join(constraints.get("backup_cities") or [])
        return {
            "node": node_name,
            "timestamp": _utc_now_iso(),
            "summary": (
                f"Origin: {constraints.get('origin', 'TBD')} | "
                f"Primary: [{cities}] | Backups: [{backups}] | "
                f"Budget <= EUR {constraints.get('max_budget_eur', 0):.0f}"
            ),
        }

    if node_name == "gather_data":
        tried = update.get("tried_cities") or []
        attempt = update.get("attempt", 1)
        return {
            "node": node_name,
            "timestamp": _utc_now_iso(),
            "summary": (
                f"Attempt {attempt}: fetched Open-Meteo weather, Transitous routes, "
                f"and EUR budgets for {', '.join(tried)}."
            ),
        }

    if node_name == "evaluate_options":
        eval_status = update.get("evaluation_status", "unknown")
        selected = update.get("selected_option")
        if eval_status == "retry":
            next_cities = ", ".join(update.get("active_cities") or [])
            return {
                "node": node_name,
                "timestamp": _utc_now_iso(),
                "summary": (
                    f"Candidates failed weather/budget critic. "
                    f"Looping back to gather_data with backup: {next_cities}."
                ),
            }
        city_name = selected["city"] if isinstance(selected, dict) else "none"
        return {
            "node": node_name,
            "timestamp": _utc_now_iso(),
            "summary": f"Critic verdict: {eval_status} (selected: {city_name}).",
        }

    if node_name == "human_approval":
        return {
            "node": node_name,
            "timestamp": _utc_now_iso(),
            "summary": f"Decision recorded: {update.get('status', 'completed')}.",
        }

    return {
        "node": node_name,
        "timestamp": _utc_now_iso(),
        "summary": f"Completed node '{node_name}'.",
    }


def _extract_interrupt_payload(state_snapshot: Any) -> dict[str, Any] | None:
    """Extract the pending interrupt payload from a LangGraph StateSnapshot."""
    tasks = getattr(state_snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            value = getattr(interrupts[0], "value", None)
            if isinstance(value, dict):
                return value
            return {"payload": value}
    return None


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EuroTransit Agent — Rail &amp; Weekend Planner</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Outfit:wght@400;500;600;700&display=swap"
    rel="stylesheet"
  />
  <style>
    :root {
      --bg: #f6f7f8;
      --surface: #ffffff;
      --surface-subtle: #f1f3f5;
      --ink: #111827;
      --ink-muted: #525b68;
      --hairline: rgba(17, 24, 39, 0.10);
      --hairline-strong: rgba(17, 24, 39, 0.18);
      --accent: #0f766e;
      --accent-hover: #115e59;
      --accent-soft: rgba(15, 118, 110, 0.09);
      --danger: #b91c1c;
      --danger-soft: rgba(185, 28, 28, 0.08);
      --warn: #b45309;
      --warn-soft: rgba(180, 83, 9, 0.09);
      --radius: 14px;
      --font-sans: "Outfit", system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100svh;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }

    .shell {
      max-width: 1360px;
      margin: 0 auto;
      padding: 28px 24px 56px;
    }

    /* Left-aligned editorial header (anti-center bias) */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--hairline);
      margin-bottom: 28px;
    }

    .brand-eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 6px;
    }

    h1 {
      margin: 0;
      font-size: clamp(1.75rem, 2.6vw, 2.35rem);
      font-weight: 600;
      letter-spacing: -0.03em;
      line-height: 1.1;
    }

    .subtitle {
      margin: 6px 0 0;
      color: var(--ink-muted);
      font-size: 0.95rem;
      max-width: 60ch;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 13px;
      border-radius: 999px;
      border: 1px solid var(--hairline);
      background: var(--surface);
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--ink-muted);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: var(--ink-muted);
      transition: background 200ms ease;
    }
    .status-dot.running { background: var(--accent); }
    .status-dot.paused { background: var(--warn); }
    .status-dot.completed { background: var(--accent); }
    .status-dot.rejected { background: var(--danger); }

    /* Asymmetric 2-column grid */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1.02fr) minmax(0, 1.38fr);
      gap: 32px;
      align-items: start;
    }

    @media (max-width: 920px) {
      .workspace {
        grid-template-columns: 1fr;
        gap: 24px;
      }
      .shell { padding: 20px 16px 40px; }
    }

    .section-label {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin-bottom: 12px;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--hairline);
      border-radius: var(--radius);
      padding: 22px;
      box-shadow: 0 12px 30px -18px rgba(17, 24, 39, 0.12);
    }

    /* Form controls (label above input, helper + inline error below) */
    .field {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    label {
      font-size: 0.9rem;
      font-weight: 500;
      color: var(--ink);
    }

    textarea, input[type="text"] {
      width: 100%;
      font-family: var(--font-sans);
      font-size: 0.95rem;
      color: var(--ink);
      background: var(--bg);
      border: 1px solid var(--hairline-strong);
      border-radius: 10px;
      padding: 12px 14px;
      transition: border-color 160ms ease, background 160ms ease;
      resize: vertical;
    }

    textarea:focus, input[type="text"]:focus {
      outline: none;
      border-color: var(--accent);
      background: var(--surface);
    }

    .helper {
      font-size: 0.82rem;
      color: var(--ink-muted);
    }

    .error-msg {
      display: none;
      font-size: 0.85rem;
      color: var(--danger);
      background: var(--danger-soft);
      border: 1px solid rgba(185, 28, 28, 0.2);
      border-radius: 8px;
      padding: 9px 12px;
    }
    .error-msg.visible { display: block; }

    .preset-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }

    .preset-btn {
      font-family: var(--font-sans);
      font-size: 0.8rem;
      color: var(--ink-muted);
      background: var(--surface-subtle);
      border: 1px solid var(--hairline);
      border-radius: 8px;
      padding: 6px 10px;
      cursor: pointer;
      transition: transform 140ms ease, border-color 140ms ease, color 140ms ease;
    }
    .preset-btn:hover {
      border-color: var(--accent);
      color: var(--ink);
    }
    .preset-btn:active { transform: translateY(-1px) scale(0.98); }

    .actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-top: 16px;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      font-family: var(--font-sans);
      font-size: 0.92rem;
      font-weight: 500;
      padding: 10px 18px;
      border-radius: 10px;
      border: 1px solid transparent;
      cursor: pointer;
      transition: transform 140ms ease, background 160ms ease, opacity 160ms ease;
    }
    .btn:active:not(:disabled) { transform: translateY(-1px) scale(0.98); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }

    .btn-primary {
      background: var(--accent);
      color: #ffffff;
    }
    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }

    .btn-danger {
      background: var(--surface);
      color: var(--danger);
      border-color: rgba(185, 28, 28, 0.35);
    }
    .btn-danger:hover:not(:disabled) { background: var(--danger-soft); }

    /* Live Step Trace (hairline list, anti-card overuse) */
    .trace-section {
      margin-top: 28px;
      padding-top: 22px;
      border-top: 1px solid var(--hairline);
    }

    .trace-list {
      list-style: none;
      margin: 0;
      padding: 0;
    }

    .trace-item {
      display: grid;
      grid-template-columns: 18px 1fr;
      gap: 12px;
      padding: 12px 0;
      border-bottom: 1px solid var(--hairline);
      opacity: 0;
      transform: translateY(6px);
      animation: reveal 260ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    .trace-item:last-child { border-bottom: none; }

    .trace-node {
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    .trace-time {
      font-weight: 400;
      color: var(--ink-muted);
      font-size: 11px;
    }

    .trace-summary {
      margin: 4px 0 0;
      font-size: 0.87rem;
      color: var(--ink-muted);
    }

    /* Right column: Proposal + Approval Gate + Itinerary */
    .empty-state {
      padding: 36px 26px;
      border: 1px dashed var(--hairline-strong);
      border-radius: var(--radius);
      background: rgba(255, 255, 255, 0.55);
    }

    .empty-state h2 {
      margin: 0 0 8px;
      font-size: 1.15rem;
      font-weight: 600;
      letter-spacing: -0.02em;
    }

    .empty-state p {
      margin: 0;
      color: var(--ink-muted);
      font-size: 0.92rem;
      max-width: 56ch;
    }

    .skeleton-block {
      display: none;
      padding: 24px;
      background: var(--surface);
      border: 1px solid var(--hairline);
      border-radius: var(--radius);
    }
    .skeleton-block.visible { display: block; }

    .skel {
      height: 14px;
      border-radius: 6px;
      background: linear-gradient(90deg, #eceff2 25%, #f6f7f8 50%, #eceff2 75%);
      background-size: 200% 100%;
      animation: shimmer 1.4s infinite linear;
      margin-bottom: 12px;
    }
    .skel.tall { height: 26px; width: 55%; }
    .skel.short { width: 40%; }

    .proposal-card { display: none; }
    .proposal-card.visible { display: block; }

    .metrics-strip {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      padding: 16px 0;
      margin: 14px 0 18px;
      border-top: 1px solid var(--hairline);
      border-bottom: 1px solid var(--hairline);
    }

    @media (max-width: 560px) {
      .metrics-strip { grid-template-columns: 1fr; }
    }

    .metric-label {
      font-family: var(--font-mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
    }

    .metric-value {
      font-family: var(--font-mono);
      font-size: 1.25rem;
      font-weight: 600;
      color: var(--ink);
      margin-top: 2px;
    }

    .warning-banner {
      display: none;
      padding: 12px 14px;
      margin-bottom: 16px;
      border-radius: 10px;
      background: var(--warn-soft);
      border: 1px solid rgba(180, 83, 9, 0.25);
      color: #78350f;
      font-size: 0.87rem;
    }
    .warning-banner.visible { display: block; }

    .approval-box {
      padding-top: 16px;
      border-top: 1px solid var(--hairline);
    }

    .itinerary-box {
      display: none;
      margin-top: 20px;
      padding-top: 18px;
      border-top: 1px solid var(--hairline);
    }
    .itinerary-box.visible { display: block; }

    .itinerary-rendered {
      font-family: var(--font-sans);
      font-size: 0.94rem;
      line-height: 1.65;
      color: var(--ink);
      background: var(--bg);
      border: 1px solid var(--hairline);
      border-radius: 10px;
      padding: 18px 20px;
      margin: 10px 0 0;
    }

    .itinerary-rendered > *:first-child { margin-top: 0; }
    .itinerary-rendered > *:last-child { margin-bottom: 0; }

    .itinerary-rendered h1,
    .itinerary-rendered h2,
    .itinerary-rendered h3,
    .itinerary-rendered h4 {
      margin: 18px 0 8px;
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--ink);
    }

    .itinerary-rendered h2 { font-size: 1.15rem; }
    .itinerary-rendered h3 {
      font-size: 1.03rem;
      padding-top: 12px;
      border-top: 1px solid var(--hairline);
      color: var(--accent);
    }
    .itinerary-rendered h3:first-child {
      padding-top: 0;
      border-top: none;
    }
    .itinerary-rendered h4 { font-size: 0.95rem; }

    .itinerary-rendered p {
      margin: 8px 0;
    }

    .itinerary-rendered ul,
    .itinerary-rendered ol {
      margin: 8px 0 12px;
      padding-left: 20px;
    }

    .itinerary-rendered li {
      margin: 5px 0;
    }

    .itinerary-rendered strong {
      font-weight: 600;
      color: var(--ink);
    }

    .itinerary-rendered code {
      font-family: var(--font-mono);
      font-size: 0.85em;
      background: var(--surface);
      border: 1px solid var(--hairline);
      border-radius: 5px;
      padding: 1px 5px;
    }

    .itinerary-rendered hr {
      border: none;
      border-top: 1px solid var(--hairline);
      margin: 16px 0;
    }

    .mono-tag {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--ink-muted);
    }

    @keyframes reveal {
      to { opacity: 1; transform: translateY(0); }
    }

    @keyframes shimmer {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }

    @media (prefers-reduced-motion: reduce) {
      .trace-item, .skel { animation: none; opacity: 1; transform: none; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div>
        <div class="brand-eyebrow">
          <svg
            width="14" height="14" viewBox="0 0 24 24" fill="none"
            stroke="currentColor" stroke-width="2" aria-hidden="true"
          >
            <path d="M4 15h16M6 19l-2 2M18 19l2 2"/>
            <rect x="4" y="3" width="16" height="16" rx="3"/>
            <path d="M9 11h.01M15 11h.01"/>
          </svg>
          EUROTRANSIT AGENT / LANGGRAPH + FASTMCP
        </div>
        <h1>European Weekend Rail Planner</h1>
        <p class="subtitle">
          Live Open-Meteo forecasts, Transitous/MOTIS timetables, deterministic
          EUR budgets, and a human approval checkpoint before finalizing.
        </p>
      </div>
      <div class="status-pill" aria-live="polite">
        <span id="statusDot" class="status-dot"></span>
        <span id="statusText">Idle</span>
      </div>
    </header>

    <main class="workspace">
      <!-- Left column: Request form + Live Step Trace -->
      <section>
        <div class="section-label">
          <span>01 / Trip Request</span>
          <span id="threadTag" class="mono-tag">thread: none</span>
        </div>

        <div class="panel">
          <form id="planForm" novalidate>
            <div class="field">
              <label for="tripPrompt">Describe your weekend rail trip</label>
              <textarea
                id="tripPrompt"
                rows="4"
                placeholder="2-night weekend from Paris Gare du Nord on 2026-12-12 under 750 EUR."
                required
              ></textarea>
              <span class="helper">
                Include origin station, target dates, nights, and maximum EUR budget.
              </span>
              <div id="formError" class="error-msg" role="alert"></div>
            </div>

            <div class="preset-row" aria-label="Sample prompts">
              <button type="button" class="preset-btn" data-preset="paris">
                Paris to Amsterdam / Brussels
              </button>
              <button type="button" class="preset-btn" data-preset="munich">
                Munich to Vienna / Prague
              </button>
            </div>

            <div class="actions">
              <button type="submit" id="planBtn" class="btn btn-primary">
                <svg
                  width="16" height="16" viewBox="0 0 24 24" fill="none"
                  stroke="currentColor" stroke-width="2" aria-hidden="true"
                >
                  <path d="M5 12h14M13 5l7 7-7 7"/>
                </svg>
                Run Planner
              </button>
            </div>
          </form>

          <div class="trace-section">
            <div class="section-label">
              <span>02 / Live Agent Step Trace</span>
              <span id="stepCount" class="mono-tag">0 steps</span>
            </div>
            <ul id="traceList" class="trace-list" aria-live="polite">
              <li class="trace-summary" id="traceEmpty">
                No run started yet. Submit a trip request to stream LangGraph nodes.
              </li>
            </ul>
          </div>
        </div>
      </section>

      <!-- Right column: Proposal Review, Approval Gate, Final Itinerary -->
      <section>
        <div class="section-label">
          <span>03 / Checkpoint Review &amp; Itinerary</span>
          <span id="criticTag" class="mono-tag">awaiting run</span>
        </div>

        <div id="emptyPane" class="empty-state">
          <h2>Human-in-the-Loop Approval Gate</h2>
          <p>
            The LangGraph agent extracts your constraints, queries FastMCP tools for
            live weather and rail routes, runs a deterministic critic (retrying backup
            cities if needed), and pauses here for your sign-off before finalizing.
          </p>
        </div>

        <div id="loadingPane" class="skeleton-block" aria-hidden="true">
          <div class="skel tall"></div>
          <div class="skel"></div>
          <div class="skel short"></div>
          <div class="skel"></div>
        </div>

        <div id="proposalPane" class="panel proposal-card">
          <div style="display:flex; justify-content:space-between; align-items:baseline; gap:12px;">
            <h2
              id="proposalCity"
              style="margin:0; font-size:1.35rem; letter-spacing:-0.02em;"
            >Proposed City</h2>
            <span id="triedCitiesTag" class="mono-tag"></span>
          </div>

          <div class="metrics-strip">
            <div>
              <div class="metric-label">Estimated Total</div>
              <div id="metricBudget" class="metric-value">--</div>
            </div>
            <div>
              <div class="metric-label">Avg Rain Prob.</div>
              <div id="metricRain" class="metric-value">--</div>
            </div>
            <div>
              <div class="metric-label">Checkpoint State</div>
              <div id="metricState" class="metric-value">Paused</div>
            </div>
          </div>

          <div id="warningBanner" class="warning-banner"></div>

          <div id="approvalBox" class="approval-box">
            <div class="field">
              <label for="approvalNotes">
                Optional notes for final itinerary (or rejection reason)
              </label>
              <input
                id="approvalNotes"
                type="text"
                placeholder="e.g., Prefer morning departure and an art museum on Saturday"
              />
            </div>
            <div id="approvalError" class="error-msg" role="alert" style="margin-top:10px;"></div>
            <div class="actions">
              <button type="button" id="approveBtn" class="btn btn-primary">
                <svg
                  width="15" height="15" viewBox="0 0 24 24" fill="none"
                  stroke="currentColor" stroke-width="2.2" aria-hidden="true"
                >
                  <path d="M20 6 9 17l-5-5"/>
                </svg>
                Approve &amp; Generate Itinerary
              </button>
              <button type="button" id="rejectBtn" class="btn btn-danger">
                <svg
                  width="15" height="15" viewBox="0 0 24 24" fill="none"
                  stroke="currentColor" stroke-width="2.2" aria-hidden="true"
                >
                  <path d="M18 6 6 18M6 6l12 12"/>
                </svg>
                Reject Proposal
              </button>
            </div>
          </div>

          <div id="itineraryBox" class="itinerary-box">
            <div class="section-label" style="margin-bottom:4px;">
              <span>Verified Final Output</span>
              <span id="finalStatusTag" class="mono-tag"></span>
            </div>
            <div id="itineraryText" class="itinerary-rendered"></div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const planForm = document.getElementById("planForm");
    const tripPrompt = document.getElementById("tripPrompt");
    const planBtn = document.getElementById("planBtn");
    const formError = document.getElementById("formError");
    const traceList = document.getElementById("traceList");
    const stepCount = document.getElementById("stepCount");
    const threadTag = document.getElementById("threadTag");
    const statusDot = document.getElementById("statusDot");
    const statusText = document.getElementById("statusText");
    const criticTag = document.getElementById("criticTag");

    const emptyPane = document.getElementById("emptyPane");
    const loadingPane = document.getElementById("loadingPane");
    const proposalPane = document.getElementById("proposalPane");
    const proposalCity = document.getElementById("proposalCity");
    const triedCitiesTag = document.getElementById("triedCitiesTag");
    const metricBudget = document.getElementById("metricBudget");
    const metricRain = document.getElementById("metricRain");
    const metricState = document.getElementById("metricState");
    const warningBanner = document.getElementById("warningBanner");
    const approvalBox = document.getElementById("approvalBox");
    const approvalNotes = document.getElementById("approvalNotes");
    const approvalError = document.getElementById("approvalError");
    const approveBtn = document.getElementById("approveBtn");
    const rejectBtn = document.getElementById("rejectBtn");
    const itineraryBox = document.getElementById("itineraryBox");
    const itineraryText = document.getElementById("itineraryText");
    const finalStatusTag = document.getElementById("finalStatusTag");

    let activeThreadId = null;
    let traceSteps = 0;

    const PRESETS = {
      paris:
        "2-night weekend by train from Paris Gare du Nord starting 2026-12-12. " +
        "Check Amsterdam or Brussels under 750 EUR with low rain.",
      munich:
        "2-night budget rail weekend from Munich Hbf starting 2026-12-12. " +
        "Try Vienna or Prague under 550 EUR, focus on architecture.",
    };

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        tripPrompt.value = PRESETS[btn.dataset.preset] || "";
        tripPrompt.focus();
      });
    });

    function escapeHtml(raw) {
      return raw
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function formatInlineMarkdown(text) {
      let out = escapeHtml(text);
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
      return out;
    }

    function renderMarkdown(md) {
      const lines = (md || "").replace(/\r\n/g, "\n").split("\n");
      const html = [];
      let listType = null;

      function closeList() {
        if (listType) {
          html.push(`</${listType}>`);
          listType = null;
        }
      }

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          closeList();
          continue;
        }

        if (/^(-{3,}|\*{3,})$/.test(line)) {
          closeList();
          html.push("<hr />");
          continue;
        }

        const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
        if (headingMatch) {
          closeList();
          const level = headingMatch[1].length;
          html.push(`<h${level}>${formatInlineMarkdown(headingMatch[2])}</h${level}>`);
          continue;
        }

        const ulMatch = line.match(/^[-*+]\s+(.+)$/);
        if (ulMatch) {
          if (listType !== "ul") {
            closeList();
            listType = "ul";
            html.push("<ul>");
          }
          html.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
          continue;
        }

        const olMatch = line.match(/^\d+\.\s+(.+)$/);
        if (olMatch) {
          if (listType !== "ol") {
            closeList();
            listType = "ol";
            html.push("<ol>");
          }
          html.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
          continue;
        }

        closeList();
        html.push(`<p>${formatInlineMarkdown(line)}</p>`);
      }

      closeList();
      return html.join("\n");
    }

    function setStatus(kind, label) {
      statusDot.className = "status-dot " + kind;
      statusText.textContent = label;
    }

    function showError(el, message) {
      if (!message) {
        el.textContent = "";
        el.classList.remove("visible");
        return;
      }
      el.textContent = message;
      el.classList.add("visible");
    }

    function appendTraceStep(step) {
      if (traceSteps === 0) {
        traceList.innerHTML = "";
      }
      traceSteps += 1;
      stepCount.textContent = traceSteps + (traceSteps === 1 ? " step" : " steps");

      const li = document.createElement("li");
      li.className = "trace-item";
      li.style.animationDelay = Math.min(traceSteps * 50, 250) + "ms";
      li.innerHTML = `
        <svg
          width="16" height="16" viewBox="0 0 24 24" fill="none"
          stroke="#0f766e" stroke-width="2" style="margin-top:2px" aria-hidden="true"
        >
          <circle cx="12" cy="12" r="8"/><path d="M9 12l2 2 4-4"/>
        </svg>
        <div>
          <div class="trace-node">
            <span>${step.node}</span>
            <span class="trace-time">${step.timestamp || ""}</span>
          </div>
          <p class="trace-summary">${step.summary || ""}</p>
        </div>
      `;
      traceList.appendChild(li);
    }

    function renderInterruptProposal(payload) {
      loadingPane.classList.remove("visible");
      emptyPane.style.display = "none";
      proposalPane.classList.add("visible");
      approvalBox.style.display = "block";
      itineraryBox.classList.remove("visible");
      approveBtn.disabled = false;
      rejectBtn.disabled = false;

      proposalCity.textContent = payload.selected_city || "No matching city";
      triedCitiesTag.textContent = "tried: " + (payload.tried_cities || []).join(", ");
      metricBudget.textContent =
        payload.estimated_total_eur != null
          ? "EUR " + Number(payload.estimated_total_eur).toFixed(2)
          : "N/A";
      metricRain.textContent =
        payload.avg_rain_probability_pct != null
          ? payload.avg_rain_probability_pct + "%"
          : "N/A";
      metricState.textContent = "Paused";
      criticTag.textContent = "awaiting human approval";

      const warnings = payload.warnings || [];
      if (warnings.length > 0) {
        warningBanner.textContent = warnings.join(" ");
        warningBanner.classList.add("visible");
      } else {
        warningBanner.classList.remove("visible");
      }
      setStatus("paused", "Paused at approval checkpoint");
    }

    planForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      showError(formError, "");
      showError(approvalError, "");

      const text = tripPrompt.value.trim();
      if (text.length < 5) {
        showError(
          formError,
          "Enter at least a short description of your origin, dates, and budget."
        );
        return;
      }

      traceSteps = 0;
      traceList.innerHTML = "";
      stepCount.textContent = "0 steps";
      emptyPane.style.display = "none";
      proposalPane.classList.remove("visible");
      loadingPane.classList.add("visible");
      planBtn.disabled = true;
      setStatus("running", "Running LangGraph agent...");
      criticTag.textContent = "streaming nodes";

      try {
        const resp = await fetch("/api/trips/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ user_request: text }),
        });

        if (!resp.ok || !resp.body) {
          throw new Error("Server returned HTTP " + resp.status);
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const chunks = buffer.split("\n\n");
          buffer = chunks.pop() || "";

          for (const chunk of chunks) {
            const lines = chunk.split("\n");
            let eventName = "message";
            let dataStr = "";
            for (const line of lines) {
              if (line.startsWith("event:")) eventName = line.slice(6).trim();
              if (line.startsWith("data:")) dataStr += line.slice(5).trim();
            }
            if (!dataStr) continue;
            const data = JSON.parse(dataStr);

            if (eventName === "started") {
              activeThreadId = data.thread_id;
              threadTag.textContent = "thread: " + activeThreadId.slice(0, 8);
            } else if (eventName === "step") {
              appendTraceStep(data);
            } else if (eventName === "interrupted") {
              activeThreadId = data.thread_id;
              renderInterruptProposal(data.interrupt_payload || {});
            } else if (eventName === "error") {
              throw new Error(data.detail || "Agent execution failed.");
            }
          }
        }
      } catch (err) {
        loadingPane.classList.remove("visible");
        emptyPane.style.display = "block";
        setStatus("rejected", "Error");
        showError(formError, err.message || "Unexpected error while planning trip.");
      } finally {
        planBtn.disabled = false;
      }
    });

    async function submitDecision(approved) {
      if (!activeThreadId) return;
      showError(approvalError, "");
      approveBtn.disabled = true;
      rejectBtn.disabled = true;
      setStatus("running", approved ? "Generating final itinerary..." : "Recording rejection...");

      try {
        const resp = await fetch(`/api/trips/${encodeURIComponent(activeThreadId)}/approve`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            approved,
            notes: approvalNotes.value.trim(),
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Approval request failed.");
        }

        appendTraceStep({
          node: "human_approval",
          timestamp: new Date().toISOString().slice(11, 19) + "Z",
          summary: approved
            ? "Human approved proposal. Final grounded itinerary generated."
            : "Human rejected proposal. Workflow terminated cleanly.",
        });

        approvalBox.style.display = "none";
        itineraryBox.classList.add("visible");
        itineraryText.innerHTML = renderMarkdown(data.final_itinerary || "");
        finalStatusTag.textContent = "status: " + data.status;
        metricState.textContent = data.status === "completed" ? "Approved" : "Rejected";
        criticTag.textContent = data.status;
        setStatus(data.status, data.status === "completed" ? "Completed" : "Rejected");
      } catch (err) {
        approveBtn.disabled = false;
        rejectBtn.disabled = false;
        setStatus("paused", "Paused at approval checkpoint");
        showError(approvalError, err.message || "Could not resume checkpoint.");
      }
    }

    approveBtn.addEventListener("click", () => submitDecision(true));
    rejectBtn.addEventListener("click", () => submitDecision(false));
  </script>
</body>
</html>
"""


def create_app(*, agent_graph: Any | None = None) -> FastAPI:
    """Create the FastAPI application wired to a compiled LangGraph agent."""
    graph = agent_graph if agent_graph is not None else build_agent_graph()

    api = FastAPI(
        title="EuroTransit Agent",
        version="0.1.0",
        description="Weekend rail trip planner powered by FastMCP, LangGraph, and FastAPI.",
    )

    @api.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=INDEX_HTML)

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "euro-transit-agent"}

    @api.post("/api/trips/plan")
    async def plan_trip(payload: TripPlanRequest) -> dict[str, Any]:
        """Run the LangGraph workflow until human_approval interrupt() or completion."""
        thread_id = payload.thread_id or str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        trace: list[dict[str, Any]] = []

        try:
            async for chunk in graph.astream(
                {"user_request": payload.user_request},
                config=config,
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    if node_name == "__interrupt__":
                        continue
                    trace.append(_summarize_node_update(node_name, update))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        snapshot = await graph.aget_state(config)
        values = getattr(snapshot, "values", {}) or {}
        interrupt_payload = _extract_interrupt_payload(snapshot)
        status = (
            "awaiting_approval"
            if interrupt_payload is not None
            else values.get("status", "completed")
        )

        return {
            "thread_id": thread_id,
            "status": status,
            "trace": trace,
            "interrupt_payload": interrupt_payload,
            "selected_option": values.get("selected_option"),
            "final_itinerary": values.get("final_itinerary"),
        }

    @api.post("/api/trips/stream")
    async def stream_trip(payload: TripPlanRequest) -> StreamingResponse:
        """Stream live LangGraph node updates over Server-Sent Events (SSE)."""
        thread_id = payload.thread_id or str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        async def event_generator() -> AsyncIterator[str]:
            yield _sse_event("started", {"thread_id": thread_id})
            try:
                async for chunk in graph.astream(
                    {"user_request": payload.user_request},
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, update in chunk.items():
                        if node_name == "__interrupt__":
                            continue
                        yield _sse_event(
                            "step",
                            _summarize_node_update(node_name, update),
                        )

                snapshot = await graph.aget_state(config)
                values = getattr(snapshot, "values", {}) or {}
                interrupt_payload = _extract_interrupt_payload(snapshot)

                if interrupt_payload is not None:
                    yield _sse_event(
                        "interrupted",
                        {
                            "thread_id": thread_id,
                            "status": "awaiting_approval",
                            "interrupt_payload": interrupt_payload,
                        },
                    )
                else:
                    yield _sse_event(
                        "completed",
                        {
                            "thread_id": thread_id,
                            "status": values.get("status", "completed"),
                            "final_itinerary": values.get("final_itinerary"),
                        },
                    )
            except Exception as exc:
                yield _sse_event("error", {"detail": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/api/trips/{thread_id}/approve")
    async def approve_trip(
        thread_id: str,
        payload: ApprovalRequest,
    ) -> dict[str, Any]:
        """Resume a paused trip checkpoint with the user's Approve/Reject decision."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        if not getattr(snapshot, "values", None):
            raise HTTPException(
                status_code=404,
                detail=f"Trip thread '{thread_id}' not found.",
            )

        if _extract_interrupt_payload(snapshot) is None:
            raise HTTPException(
                status_code=409,
                detail=f"Trip thread '{thread_id}' is not awaiting approval.",
            )

        try:
            final_state = await graph.ainvoke(
                Command(
                    resume={
                        "approved": payload.approved,
                        "notes": payload.notes,
                    }
                ),
                config=config,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "thread_id": thread_id,
            "status": final_state.get("status", "completed"),
            "human_decision": final_state.get("human_decision"),
            "selected_option": final_state.get("selected_option"),
            "final_itinerary": final_state.get("final_itinerary"),
        }

    @api.get("/api/trips/{thread_id}")
    async def get_trip_state(thread_id: str) -> dict[str, Any]:
        """Inspect the current checkpointed state for a trip thread."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        values = getattr(snapshot, "values", None)
        if not values:
            raise HTTPException(
                status_code=404,
                detail=f"Trip thread '{thread_id}' not found.",
            )

        interrupt_payload = _extract_interrupt_payload(snapshot)
        return {
            "thread_id": thread_id,
            "status": (
                "awaiting_approval"
                if interrupt_payload is not None
                else values.get("status", "running")
            ),
            "interrupt_payload": interrupt_payload,
            "selected_option": values.get("selected_option"),
            "final_itinerary": values.get("final_itinerary"),
        }

    return api


app = create_app()
