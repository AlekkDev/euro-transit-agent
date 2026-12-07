# EuroTransit Agent

A weekend European rail & trip planner that combines a **LangGraph** stateful AI workflow, **FastMCP** tools for live weather and public-transit schedules, deterministic EUR budget math, and a **human-in-the-loop approval checkpoint** before generating the final itinerary.

![EuroTransit Agent Dashboard](docs/images/dashboard.png)

---

## How It Works (In Simple Terms)

Instead of letting an LLM guess train timetables, weather, or prices, EuroTransit Agent splits the job cleanly:

1. **Understand the Request (`parse_request`)**: The LLM converts your plain-English prompt into a strict Pydantic `TripConstraints` object (origin, dates, nights, max EUR budget, primary & backup cities).
2. **Fetch Real Data (`gather_data`)**: Calls 3 async **FastMCP** tools (`src/tools_server.py`) backed by **HTTPX**:
   - `get_weather_forecast` — Live daily temperatures & rain probability from **Open-Meteo** (free, no key needed).
   - `get_transit_routes` — Live European train itineraries & transfers from **Transitous / MOTIS** (free, no key needed).
   - `estimate_trip_budget` — Deterministic Python EUR math (lodging, food, activities, transit, + 10% buffer).
3. **Deterministic Critic & Retry (`evaluate_options`)**: Checks each city against your budget and rain limits. If primary cities fail, a conditional edge automatically loops back to try your backup cities.
4. **Human Approval (`human_approval`)**: Pauses at a LangGraph `interrupt()` checkpoint and streams the proposal to the web UI. Once you click **Approve**, the LLM writes a formatted day-by-day itinerary grounded strictly in the verified tool data.

```mermaid
flowchart LR
    UI["Web UI (SSE)"] <--> API["FastAPI (src/api.py)"]
    API <--> LG["LangGraph Agent (src/agent.py)"]
    LG --> LLM["LLM Factory (src/config.py)<br/>Groq / Gemini"]
    LG --> MCP["FastMCP Tools (src/tools_server.py)"]
    MCP --> EXT["Open-Meteo + Transitous + EUR Math"]
```

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Web UI & API** | `FastAPI`, `Uvicorn`, Server-Sent Events (SSE) | Single-page UI, live node trace streaming, and `/approve` checkpoint resume |
| **Agent Orchestration** | `LangGraph` (`StateGraph`, `MemorySaver`, `interrupt`) | 4-node state machine with conditional retry loops and pause/resume checkpoints |
| **Tool Protocol** | `FastMCP`, `httpx` | Exposes async weather, transit, and budget tools over MCP |
| **LLM Provider Layer** | `langchain-openai`, `pydantic-settings` | Provider-agnostic `get_llm()` supporting **Groq** (`qwen/qwen3.8-27b`) & **Google Gemini** (`gemini-2.5-flash`) |
| **Testing & Evals** | `pytest`, `pytest-asyncio`, `ruff` | 25 offline tests including 5 behavioral evals (budget guardrails & zero hallucinated transit times) |
| **Deployment** | `Docker`, `uv`, Python `3.12` | Multi-arch (`linux/arm64` + `linux/amd64`) container for home servers |

---

## Quick Start

### 1. Install dependencies
```bash
uv sync
```

### 2. Configure your LLM provider
Copy `.env.example` to `.env` and add either your **Groq** or **Gemini** API key:
```bash
cp .env.example .env
```
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key-here
GROQ_MODEL=qwen/qwen3.8-27b
```
*(To use Google Gemini instead, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`.)*

### 3. Run the web app
```bash
uv run uvicorn src.api:app --reload --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

---

## Project Structure

```text
├── src/
│   ├── config.py          # Pydantic settings & OpenAI-compatible get_llm() factory
│   ├── tools_server.py    # FastMCP server (Open-Meteo, Transitous/MOTIS, EUR budget)
│   ├── agent.py           # 4-node LangGraph workflow with retry loop & interrupt()
│   └── api.py             # FastAPI REST/SSE backend + single-page web UI
├── tests/
│   ├── test_config.py     # LLM factory & SecretStr validation tests
│   ├── test_tools_server.py # Offline MCP tool tests (httpx.MockTransport)
│   ├── test_agent.py      # Pause/resume, backup-city retry & rejection tests
│   └── test_evals.py      # 5 behavioral evals (budget guardrails & zero hallucinations)
├── scripts/
│   └── test_tools_cli.py  # CLI runner for testing FastMCP tools (--offline or live)
├── docs/
│   ├── EuroTransit_Agent_Guide.pdf  # 5-page visual beginner's architecture guide
│   └── images/dashboard.png         # Web UI screenshot
├── Dockerfile             # Multi-arch (ARM64 / AMD64) container
└── pyproject.toml         # uv project manifest & tool configuration
```

---

## Tests, Linting & CLI

```bash
# Run all 25 offline unit & evaluation tests
uv run pytest -v

# Run linter
uv run ruff check src tests scripts

# Test FastMCP tools directly from the CLI
uv run python scripts/test_tools_cli.py --offline
uv run python scripts/test_tools_cli.py
```

---

## Docker (ARM64 Linux Home Server & AMD64)

```bash
docker buildx build --platform linux/arm64 -t euro-transit-agent:latest .
docker run -p 8000:8000 --env-file .env euro-transit-agent:latest
```

---

## Attribution
- Weather forecasts by [Open-Meteo](https://open-meteo.com/).
- Public-transit routing by [Transitous](https://transitous.org/sources/) / MOTIS.
