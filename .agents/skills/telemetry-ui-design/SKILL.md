---
name: telemetry-ui-design
description: Refactors dark-mode data dashboards and live map interfaces into refined, modern, human-friendly telemetry UIs. Use when styling, redesigning, or improving the frontend UI, layout, cards, legends, or event feeds.
---

# Modern Telemetry & Map UI Design Guidelines

When refactoring or building frontend UI components for this application, apply these design standards:

## 1. Color & Surface Hierarchy (Ban Harsh Defaults)
- **No pure `#000000` backgrounds:** Use layered obsidian/slate surfaces (`#0B0F17` base canvas, `#111827` elevated panels, `#1E293B` hover/active states) to reduce eye strain and let map markers stand out naturally.
- **Hairline borders over heavy boxes:** Separate panels using subtle translucent borders (`1px solid rgba(255, 255, 255, 0.08)`) rather than high-contrast outlines.
- **Frosted map overlays:** Style floating legends, search bars, and status headers with `backdrop-filter: blur(12px)` and semi-transparent backgrounds (`rgba(15, 23, 42, 0.78)`), rounded corners (`10px–12px`), and generous internal padding (`12px–16px`).

## 2. Typography & Data Legibility
- **Tabular numbers:** Apply `font-variant-numeric: tabular-nums` to all timestamps, aircraft counts, sigma values, and altitudes so live updates never cause layout jitter.
- **Human-first hierarchy:** Never display raw spatial hashes (e.g., H3 hex IDs) or debug codes as primary headlines. Lead with human-readable location names, sectors, or plain-English summaries, and demote raw IDs/metrics to muted secondary pills (`#94A3B8`, `12px`).

## 3. Feed & Card Ergonomics
- **Group repetitive events:** Avoid walls of identical log rows (`WARN ANOMALY START/END`). Group consecutive alerts for the same sector or entity into clean, scannable cards with status badges (`Active`, `Resolved`) and relative timestamps.
- **Breathing room:** Maintain consistent spacing (`12px` gap between cards, `14px–16px` card padding) and clear visual separation between tabs, filters, and scrollable feed items.