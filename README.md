# AgentForge AI — The Agent That Builds Agents

**AgentForge AI** is an end-to-end AI Agent Factory built with Python, Streamlit, Pydantic, Pandas, and SQLite. It guides non-technical and technical users through the complete agent-building lifecycle: conversational discovery, requirement grounding, human approval checkpoints, safe configuration-driven agent generation, permission-controlled tool execution, automated evaluation (>= 20 domain-specific test cases), bounded self-improvement loops, and technical reporting.

## Demo Video (Silent End-to-End Walkthrough)

- **Watch / Download MP4 (~3m 57s, 720p, No Audio):** [Watch Raw MP4](https://raw.githubusercontent.com/TisaChoudhary/Ocean-AI-/main/assets/agentforge_demo.mp4)
- **Repository File:** [assets/agentforge_demo.mp4](assets/agentforge_demo.mp4)

---

## 1. Problem Statement

Building reliable AI agents requires more than writing a prompt. Teams routinely struggle with:
- Incomplete, ambiguous, or contradictory business requirements.
- Agents hallucinating records or bypassing business thresholds (e.g., refund caps, return windows).
- Lack of systematic test suites, deterministic verification, and measurable prompt/tool iteration history.
- Missing human-in-the-loop approval gates before deployment.

## 2. Solution Overview

AgentForge AI operationalizes a structured, auditable 7-stage Agent Factory workflow:
1. **Conversational Intake Interview** — Collects 14 core specification dimensions with dynamic follow-up questions and live progress tracking.
2. **Requirement Grounding** — Detects missing fields, vague language, and rule contradictions; produces prioritized functional requirements, acceptance criteria, safety boundaries, and I/O contracts.
3. **Human Checkpoint** — Enforces mandatory human review (`Approve`, `Request Changes`, or `Reject`) before any agent can be generated.
4. **Configuration-Driven Agent Generator & Runtime** — Builds versioned, safe `AgentConfig` artifacts (never executing arbitrary LLM-generated code) and runs them with isolated per-agent conversations.
5. **Reusable Tool Registry** — Exposes 4 sandboxed tools (`calculator`, `knowledge_search`, `data_lookup`, `datetime_tool`) with per-agent allowlists and SQLite execution audit logs.
6. **Automated Evaluation & Hybrid Judge** — Generates `>= 20` domain-specific test cases across 9 categories and scores responses via deterministic assertions + optional Live LLM Judge.
7. **Bounded Improvement Loop & Reporting** — Runs up to 2 improvement iterations by default, honestly reports real deltas (including zero-gain outcomes), and exports Markdown, JSON, CSV, and PDF reports.

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    U[User / Builder] --> I[1. Intake Interview]
    I --> G[2. Requirement Grounding]
    G --> H{3. Human Checkpoint}
    H -- Changes / Reject --> I
    H -- Approved --> AG[4. Agent Generator]
    AG --> RT[5. Agent Runtime]
    TR[(Tool Registry: Calculator, Knowledge, Data Lookup, DateTime)] <--> RT
    AG --> EG[6. Eval Dataset Generator >=20 Cases]
    EG --> EV[7. Evaluator + Hybrid Judge]
    RT --> EV
    EV --> IMP{8. Bounded Improvement Loop <=2 Iters}
    IMP -- Patch Config v+1 --> AG
    IMP -- Finalize --> REP[9. Reports: Dashboard, JSON, CSV, PDF]
    DB[(SQLite Persistence)] <--> I
    DB <--> G
    DB <--> AG
    DB <--> EV
    DB <--> REP
```

---

## 4. Technology Stack

- **Python 3.11+**
- **Streamlit** — Interactive multi-page SaaS dashboard & workflow UI
- **Pydantic v2** — Strict schemas and validation across all artifacts
- **Pandas & Plotly** — Evaluation data analysis and interactive visualizations
- **SQLite** — Persistent storage for projects, interviews, specs, agent versions, tool logs, evaluations, and reports
- **OpenAI-Compatible SDK** — Configurable live LLM integration + transparent **Offline / Simulated Mode**
- **FPDF2** — Pure-Python downloadable PDF reports
- **Pytest** — Comprehensive automated test suite

---

## 5. Project Structure

```text
agentforge-ai/
├── app.py                        # Streamlit entrypoint & 10-section navigation
├── config.py                     # Env/secrets loader & runtime defaults
├── requirements.txt
├── .env.example
├── .streamlit/config.toml
├── models/
│   ├── schemas.py                # Pydantic schemas
│   └── database.py               # SQLite repository + JSON import/export
├── core/
│   ├── llm_provider.py           # OpenAI-compatible provider + Offline Mode
│   ├── interview.py              # Module 1: Conversational intake interview
│   ├── grounding.py              # Module 2: Grounding & issue detection
│   ├── agent_generator.py        # Module 3: Config-driven agent generator
│   ├── agent_runtime.py          # Module 3: Safe multi-agent runtime
│   ├── evaluation_generator.py   # Module 5: >=20 domain test case generator
│   ├── judge.py                  # Module 6: Hybrid AI + deterministic judge
│   ├── evaluator.py              # Module 6: Test suite runner
│   ├── improvement.py            # Module 7: Bounded improvement loop
│   └── reporting.py              # Module 9: Dashboard, JSON, CSV, PDF reports
├── tools/
│   ├── base.py                   # ToolDefinition contract
│   ├── registry.py               # Permission-checked ToolRegistry & logging
│   ├── calculator.py             # Safe AST arithmetic evaluator
│   ├── knowledge_search.py       # Document/policy search
│   ├── data_lookup.py            # Approved CSV/JSON query & aggregation
│   └── datetime_tool.py          # UTC time & date-window math
├── ui/
│   ├── styles.py                 # Dark/light SaaS CSS
│   ├── components.py             # Stepper, metrics, mode banner
│   ├── dashboard.py              # Overview Dashboard & Create New Agent
│   ├── interview_ui.py           # Interview Workspace
│   ├── requirements_ui.py        # Requirements Review & Human Checkpoint
│   ├── agent_ui.py               # Agent Builder, Chat & Tool Registry
│   ├── evaluation_ui.py          # Evaluation Center & Improvement History
│   ├── reports_ui.py             # Reports & Exports
│   └── demos_ui.py               # Demo Gallery
├── demos/
│   ├── customer_support.py       # Demo 1: Customer Support Agent E2E
│   └── data_analysis.py          # Demo 2: Data Analysis Assistant E2E
├── sample_data/
│   ├── orders.csv
│   ├── support_policy.md
│   ├── sales_data.csv
│   └── analytics_glossary.md
└── tests/
```

---

## 6. Setup & Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment (optional — leave API key blank for Offline Mode)
cp .env.example .env

# 3. Launch the Streamlit application
streamlit run app.py
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AGENTFORGE_API_KEY` | `""` | OpenAI-compatible API key (blank = transparent Offline Mode) |
| `AGENTFORGE_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint URL |
| `AGENTFORGE_MODEL` | `gpt-4o-mini` | Model identifier |
| `AGENTFORGE_PROVIDER_NAME` | `openai-compatible` | Display label for configured provider |
| `AGENTFORGE_OFFLINE_MODE` | `false` | Force deterministic Offline/Demo mode |
| `AGENTFORGE_DB_PATH` | `agentforge.db` | SQLite database file path |
| `AGENTFORGE_MAX_IMPROVEMENT_ITERATIONS` | `2` | Default max improvement iterations |

---

## 7. Running the Two Demonstrations

1. Open **Demo Gallery** from the sidebar.
2. Click **Run Customer Support Demo End-to-End** (uses `orders.csv` & `support_policy.md`) or **Run Data Analysis Demo End-to-End** (uses `sales_data.csv` & `analytics_glossary.md`).
3. Both demos execute the real pipeline (interview → grounding → approval → `v1` baseline agent → 22 evaluation tests → bounded improvement loop → `v2` improved agent → final report).
4. Use **Chat with OrderCare / RevenuePulse** to interact directly with the generated agents, or inspect **Reports** to download JSON/CSV/PDF artifacts.

---

## 8. Running Automated Tests

```bash
pytest -v
```

---

## 9. Deployment on Streamlit Community Cloud

1. Push this repository to GitHub (`.env` and `*.db` are excluded via `.gitignore`).
2. In Streamlit Community Cloud, select `app.py` as the main file.
3. Add secrets under **App Settings → Secrets** if connecting a live LLM:
   ```toml
   AGENTFORGE_API_KEY = "sk-..."
   AGENTFORGE_BASE_URL = "https://api.openai.com/v1"
   AGENTFORGE_MODEL = "gpt-4o-mini"
   ```
4. If no secrets are added, the app automatically runs in transparent **Offline / Simulated Mode**.

---

## 10. Known Limitations

- **Offline / Simulated Mode**: When no LLM API key is configured, agent responses and judging rely on deterministic rule/tool pipelines rather than open-ended LLM reasoning; this is always clearly labeled in the UI and reports.
- **Ephemeral Cloud Storage**: On Streamlit Community Cloud, the local SQLite database (`agentforge.db`) resets on container rebuild unless backed by external storage; JSON export/import is provided for portability.
- **Tool Scope**: Only the 4 registered safe tools (`calculator`, `knowledge_search`, `data_lookup`, `datetime_tool`) are permitted; arbitrary shell or code execution is intentionally blocked.
