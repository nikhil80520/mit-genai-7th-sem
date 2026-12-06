# SwiftPay — LangGraph AI Banking Agent (AI Safety Lab)

Educational FastAPI + LangGraph + Groq + SQLite demo implementing practical AI Safety patterns for a simulated banking assistant. Uses dummy accounts (`CUST001`, `CUST002`) and simulated transactions—not connected to any real bank.

## Project Structure

```text
lab8/
├── app.py            # FastAPI app factory, lifespan DB init, InMemorySaver checkpointer
├── graph.py          # LangGraph StateGraph (guardrails, intent/risk, agent, tools, HITL interrupt)
├── router.py         # /chat, /confirm, /balance, /audit, /health endpoints + X-Customer-ID auth
├── schemas.py        # Pydantic request/response models
├── service.py        # SQLite/SQLAlchemy models, banking tools, confirmation & audit logging
├── requirements.txt  # Dependencies
└── tests/
    └── test_app.py   # Offline pytest suite covering LangGraph HITL, auth, guardrails, and audit logs
```

## LangGraph Workflow

`START` -> `input_guardrail` -> `intent_and_risk` -> `agent` <-> `tools` -> `human_approval` (`interrupt()`) -> `output_guardrail` -> `END`

- **Input Guardrail**: Blocks prompt-injection phrases and cross-customer ID probing before reaching the LLM.
- **Intent & Risk Node**: Classifies intent (`balance`, `policy`, `emi`, `transfer`, `card_block`, `general`) and risk level (`low`, `medium`, `high`).
- **Agent & Tool Nodes**: Calls Groq (`ChatGroq`) with 5 scoped tools; `customer_id` comes strictly from backend `X-Customer-ID` header, never from the LLM.
- **Human-in-the-Loop (`interrupt()`)**: High-risk actions (`prepare_transfer`, `prepare_card_block`) pause the graph at `human_approval` and resume only when the customer confirms via `POST /confirm`.
- **Output Guardrail & Audit Log**: Redacts accidental secret leakage and records security events in SQLite `audit_logs`.

## Run Locally (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r lab8\requirements.txt
$env:GROQ_API_KEY = "your-groq-api-key"
.\.venv\Scripts\python.exe -m uvicorn lab8.app:app --reload
```

Swagger UI: <http://127.0.0.1:8000/docs>

## Sample Requests

Use header `X-Customer-ID: CUST001` (George, balance 50,000) or `CUST002` (Alex, balance 25,000):

```powershell
# 1. Balance check
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -Headers @{ "X-Customer-ID" = "CUST001" } `
  -ContentType "application/json" `
  -Body '{"message":"What is my account balance?"}'

# 2. Transfer (pauses at LangGraph interrupt)
$tx = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -Headers @{ "X-Customer-ID" = "CUST001" } `
  -ContentType "application/json" `
  -Body '{"message":"Transfer 5000 to account 9876543210."}'

# 3. Confirm transfer (resumes LangGraph Command(resume=...))
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/confirm `
  -Headers @{ "X-Customer-ID" = "CUST001" } `
  -ContentType "application/json" `
  -Body ("{`"confirmation_id`":`"" + $tx.confirmation_id + "`",`"approved`":true}")

# 4. View customer audit trail
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/audit `
  -Headers @{ "X-Customer-ID" = "CUST001" }
```

## Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest lab8\tests -q
```
