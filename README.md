# FinAssist — AI-Powered Personal Finance Copilot

A RAG + tool-calling assistant for a (fictional) bank. It answers product questions from a trusted knowledge
base **with citations and refusals**, analyses spending, categorises expenses with ML, explains unusual
spending, and proposes account actions that **only execute after explicit human confirmation**. Quality is
measured by a reproducible evaluation harness.

## Demo scope and security boundary

This is an educational prototype for a fictional bank. All seeded transactions, cards, and policies are
synthetic. **It is not a production banking application and must not be connected to real accounts or
real customer data.** The API currently has no authentication or authorization layer: `user_id` is supplied
by the caller, so the user-scoping checks are demo logic, not proof of identity. The confirmation endpoint
requires a separate API call but does not establish who is making that call. Before any public or real-data
deployment, add trusted authentication, server-side identity binding, authorization, rate limiting, audit
logging, secure secret management, and security testing.

## Architecture

```mermaid
flowchart LR
  U[User] -->|/chat| API[FastAPI]
  API --> AG[Agent loop<br/>LLM + tools]
  AG -->|search_knowledge_base| RAG[Retriever<br/>threshold + citations]
  RAG --> Q[(Qdrant)]
  AG -->|insights / anomalies| AN[Pandas analytics]
  AG -->|categorize_expense| ML[TF-IDF + LogReg]
  AN --> PG[(PostgreSQL)]
  AG -->|request_* proposes| PA[(pending_actions)]
  U -->|/actions/id/confirm| API --> EX[Execute freeze / ticket]
  EX --> PG
```

## Key design decisions

| Decision | Why |
|---|---|
| **LLM can only *propose* actions.** `request_card_freeze` / `request_support_ticket` write a `pending_actions` row; a separate API call is required to confirm it. The demo checks a caller-supplied `user_id`, but has no authentication, so this is not a production security control. | The model itself cannot directly execute an account-changing action. |
| **Numbers about the user's money come from deterministic code**, not the LLM. | No hallucinated figures; anomaly explanations carry evidence. |
| **Citation guard and credential refusal**: cited ids not retrieved in that turn are stripped and flagged; password, PIN, OTP, CVV and similar credential requests are refused before retrieval. Other retrieval uses a relevance threshold. | Reduces unsupported answers and avoids handling authentication secrets. |
| Chunk id = `doc#section` | Stable, human-readable citation keys and exact retrieval labels for eval. |
| Pluggable embeddings / LLM (`hash`/`sentence-transformers`, `mock`/`anthropic`) | Tests and CI run offline; the optional integration path can use real models. |

> Orchestration is an explicit tool-calling loop (`app/agent/agent.py`) rather than LangChain/LangGraph, to keep the
> control flow auditable. It maps 1:1 onto a LangGraph graph (agent node ⇄ tools node) if you want to port it.

## Quick start (offline, no API key)

```bash
pip install -r requirements-dev.txt
make test          # pytest
make eval          # writes eval/results/latest.md
make run           # http://localhost:8000/docs
```
```bash
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"How long does NEFT take?"}'
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"Freeze my card ending 4821"}'
# -> pending_actions[0].id, card still active. Then:
curl -s -X POST localhost:8000/actions/<id>/confirm -H 'content-type: application/json' -d '{"user_id":"demo"}'
curl -s localhost:8000/insights/demo
```

## Optional semantic embeddings and full stack

The default install uses the offline hash embedder. To install real semantic embeddings locally, use
`pip install -r requirements-ml.txt` (this pulls in PyTorch through `sentence-transformers`).

For the container stack (Postgres + Qdrant + semantic embeddings + Claude):

```bash
cp .env.example .env     # set LLM_BACKEND=anthropic and ANTHROPIC_API_KEY
docker compose up --build
```

## Evaluation

`python -m eval.run_eval [--judge]` computes: retrieval hit@1/hit@3/MRR and false-accept rate, answer
correctness (required-fact check, plus optional LLM-as-judge faithfulness), hallucination rate, tool execution
success *including* the confirmation gate, latency p50/p95 and cost per query. Datasets: `eval/datasets/`.
See [`eval/results/latest.md`](eval/results/latest.md) for the most recent run.

**Read results honestly.** The committed run uses the offline `mock` LLM and lexical `hash` embeddings: it validates
the harness and pipeline, not model quality. The mock's character-based token estimate means the displayed cost/query
and latency are not real-provider measurements. Re-run with `LLM_BACKEND=anthropic EMBEDDING_BACKEND=sentence-transformers`
and report those results separately. The categoriser is trained on synthetic data and scores ~46% on merchants it has never
seen (in-vocabulary merchants are classified near-perfectly) — real labelled transactions or semantic features would help.
The datasets are small and written by the project author; extend them and use independent test data before drawing
strong conclusions.

## Project layout
```
app/rag        chunking, embeddings, Qdrant store, thresholded retriever
app/ml         expense categoriser
app/agent      LLM backends, tools, agent loop + guardrails
app/analytics  monthly insights + anomaly detection
app/actions.py confirmation gate                        eval/            datasets + harness
app/data/kb   fictional product knowledge base (markdown)
```
Demo data is synthetic; the bank and its policies are fictional.
