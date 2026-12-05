# FinAssist — AI-Powered Personal Finance Copilot

A RAG + tool-calling assistant for a (fictional) bank. It answers product questions from a trusted knowledge
base with citations and refusals, analyses spending, categorises expenses with ML, explains unusual
spending, and proposes account actions that only execute after explicit human confirmation. Quality is
measured by a reproducible evaluation harness.

## Demo scope and security boundary

This is an educational prototype for a fictional bank. All seeded transactions, cards, and policies are
synthetic. It is not a production banking application and must not be connected to real accounts or
real customer data. The API currently has no authentication or authorization layer: user_id is supplied
by the caller, so the user-scoping checks are demo logic, not proof of identity. The confirmation endpoint
requires a separate API call but does not establish who is making that call. Before any public or real-data
deployment, add trusted authentication, server-side identity binding, authorization, rate limiting, audit
logging, secure secret management, and security testing. See docs/security.md.

## Architecture

- FastAPI application with SQLAlchemy-backed transaction, card, ticket, and pending-action records.
- Retrieval-augmented generation over a small, fictional banking knowledge base, with citation filtering.
- Tool-calling agent with a bounded loop and a deterministic offline mock backend for tests.
- Expense categorisation using character n-gram TF-IDF and logistic regression.
- Pandas-based spend summaries, category comparisons, and heuristic anomaly detection.
- Qdrant vector store with offline hash embeddings or optional sentence-transformers embeddings.
- Human confirmation gate for card-freeze and support-ticket actions.
- Reproducible retrieval, answer, tool, latency, and ML evaluation harness.

## Key design decisions

| Decision | Why |
|---|---|
| LLM tools can only propose account-changing actions. A separate confirmation request is required. | The model itself cannot directly execute an account-changing action. |
| Numbers about a user's money come from deterministic code, not the LLM. | Avoids asking the model to calculate or invent financial totals. |
| Retrieved citation ids are checked against sources returned in that turn. | Removes citations the model did not actually receive. |
| Credential retrieval requests are refused, while policy questions about OTP/PIN handling remain answerable. | Separates secret disclosure from legitimate security education. |
| Pluggable embeddings and LLM backends. | Tests and CI can run offline; optional integrations can use real models. |

## Quick start (offline, no API key)

Use Python 3.11 or newer.

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements-dev.txt
    make test
    make eval
    make run

Open http://localhost:8000/docs for the interactive API documentation.

Example requests:

    curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"How long does NEFT take?"}'
    curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"message":"Freeze my card ending 4821"}'
    # The card remains active until the returned pending action is confirmed.
    curl -s -X POST localhost:8000/actions/<action-id>/confirm -H 'content-type: application/json' -d '{"user_id":"demo"}'
    curl -s localhost:8000/insights/demo

## Optional semantic embeddings and full stack

The default install uses the offline hash embedder. To install semantic embeddings locally, use:

    pip install -r requirements-ml.txt

This optional dependency installs PyTorch through sentence-transformers and may require a larger download.

For the container stack (Postgres + Qdrant + semantic embeddings + Anthropic):

    cp .env.example .env
    # Set LLM_BACKEND=anthropic and ANTHROPIC_API_KEY in .env
    docker compose up --build

## Evaluation

Run:

    python -m eval.run_eval

The harness measures retrieval hit@1/hit@3/MRR and false-accept rate, answer correctness, correct refusal rate,
hallucination flags, tool execution including the confirmation gate, latency p50/p95, estimated cost, and
unseen-merchant categorisation accuracy.

Read results honestly. The committed run uses the offline mock LLM and hash embeddings: it validates the
harness and pipeline, not model quality. Mock token counts and local latency are not real-provider benchmarks.
The categoriser is trained on synthetic data and its unseen-merchant score is materially lower than its
in-vocabulary score. Use independently labelled data before drawing strong conclusions.

## Project layout

    app/agent      LLM backends, tools, agent loop and guardrails
    app/analytics  monthly insights and anomaly detection
    app/data/kb    fictional product and security knowledge base
    app/ml         expense categoriser
    app/rag        chunking, embeddings, vector store and thresholded retriever
    eval/          datasets and reproducible evaluation harness
    tests/         automated tests

The bank, its product policies, and all demo data are fictional. This project is an educational engineering
prototype, not a financial service or a production-ready banking system.
