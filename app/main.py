from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app import analytics
from app.actions import ActionError, cancel_action, confirm_action
from app.config import Settings
from app.db import Card, PendingAction, Ticket, Transaction
from app.runtime import Runtime
from app.services import add_transaction


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "rt"):
        app.state.rt = Runtime(Settings())
    yield


app = FastAPI(title="FinAssist", version="1.0.0", lifespan=lifespan)


def get_session(request: Request):
    with request.app.state.rt.sessions() as session:
        yield session


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    user_id: str = Field(default="demo", min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)


class ActionRequest(BaseModel):
    user_id: str = Field(default="demo", min_length=1, max_length=64)


class TxnIn(BaseModel):
    user_id: str = Field(default="demo", min_length=1, max_length=64)
    txn_date: date
    description: str = Field(min_length=1, max_length=255)
    # Negative = outgoing spend; positive = incoming income. Reject NaN and infinity.
    amount: float = Field(allow_inf_nan=False)


def _action_dict(a: PendingAction) -> dict:
    return {"id": a.id, "kind": a.kind, "summary": a.summary, "status": a.status}


@app.get("/health")
def health(request: Request):
    rt: Runtime = request.app.state.rt
    return {"status": "ok", "kb_chunks": rt.n_chunks, "llm_backend": rt.settings.llm_backend,
            "embedding_backend": rt.settings.embedding_backend}


@app.post("/chat")
def chat(req: ChatRequest, request: Request, session=Depends(get_session)):
    rt: Runtime = request.app.state.rt
    r = rt.agent.run(session, req.user_id, req.message, [m.model_dump() for m in req.history])
    pending = [_action_dict(session.get(PendingAction, i)) for i in r.pending_action_ids]
    return {"answer": r.answer, "citations": r.citations, "pending_actions": pending, "refused": r.refused,
            "flags": r.flags, "tool_calls": r.tool_calls,
            "metrics": {"latency_s": round(r.latency_s, 3), "input_tokens": r.input_tokens,
                        "output_tokens": r.output_tokens, "cost_usd": round(r.cost_usd, 6)}}


@app.post("/actions/{action_id}/confirm")
def confirm(action_id: str, req: ActionRequest, request: Request, session=Depends(get_session)):
    try:
        a = confirm_action(session, action_id, req.user_id, request.app.state.rt.settings.action_ttl_minutes)
    except ActionError as e:
        raise HTTPException(409, str(e))
    return _action_dict(a)


@app.post("/actions/{action_id}/cancel")
def cancel(action_id: str, req: ActionRequest, session=Depends(get_session)):
    try:
        return _action_dict(cancel_action(session, action_id, req.user_id))
    except ActionError as e:
        raise HTTPException(409, str(e))


@app.get("/insights/{user_id}")
def insights(user_id: str, month: str | None = None, session=Depends(get_session)):
    return {"summary": analytics.monthly_insights(session, user_id, month),
            "unusual": analytics.detect_anomalies(session, user_id, month)}


@app.get("/transactions")
def transactions(
    user_id: str = Query(default="demo", min_length=1, max_length=64),
    limit: int = Query(default=50, ge=1, le=500),
    session=Depends(get_session),
):
    rows = session.scalars(select(Transaction).where(Transaction.user_id == user_id)
                           .order_by(Transaction.txn_date.desc(), Transaction.id.desc()).limit(limit)).all()
    return [{"id": t.id, "date": t.txn_date, "description": t.description, "amount": t.amount,
             "category": t.category, "category_confidence": round(t.category_confidence, 3)} for t in rows]


@app.post("/transactions", status_code=201)
def create_transaction(t: TxnIn, request: Request, session=Depends(get_session)):
    txn = add_transaction(session, request.app.state.rt.categorizer, t.user_id, t.txn_date, t.description, t.amount)
    session.commit()
    return {"id": txn.id, "category": txn.category, "confidence": round(txn.category_confidence, 3)}


@app.get("/cards")
def cards(user_id: str = "demo", session=Depends(get_session)):
    return [{"last4": c.last4, "kind": c.kind, "status": c.status}
            for c in session.scalars(select(Card).where(Card.user_id == user_id))]


@app.get("/tickets")
def tickets(user_id: str = "demo", session=Depends(get_session)):
    return [{"id": t.id, "subject": t.subject, "status": t.status}
            for t in session.scalars(select(Ticket).where(Ticket.user_id == user_id))]
