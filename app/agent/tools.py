"""Tools exposed to the LLM.

SAFETY DESIGN: the model can only *propose* account-changing actions (``request_*`` tools create a
``PendingAction`` row). There is deliberately no tool that executes one - execution happens only via
the ``/actions/{id}/confirm`` endpoint, which a human must call. The LLM cannot confirm on its own.
"""
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import analytics
from app.db import Card, PendingAction
from app.ml.categorizer import Categorizer
from app.rag.retriever import Retriever

TOOL_SPECS = [
    {"name": "search_knowledge_base",
     "description": "Search the trusted FinAssist knowledge base for product, fee, limit, policy and how-to answers about "
                    "cards, transfers, currency exchange, disputes, security and support. Always use this for such questions.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "get_monthly_insights",
     "description": "Spending summary for the user: totals, category breakdown, month-over-month change, top merchants.",
     "input_schema": {"type": "object", "properties": {"month": {"type": "string", "description": "YYYY-MM; omit for latest month"}}}},
    {"name": "explain_unusual_spending",
     "description": "Detect and explain unusual spending (category spikes, very large purchases, duplicate charges).",
     "input_schema": {"type": "object", "properties": {"month": {"type": "string", "description": "YYYY-MM; omit for latest month"}}}},
    {"name": "categorize_expense",
     "description": "Predict the spending category of a raw transaction description using the ML categoriser.",
     "input_schema": {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}},
    {"name": "request_card_freeze",
     "description": "PROPOSE freezing one of the user's cards. Does NOT freeze anything - the user must confirm separately.",
     "input_schema": {"type": "object", "properties": {"card_last4": {"type": "string"}, "reason": {"type": "string"}},
                      "required": ["card_last4"]}},
    {"name": "request_support_ticket",
     "description": "PROPOSE creating a support ticket. Does NOT create it - the user must confirm separately.",
     "input_schema": {"type": "object", "properties": {"subject": {"type": "string"}, "description": {"type": "string"}},
                      "required": ["subject", "description"]}},
]


@dataclass
class ToolContext:
    session: Session
    user_id: str
    retriever: Retriever
    categorizer: Categorizer
    retrieved_ids: set[str] = field(default_factory=set)
    pending_ids: list[str] = field(default_factory=list)
    kb_supported: bool | None = None


def _propose(ctx: ToolContext, kind: str, payload: dict, summary: str) -> dict:
    action = PendingAction(user_id=ctx.user_id, kind=kind, payload=payload, summary=summary)
    ctx.session.add(action)
    ctx.session.commit()
    ctx.pending_ids.append(action.id)
    return {"status": "awaiting_confirmation", "action_id": action.id,
            "message": f"I've prepared this action: {summary}. Nothing has changed yet - please confirm to proceed."}


def execute_tool(name: str, args: dict, ctx: ToolContext) -> dict:
    try:
        if name == "search_knowledge_base":
            res = ctx.retriever.retrieve(str(args.get("query", "")))
            ctx.kb_supported = res.supported
            ctx.retrieved_ids |= {h.chunk.chunk_id for h in res.hits}
            if not res.supported:
                return {"supported": False, "results": [],
                        "instruction": "No sufficiently relevant source found. Say you don't have this information; do not guess."}
            return {"supported": True,
                    "results": [{"id": h.chunk.chunk_id, "title": h.chunk.title, "section": h.chunk.section,
                                 "text": h.chunk.text, "score": round(h.score, 3)} for h in res.hits],
                    "instruction": "Answer only from these results and cite ids like [cards#freezing-a-card]."}
        if name == "get_monthly_insights":
            return analytics.monthly_insights(ctx.session, ctx.user_id, args.get("month"))
        if name == "explain_unusual_spending":
            return analytics.detect_anomalies(ctx.session, ctx.user_id, args.get("month"))
        if name == "categorize_expense":
            label, conf = ctx.categorizer.predict(str(args["description"]))
            return {"description": args["description"], "category": label, "confidence": round(conf, 3)}
        if name == "request_card_freeze":
            card = ctx.session.scalar(select(Card).where(Card.user_id == ctx.user_id, Card.last4 == str(args["card_last4"])))
            if card is None:
                return {"error": f"No card ending {args['card_last4']} found on your account."}
            if card.status == "frozen":
                return {"error": f"The card ending {card.last4} is already frozen."}
            return _propose(ctx, "freeze_card", {"card_id": card.id, "last4": card.last4, "reason": args.get("reason", "")},
                            f"Freeze {card.kind} card ending {card.last4}")
        if name == "request_support_ticket":
            return _propose(ctx, "create_ticket", {"subject": args["subject"], "body": args["description"]},
                            f"Create support ticket: \"{str(args['subject'])[:80]}\"")
        return {"error": f"Unknown tool {name}"}
    except Exception as exc:  # tool failures must never crash the agent loop
        return {"error": f"Tool {name} failed: {exc}"}
