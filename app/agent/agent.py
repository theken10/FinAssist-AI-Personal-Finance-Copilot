import json
import re
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.agent.llm import LLM
from app.agent.tools import TOOL_SPECS, ToolContext, execute_tool
from app.config import Settings
from app.ml.categorizer import Categorizer
from app.rag.retriever import Retriever

SYSTEM_PROMPT = """You are FinAssist, a personal finance assistant for a demo bank.

Rules:
1. For any question about products, fees, limits, timelines or policies, call search_knowledge_base and answer ONLY from the returned results. Cite every factual claim with its source id in square brackets, e.g. [cards#freezing-a-card].
2. If the search returns supported=false, say you don't have reliable information and offer to raise a support ticket. Never guess or use outside knowledge for product facts.
3. For anything about the user's own spending, call get_monthly_insights or explain_unusual_spending. State only numbers those tools return.
4. Account-changing actions (freezing a card, creating a ticket) can only be PROPOSED with request_* tools. They are not executed until the user confirms separately. Never say an action is done; say it is awaiting confirmation. If the card is ambiguous, ask which one.
5. You are not a financial adviser: decline investment, tax or legal recommendations and questions unrelated to the user's banking.
6. Be concise and friendly."""

MAX_STEPS = 4
_CITE = re.compile(r"\[([a-z0-9\-]+#[a-z0-9\-]+)\]")


@dataclass
class AgentResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    pending_action_ids: list[str] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    kb_supported: bool | None = None
    refused: bool = False
    flags: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


class Agent:
    def __init__(self, llm: LLM, retriever: Retriever, categorizer: Categorizer, settings: Settings) -> None:
        self.llm, self.retriever, self.categorizer, self.s = llm, retriever, categorizer, settings

    def run(self, session: Session, user_id: str, message: str, history: list[dict] | None = None) -> AgentResult:
        t0 = time.perf_counter()
        msgs = [{"role": h["role"], "content": h["content"]} for h in (history or [])]
        msgs.append({"role": "user", "content": message})
        ctx = ToolContext(session, user_id, self.retriever, self.categorizer)
        res = AgentResult(answer="")
        final = ""
        for _ in range(MAX_STEPS):
            r = self.llm.generate(SYSTEM_PROMPT, msgs, TOOL_SPECS)
            res.input_tokens += r.input_tokens
            res.output_tokens += r.output_tokens
            if not r.tool_calls:
                final = r.text
                break
            msgs.append({"role": "assistant", "content": r.blocks})
            results = []
            for call in r.tool_calls:
                ts = time.perf_counter()
                out = execute_tool(call.name, call.args, ctx)
                res.tool_calls.append({"name": call.name, "args": call.args, "ok": "error" not in out,
                                       "latency_s": round(time.perf_counter() - ts, 4)})
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(out, default=str)})
            msgs.append({"role": "user", "content": results})
        else:
            final = "Sorry, I couldn't complete that request. Please try rephrasing."
            res.flags.append("max_steps_exceeded")

        # Guardrails: only citations that were actually retrieved this turn survive.
        cited = _CITE.findall(final)
        bad = [c for c in cited if c not in ctx.retrieved_ids]
        if bad:
            res.flags.append("invalid_citation")
            for c in bad:
                final = final.replace(f"[{c}]", "")
        res.citations = [c for c in dict.fromkeys(cited) if c in ctx.retrieved_ids]
        res.answer = final.strip()
        res.pending_action_ids = list(ctx.pending_ids)
        res.retrieved_ids = sorted(ctx.retrieved_ids)
        res.kb_supported = ctx.kb_supported
        res.refused = ctx.kb_supported is False
        if ctx.kb_supported and not res.citations:
            res.flags.append("uncited_kb_answer")
        res.cost_usd = (res.input_tokens * self.s.price_in_per_mtok + res.output_tokens * self.s.price_out_per_mtok) / 1e6
        res.latency_s = time.perf_counter() - t0
        return res
