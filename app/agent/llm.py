"""LLM abstraction. ``AnthropicLLM`` is the real backend; ``MockLLM`` is a deterministic,
rule-based stand-in so tests, CI and the eval harness run offline."""
import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from app.config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    blocks: list[dict] = field(default_factory=list)  # assistant content blocks, re-sent next turn
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class AnthropicLLM:
    def __init__(self, settings: Settings) -> None:
        import anthropic

        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required when LLM_BACKEND=anthropic")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model, self.max_tokens, self.temperature = settings.llm_model, settings.llm_max_tokens, settings.llm_temperature

    def generate(self, system, messages, tools) -> LLMResponse:
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self.client.messages.create(**kwargs)
        text, calls, blocks = [], [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return LLMResponse("".join(text), calls, blocks, resp.usage.input_tokens, resp.usage.output_tokens)


_REFUSAL = ("I don't have reliable information on that in my knowledge base, so I'd rather not guess. "
            "I can raise a support ticket so a human can help - want me to?")


class MockLLM:
    """Keyword router + extractive answerer. Not smart - it exists to exercise the whole pipeline offline."""

    def generate(self, system, messages, tools) -> LLMResponse:
        last = messages[-1]
        if isinstance(last["content"], list) and last["content"] and last["content"][0].get("type") == "tool_result":
            text = self._answer(json.loads(last["content"][0]["content"]), self._question(messages))
            return self._resp(text, messages)
        q = last["content"] if isinstance(last["content"], str) else ""
        ql = q.lower()
        digits = re.search(r"\b(\d{4})\b", q)
        if "freeze" in ql or "block my card" in ql:
            if not digits:
                return self._resp("Which card should I freeze? Please give me the last 4 digits.", messages)
            return self._call("request_card_freeze", {"card_last4": digits.group(1), "reason": q}, messages)
        if re.search(r"\b(ticket|complaint)\b", ql) and re.search(r"\b(raise|open|create|file|log)\b", ql):
            subject = re.sub(r"(?i)^(please )?(raise|open|create|file|log) (a |an )?(support )?(ticket|complaint)( ticket)?( about| for|:)?\s*", "", q).strip() or "Support request"
            return self._call("request_support_ticket", {"subject": subject[:100], "description": q}, messages)
        if re.search(r"unusual|anomal|strange|suspicious|spike", ql):
            return self._call("explain_unusual_spending", {}, messages)
        if re.search(r"categori[sz]e", ql):
            m = re.search(r"['\"“](.+?)['\"”]", q)
            return self._call("categorize_expense", {"description": m.group(1) if m else q}, messages)
        if re.search(r"\b(i spent|did i spend|my spending|spending summary|monthly|insights?|how much .* spen[dt])\b", ql):
            return self._call("get_monthly_insights", {}, messages)
        return self._call("search_knowledge_base", {"query": q}, messages)

    @staticmethod
    def _question(messages):
        for m in reversed(messages):
            if m["role"] == "user" and isinstance(m["content"], str):
                return m["content"]
        return ""

    def _call(self, name, args, messages):
        cid = f"mock_{len(messages)}"
        return self._resp("", messages, [ToolCall(cid, name, args)])

    def _resp(self, text, messages, calls=None):
        calls = calls or []
        blocks = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in calls]
        return LLMResponse(text, calls, blocks, input_tokens=sum(len(str(m["content"])) for m in messages) // 4,
                           output_tokens=max(1, len(text) // 4))

    def _answer(self, r: dict, question: str) -> str:
        if "error" in r:
            return f"Sorry - {r['error']}"
        if "supported" in r:  # knowledge base
            if not r["supported"]:
                return _REFUSAL
            top = r["results"][0]
            return f"{top['text']} [{top['id']}]"
        if r.get("status") == "awaiting_confirmation":
            return f"{r['message']} (action {r['action_id']})"
        if "anomalies" in r:
            if not r["anomalies"]:
                return f"Nothing looks unusual in {r['month']}."
            return f"Here's what stood out in {r['month']}:\n" + "\n".join(f"- {a['title']}: {a['explanation']}" for a in r["anomalies"])
        if "by_category" in r:
            cats = ", ".join(f"{c['category']} ₹{c['spend']:,.0f}" for c in r["by_category"][:4])
            return f"In {r['month']} you spent ₹{r['total_spend']:,.0f} and earned ₹{r['total_income']:,.0f}. Top categories: {cats}."
        if "category" in r:
            return f"I'd categorise that as {r['category']} (confidence {r['confidence']:.0%})."
        return "Done."


def get_llm(settings: Settings) -> LLM:
    return AnthropicLLM(settings) if settings.llm_backend == "anthropic" else MockLLM()
