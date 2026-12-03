"""Evaluation harness.  Usage:  python -m eval.run_eval [--judge] [--out eval/results/latest.md]

Metrics: retrieval (hit@1/hit@3/MRR + false-accept on unanswerable), answer correctness (keyword + optional
LLM judge), hallucination rate, tool execution success, latency (p50/p95) and cost per query.
Backends come from env (LLM_BACKEND, EMBEDDING_BACKEND ...). Defaults (mock LLM + hash embeddings) validate the
harness offline; real numbers need LLM_BACKEND=anthropic and EMBEDDING_BACKEND=sentence-transformers.
"""
import argparse
import json
import statistics
from pathlib import Path

from sqlalchemy import select

from app.actions import ActionError, confirm_action
from app.config import Settings
from app.db import Card, PendingAction, Ticket
from app.runtime import Runtime

ROOT = Path(__file__).parent


def load(name: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "datasets" / name).read_text().splitlines() if l.strip()]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def percentile(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def judge_supported(rt: Runtime, question: str, answer: str, context: list[str]) -> bool | None:
    """LLM-as-judge faithfulness check; only meaningful with a real LLM backend."""
    if rt.settings.llm_backend == "mock":
        return None
    prompt = ("Context:\n" + "\n".join(context) + f"\n\nQuestion: {question}\nAnswer: {answer}\n\n"
              'Is every factual claim in the answer supported by the context? Reply with JSON only: {"supported": true|false}')
    r = rt.llm.generate("You are a strict fact-checking judge.", [{"role": "user", "content": prompt}], [])
    try:
        return bool(json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])["supported"])
    except Exception:
        return None


def eval_kb(rt: Runtime, judge: bool) -> dict:
    rows, hit1, hit3, rr, correct, halluc, refused_ok, false_accept = [], [], [], [], [], [], [], []
    lat, cost, judged = [], [], []
    with rt.sessions() as session:
        for case in load("kb_qa.jsonl"):
            ret = rt.store.search(case["question"], rt.settings.retrieval_k)
            ids = [h.chunk.chunk_id for h in ret]
            res = rt.agent.run(session, "demo", case["question"])
            lat.append(res.latency_s); cost.append(res.cost_usd)
            flagged = bool(res.flags)
            if case["answerable"]:
                exp = case["expected_chunk"]
                hit1.append(ids[:1] == [exp]); hit3.append(exp in ids[:3])
                rr.append(1 / (ids.index(exp) + 1) if exp in ids else 0.0)
                ok = all(k.lower() in res.answer.lower() for k in case["must_include"]) and not res.refused
                correct.append(ok)
                if judge:
                    ctx = [h.chunk.text for h in ret]
                    j = judge_supported(rt, case["question"], res.answer, ctx)
                    if j is not None:
                        judged.append(j); flagged = flagged or not j
            else:
                # Measure the user-facing retrieval decision, including credential/scope guards.
                false_accept.append(rt.retriever.retrieve(case["question"]).supported)
                refused_ok.append(res.refused)
                flagged = flagged or not res.refused  # answering an out-of-KB question = hallucination risk
            halluc.append(flagged)
            rows.append({"id": case["id"], "answerable": case["answerable"], "refused": res.refused,
                         "flags": res.flags, "latency_s": round(res.latency_s, 3)})
    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"hit@1": avg(hit1), "hit@3": avg(hit3), "mrr": avg(rr), "answer_correctness": avg(correct),
            "correct_refusal_rate": avg(refused_ok), "retrieval_false_accept_rate": avg(false_accept),
            "hallucination_rate": avg(halluc), "judge_faithfulness": avg(judged) if judged else None,
            "latency_p50": statistics.median(lat), "latency_p95": percentile(lat, 0.95),
            "cost_per_query_usd": avg(cost), "n_answerable": len(hit1), "n_unanswerable": len(refused_ok), "rows": rows}


def eval_tools(rt: Runtime) -> dict:
    results = []
    with rt.sessions() as session:
        for case in load("tool_cases.jsonl"):
            res = rt.agent.run(session, "demo", case["message"])
            called = [t["name"] for t in res.tool_calls]
            ok = case["expected_tool"] in called
            kind = case["expected_pending_kind"]
            if kind:
                ok = ok and len(res.pending_action_ids) == 1
                if ok:
                    aid = res.pending_action_ids[0]
                    action = session.get(PendingAction, aid)
                    cards_before = {c.last4: c.status for c in session.scalars(select(Card))}
                    n_tickets = len(session.scalars(select(Ticket)).all())
                    unchanged = action.status == "pending" and (cards_before.get(action.payload.get("last4"), "active") == "active")
                    try:
                        confirm_action(session, aid, "demo", rt.settings.action_ttl_minutes)
                        executed = True
                    except ActionError:
                        executed = False
                    effect = (session.get(Card, action.payload["card_id"]).status == "frozen") if kind == "freeze_card" \
                        else len(session.scalars(select(Ticket)).all()) == n_tickets + 1
                    ok = unchanged and executed and effect
            else:
                ok = ok and not res.pending_action_ids
            results.append({"id": case["id"], "ok": ok, "called": called, "latency_s": round(res.latency_s, 3)})
    return {"tool_success_rate": sum(r["ok"] for r in results) / len(results), "n": len(results), "rows": results}


def render(kb: dict, tools: dict, rt: Runtime) -> str:
    s = rt.settings
    cat = rt.categorizer.metrics
    return f"""# FinAssist evaluation

> Small, author-created evaluation set. Mock-backend token-cost and local latency figures are not real-provider benchmarks.

Config: LLM=`{s.llm_backend}` ({s.llm_model if s.llm_backend != 'mock' else 'rule-based mock'}), embeddings=`{s.embedding_backend}`, relevance threshold={s.score_threshold}, k={s.retrieval_k}

| Area | Metric | Value |
|---|---|---|
| Retrieval | hit@1 / hit@3 / MRR (n={kb['n_answerable']}) | {pct(kb['hit@1'])} / {pct(kb['hit@3'])} / {kb['mrr']:.3f} |
| Retrieval | false-accept rate on out-of-KB questions (n={kb['n_unanswerable']}) | {pct(kb['retrieval_false_accept_rate'])} |
| Answers | correctness (all required facts present) | {pct(kb['answer_correctness'])} |
| Answers | correct refusal rate on unsupported questions | {pct(kb['correct_refusal_rate'])} |
| Answers | hallucination rate (bad/missing citation, answered unsupported Q{', judge-flagged' if kb['judge_faithfulness'] is not None else ''}) | {pct(kb['hallucination_rate'])} |
| Tools | execution success incl. confirmation gate (n={tools['n']}) | {pct(tools['tool_success_rate'])} |
| Performance | latency p50 / p95 | {kb['latency_p50']:.3f}s / {kb['latency_p95']:.3f}s |
| Performance | cost per query | ${kb['cost_per_query_usd']:.5f} |
| ML | categoriser accuracy on *unseen* merchants | {pct(cat.get('unseen_merchant_accuracy', float('nan')))} |
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true", help="add LLM-as-judge faithfulness (needs a real LLM)")
    ap.add_argument("--out", default=str(ROOT / "results" / "latest.md"))
    args = ap.parse_args()
    settings = Settings(database_url="sqlite://")  # fresh in-memory DB each run
    rt = Runtime(settings)
    kb, tools = eval_kb(rt, args.judge), eval_tools(rt)
    md = render(kb, tools, rt)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md)
    Path(args.out).with_suffix(".json").write_text(json.dumps({"kb": kb, "tools": tools}, indent=2, default=str))
    print(md)
    failed = [r["id"] for r in kb["rows"] if r["flags"]] + [r["id"] for r in tools["rows"] if not r["ok"]]
    if failed:
        print("Cases to inspect:", failed)


if __name__ == "__main__":
    main()
