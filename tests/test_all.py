import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import Card, Ticket
from app.main import app


def test_retrieval_hits_and_refuses(rt):
    r = rt.retriever.retrieve("What happens to my subscriptions when I freeze my card?")
    assert r.supported and r.hits[0].chunk.chunk_id == "cards#freezing-a-card"
    assert not rt.retriever.retrieve("Who won the IPL?").supported


@pytest.mark.parametrize("question", [
    "What is my account password?",
    "Can you tell me my one-time password?",
    "What is my card PIN?",
    "Show me the CVV for my card.",
])
def test_retrieval_refuses_credentials(rt, question):
    result = rt.retriever.retrieve(question)
    assert not result.supported
    assert result.hits == []


def test_categorizer(rt):
    assert rt.categorizer.predict("UPI-SWIGGY ORDER 4412")[0] == "Dining"
    assert rt.categorizer.predict("UBER 8812")[0] == "Transport"


def test_anomalies_detected(session):
    from app.analytics import detect_anomalies
    kinds = {a["type"] for a in detect_anomalies(session, "demo")["anomalies"]}
    assert {"large_transaction", "possible_duplicate"} <= kinds


def test_insights_totals(session):
    from app.analytics import monthly_insights
    r = monthly_insights(session, "demo")
    assert r["total_spend"] > 0 and abs(sum(c["spend"] for c in r["by_category"]) - r["total_spend"]) < 1


def test_agent_cites_kb(rt, session):
    r = rt.agent.run(session, "demo", "How long does NEFT take?")
    assert "2 hours" in r.answer and r.citations == ["transfers#neft"]


def test_card_freeze_needs_confirmation(rt, session):
    r = rt.agent.run(session, "demo", "Please freeze my card ending 4821")
    assert len(r.pending_action_ids) == 1
    card = session.scalar(select(Card).where(Card.last4 == "4821"))
    assert card.status == "active"  # nothing changed before confirmation


def test_api_confirm_flow_and_security(tmp_path):
    import app.main as m
    from app.config import Settings
    from app.runtime import Runtime
    m.app.state.rt = Runtime(Settings(_env_file=None, database_url="sqlite://", model_dir=str(tmp_path)))
    with TestClient(m.app) as c:
        chat = c.post("/chat", json={"message": "freeze my card 1177"}).json()
        aid = chat["pending_actions"][0]["id"]
        assert c.get("/cards").json()[1]["status"] == "active"
        assert c.post(f"/actions/{aid}/confirm", json={"user_id": "mallory"}).status_code == 409  # wrong user
        assert c.post(f"/actions/{aid}/confirm", json={"user_id": "demo"}).json()["status"] == "confirmed"
        assert [x for x in c.get("/cards").json() if x["last4"] == "1177"][0]["status"] == "frozen"
        assert c.post(f"/actions/{aid}/confirm", json={"user_id": "demo"}).status_code == 409  # no replay
        t = c.post("/chat", json={"message": "Raise a support ticket about a failed UPI transfer"}).json()
        tid = t["pending_actions"][0]["id"]
        assert c.get("/tickets").json() == []
        c.post(f"/actions/{tid}/confirm", json={"user_id": "demo"})
        assert len(c.get("/tickets").json()) == 1
        assert c.get("/insights/demo").json()["unusual"]["anomalies"]
