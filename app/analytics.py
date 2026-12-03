"""Deterministic spend analytics. Every number the assistant states about a user's money
comes from here, never from the LLM."""
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import Transaction


def _df(session: Session, user_id: str) -> pd.DataFrame:
    rows = session.execute(select(Transaction).where(Transaction.user_id == user_id)).scalars().all()
    df = pd.DataFrame([{"id": t.id, "date": pd.Timestamp(t.txn_date), "merchant": t.merchant,
                        "description": t.description, "amount": t.amount, "category": t.category} for t in rows])
    if df.empty:
        return df
    df["month"] = df["date"].dt.strftime("%Y-%m")
    return df


def _resolve_month(df: pd.DataFrame, month: str | None) -> str | None:
    if df.empty:
        return None
    return month or sorted(df["month"].unique())[-1]


def _inr(x: float) -> str:
    return f"₹{x:,.0f}"


def monthly_insights(session: Session, user_id: str, month: str | None = None) -> dict:
    df = _df(session, user_id)
    month = _resolve_month(df, month)
    if month is None or month not in set(df["month"]):
        return {"error": f"No transactions found for {month or 'this user'}."}
    cur = df[df.month == month]
    spend = cur[(cur.amount < 0)]
    income = float(cur[cur.amount > 0].amount.sum())
    total = float(-spend.amount.sum())
    months = sorted(df.month.unique())
    prev_month = months[months.index(month) - 1] if months.index(month) > 0 else None
    prev_spend = df[(df.month == prev_month) & (df.amount < 0)] if prev_month else df.iloc[0:0]
    prev_by_cat = (-prev_spend.groupby("category").amount.sum()).to_dict()

    cats = []
    for cat, v in (-spend.groupby("category").amount.sum()).sort_values(ascending=False).items():
        p = prev_by_cat.get(cat)
        cats.append({"category": cat, "spend": round(float(v), 2), "share_pct": round(100 * v / total, 1) if total else 0,
                     "vs_previous_month_pct": round(100 * (v - p) / p, 1) if p else None})
    top = (-spend.groupby("merchant").amount.sum()).sort_values(ascending=False).head(5)
    return {
        "month": month, "currency": "INR", "total_spend": round(total, 2), "total_income": round(income, 2),
        "savings_rate_pct": round(100 * (income - total) / income, 1) if income else None,
        "previous_month": prev_month, "previous_month_spend": round(float(-prev_spend.amount.sum()), 2) if prev_month else None,
        "by_category": cats, "top_merchants": [{"merchant": k, "spend": round(float(v), 2)} for k, v in top.items()],
    }


def detect_anomalies(session: Session, user_id: str, month: str | None = None) -> dict:
    df = _df(session, user_id)
    month = _resolve_month(df, month)
    if month is None or month not in set(df["month"]):
        return {"month": month, "anomalies": [], "error": "No transactions found."}
    debits = df[df.amount < 0].copy()
    debits["spend"] = -debits.amount
    cur = debits[debits.month == month]
    hist = debits[debits.month < month]
    out: list[dict] = []

    # 1. Category spikes vs. the user's own history (needs >= 2 prior months)
    monthly = hist.groupby(["category", "month"]).spend.sum().reset_index()
    for cat, v in cur.groupby("category").spend.sum().items():
        h = monthly[monthly.category == cat].spend
        if len(h) >= 2 and v > h.mean() + 2 * h.std(ddof=0) and v > 1.3 * h.mean():
            out.append({"type": "category_spike", "severity": "medium", "category": cat,
                        "title": f"{cat} spending spike",
                        "explanation": f"{cat} spend was {_inr(v)} this month versus a typical {_inr(h.mean())} "
                                       f"(average of {len(h)} prior months), {100 * (v - h.mean()) / h.mean():.0f}% higher.",
                        "evidence": {"month_spend": round(float(v), 2), "avg_prior": round(float(h.mean()), 2)}})

    # 2. Unusually large single transactions relative to the category's normal size
    for _, t in cur.iterrows():
        base = debits[(debits.category == t.category) & (debits.id != t.id)].spend
        if len(base) >= 5 and t.spend >= 3000 and t.spend > 4 * base.median():
            out.append({"type": "large_transaction", "severity": "high", "transaction_id": int(t.id),
                        "title": f"Unusually large {t.category} purchase",
                        "explanation": f"{_inr(t.spend)} at {t.merchant} on {t.date:%d %b} is {t.spend / base.median():.0f}x "
                                       f"your median {t.category} transaction ({_inr(base.median())}).",
                        "evidence": {"amount": round(float(t.spend), 2), "category_median": round(float(base.median()), 2)}})

    # 3. Possible duplicate charges: same merchant + amount within 2 days
    cur_sorted = cur.sort_values("date")
    seen: set[int] = set()
    rows = [r for _, r in cur_sorted.iterrows()]
    for a in rows:
        for b in rows:
            if a.id < b.id and a.id not in seen and a.merchant == b.merchant and a.spend == b.spend \
                    and abs((a.date - b.date).days) <= 2:
                seen.add(a.id)
                out.append({"type": "possible_duplicate", "severity": "medium", "transaction_id": int(b.id),
                            "title": "Possible duplicate charge",
                            "explanation": f"{_inr(a.spend)} was charged twice by {a.merchant} within 2 days "
                                           f"({a.date:%d %b} and {b.date:%d %b}).",
                            "evidence": {"amount": round(float(a.spend), 2), "merchant": a.merchant}})
    order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda x: order[x["severity"]])
    return {"month": month, "anomalies": out}
