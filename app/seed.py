"""Deterministic synthetic demo data: 5 complete months of history with planted anomalies
in the most recent month (a very large purchase, a duplicate charge, a dining spike)."""
import random
from datetime import date

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import Card, Transaction
from app.ml.categorizer import Categorizer
from app.services import add_transaction


def _months_back(today: date, n: int) -> list[tuple[int, int]]:
    y, m = today.year, today.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append((y, m))
    return out[::-1]


def seed_demo(session: Session, cat: Categorizer, user_id: str = "demo",
              today: date | None = None, seed: int = 7) -> None:
    if session.scalar(select(func.count()).select_from(Transaction).where(Transaction.user_id == user_id)):
        return
    rng = random.Random(seed)
    months = _months_back(today or date.today(), 5)
    session.add_all([Card(user_id=user_id, last4="4821", kind="virtual"),
                     Card(user_id=user_id, last4="1177", kind="physical")])

    def add(y, m, d, desc, amt):
        add_transaction(session, cat, user_id, date(y, m, min(d, 28)), desc, -abs(amt) if amt > 0 else amt)

    for idx, (y, m) in enumerate(months):
        add_transaction(session, cat, user_id, date(y, m, 1), "SALARY NOVA TECH PVT LTD", 85000)
        add(y, m, 2, "HOUSE RENT LANDLORD", 18000)
        add(y, m, 5, "NETFLIX", 649)
        add(y, m, 6, "AIRTEL", 599)
        add(y, m, 8, "TSSPDCL ELECTRICITY", rng.randint(900, 1600))
        for _ in range(8):
            add(y, m, rng.randint(1, 28), f"{rng.choice(['BIGBASKET', 'BLINKIT', 'DMART', 'ZEPTO'])} {rng.randint(1000, 9999)}", rng.randint(300, 1800))
        for _ in range(9):
            add(y, m, rng.randint(1, 28), f"{rng.choice(['SWIGGY', 'ZOMATO', 'STARBUCKS'])} ORDER {rng.randint(1000, 9999)}", rng.randint(200, 900))
        for _ in range(12):
            add(y, m, rng.randint(1, 28), f"{rng.choice(['UBER', 'OLA CABS', 'RAPIDO'])} {rng.randint(1000, 9999)}", rng.randint(80, 450))
        for _ in range(3):
            add(y, m, rng.randint(1, 28), f"{rng.choice(['AMAZON', 'FLIPKART', 'MYNTRA'])} {rng.randint(1000, 9999)}", rng.randint(500, 3500))
        add(y, m, rng.randint(1, 28), "APOLLO PHARMACY", rng.randint(300, 1200))
        if idx == 2:
            add(y, m, 18, "IRCTC", 2400)

        if idx == len(months) - 1:  # planted anomalies in the latest month
            add(y, m, 12, "CROMA ELECTRONICS HYDERABAD", 58999)
            add(y, m, 20, "SWIGGY ORDER 7731", 749)
            add(y, m, 20, "SWIGGY ORDER 7731", 749)
            for d in (3, 9, 14, 17, 22, 26):
                add(y, m, d, f"ZOMATO ORDER {rng.randint(1000, 9999)}", rng.randint(900, 1600))
    session.commit()
