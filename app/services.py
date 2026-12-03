from datetime import date

from sqlalchemy.orm import Session

from app.db import Transaction
from app.ml.categorizer import Categorizer, normalize_merchant


def add_transaction(session: Session, cat: Categorizer, user_id: str, txn_date: date,
                    description: str, amount: float, currency: str = "INR") -> Transaction:
    """Ingest a raw bank transaction: the ML categoriser assigns the category."""
    label, conf = cat.predict(description)
    txn = Transaction(user_id=user_id, txn_date=txn_date, description=description,
                      merchant=normalize_merchant(description), amount=amount,
                      currency=currency, category=label, category_confidence=conf)
    session.add(txn)
    return txn
