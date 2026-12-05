from datetime import timedelta

from sqlalchemy.orm import Session

from app.db import Card, PendingAction, Ticket, utcnow


class ActionError(Exception):
    pass


def _load(session: Session, action_id: str, user_id: str) -> PendingAction:
    action = session.get(PendingAction, action_id)
    if action is None or action.user_id != user_id:
        raise ActionError("Action not found.")
    return action


def confirm_action(session: Session, action_id: str, user_id: str, ttl_minutes: int) -> PendingAction:
    action = _load(session, action_id, user_id)
    if action.status != "pending":
        raise ActionError(f"Action is already {action.status}.")
    if utcnow() - action.created_at > timedelta(minutes=ttl_minutes):
        action.status, action.resolved_at = "expired", utcnow()
        session.commit()
        raise ActionError("Action expired; please ask again.")
    if action.kind == "freeze_card":
        card = session.get(Card, action.payload["card_id"])
        if card is None or card.user_id != user_id:
            raise ActionError("The card associated with this action no longer exists.")
        if card.status == "frozen":
            raise ActionError("This card is already frozen.")
        card.status = "frozen"
    elif action.kind == "create_ticket":
        session.add(Ticket(user_id=user_id, subject=action.payload["subject"], body=action.payload["body"]))
    else:
        raise ActionError(f"Unsupported action kind {action.kind}")
    action.status, action.resolved_at = "confirmed", utcnow()
    session.commit()
    return action


def cancel_action(session: Session, action_id: str, user_id: str) -> PendingAction:
    action = _load(session, action_id, user_id)
    if action.status != "pending":
        raise ActionError(f"Action is already {action.status}.")
    action.status, action.resolved_at = "cancelled", utcnow()
    session.commit()
    return action
