"""Assignment 03 - Task 2: the Ticket Support Agent's tools.

D7 contract-first mocks: the Pydantic schemas below ARE the contract, copied
field-for-field from the exam's Ticket data-model table. The store is an
in-memory dict - the PERMANENT mock until a real FastAPI backend exists.
When that backend arrives, only the four tool bodies change (call HTTP
instead of the dict); signatures, schemas, and agent code stay untouched.

Tool style: each tool takes ONE Pydantic model as its argument. LangChain
derives the nested JSON schema from it, so the model sees the exact shape
to fill, and validation happens automatically at the boundary (defense
layer 1, D8). A validation failure never crashes the graph - ToolNode's
guard turns it into an error observation (layer 2's backup net).

Business failures ("unknown ticket id") are also observations, not
exceptions - the model reads them and can tell the user.
"""

import logging
import re
import uuid
from datetime import datetime
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from db import TableView, TicketRow, get_session

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# The contracts (schema = what the model must fill)
# ----------------------------------------------------------------------

TicketStatus = Literal["Pending", "InProgress", "Resolved", "Canceled"]

ALLOWED_TICKET_TRANSITIONS: dict[TicketStatus, set[TicketStatus]] = {
    "Pending": {"InProgress", "Canceled"},
    "InProgress": {"Resolved", "Canceled"},
    "Resolved": set(),
    "Canceled": set(),
}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_optional_email(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _EMAIL_RE.match(cleaned):
        raise ValueError("email must be a valid email address (e.g. name@fpt.com)")
    return cleaned


class CreateTicket(BaseModel):
    """Arguments for opening a new support ticket."""

    content: str = Field(description="Short summary of the customer's issue")
    description: Optional[str] = Field(None, description="Longer details, if given")
    customer_name: str = Field(description="Customer's full name")
    customer_phone: str = Field(description="Customer's phone number")
    email: Optional[str] = Field(None, description="Customer email; auto-filled from context when known")

    @field_validator("email")
    @classmethod
    def _check_email(cls, value: Optional[str]) -> Optional[str]:
        return _validate_optional_email(value)


class TrackTicket(BaseModel):
    """Arguments for looking up one ticket."""

    ticket_id: str = Field(description="The ticket id to look up")


class UpdateTicket(BaseModel):
    """Arguments for updating a ticket. Only provided fields change."""

    ticket_id: str = Field(description="The ticket id to update")
    content: Optional[str] = None
    description: Optional[str] = None
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    email: Optional[str] = None
    status: Optional[TicketStatus] = None

    @field_validator("email")
    @classmethod
    def _check_email(cls, value: Optional[str]) -> Optional[str]:
        return _validate_optional_email(value)


class CancelTicket(BaseModel):
    """Arguments for canceling a ticket."""

    ticket_id: str = Field(description="The ticket id to cancel")


# ----------------------------------------------------------------------
# Database-backed store (D7 contract-first records in `tickets` table)
# ----------------------------------------------------------------------

TICKETS = TableView(TicketRow, "ticket_id")


def _record(ticket_id: str, ticket: CreateTicket, status: TicketStatus) -> dict:
    """Build one store record with the auto fields filled."""
    return {
        "ticket_id": ticket_id,
        "content": ticket.content,
        "description": ticket.description,
        "customer_name": ticket.customer_name,
        "customer_phone": ticket.customer_phone,
        "email": ticket.email,
        "status": status,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _format(record: dict) -> str:
    """Render a record the way the model (and user) should read it."""
    return (
        f"Ticket {record['ticket_id']} [{record['status']}]\n"
        f"  issue: {record['content']}\n"
        f"  description: {record['description'] or '-'}\n"
        f"  customer: {record['customer_name']} ({record['customer_phone']}, "
        f"{record['email'] or 'no email'})\n"
        f"  created: {record['created_at']}"
    )


# ----------------------------------------------------------------------
# The four tools (phone-book listings = docstrings)
# ----------------------------------------------------------------------

@tool
def create_ticket(ticket: CreateTicket) -> str:
    """Open a new FPT support ticket. Use when a customer reports an issue
    that support staff must handle. New tickets start with status Pending."""
    ticket_id = uuid.uuid4().hex[:8]
    data = _record(ticket_id, ticket, "Pending")
    try:
        with get_session() as db:
            db.add(TicketRow(**data))
            db.commit()
    except SQLAlchemyError as exc:
        logger.warning("Database error in create_ticket: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing tickets ({type(exc).__name__})."
    return f"Ticket {ticket_id} created with status Pending.\n{_format(data)}"


@tool
def track_ticket(track: TrackTicket) -> str:
    """Look up one FPT support ticket by id and show its current details."""
    try:
        with get_session() as db:
            row = db.get(TicketRow, track.ticket_id)
            record = row.to_dict() if row is not None else None
    except SQLAlchemyError as exc:
        logger.warning("Database error in track_ticket: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing tickets ({type(exc).__name__})."
    if record is None:
        return f"TOOL ERROR: no ticket with id '{track.ticket_id}'. " \
               "Check the id with the customer or offer to create a new ticket."
    return _format(record)


@tool
def update_ticket(update: UpdateTicket) -> str:
    """Update an FPT support ticket. Only the fields you provide change;
    everything else keeps its current value."""
    try:
        with get_session() as db:
            row = db.get(TicketRow, update.ticket_id)
            if row is None:
                return f"TOOL ERROR: no ticket with id '{update.ticket_id}'. " \
                       "Check the id with the customer."

            current_status: TicketStatus = row.status  # type: ignore[assignment]
            if update.status is not None and update.status != current_status:
                allowed = ALLOWED_TICKET_TRANSITIONS.get(current_status, set())
                if update.status not in allowed:
                    allowed_str = ", ".join(sorted(allowed)) or "none"
                    return (
                        f"TOOL ERROR: invalid ticket status transition {current_status} -> {update.status} "
                        f"for ticket {update.ticket_id} (allowed next: {allowed_str})."
                    )

            changed = []
            for field in ("content", "description", "customer_name",
                          "customer_phone", "email", "status"):
                value = getattr(update, field)
                if value is not None:
                    setattr(row, field, value)
                    changed.append(f"{field}={value!r}")
            if not changed:
                return f"Nothing to update on ticket {update.ticket_id} - no fields provided."
            db.commit()
            record = row.to_dict()
    except SQLAlchemyError as exc:
        logger.warning("Database error in update_ticket: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing tickets ({type(exc).__name__})."
    return f"Ticket {update.ticket_id} updated ({', '.join(changed)}).\n{_format(record)}"


@tool
def cancel_ticket(cancel: CancelTicket) -> str:
    """Cancel an FPT support ticket by setting its status to Canceled."""
    try:
        with get_session() as db:
            row = db.get(TicketRow, cancel.ticket_id)
            if row is None:
                return f"TOOL ERROR: no ticket with id '{cancel.ticket_id}'. " \
                       "Check the id with the customer."
            current_status: TicketStatus = row.status  # type: ignore[assignment]
            if "Canceled" not in ALLOWED_TICKET_TRANSITIONS.get(current_status, set()):
                return (
                    f"TOOL ERROR: ticket {cancel.ticket_id} is already {current_status} "
                    "and cannot be canceled."
                )
            row.status = "Canceled"
            db.commit()
            record = row.to_dict()
    except SQLAlchemyError as exc:
        logger.warning("Database error in cancel_ticket: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing tickets ({type(exc).__name__})."
    return f"Ticket {cancel.ticket_id} canceled.\n{_format(record)}"


TICKET_TOOLS = [create_ticket, track_ticket, update_ticket, cancel_ticket]
