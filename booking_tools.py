"""Goal 2 — Booking Specialist Agent tools and contract-first Pydantic schemas.

Matches the exam's Booking data model (booking_id, reason, time, customer_name,
customer_phone, email, note, status) with future-datetime validation and
explicit Scheduled -> Finished | Canceled state-transition guards.
"""

import logging
import re
import uuid
from datetime import datetime
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from db import BookingRow, TableView, get_session

logger = logging.getLogger(__name__)

BookingStatus = Literal["Scheduled", "Finished", "Canceled"]

ALLOWED_BOOKING_TRANSITIONS: dict[BookingStatus, set[BookingStatus]] = {
    "Scheduled": {"Finished", "Canceled"},
    "Finished": set(),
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


def _validate_future_time(value: datetime) -> datetime:
    now = datetime.now(value.tzinfo) if value.tzinfo is not None else datetime.now()
    if value <= now:
        raise ValueError("booking time must be in the future")
    return value


class BookRoom(BaseModel):
    """Arguments for booking a meeting room or appointment."""

    reason: str = Field(description="Purpose or meeting title for the room booking")
    time: datetime = Field(description="Scheduled ISO-8601 date/time in the future (e.g. 2027-01-15T10:00:00)")
    customer_name: str = Field(description="Customer's full name")
    customer_phone: str = Field(description="Customer's phone number")
    email: Optional[str] = Field(None, description="Customer email; auto-filled from context when known")
    note: Optional[str] = Field(None, description="Optional room equipment or seating notes")

    @field_validator("time")
    @classmethod
    def _check_future(cls, value: datetime) -> datetime:
        return _validate_future_time(value)

    @field_validator("email")
    @classmethod
    def _check_email(cls, value: Optional[str]) -> Optional[str]:
        return _validate_optional_email(value)


class TrackBooking(BaseModel):
    """Arguments for looking up an existing booking."""

    booking_id: str = Field(description="The booking id to look up")


class UpdateBooking(BaseModel):
    """Arguments for updating a booking. Only provided fields change."""

    booking_id: str = Field(description="The booking id to update")
    reason: Optional[str] = None
    time: Optional[datetime] = None
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    email: Optional[str] = None
    note: Optional[str] = None
    status: Optional[BookingStatus] = None

    @field_validator("time")
    @classmethod
    def _check_future(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _validate_future_time(value) if value is not None else None

    @field_validator("email")
    @classmethod
    def _check_email(cls, value: Optional[str]) -> Optional[str]:
        return _validate_optional_email(value)


class CancelBooking(BaseModel):
    """Arguments for canceling a scheduled booking."""

    booking_id: str = Field(description="The booking id to cancel")


BOOKINGS = TableView(BookingRow, "booking_id")


def _record(booking_id: str, booking: BookRoom, status: BookingStatus) -> dict:
    return {
        "booking_id": booking_id,
        "reason": booking.reason,
        "time": booking.time.isoformat(timespec="minutes"),
        "customer_name": booking.customer_name,
        "customer_phone": booking.customer_phone,
        "email": booking.email,
        "note": booking.note,
        "status": status,
    }


def _format(record: dict) -> str:
    return (
        f"Booking {record['booking_id']} [{record['status']}]\n"
        f"  reason: {record['reason']}\n"
        f"  time: {record['time']}\n"
        f"  customer: {record['customer_name']} ({record['customer_phone']}, "
        f"{record['email'] or 'no email'})\n"
        f"  note: {record['note'] or '-'}"
    )


@tool
def book_room(booking: BookRoom) -> str:
    """Book a meeting room or appointment. Requires reason, future time, customer_name, and customer_phone."""
    booking_id = uuid.uuid4().hex[:8]
    data = _record(booking_id, booking, "Scheduled")
    try:
        with get_session() as db:
            db.add(BookingRow(**data))
            db.commit()
    except SQLAlchemyError as exc:
        logger.warning("Database error in book_room: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing bookings ({type(exc).__name__})."
    return f"Booking {booking_id} created with status Scheduled.\n{_format(data)}"


@tool
def track_booking(track: TrackBooking) -> str:
    """Look up an FPT room booking by id and show its details."""
    try:
        with get_session() as db:
            row = db.get(BookingRow, track.booking_id)
            record = row.to_dict() if row is not None else None
    except SQLAlchemyError as exc:
        logger.warning("Database error in track_booking: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing bookings ({type(exc).__name__})."
    if record is None:
        return (
            f"TOOL ERROR: no booking with id '{track.booking_id}'. "
            "Check the id with the customer or offer to create a new booking."
        )
    return _format(record)


@tool
def update_booking(update: UpdateBooking) -> str:
    """Update a room booking. Only provided fields change; status transitions follow Scheduled -> Finished/Canceled."""
    try:
        with get_session() as db:
            row = db.get(BookingRow, update.booking_id)
            if row is None:
                return (
                    f"TOOL ERROR: no booking with id '{update.booking_id}'. "
                    "Check the id with the customer."
                )

            current_status: BookingStatus = row.status  # type: ignore[assignment]
            if update.status is not None and update.status != current_status:
                allowed = ALLOWED_BOOKING_TRANSITIONS.get(current_status, set())
                if update.status not in allowed:
                    allowed_str = ", ".join(sorted(allowed)) or "none"
                    return (
                        f"TOOL ERROR: invalid booking status transition {current_status} -> {update.status} "
                        f"for booking {update.booking_id} (allowed next: {allowed_str})."
                    )

            changed = []
            for field in ("reason", "time", "customer_name", "customer_phone", "email", "note", "status"):
                value = getattr(update, field)
                if value is not None:
                    normalized = value.isoformat(timespec="minutes") if field == "time" else value
                    setattr(row, field, normalized)
                    changed.append(f"{field}={normalized!r}")
            if not changed:
                return f"Nothing to update on booking {update.booking_id} - no fields provided."
            db.commit()
            record = row.to_dict()
    except SQLAlchemyError as exc:
        logger.warning("Database error in update_booking: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing bookings ({type(exc).__name__})."
    return f"Booking {update.booking_id} updated ({', '.join(changed)}).\n{_format(record)}"


@tool
def cancel_booking(cancel: CancelBooking) -> str:
    """Cancel a scheduled room booking by setting its status to Canceled."""
    try:
        with get_session() as db:
            row = db.get(BookingRow, cancel.booking_id)
            if row is None:
                return (
                    f"TOOL ERROR: no booking with id '{cancel.booking_id}'. "
                    "Check the id with the customer."
                )
            current_status: BookingStatus = row.status  # type: ignore[assignment]
            if "Canceled" not in ALLOWED_BOOKING_TRANSITIONS.get(current_status, set()):
                return (
                    f"TOOL ERROR: booking {cancel.booking_id} is already {current_status} "
                    "and cannot be canceled."
                )
            row.status = "Canceled"
            db.commit()
            record = row.to_dict()
    except SQLAlchemyError as exc:
        logger.warning("Database error in cancel_booking: %s", exc)
        return f"TOOL ERROR: database unavailable while accessing bookings ({type(exc).__name__})."
    return f"Booking {cancel.booking_id} canceled.\n{_format(record)}"


BOOKING_TOOLS = [book_room, track_booking, update_booking, cancel_booking]
