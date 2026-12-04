"""Shared pytest configuration: keep offline tests isolated from live PostgreSQL."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import db
import ui_server


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "postgres: integration tests requiring a running Docker PostgreSQL instance",
    )


@pytest.fixture(autouse=True)
def _isolate_database(request):
    """Route all non-postgres tests to an in-memory SQLite DB and reset UI singletons."""
    ui_server.FAQ_AGENT = None
    ui_server.MULTI_AGENT = None
    ui_server.HARNESS_AGENT = None
    if "postgres" in request.keywords:
        db.configure_database(None)
        yield
        ui_server.FAQ_AGENT = None
        ui_server.MULTI_AGENT = None
        ui_server.HARNESS_AGENT = None
        db.close_database()
        return

    db.configure_database("sqlite:///:memory:")
    db.init_database()
    try:
        yield
    finally:
        ui_server.FAQ_AGENT = None
        ui_server.MULTI_AGENT = None
        ui_server.HARNESS_AGENT = None
        db.configure_database(None)
