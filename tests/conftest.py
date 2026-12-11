"""Shared pytest configuration: keep offline tests isolated from live PostgreSQL."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import config as app_config
import db
import ui_server
from memory_store import reset_memory_store
from rag.response_cache import reset_response_cache


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "postgres: integration tests requiring a running Docker PostgreSQL instance",
    )


@pytest.fixture(autouse=True)
def _isolate_database(request):
    """Route all non-postgres tests to an in-memory SQLite DB and reset singletons."""
    ui_server.FAQ_AGENT = None
    ui_server.MULTI_AGENT = None
    ui_server.HARNESS_AGENT = None
    reset_response_cache()
    reset_memory_store()
    prev_hitl = app_config.HITL_ENABLED
    prev_tracing = app_config.TRACING_ENABLED
    app_config.HITL_ENABLED = False
    app_config.TRACING_ENABLED = False
    if "postgres" in request.keywords:
        db.configure_database(None)
        yield
        ui_server.FAQ_AGENT = None
        ui_server.MULTI_AGENT = None
        ui_server.HARNESS_AGENT = None
        reset_response_cache()
        reset_memory_store()
        app_config.HITL_ENABLED = prev_hitl
        app_config.TRACING_ENABLED = prev_tracing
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
        reset_response_cache()
        reset_memory_store()
        app_config.HITL_ENABLED = prev_hitl
        app_config.TRACING_ENABLED = prev_tracing
        db.configure_database(None)
