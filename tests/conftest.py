"""Shared pytest fixtures."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from adt.models import Scenario, load_scenarios
from adt.server.app import create_app
from adt.server.store import Store
from tests.support import LiveServer, make_offline_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def scenarios() -> dict[str, Scenario]:
    return load_scenarios(PROJECT_ROOT / "scenarios")


@pytest.fixture
def store() -> Store:
    return Store()


@pytest.fixture
def app(store: Store):
    return create_app(store)


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def offline_client():
    return make_offline_client()


@pytest.fixture
def live_server() -> Iterator[LiveServer]:
    server = LiveServer()
    try:
        yield server
    finally:
        server.close()
