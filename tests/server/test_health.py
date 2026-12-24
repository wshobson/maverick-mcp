"""Tests for the HTTP `/health` endpoint."""

import httpx
from sqlalchemy.exc import OperationalError

import maverick
from maverick.server import health
from maverick.server.assembly import build_server


async def _get_health() -> httpx.Response:
    transport = httpx.ASGITransport(app=build_server().http_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/health")


async def test_health_reports_ok_and_the_version():
    response = await _get_health()

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": maverick.__version__}


async def test_health_is_503_when_the_database_is_unreachable(monkeypatch):
    def fail(engine):
        raise OperationalError("SELECT 1", {}, Exception("password=hunter2"))

    monkeypatch.setattr(health, "_ping", fail)

    response = await _get_health()

    assert response.status_code == 503
    assert response.json() == {"status": "error", "error": "database unavailable"}
