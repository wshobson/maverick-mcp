"""The HTTP `/health` endpoint, for container and uptime checks. Third layer: imports nothing from the domains."""

import asyncio

from fastmcp import FastMCP
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import Request
from starlette.responses import JSONResponse

import maverick
from maverick.platform.telemetry import get_logger

logger = get_logger(__name__)


def _ping(engine: Engine) -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def register(mcp: FastMCP, engine: Engine) -> None:
    """Serve `GET /health` beside `/mcp`. The STDIO transport has no routes."""

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        try:
            await asyncio.to_thread(_ping, engine)
        except SQLAlchemyError as exc:
            # The error text can hold the connection URL, so it is only logged.
            logger.warning("health: database check failed: %s", exc)
            return JSONResponse(
                {"status": "error", "error": "database unavailable"}, status_code=503
            )
        return JSONResponse({"status": "ok", "version": maverick.__version__})
