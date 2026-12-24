"""Shared fixtures for `tests/market_data/`.

Isolates each test from process-global state that persists across the
`maverick.platform.http` circuit-breaker registry, the cached
`maverick.market_data.config` settings singleton, and the cached exchange
schedules in `maverick.market_data.calendars` -- all are module-level
dicts/caches that would otherwise leak breaker state, stale settings, or a
faked exchange schedule between tests.
"""

import pytest

from maverick.market_data.calendars import reset_calendar_cache
from maverick.market_data.config import reset_market_data_settings
from maverick.platform.http import reset_breakers


@pytest.fixture(autouse=True)
def _reset_market_data_process_state():
    reset_breakers()
    reset_market_data_settings()
    reset_calendar_cache()
    yield
    reset_breakers()
    reset_market_data_settings()
    reset_calendar_cache()
