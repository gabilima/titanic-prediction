"""API key check and rate limit for the /api/v1 routes.

Both dependencies are `async def` so they run on the event loop instead of taking a
thread from the pool.
"""

import math
import secrets
import threading
import time

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings

ANONYMOUS = "anonymous"

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Required when the server is started with API_KEYS.",
)


class TokenBucket:
    """Rate limiter: `rate` requests per second on average, bursts of up to `burst`.

    Kept in memory, so each process (and each Kubernetes replica) counts on its own.
    """

    def __init__(self, rate: float, burst: int, clock=time.monotonic):
        self.rate = rate
        self.burst = burst
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def acquire(self, client: str) -> float:
        """Take one token for `client`. Returns 0 if allowed, else seconds until a token frees."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(client, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                return 0.0
            self._buckets[client] = (tokens, now)
            return (1 - tokens) / self.rate


async def authenticate(api_key: str | None = Depends(api_key_header)) -> str:
    """Return who is calling: the API key, or ANONYMOUS when no keys are configured."""
    keys = get_settings().api_key_list
    if not keys:
        return ANONYMOUS
    # Compare against every key in constant time, so timing does not leak which one matched.
    matched = None
    for key in keys:
        if api_key is not None and secrets.compare_digest(api_key.encode(), key.encode()):
            matched = key
    if matched is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")
    return matched


async def rate_limit(request: Request, client: str = Depends(authenticate)) -> None:
    limiter: TokenBucket | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    wait = limiter.acquire(client)
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            headers={"Retry-After": str(math.ceil(wait))},
        )
