"""Error classification, backoff calculation, and retry policies (Section 7.4)."""

import asyncio
import random
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Coroutine, Optional, TypeVar
from Relay.utils.errors import AuthenticationError, NetworkTimeoutError, RateLimitError

T = TypeVar("T")

_RETRY_AFTER_RE = re.compile(r"retry[-_\s]+after\s*[:=]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def extract_retry_after_seconds(e: Exception) -> Optional[float]:
    """Extract Retry-After delay (seconds) from structured error details, HTTP headers, or text."""
    details = getattr(e, "details", None)
    if isinstance(details, dict) and details.get("retry_after") is not None:
        try:
            val = float(details["retry_after"])
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass

    direct = getattr(e, "retry_after", None)
    if direct is not None:
        try:
            val = float(direct)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass

    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw_hdr = headers.get("retry-after") or headers.get("Retry-After")
        if raw_hdr is not None:
            raw_str = str(raw_hdr).strip()
            try:
                val = float(raw_str)
                if val > 0:
                    return val
            except ValueError:
                try:
                    dt = parsedate_to_datetime(raw_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt - datetime.now(timezone.utc)).total_seconds()
                    if delta > 0:
                        return delta
                except Exception:
                    pass

    match = _RETRY_AFTER_RE.search(str(e))
    if match:
        try:
            val = float(match.group(1))
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def is_transient_error(e: Exception) -> bool:
    """Determine whether an error is transient and safe to retry with backoff."""
    if isinstance(e, (RateLimitError, NetworkTimeoutError)):
        return True

    # Never retry authentication or permission errors
    if isinstance(e, AuthenticationError):
        return False

    msg = str(e).lower()
    transient_indicators = [
        "rate limit",
        "429",
        "timeout",
        "timed out",
        "502",
        "503",
        "504",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "overloaded",
        "connection reset",
    ]
    return any(ind in msg for ind in transient_indicators)


class RetryPolicy:
    """Configurable exponential backoff retry policy with jitter."""

    def __init__(
        self,
        max_retries: int = 3,
        initial_delay: float = 1.0,
        backoff_factor: float = 2.0,
        max_delay: float = 30.0,
        jitter: bool = True,
    ):
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay
        self.jitter = jitter

    def get_delay(self, attempt: int, error: Optional[Exception] = None) -> float:
        """Calculate exponential delay for a retry attempt, honoring Retry-After headers when present."""
        delay = min(self.initial_delay * (self.backoff_factor ** attempt), self.max_delay)
        if self.jitter:
            delay = delay * (0.5 + random.random() * 0.5)
        if error is not None:
            retry_after = extract_retry_after_seconds(error)
            if retry_after is not None and retry_after > 0:
                delay = max(delay, min(retry_after, max(self.max_delay, 60.0)))
        return round(delay, 3)

    async def execute(
        self,
        fn: Callable[..., Coroutine[Any, Any, T]],
        *args: Any,
        on_retry: Optional[Callable[[int, float, Exception], None]] = None,
        **kwargs: Any,
    ) -> T:
        """Execute an async function with bounded exponential retry for transient errors."""
        attempt = 0
        while True:
            try:
                return await fn(*args, **kwargs)
            except Exception as e:
                if not is_transient_error(e) or attempt >= self.max_retries:
                    raise e

                delay = self.get_delay(attempt, error=e)
                if on_retry:
                    on_retry(attempt + 1, delay, e)

                await asyncio.sleep(delay)
                attempt += 1
