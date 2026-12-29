"""Polite HTTP client with exponential backoff for DATA.GOV.HK & HKO feeds."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


USER_AGENT = "HK-Transit-Weather-Resilience-Index/0.1 (+https://data.gov.hk; portfolio-analytics)"


@dataclass
class HttpResponsePayload:
    url: str
    status_code: int
    text: str

    def json(self) -> Any:
        return json.loads(self.text)


class PoliteHttpClient:
    """HTTP GET client with retry/backoff and optional httpx acceleration."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.75,
        min_request_interval_seconds: float = 0.08,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.min_request_interval_seconds = min_request_interval_seconds
        self._last_request_ts = 0.0
        self._client: Any = (
            httpx.Client(
                timeout=timeout_seconds,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml, text/xml, */*"},
                follow_redirects=True,
            )
            if httpx is not None
            else None
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def __enter__(self) -> PoliteHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_request_interval_seconds:
            time.sleep(self.min_request_interval_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def get(self, url: str) -> HttpResponsePayload:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                if self._client is not None:
                    resp = self._client.get(url)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise RuntimeError(f"Transient HTTP {resp.status_code} for {url}")
                    resp.raise_for_status()
                    return HttpResponsePayload(url=url, status_code=resp.status_code, text=resp.text)

                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Accept": "application/json, application/xml, text/xml, */*",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    status = int(resp.getcode() or 200)
                    body = resp.read().decode("utf-8", errors="replace")
                    return HttpResponsePayload(url=url, status_code=status, text=body)
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} attempts: {last_exc}") from last_exc
