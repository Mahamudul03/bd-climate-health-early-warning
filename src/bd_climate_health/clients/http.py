"""Cached HTTP JSON client with retries and deterministic cache keys."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class ApiClientError(RuntimeError):
    """Raised when an upstream public API request fails or returns invalid JSON."""


class CachedHttpClient:
    """Thin wrapper over requests.Session with retries and optional disk caching."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        cache_ttl_seconds: int = 3600,
        timeout_seconds: float = 25.0,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout_seconds = timeout_seconds
        if session is not None:
            self.session = session
        else:
            retry = Retry(
                total=3,
                backoff_factor=0.6,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=("GET",),
            )
            adapter = HTTPAdapter(max_retries=retry)
            self.session = requests.Session()
            self.session.mount("https://", adapter)
            self.session.mount("http://", adapter)
            self.session.headers.update(
                {"User-Agent": "bd-climate-health-early-warning/0.1.0"}
            )

    def _cache_path(self, url: str, params: Mapping[str, Any] | None) -> Path | None:
        if self.cache_dir is None:
            return None
        normalized = json.dumps(
            {"url": url, "params": sorted((params or {}).items())},
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        use_cache: bool = True,
    ) -> Any:
        """Fetch JSON from an HTTP endpoint with optional TTL disk cache."""
        cache_file = self._cache_path(url, params)
        if use_cache and cache_file is not None and cache_file.exists():
            age = time.time() - cache_file.stat().st_mtime
            if age <= self.cache_ttl_seconds:
                return json.loads(cache_file.read_text(encoding="utf-8"))

        try:
            response = self.session.get(
                url,
                params=dict(params) if params else None,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ApiClientError(f"Request failed for {url}: {exc}") from exc

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        return payload
