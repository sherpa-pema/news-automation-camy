"""HTTP transport, rate limiting, robots.txt, and circuit breaker for scraper.

Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 3 (Explicit Error Handling).
"""

from __future__ import annotations

from datetime import datetime, timezone
import email.utils
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import urllib.robotparser

import requests
from requests.adapters import HTTPAdapter

from src.utils.pipeline_errors import TransientRetryableError

logger = logging.getLogger("scraper.http")


class ScraperHttpClient:
    """Manages HTTP session pooling, polite per-domain rate limiting, robots.txt caching, and circuit breaker."""

    def __init__(
        self,
        cache_dir: Path,
        runtime_settings: dict[str, Any] | None = None,
        logger_instance: logging.Logger | None = None,
        allow_robots_fallback: bool = False,
        force_source: str | None = None,
        agent: Any = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.runtime_settings = runtime_settings or {}
        self.logger = logger_instance or logger
        self.allow_robots_fallback = allow_robots_fallback
        self.force_source = force_source
        self.agent = agent

        self._sessions: dict[str, requests.Session] = {}
        self._domain_locks: dict[str, threading.Lock] = {}
        self._domain_locks_guard = threading.Lock()
        self._domain_cooldowns: dict[str, float] = {}
        self.last_domain_request: dict[str, float] = {}

        self.robot_parsers: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._robots_failed: set[str] = set()
        self._robots_lock = threading.Lock()

        self._circuit_breaker_lock = threading.Lock()
        self._circuit_breaker_file = self.cache_dir / "source_health.json"
        self._last_http_status: int | None = None

    def get_session(self, domain: str) -> requests.Session:
        """Retrieves or creates a connection-pooled requests.Session for domain."""
        with self._domain_locks_guard:
            if domain not in self._sessions:
                s = requests.Session()
                adapter = HTTPAdapter(max_retries=0)
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                self._sessions[domain] = s
            return self._sessions[domain]

    def close_sessions(self) -> None:
        """Closes all open HTTP sessions cleanly."""
        with self._domain_locks_guard:
            for s in self._sessions.values():
                try:
                    s.close()
                except OSError as e:
                    self.logger.debug(f"Error closing session: {e}")
            self._sessions.clear()

    def get_domain_lock(self, domain: str) -> threading.Lock:
        """Thread-safe per-domain lock lookup."""
        with self._domain_locks_guard:
            lock = self._domain_locks.get(domain)
            if lock is None:
                lock = threading.Lock()
                self._domain_locks[domain] = lock
            return lock

    def respect_request_delay(self, url: str, delay_seconds: float) -> None:
        """Enforces polite crawl rate limiting per domain with jitter and rate limit cooldown."""
        domain = urlparse(url).netloc
        if not domain:
            return

        # Check domain-wide 429 rate limit cooldown
        cooldown_until = self._domain_cooldowns.get(domain, 0.0)
        now = time.monotonic()
        if cooldown_until > now:
            wait_time = cooldown_until - now
            self.logger.info(f"Rate limit cooldown active for {domain}: sleeping {wait_time:.1f}s")
            time.sleep(wait_time)

        lock = self.get_domain_lock(domain)
        with lock:
            last_time = self.last_domain_request.get(domain, 0.0)
            elapsed = time.time() - last_time
            jitter_max = float(self.runtime_settings.get("jitter_seconds", 0.5))
            jitter = random.uniform(0.0, jitter_max) if jitter_max > 0 else 0.0
            effective_delay = delay_seconds + jitter
            if elapsed < effective_delay:
                sleep_duration = effective_delay - elapsed
                time.sleep(sleep_duration)
            self.last_domain_request[domain] = time.time()

    def _execute_http_get(
        self,
        url: str,
        domain: str,
        headers: dict[str, str],
        timeout: int,
    ) -> requests.Response:
        """Dispatches requests.get respecting mocks in unit tests."""
        scraper_mod = sys.modules.get("src.agents.scraper")
        scraper_req = getattr(scraper_mod, "requests", requests) if scraper_mod else requests
        if getattr(scraper_req.get, "__module__", "").startswith("unittest.mock") or hasattr(scraper_req.get, "mock"):
            return scraper_req.get(url, headers=headers, timeout=timeout)
        if getattr(requests.get, "__module__", "").startswith("unittest.mock") or hasattr(requests.get, "mock"):
            return requests.get(url, headers=headers, timeout=timeout)
        session_fn = getattr(self.agent, "_get_session", self.get_session) if self.agent else self.get_session
        session = session_fn(domain) if domain else None
        if session:
            return session.get(url, headers=headers, timeout=timeout)
        return requests.get(url, headers=headers, timeout=timeout)

    def _handle_retry_after(self, response: requests.Response, domain: str) -> float:
        """Extracts Retry-After header cooldown duration."""
        retry_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        cooldown = 5.0
        if retry_after:
            try:
                cooldown = float(retry_after)
            except ValueError:
                try:
                    parsed_d = email.utils.parsedate_to_datetime(retry_after)
                    cooldown = max(0.0, (parsed_d - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError):
                    cooldown = 5.0
        cooldown = min(max(cooldown, 1.0), 30.0)
        if domain:
            self._domain_cooldowns[domain] = time.monotonic() + cooldown
        return cooldown

    def fetch_with_retry(
        self,
        url: str,
        user_agent: str,
        delay_seconds: float,
        timeout: int = 15,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
        latency_sink: list[float] | None = None,
    ) -> requests.Response | None:
        """Fetches a URL with polite delay, custom headers, and retries for 5xx/429/transient errors."""
        headers = {"User-Agent": user_agent}
        if extra_headers:
            headers.update(extra_headers)
        attempt = 0
        backoff = 1.0
        domain = urlparse(url).netloc

        while attempt <= max_retries:
            self.respect_request_delay(url, delay_seconds)
            t0 = time.monotonic()
            try:
                response = self._execute_http_get(url, domain, headers, timeout)
                if latency_sink is not None:
                    latency_sink.append(round((time.monotonic() - t0) * 1000.0, 1))

                self._last_http_status = getattr(response, "status_code", None)

                # 429 Too Many Requests: dedicated rate limit handling
                if response.status_code == 429:
                    self.logger.warning(f"HTTP 429 Too Many Requests for {url}")
                    cooldown = self._handle_retry_after(response, domain)
                    attempt += 1
                    if attempt <= max_retries:
                        time.sleep(cooldown)
                        continue
                    return response

                # 4xx client errors (excluding 429): do not retry
                if 400 <= response.status_code < 500:
                    self.logger.warning(f"Client error HTTP {response.status_code} for {url}. No retry.")
                    return response

                # 5xx server errors: transient, retry with capped backoff
                if response.status_code >= 500:
                    self.logger.warning(f"Server error HTTP {response.status_code} on {url} (attempt {attempt+1}/{max_retries+1})")
                    attempt += 1
                    if attempt <= max_retries:
                        time.sleep(backoff)
                        backoff = min(backoff * 2.0, 10.0)
                        continue
                    return response

                return response

            except requests.exceptions.SSLError as e:
                self.logger.warning(f"SSL/TLS error for {url}: {e}. Skipping without retry.")
                return None

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                self.logger.warning(f"Network error ({type(e).__name__}) for {url} (attempt {attempt+1}/{max_retries+1}): {e}")
                attempt += 1
                if attempt <= max_retries:
                    time.sleep(backoff)
                    backoff = min(backoff * 2.0, 10.0)
                    continue
                return None
            except requests.exceptions.RequestException as e:
                self.logger.warning(f"Request error ({type(e).__name__}) fetching {url}: {e}")
                return None
            except OSError as e:
                self.logger.error(f"OS/socket error fetching {url}: {e}")
                return None

        return None

    def load_cached_robots(self, domain: str, ttl_seconds: float = 86400.0) -> tuple[bool, str | None, bool]:
        """Returns (hit, body, is_failure) from disk robots cache if within TTL."""
        try:
            safe_domain = re.sub(r"[^a-zA-Z0-9._-]", "_", domain)
            cache_file = self.cache_dir / "robots" / f"{safe_domain}.json"
            if not cache_file.exists():
                return False, None, False
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            fetched_at = float(data.get("fetched_at", 0.0))
            is_failure = bool(data.get("failure", False))
            effective_ttl = 1800.0 if is_failure else ttl_seconds
            if (time.time() - fetched_at) <= effective_ttl:
                return True, data.get("body"), is_failure
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            pass
        return False, None, False

    def save_cached_robots(self, domain: str, body: str | None, failure: bool = False) -> None:
        """Persists robots.txt body to disk cache (fail-safe)."""
        try:
            safe_domain = re.sub(r"[^a-zA-Z0-9._-]", "_", domain)
            robots_dir = self.cache_dir / "robots"
            robots_dir.mkdir(parents=True, exist_ok=True)
            cache_file = robots_dir / f"{safe_domain}.json"
            cache_file.write_text(
                json.dumps({"fetched_at": time.time(), "body": str(body) if body is not None else None, "failure": failure}),
                encoding="utf-8",
            )
        except Exception as e:
            self.logger.debug(f"Could not persist robots.txt cache: {e}")

    def get_robot_parser(
        self, domain: str, user_agent: str, delay_seconds: float
    ) -> tuple[bool, urllib.robotparser.RobotFileParser | None, str | None]:
        """Retrieves or loads RobotFileParser for domain.
        Returns (can_proceed, parser, error_code).
        """
        robots_policy = self.runtime_settings.get("robots_policy", "fail_closed")

        with self._robots_lock:
            if domain in self.robot_parsers:
                return True, self.robot_parsers[domain], None
            if domain in self._robots_failed and not self.allow_robots_fallback and robots_policy == "fail_closed":
                return False, None, "ROBOTS_UNKNOWN"

        hit, cached_body, is_failure = self.load_cached_robots(domain)
        if hit:
            if not is_failure and cached_body is not None:
                rp = urllib.robotparser.RobotFileParser()
                rp.parse(cached_body.splitlines())
                with self._robots_lock:
                    self.robot_parsers[domain] = rp
                return True, rp, None
            elif is_failure:
                if self.allow_robots_fallback or robots_policy != "fail_closed":
                    rp = urllib.robotparser.RobotFileParser()
                    rp.allow_all = True
                    with self._robots_lock:
                        self.robot_parsers[domain] = rp
                    return True, rp, None
                else:
                    return False, None, "ROBOTS_UNKNOWN"

        domain_lock = self.get_domain_lock(f"robots_{domain}")
        with domain_lock:
            with self._robots_lock:
                if domain in self.robot_parsers:
                    return True, self.robot_parsers[domain], None
                if domain in self._robots_failed and not self.allow_robots_fallback and robots_policy == "fail_closed":
                    return False, None, "ROBOTS_UNKNOWN"

            robots_url = f"https://{domain}/robots.txt"
            rp = urllib.robotparser.RobotFileParser()
            try:
                fetch_fn = getattr(self.agent, "fetch_with_retry", self.fetch_with_retry) if self.agent else self.fetch_with_retry
                resp = fetch_fn(robots_url, user_agent, delay_seconds, timeout=10, max_retries=1)
                if resp and resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self.save_cached_robots(domain, resp.text, failure=False)
                    with self._robots_lock:
                        self.robot_parsers[domain] = rp
                    return True, rp, None
                elif resp and resp.status_code == 404:
                    rp.allow_all = True
                    self.save_cached_robots(domain, "", failure=False)
                    with self._robots_lock:
                        self.robot_parsers[domain] = rp
                    return True, rp, None
                else:
                    status_desc = resp.status_code if resp else "fetch_failed"
                    self.logger.warning(f"Could not read robots.txt for {domain} (status: {status_desc})")
                    self.save_cached_robots(domain, None, failure=True)
                    with self._robots_lock:
                        self._robots_failed.add(domain)
                    if self.allow_robots_fallback or robots_policy != "fail_closed":
                        self.logger.warning(f"robots.txt fallback allowed by flag for {domain}.")
                        rp.allow_all = True
                        with self._robots_lock:
                            self.robot_parsers[domain] = rp
                        return True, rp, None
                    else:
                        return False, None, "ROBOTS_UNKNOWN"
            except (requests.exceptions.RequestException, OSError) as e:
                self.logger.warning(f"Error fetching robots.txt for {domain}: {e}")
                self.save_cached_robots(domain, None, failure=True)
                with self._robots_lock:
                    self._robots_failed.add(domain)
                if self.allow_robots_fallback or robots_policy != "fail_closed":
                    rp.allow_all = True
                    with self._robots_lock:
                        self.robot_parsers[domain] = rp
                    return True, rp, None
                else:
                    return False, None, "ROBOTS_UNKNOWN"

    def check_robots_for_url(self, url: str, user_agent: str, delay_seconds: float) -> tuple[bool, str | None]:
        """Checks if URL is allowed according to robots.txt policy."""
        domain = urlparse(url).netloc
        if not domain:
            return True, None
        parser_fn = getattr(self.agent, "_get_robot_parser", self.get_robot_parser) if self.agent else self.get_robot_parser
        ok, rp, err = parser_fn(domain, user_agent, delay_seconds)
        if not ok:
            return False, err or "ROBOTS_UNKNOWN"
        if rp is None:
            return True, None
        if not rp.can_fetch(user_agent, url):
            return False, "ROBOTS_DISALLOWED"
        return True, None

    def is_url_allowed_by_robots(self, url: str, user_agent: str, delay_seconds: float) -> bool:
        """Backwards-compatible boolean check for robots.txt allowance."""
        allowed, _ = self.check_robots_for_url(url, user_agent, delay_seconds)
        return allowed

    def load_circuit_breaker_state(self) -> dict[str, Any]:
        """Loads persistent circuit breaker state."""
        try:
            if self._circuit_breaker_file.exists():
                return json.loads(self._circuit_breaker_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        return {"sources": {}}

    def save_circuit_breaker_state(self, state: dict[str, Any]) -> None:
        """Safely persists circuit breaker state via atomic temporary file replace."""
        try:
            self._circuit_breaker_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._circuit_breaker_file.with_name(
                f"{self._circuit_breaker_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp_path, self._circuit_breaker_file)
        except OSError as e:
            self.logger.warning(f"Could not persist circuit breaker state: {e}")

    def is_circuit_breaker_tripped(self, source_name: str, cb_cfg: dict[str, Any] | None = None) -> bool:
        """Checks if a source is currently in circuit breaker cooldown."""
        forced = getattr(self.agent, "force_source", self.force_source) if self.agent else self.force_source
        if forced and forced.lower() == source_name.lower():
            return False
        with self._circuit_breaker_lock:
            state = self.load_circuit_breaker_state()
            src_data = state.get("sources", {}).get(source_name, {})
            cooldown = int(src_data.get("cooldown_runs_left", 0))
            if cooldown > 0:
                src_data["cooldown_runs_left"] = cooldown - 1
                state.setdefault("sources", {})[source_name] = src_data
                self.save_circuit_breaker_state(state)
                return True
            return False

    def record_circuit_breaker_outcome(
        self,
        source_name: str,
        kept: int,
        error: str | None = None,
        cb_cfg: dict[str, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        """Records success or failure outcome to update circuit breaker state."""
        with self._circuit_breaker_lock:
            state = self.load_circuit_breaker_state()
            src_data = state.get("sources", {}).get(source_name, {})
            cfg = cb_cfg or self.runtime_settings.get("circuit_breaker") or {"failures": 3, "cooldown_runs": 3}
            failures_thresh = int(cfg.get("failures", 3))
            cooldown_runs = int(cfg.get("cooldown_runs", 3))

            if error:
                is_failure = True
            elif kept > 0:
                is_failure = False
            elif stats:
                found = int(stats.get("found", 0))
                drop_reasons = stats.get("drop_reasons") or {}
                cat_filtered = int(drop_reasons.get("category_filtered", 0))
                lookback_dropped = int(drop_reasons.get("lookback", 0))
                if found > 0 and (cat_filtered > 0 or lookback_dropped > 0):
                    is_failure = False
                else:
                    is_failure = True
            else:
                is_failure = True

            if is_failure:
                consecutive = int(src_data.get("consecutive_failures", 0)) + 1
                src_data["consecutive_failures"] = consecutive
                src_data["last_status"] = error or "EMPTY"
                if consecutive >= failures_thresh:
                    src_data["cooldown_runs_left"] = cooldown_runs
                    self.logger.warning(
                        f"Circuit breaker TRIPPED for {source_name}: {consecutive} consecutive failures. "
                        f"Entering cooldown for {cooldown_runs} runs."
                    )
            else:
                src_data["consecutive_failures"] = 0
                src_data["cooldown_runs_left"] = 0
                src_data["last_status"] = "OK"

            src_data["last_updated"] = datetime.now(timezone.utc).isoformat()
            state.setdefault("sources", {})[source_name] = src_data
            self.save_circuit_breaker_state(state)
