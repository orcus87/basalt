"""Standard-library client for an external OpenAI-compatible HTTP backend.

The client is independent of Basalt's engine and tokenizer. It forwards request
bodies and SSE bytes without interpreting model output. A typical integration::

    client = HTTPBackendClient(
        base_url="http://127.0.0.1:4001",
        model="upstream-model-name",
        health_path="/health",
        api_key_env="EXTERNAL_BACKEND_API_KEY",  # or api_key_file="/run/secrets/key"
        start_command=["external-backend", "start"],  # optional argv hooks
        stop_command=["external-backend", "stop"],
    )
    client.start()                         # optional command hook
    ready = client.wait_until_healthy(timeout=30)
    response = client.request_json("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    })
    events = client.stream_sse("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    }, cancel=cancel_event)
    for raw_sse_line in events:
        ...
    client.stop()                          # optional command hook
    client.close()                         # close any active upstream connections

``request`` accepts raw bytes and performs no JSON encoding. ``request_json``
JSON-encodes a payload and, for a dictionary payload, replaces its ``model``
field with the configured upstream model (pass ``set_model=False`` to forward
the dictionary unchanged). Both methods return :class:`BackendResponse`;
non-2xx responses raise :class:`UpstreamError` with the original status, body,
and headers. ``stream_sse`` yields raw SSE lines, including comments and blank
lines, and closes the upstream response and connection when the iterator is
closed or cancelled. It raises :class:`StreamCancelled` when the supplied
``threading.Event``-like cancellation object is set. By default it requires a
final ``data: [DONE]`` line and raises :class:`UpstreamStreamError` for EOF
before that marker; pass ``require_done=False`` for other SSE APIs.

``wait_until_healthy`` polls the configurable health endpoint until a 2xx
response arrives or the timeout expires. If the JSON health response contains
``state``, it must be ``ready`` unless ``require_ready=False`` is passed. It
returns the health :class:`BackendResponse`. ``metrics_snapshot`` fetches
``/api/stats`` and
returns generic speed fields plus, when the upstream provides them, live prefill progress and upstream totals/metadata::

    {
        "live": {"tok_s": ..., "prefill_tok_s_mean": ...},
        "last": {"decode_tok_s": ...},
        "best": {"tok_s": ..., "prefill_tok_s_mean": ...},
        "history": {"tok_s": [...], "prefill_tok_s_mean": [...]},
    }

NimbleChonk's ``live.decode_tps`` and ``live.prefill_tps`` are mapped to the
live fields, ``last.gen_tokens / last.gen_s`` is preferred for the last
request (with ``last.decode_tps`` as a fallback), and ``best`` and the two
history arrays are mapped as well. Missing or invalid values become ``None``
(or an empty history list). No API key is accepted as a literal constructor
argument: credentials are read lazily from ``api_key_env`` or ``api_key_file``
on each request, so environment and secret-file rotation works. Commands are
argv sequences (strings are split with ``shlex`` and never run through a
shell). The module uses only the Python standard library.
``close()`` is idempotent and closes any active upstream connections; later
requests use fresh connections.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import shlex
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class BackendResponse:
    """A complete upstream response, with its body kept as raw bytes."""

    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        """Decode the body as JSON without changing the stored bytes."""
        return json.loads(self.body)


class HTTPBackendError(Exception):
    """Base class for client configuration, transport, and upstream errors."""


class ConfigurationError(HTTPBackendError):
    """A credential or other client setting is missing or invalid."""


class UpstreamError(HTTPBackendError):
    """An HTTP error response from the upstream backend.

    ``status`` and ``body`` are the upstream values. ``gateway_status`` is a
    generic proxy mapping: upstream 4xx statuses are retained and upstream
    5xx statuses become 502. Integrators can use ``status`` directly when they
    need Basalt-specific error mapping.
    """

    def __init__(self, status: int, body: bytes = b"", headers: Mapping[str, str] | None = None,
                 message: str | None = None):
        self.status = status
        self.body = body
        self.headers = dict(headers or {})
        self.gateway_status = status if 400 <= status < 500 else 502
        super().__init__(message or f"upstream returned HTTP {status}")

    def json(self) -> Any:
        """Decode an upstream error body when it contains JSON."""
        return json.loads(self.body)


class UpstreamConnectionError(UpstreamError):
    """The upstream could not be reached; generic gateway status is 502."""

    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(502, message=message)
        self.cause = cause


class UpstreamTimeoutError(UpstreamError):
    """The upstream did not answer within the configured timeout."""

    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(504, message=message)
        self.gateway_status = 504
        self.cause = cause


class UpstreamStreamError(UpstreamError):
    """An upstream stream ended or failed before a valid completion."""

    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(502, message=message)
        self.cause = cause


class HealthTimeout(HTTPBackendError):
    """The health endpoint did not return a successful response in time."""

    gateway_status = 503


class StreamCancelled(HTTPBackendError):
    """The caller cancelled a streaming request."""

    gateway_status = 499


class LifecycleError(HTTPBackendError):
    """An optional start or stop command failed."""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _ratio(numerator: Any, denominator: Any) -> float | None:
    n, d = _number(numerator), _number(denominator)
    if n is None or d is None or d <= 0:
        return None
    return n / d


def _history(value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)):
        return []
    return [number for item in value if (number := _number(item)) is not None]


def _milliseconds(value: Any) -> float | None:
    seconds = _number(value)
    return seconds * 1000 if seconds is not None else None


class HTTPBackendClient:
    """Reusable raw HTTP client; see the module docstring for the full API."""

    _CANCEL_POLL_S = 0.2

    def __init__(self, base_url: str, model: str, health_path: str = "/health", *,
                 api_key_env: str | None = None, api_key_file: str | os.PathLike[str] | None = None,
                 start_command: str | Sequence[str] | None = None,
                 stop_command: str | Sequence[str] | None = None, timeout: float = 30.0,
                 command_timeout: float = 30.0):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("base_url must be an absolute http:// or https:// URL")
        if parts.query or parts.fragment:
            raise ValueError("base_url cannot contain a query or fragment")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(health_path, str) or not health_path.startswith("/"):
            raise ValueError("health_path must be an absolute path")
        if api_key_env and api_key_file is not None:
            raise ValueError("configure only one of api_key_env and api_key_file")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.health_path = health_path
        self.api_key_env = api_key_env
        self.api_key_file = Path(api_key_file) if api_key_file is not None else None
        self.start_command = self._command(start_command, "start_command")
        self.stop_command = self._command(stop_command, "stop_command")
        self.timeout = self._positive_timeout(timeout, "timeout")
        self.command_timeout = self._positive_timeout(command_timeout, "command_timeout")
        self._connections = set()
        self._sockets = set()
        self._connections_lock = threading.Lock()

    @staticmethod
    def _positive_timeout(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be a positive number")
        return float(value)

    @staticmethod
    def _command(command: str | Sequence[str] | None, name: str) -> tuple[str, ...] | None:
        if command is None:
            return None
        if isinstance(command, str):
            command = shlex.split(command)
        else:
            command = tuple(command)
        if not command or not all(isinstance(part, str) and part for part in command):
            raise ValueError(f"{name} must contain a non-empty argv")
        return tuple(command)

    def _target(self, path: str) -> str:
        if not isinstance(path, str) or not path or path.startswith(("http://", "https://")):
            raise ValueError("path must be a non-empty relative URL path")
        if not path.startswith("/"):
            path = "/" + path
        if "#" in path:
            raise ValueError("path cannot contain a fragment")
        base_path = urlsplit(self.base_url).path.rstrip("/")
        parts = urlsplit(base_path + path)
        return urlunsplit(("", "", parts.path or "/", parts.query, ""))

    def _open(self, path: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
        parts = urlsplit(self.base_url)
        target = self._target(path)
        connection_type = http.client.HTTPConnection if parts.scheme == "http" else http.client.HTTPSConnection
        connection = connection_type(parts.hostname, parts.port, timeout=timeout)
        with self._connections_lock:
            self._connections.add(connection)
        return connection, target

    def _track_socket(self, connection: http.client.HTTPConnection):
        sock = connection.sock
        if sock is not None:
            with self._connections_lock:
                self._sockets.add(sock)
        return sock

    def _discard_connection(self, connection: http.client.HTTPConnection, sock=None) -> None:
        with self._connections_lock:
            self._connections.discard(connection)
            if sock is not None:
                self._sockets.discard(sock)
            if connection.sock is not None:
                self._sockets.discard(connection.sock)

    @staticmethod
    def _shutdown_socket(sock) -> None:
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _shutdown_connection(self, connection: http.client.HTTPConnection, sock=None) -> None:
        for candidate in {sock, connection.sock}:
            self._shutdown_socket(candidate)
        try:
            connection.close()
        except OSError:
            pass

    def close(self) -> None:
        """Close active upstream connections; later requests use fresh connections.

        Each request already uses a fresh connection. This method is provided
        for service shutdown and also interrupts an in-flight streaming read.
        """
        with self._connections_lock:
            connections = list(self._connections)
            sockets = list(self._sockets)
        for sock in sockets:
            self._shutdown_socket(sock)
        for connection in connections:
            self._shutdown_connection(connection)

    def _watch_cancellation(self, cancel, connection: http.client.HTTPConnection, state: dict):
        """Interrupt request/header/body reads when `cancel` is set, including plain threading.Event objects."""
        if cancel is None:
            return lambda: None

        def shutdown():
            self._shutdown_connection(connection, state.get("sock"))

        if hasattr(cancel, "add_callback"):
            cancel.add_callback(shutdown)
            return lambda: cancel.remove_callback(shutdown)

        done = threading.Event()

        def watch():
            while not done.wait(0.05):
                if cancel.is_set():
                    shutdown()
                    return

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()

        def cleanup():
            done.set()
            thread.join(timeout=0.2)

        return cleanup

    def _headers(self, headers: Mapping[str, str] | None, *, json_body: bool = False,
                 sse: bool = False) -> dict[str, str]:
        result = dict(headers or {})
        if json_body:
            result.setdefault("Content-Type", "application/json")
        if sse:
            result.setdefault("Accept", "text/event-stream")
        key = self._api_key()
        if key is not None:
            result["Authorization"] = f"Bearer {key}"
        return result

    def _api_key(self) -> str | None:
        if self.api_key_env:
            value = os.environ.get(self.api_key_env)
            if value is None or not value.strip():
                raise ConfigurationError(f"environment variable {self.api_key_env} is missing or empty")
            return value.strip()
        if self.api_key_file is not None:
            try:
                value = self.api_key_file.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ConfigurationError(f"cannot read API key file {self.api_key_file}") from exc
            if not value:
                raise ConfigurationError(f"API key file {self.api_key_file} is empty")
            return value
        return None

    def _json_body(self, payload: Any, set_model: bool) -> bytes | None:
        if payload is None:
            return None
        if set_model and isinstance(payload, dict):
            payload = {**payload, "model": self.model}
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def request(self, method: str, path: str, body: bytes | None = None, *,
                headers: Mapping[str, str] | None = None, timeout: float | None = None,
                cancel: Any = None) -> BackendResponse:
        """Forward raw bytes and return a complete response, raising on non-2xx."""
        wait = self.timeout if timeout is None else self._positive_timeout(timeout, "timeout")
        if cancel is not None and cancel.is_set():
            raise StreamCancelled("upstream request was cancelled")
        connection, target = self._open(path, wait)
        state = {"sock": None, "response": None}
        cleanup_cancel = self._watch_cancellation(cancel, connection, state)
        try:
            request_headers = self._headers(headers)
            connection.request(method.upper(), target, body=body, headers=request_headers)
            state["sock"] = self._track_socket(connection)
            response = connection.getresponse()
            state["response"] = response
            response_body = response.read()
            if cancel is not None and cancel.is_set():
                raise StreamCancelled("upstream request was cancelled")
            response_headers = dict(response.getheaders())
        except (socket.timeout, TimeoutError) as exc:
            if cancel is not None and cancel.is_set():
                raise StreamCancelled("upstream request was cancelled") from exc
            raise UpstreamTimeoutError(f"upstream timed out: {path}") from exc
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.is_set():
                raise StreamCancelled("upstream request was cancelled") from exc
            raise UpstreamConnectionError(f"upstream connection failed: {path}") from exc
        finally:
            cleanup_cancel()
            self._discard_connection(connection, state["sock"])
            try:
                connection.close()
            except OSError:
                pass
        if not 200 <= response.status < 300:
            raise UpstreamError(response.status, response_body, response_headers)
        return BackendResponse(response.status, response_headers, response_body)

    def request_json(self, method: str, path: str, payload: Any = None, *,
                     headers: Mapping[str, str] | None = None, timeout: float | None = None,
                     set_model: bool = True, cancel: Any = None) -> BackendResponse:
        """Forward a JSON payload, optionally replacing its top-level model field."""
        body = self._json_body(payload, set_model)
        request_headers = dict(headers or {})
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
        return self.request(method, path, body, headers=request_headers, timeout=timeout, cancel=cancel)

    def health(self, timeout: float | None = None) -> BackendResponse:
        """GET the configured health endpoint."""
        return self.request("GET", self.health_path, timeout=timeout)

    def wait_until_healthy(self, timeout: float = 30.0, poll_interval: float = 0.2,
                           require_ready: bool = True) -> BackendResponse:
        """Poll health until ready or ``timeout``; raise HealthTimeout on expiry.

        A JSON ``state`` other than ``ready`` is retried. Set require_ready=False
        for a backend whose health endpoint only reports process liveness.
        """
        limit = self._positive_timeout(timeout, "timeout")
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive number")
        deadline = time.monotonic() + limit
        last_error: BaseException | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and last_error is not None:
                break
            try:
                response = self.health(timeout=min(self.timeout, max(remaining, 0.01)))
                if require_ready:
                    try:
                        health_json = response.json()
                    except (TypeError, ValueError):
                        health_json = None
                    if isinstance(health_json, Mapping) and health_json.get("state") not in (None, "ready"):
                        raise UpstreamError(503, response.body, response.headers,
                                            message=f"upstream state is {health_json['state']!r}")
                return response
            except (UpstreamError, OSError) as exc:
                last_error = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(float(poll_interval), remaining))
        raise HealthTimeout(f"health endpoint did not become ready within {limit:g}s: {last_error}")

    def start(self) -> None:
        """Run the optional start argv hook, without invoking a shell."""
        self._run_hook(self.start_command, "start")

    def stop(self) -> None:
        """Run the optional stop argv hook, without invoking a shell."""
        self._run_hook(self.stop_command, "stop")

    def _run_hook(self, command: tuple[str, ...] | None, action: str) -> None:
        if command is None:
            return
        try:
            subprocess.run(command, check=True, timeout=self.command_timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise LifecycleError(f"{action} command failed: {exc}") from exc

    @staticmethod
    def map_nimblechonk_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
        """Map NimbleChonk's stats JSON to Basalt's metrics fields.

        The speed fields remain generic.  Live prefill progress and the upstream's own totals/metadata are retained as
        well: Basalt uses them for the live dashboard instead of replacing them with the last completed request.
        """
        if not isinstance(stats, Mapping):
            raise TypeError("stats must be a mapping")
        live = stats.get("live") if isinstance(stats.get("live"), Mapping) else {}
        last = stats.get("last") if isinstance(stats.get("last"), Mapping) else {}
        best = stats.get("best") if isinstance(stats.get("best"), Mapping) else {}
        totals = stats.get("totals") if isinstance(stats.get("totals"), Mapping) else {}
        cache = stats.get("cache") if isinstance(stats.get("cache"), Mapping) else {}
        tiers = stats.get("tiers") if isinstance(stats.get("tiers"), Mapping) else {}
        guardrails = stats.get("guardrails") if isinstance(stats.get("guardrails"), Mapping) else {}
        last_decode = _ratio(last.get("gen_tokens"), last.get("gen_s"))
        if last_decode is None:
            last_decode = _number(last.get("decode_tps"))
        live_prefill = _number(live.get("prefill_tps"))
        if live_prefill is None:
            live_prefill = _ratio(live.get("prefill_done"), live.get("prefill_s"))
        last_prefill = _number(last.get("prefill_tps"))
        prompt = _number(last.get("prompt_tokens"))
        cached = _number(last.get("cached_tokens"))
        if last_prefill is None and prompt is not None and cached is not None:
            last_prefill = _ratio(max(0, prompt - cached), last.get("prefill_s"))
        result = {
            "live": {
                "tok_s": _number(live.get("decode_tps")),
                "prefill_tok_s_mean": live_prefill,
            },
            "last": {
                "decode_tok_s": last_decode,
                "prefill_tps": last_prefill,
                "prompt_tokens": last.get("prompt_tokens"),
                "cached_tokens": last.get("cached_tokens"),
                "gen_tokens": last.get("gen_tokens"),
                "prefill_s": _number(last.get("prefill_s")),
                "gen_s": _number(last.get("gen_s")),
                "finish_reason": last.get("finish_reason"),
            },
            "best": {
                "tok_s": _number(best.get("decode_tps")),
                "prefill_tok_s_mean": _number(best.get("prefill_tps")),
            },
            "history": {
                "tok_s": _history(stats.get("decode_hist")),
                "prefill_tok_s_mean": _history(stats.get("prefill_hist")),
            },
        }
        for key in ("prefill_done", "prefill_total", "prefill_s"):
            if key in live:
                result["live"][key] = _number(live[key])
        for source, target in (("gen_tokens", "generated"), ("gen_s", "gen_s")):
            if source in live:
                result["live"][target] = _number(live[source])
        if "cache_mode" in last:
            result["last"]["cache_mode"] = last["cache_mode"]
        if totals:
            result["totals"] = {
                "requests": _number(totals.get("requests")),
                "prompt": _number(totals.get("prompt_tokens")),
                "reused": _number(totals.get("cached_tokens")),
                "written": _number(totals.get("gen_tokens")),
                "prompt_ms": _milliseconds(totals.get("prefill_s")),
                "decode_ms": _milliseconds(totals.get("gen_s")),
                "avg_decode_tok_s": _number(totals.get("avg_decode_tps")),
                "cache_hit_pct": _number(totals.get("cache_hit_pct")),
            }
        upstream = {}
        for key in ("state", "active_req_id", "device", "gpu_arch", "version", "commit", "model"):
            if key in stats:
                upstream[key] = stats[key]
        for key in ("queued", "ctx_max", "uptime_s"):
            if key in stats:
                upstream[key] = _number(stats[key])
        if cache:
            upstream["cache"] = {key: cache[key] for key in (
                "live_tokens", "max_ctx", "ctx_used_pct", "last_mode", "last_miss_reason", "trie_nodes",
                "disk_entries", "disk_used_mb", "disk_max_gb", "disk_used_pct", "disk_hits",
            ) if key in cache}
        if tiers:
            upstream["tiers"] = {key: tiers[key] for key in (
                "n_managed", "vram_slots", "ram_slots", "ssd_slots", "vram_hit_pct", "ram_hit_pct", "ssd_hit_pct",
                "promotions", "evictions", "ram_arena_gb", "vram_dense_gb", "vram_slab_gb", "kv_gb",
                "vram_used_gb", "vram_free_gb", "vram_total_gb", "cpu_threads", "cpu_kernel",
            ) if key in tiers}
        if guardrails:
            upstream["guardrails"] = {key: _number(guardrails[key]) for key in (
                "ram_limit_gib", "ram_used_pct", "ram_hard_gib", "ram_soft_gib", "ram_avail_gib",
                "vram_hard_mb", "vram_soft_mb", "cpu_hard_pct", "cpu_soft_pct", "cpu_used_pct",
                "phys_cores_used", "phys_cores_total",
            ) if key in guardrails}
        if upstream:
            result["upstream"] = upstream
        return result

    def metrics_snapshot(self, stats_path: str = "/api/stats", *, timeout: float | None = None) -> dict[str, Any]:
        """Fetch and map an upstream stats endpoint (NimbleChonk by default)."""
        response = self.request("GET", stats_path, timeout=timeout)
        stats = response.json()
        if not isinstance(stats, Mapping):
            raise ValueError("upstream stats response must be a JSON object")
        return self.map_nimblechonk_stats(stats)

    def stream_sse(self, path: str, payload: Any, *, cancel: Any = None, headers: Mapping[str, str] | None = None,
                   timeout: float | None = None, set_model: bool = True,
                   require_done: bool = True) -> Iterator[bytes]:
        """Yield raw SSE lines and close the upstream connection on every exit.

        ``cancel`` may be a threading.Event or any object with is_set().
        Cancellation interrupts the read by shutting the socket down (see
        ``_watch_cancellation``), so the response is read with the full
        ``wait`` timeout: a short socket timeout would poison http.client's
        buffered reader and turn a brief gap between SSE lines into an EOF.
        A clean EOF before [DONE] is an UpstreamStreamError unless
        require_done=False or cancellation wins.
        """
        wait = self.timeout if timeout is None else self._positive_timeout(timeout, "timeout")
        if cancel is not None and cancel.is_set():
            raise StreamCancelled("upstream stream was cancelled")
        body = self._json_body(payload, set_model)
        request_headers = self._headers(headers, json_body=body is not None, sse=True)
        connection, target = self._open(path, wait)
        response = None
        state = {"sock": None, "response": None}
        cleanup_cancel = self._watch_cancellation(cancel, connection, state)
        saw_done = False
        try:
            connection.request("POST", target, body=body, headers=request_headers)
            state["sock"] = self._track_socket(connection)
            response = connection.getresponse()
            state["response"] = response
            response_headers = dict(response.getheaders())
            if not 200 <= response.status < 300:
                error_body = response.read()
                raise UpstreamError(response.status, error_body, response_headers)
            sock = state["sock"] or connection.sock
            if sock is not None:
                sock.settimeout(wait)
            while True:
                if cancel is not None and cancel.is_set():
                    raise StreamCancelled("upstream stream was cancelled")
                try:
                    line = response.readline()
                except (socket.timeout, TimeoutError):
                    if cancel is not None and cancel.is_set():
                        raise StreamCancelled("upstream stream was cancelled")
                    raise UpstreamTimeoutError(f"upstream stream timed out: {path}")
                if not line:
                    if cancel is not None and cancel.is_set():
                        raise StreamCancelled("upstream stream was cancelled")
                    if require_done and not saw_done:
                        raise UpstreamStreamError(f"upstream stream ended before [DONE]: {path}")
                    return
                if line.strip().startswith(b"data:") and line.strip()[5:].strip() == b"[DONE]":
                    saw_done = True
                    yield line
                    # [DONE] completes the event; do not wait for a persistent upstream to close its connection.
                    # Consume the event's blank line when it is already available, but never turn a valid DONE into
                    # a timeout merely because the server keeps the socket open. A short timeout is safe here:
                    # no further reads are needed once the blank line is skipped.
                    if sock is not None:
                        sock.settimeout(min(wait, self._CANCEL_POLL_S))
                    try:
                        ending = response.readline()
                    except (socket.timeout, TimeoutError, OSError, http.client.HTTPException):
                        ending = b""
                    if ending and not ending.strip():
                        yield ending
                    return
                yield line
        except StreamCancelled:
            raise
        except UpstreamError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            raise UpstreamTimeoutError(f"upstream stream timed out: {path}") from exc
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.is_set():
                raise StreamCancelled("upstream stream was cancelled") from exc
            raise UpstreamStreamError(f"upstream stream failed: {path}") from exc
        finally:
            cleanup_cancel()
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            self._discard_connection(connection, state["sock"])
            try:
                connection.close()
            except OSError:
                pass
