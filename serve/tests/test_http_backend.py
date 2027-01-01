"""Offline tests for the standalone external HTTP backend client."""
from __future__ import annotations

import http.server
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.http_backend import (
    ConfigurationError,
    HealthTimeout,
    HTTPBackendClient,
    LifecycleError,
    StreamCancelled,
    UpstreamConnectionError,
    UpstreamError,
    UpstreamStreamError,
    UpstreamTimeoutError,
)


SSE_BODY = (
    b": prefilling done/total\r\n"
    b"\r\n"
    b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\r\n"
    b"\r\n"
    b": keepalive\r\n"
    b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"cached_tokens\":2,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\r\n"
    b"\r\n"
    b"data: [DONE]\r\n"
    b"\r\n"
)

STATS = {
    "state": "generating",
    "device": "not part of the generic speed snapshot",
    "live": {"decode_tps": 148.2, "prefill_tps": 3157.9, "gen_tokens": 120, "gen_s": 0.81},
    "last": {"decode_tps": 152.1, "prefill_tps": 3180.0, "prompt_tokens": 100, "cached_tokens": 20,
             "gen_tokens": 256, "prefill_s": 0.5, "gen_s": 1.68},
    "best": {"decode_tps": 172.6, "prefill_tps": 3515.0},
    "decode_hist": [120.1, 145.3],
    "prefill_hist": [1800.0, 3150.2],
}


class FakeUpstream:
    """A loopback-only HTTP server; no model or engine is involved."""

    def __init__(self):
        self.requests = []
        self.health_failures = 0
        self.health_attempts = 0
        self.health_states = []
        self.cancel_release = threading.Event()
        self.cancel_started = threading.Event()
        self.chat_started = threading.Event()
        self.chat_release = threading.Event()
        self.lock = threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def record(self, body=b""):
                with outer.lock:
                    outer.requests.append({
                        "method": self.command,
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "body": body,
                    })

            def send_bytes(self, status, body, content_type="application/json", extra=None):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                for key, value in (extra or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def send_json(self, status, value, extra=None):
                self.send_bytes(status, json.dumps(value).encode(), extra=extra)

            def do_GET(self):
                self.record()
                if self.path == "/health":
                    outer.health_attempts += 1
                    if outer.health_attempts <= outer.health_failures:
                        self.send_json(503, {"status": "starting"})
                    elif outer.health_states:
                        self.send_json(200, {"status": "ok", "state": outer.health_states.pop(0)})
                    else:
                        self.send_json(200, {"status": "ok", "state": "ready"})
                elif self.path == "/api/stats":
                    self.send_json(200, STATS)
                elif self.path == "/v1/models":
                    self.send_json(200, {"object": "list", "data": [{"id": "upstream-model", "object": "model"}]})
                elif self.path == "/v1/models/upstream-model":
                    self.send_json(200, {"id": "upstream-model", "object": "model"})
                elif self.path == "/slow":
                    time.sleep(0.2)
                    self.send_json(200, {"ok": True})
                elif self.path == "/slow-headers":
                    time.sleep(1)
                    self.send_json(200, {"ok": True})
                elif self.path.startswith("/error/"):
                    code = int(self.path.rsplit("/", 1)[1])
                    self.send_json(code, {"error": {"message": "fake upstream error"}})
                else:
                    self.send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                self.record(body)
                if self.path == "/raw":
                    self.send_bytes(200, body, "application/octet-stream")
                elif self.path.startswith("/v1/chat/completions"):
                    payload = json.loads(body)
                    if payload.get("upstream_error"):
                        self.send_json(503, {"error": {"message": "upstream failed"}})
                        return
                    if payload.get("stream_eof"):
                        self.send_stream(b"data: {\"choices\":[]}\n\n")
                        return
                    if payload.get("delay"):
                        outer.chat_started.set()
                        outer.chat_release.wait(2)
                    if payload.get("stream"):
                        self.send_stream(SSE_BODY)
                    else:
                        self.send_json(200, {"ok": True, "echo": payload})
                elif self.path == "/stream":
                    self.send_stream(SSE_BODY)
                elif self.path == "/stream-eof":
                    self.send_stream(b"data: {\"choices\":[]}\n\n")
                elif self.path == "/stream-slow-headers":
                    time.sleep(1)
                    try:
                        self.send_stream(SSE_BODY)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                elif self.path == "/stream-error":
                    self.send_json(503, {"error": {"message": "runtime failed"}})
                elif self.path == "/stream-delayed":
                    # First line, then a gap longer than any short poll timeout,
                    # then the rest of the stream.
                    self.send_stream_headers()
                    try:
                        self.wfile.write(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n")
                        self.wfile.flush()
                        time.sleep(0.5)
                        self.wfile.write(b"data: [DONE]\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                elif self.path == "/stream-cancel":
                    self.send_stream_headers()
                    try:
                        self.wfile.write(b": keepalive\r\n")
                        self.wfile.flush()
                        outer.cancel_started.set()
                        outer.cancel_release.wait(2)
                        self.wfile.write(b"data: [DONE]\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        self.close_connection = True
                else:
                    self.send_json(404, {"error": {"message": "not found"}})

            def send_stream_headers(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def send_stream(self, body):
                self.send_stream_headers()
                try:
                    self.wfile.write(body)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.cancel_release.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


class HTTPBackendClientTests(unittest.TestCase):
    def setUp(self):
        self.upstream = FakeUpstream()
        self.addCleanup(self.upstream.close)
        self.client = HTTPBackendClient(self.upstream.base_url, "upstream-model", timeout=1)

    def test_raw_and_json_forwarding_preserve_payload_and_response(self):
        response = self.client.request_json("POST", "/v1/chat/completions", {
            "model": "local-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "tools": [{"type": "function", "function": {"name": "f"}}],
        })
        self.assertEqual(response.status, 200)
        self.assertTrue(response.json()["ok"])
        sent = json.loads(self.upstream.requests[-1]["body"])
        self.assertEqual(sent["model"], "upstream-model")
        self.assertEqual(sent["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(sent["tools"][0]["function"]["name"], "f")
        self.assertEqual(self.upstream.requests[-1]["headers"]["Content-Type"], "application/json")

        raw = b'{"already":"encoded"}'
        response = self.client.request("POST", "/raw", raw)
        self.assertEqual(response.body, raw)
        self.assertEqual(self.upstream.requests[-1]["body"], raw)

        self.client.request_json("POST", "/v1/chat/completions", {"model": "keep-me"}, set_model=False)
        self.assertEqual(json.loads(self.upstream.requests[-1]["body"])["model"], "keep-me")

    def test_api_key_comes_from_environment_and_secret_file(self):
        with tempfile.TemporaryDirectory() as directory:
            secret = Path(directory) / "key"
            secret.write_text("file-secret\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"FAKE_BACKEND_KEY": "env-secret"}):
                client = HTTPBackendClient(self.upstream.base_url, "m", api_key_env="FAKE_BACKEND_KEY")
                client.request("GET", "/api/stats")
                self.assertEqual(self.upstream.requests[-1]["headers"]["Authorization"], "Bearer env-secret")
                os.environ["FAKE_BACKEND_KEY"] = "rotated-secret"
                client.request("GET", "/api/stats")
                self.assertEqual(self.upstream.requests[-1]["headers"]["Authorization"], "Bearer rotated-secret")
            client = HTTPBackendClient(self.upstream.base_url, "m", api_key_file=secret)
            client.request("GET", "/api/stats")
            self.assertEqual(self.upstream.requests[-1]["headers"]["Authorization"], "Bearer file-secret")

        missing = HTTPBackendClient(self.upstream.base_url, "m", api_key_env="FAKE_BACKEND_KEY_MISSING")
        with self.assertRaises(ConfigurationError):
            missing.request("GET", "/api/stats")

    def test_health_wait_retries_and_times_out(self):
        self.upstream.health_failures = 2
        self.client.health_path = "/health"
        response = self.client.wait_until_healthy(timeout=2, poll_interval=0.01)
        self.assertEqual(response.json()["state"], "ready")
        self.assertEqual(self.upstream.health_attempts, 3)

        self.upstream.health_attempts = 0
        self.upstream.health_failures = 0
        self.upstream.health_states = ["prefilling", "ready"]
        response = self.client.wait_until_healthy(timeout=2, poll_interval=0.01)
        self.assertEqual(response.json()["state"], "ready")
        self.assertEqual(self.upstream.health_attempts, 2)

        self.upstream.health_failures = 1000
        with self.assertRaises(HealthTimeout):
            self.client.wait_until_healthy(timeout=0.05, poll_interval=0.01)

    def test_lifecycle_hooks_use_argv_without_a_shell(self):
        client = HTTPBackendClient(
            self.upstream.base_url, "m",
            start_command="fake-backend start --flag",
            stop_command=["fake-backend", "stop"],
        )
        with mock.patch("serve.http_backend.subprocess.run") as run:
            client.start()
            client.stop()
        self.assertEqual(run.call_args_list[0].args[0], ("fake-backend", "start", "--flag"))
        self.assertEqual(run.call_args_list[1].args[0], ("fake-backend", "stop"))
        self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))
        self.assertTrue(all("shell" not in call.kwargs for call in run.call_args_list))
        with mock.patch("serve.http_backend.subprocess.run", side_effect=OSError("no command")):
            with self.assertRaises(LifecycleError):
                client.start()

    def test_upstream_http_errors_keep_body_and_map_gateway_status(self):
        for code, gateway in ((400, 400), (401, 401), (413, 413), (500, 502), (503, 502)):
            with self.subTest(code=code):
                with self.assertRaises(UpstreamError) as caught:
                    self.client.request("GET", f"/error/{code}")
                error = caught.exception
                self.assertEqual(error.status, code)
                self.assertEqual(error.gateway_status, gateway)
                self.assertEqual(error.json()["error"]["message"], "fake upstream error")
                self.assertIn("Content-Type", error.headers)

    def test_connection_and_timeout_errors_have_distinct_gateway_statuses(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        refused = HTTPBackendClient(f"http://127.0.0.1:{port}", "m", timeout=0.2)
        with self.assertRaises(UpstreamConnectionError) as caught:
            refused.request("GET", "/health")
        self.assertEqual(caught.exception.gateway_status, 502)

        with self.assertRaises(UpstreamTimeoutError) as caught:
            self.client.request("GET", "/slow", timeout=0.05)
        self.assertEqual(caught.exception.gateway_status, 504)

    def test_streaming_forwards_raw_sse_and_upstream_model(self):
        lines = list(self.client.stream_sse("/stream", {"stream": True, "model": "alias"}))
        self.assertEqual(b"".join(lines), SSE_BODY)
        sent = json.loads(self.upstream.requests[-1]["body"])
        self.assertEqual(sent["model"], "upstream-model")
        self.assertTrue(sent["stream"])
        self.assertEqual(self.upstream.requests[-1]["headers"]["Accept"], "text/event-stream")

    def test_streaming_distinguishes_premature_eof_and_http_errors(self):
        stream = self.client.stream_sse("/stream-eof", {"stream": True})
        self.assertEqual(next(stream), b"data: {\"choices\":[]}\n")
        with self.assertRaises(UpstreamStreamError):
            list(stream)
        stream.close()

        lines = list(self.client.stream_sse("/stream-eof", {"stream": True}, require_done=False))
        self.assertEqual(b"".join(lines), b"data: {\"choices\":[]}\n\n")
        with self.assertRaises(UpstreamError) as caught:
            list(self.client.stream_sse("/stream-error", {"stream": True}))
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual(caught.exception.json()["error"]["message"], "runtime failed")

    def test_streaming_survives_a_gap_between_lines(self):
        # A pause between SSE lines must not poison the buffered reader or
        # turn into a premature EOF.
        lines = list(self.client.stream_sse("/stream-delayed", {"stream": True}, timeout=5))
        self.assertEqual(
            b"".join(lines),
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\r\n\r\n'
            b"data: [DONE]\r\n\r\n",
        )

    def test_streaming_cancellation_closes_the_iterator_without_done(self):
        cancel = threading.Event()
        stream = self.client.stream_sse("/stream-cancel", {"stream": True}, cancel=cancel, timeout=1)
        try:
            self.assertEqual(next(stream), b": keepalive\r\n")
            self.assertTrue(self.upstream.cancel_started.wait(1))
            timer = threading.Timer(0.1, cancel.set)
            timer.start()
            with self.assertRaises(StreamCancelled):
                next(stream)
            timer.join(timeout=1)
        finally:
            cancel.set()
            stream.close()
            self.upstream.cancel_release.set()

    def test_cancellation_interrupts_header_waits(self):
        for kind in ("request", "stream"):
            with self.subTest(kind=kind):
                cancel = threading.Event()
                timer = threading.Timer(0.05, cancel.set)
                timer.start()
                started = time.monotonic()
                try:
                    with self.assertRaises(StreamCancelled):
                        if kind == "request":
                            self.client.request("GET", "/slow-headers", cancel=cancel, timeout=5)
                        else:
                            next(self.client.stream_sse("/stream-slow-headers", {"stream": True},
                                                        cancel=cancel, timeout=5))
                    self.assertLess(time.monotonic() - started, 0.8)
                finally:
                    cancel.set()
                    timer.join(timeout=1)

    def test_close_interrupts_an_active_stream(self):
        stream = self.client.stream_sse("/stream-cancel", {"stream": True}, timeout=5)
        try:
            self.assertEqual(next(stream), b": keepalive\r\n")
            self.assertTrue(self.upstream.cancel_started.wait(1))
            started = time.monotonic()
            self.client.close()
            with self.assertRaises(UpstreamStreamError):
                next(stream)
            self.assertLess(time.monotonic() - started, 0.8)
        finally:
            stream.close()
            self.upstream.cancel_release.set()

    def test_metrics_snapshot_maps_speed_and_upstream_metadata(self):
        snapshot = self.client.metrics_snapshot()
        self.assertEqual(set(snapshot), {"live", "last", "best", "history", "upstream"})
        self.assertEqual(snapshot["live"], {"tok_s": 148.2, "prefill_tok_s_mean": 3157.9,
                                            "generated": 120.0, "gen_s": 0.81})
        self.assertAlmostEqual(snapshot["last"]["decode_tok_s"], 256 / 1.68)
        self.assertEqual(snapshot["best"], {"tok_s": 172.6, "prefill_tok_s_mean": 3515.0})
        self.assertEqual(snapshot["history"], {"tok_s": [120.1, 145.3], "prefill_tok_s_mean": [1800.0, 3150.2]})
        self.assertEqual(snapshot["upstream"], {"state": "generating", "device": "not part of the generic speed snapshot"})
        self.assertNotIn("device", snapshot)

        fallback = HTTPBackendClient.map_nimblechonk_stats({
            "live": {"prefill_done": 100, "prefill_s": 2},
            "last": {"decode_tps": 42.5, "gen_s": 0},
            "decode_hist": [1, True, -1, float("nan")],
        })
        self.assertEqual(fallback["live"]["prefill_tok_s_mean"], 50)
        self.assertEqual(fallback["last"]["decode_tok_s"], 42.5)
        self.assertEqual(fallback["history"]["tok_s"], [1.0])

    def test_metrics_snapshot_preserves_live_prefill_and_upstream_totals(self):
        snapshot = HTTPBackendClient.map_nimblechonk_stats({
            "state": "prefilling", "active_req_id": "chatcmpl-1", "queued": 2,
            "device": "GPU", "gpu_arch": "blackwell", "ctx_max": 524288, "uptime_s": 12.5,
            "model": "upstream-model", "version": "1.2.5", "commit": "abc",
            "live": {"decode_tps": 0, "gen_tokens": 0, "gen_s": 0, "prefill_done": 50,
                     "prefill_total": 100, "prefill_s": 0.25, "prefill_tps": 200},
            "last": {"decode_tps": 80, "prefill_tps": 1600, "prompt_tokens": 100, "cached_tokens": 20,
                     "gen_tokens": 10, "prefill_s": 0.05, "gen_s": 0.125, "cache_mode": "msg-continue"},
            "totals": {"requests": 7, "prompt_tokens": 1000, "cached_tokens": 800, "gen_tokens": 70,
                       "prefill_s": 2.5, "gen_s": 1.25, "avg_decode_tps": 56, "cache_hit_pct": 80},
            "cache": {"live_tokens": 100, "ctx_used_pct": 12.5, "disk_used_mb": 10},
            "tiers": {"vram_hit_pct": 90, "ram_hit_pct": 8, "ssd_hit_pct": 2, "cpu_kernel": "AVX-512"},
            "guardrails": {"ram_limit_gib": 32, "ram_avail_gib": 4.5, "cpu_used_pct": 75,
                           "phys_cores_used": 6, "phys_cores_total": 8},
        })
        self.assertEqual(snapshot["live"]["prefill_done"], 50)
        self.assertEqual(snapshot["live"]["prefill_total"], 100)
        self.assertEqual(snapshot["live"]["prefill_s"], 0.25)
        self.assertEqual(snapshot["live"]["generated"], 0)
        self.assertEqual(snapshot["last"]["cache_mode"], "msg-continue")
        self.assertEqual(snapshot["totals"]["prompt_ms"], 2500)
        self.assertEqual(snapshot["totals"]["decode_ms"], 1250)
        self.assertEqual(snapshot["totals"]["cache_hit_pct"], 80)
        self.assertEqual(snapshot["upstream"]["state"], "prefilling")
        self.assertEqual(snapshot["upstream"]["ctx_max"], 524288)
        self.assertEqual(snapshot["upstream"]["cache"]["live_tokens"], 100)
        self.assertEqual(snapshot["upstream"]["tiers"]["vram_hit_pct"], 90)
        self.assertEqual(snapshot["upstream"]["tiers"]["cpu_kernel"], "AVX-512")
        self.assertEqual(snapshot["upstream"]["guardrails"]["phys_cores_used"], 6)
        self.assertEqual(snapshot["upstream"]["guardrails"]["ram_avail_gib"], 4.5)

    def test_close_is_idempotent_and_later_requests_use_fresh_connections(self):
        self.client.close()
        self.client.close()
        response = self.client.request("GET", "/api/stats")
        self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
