"""Integration tests for the external HTTP service behind the real Basalt handler/router."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import EngineDied, EngineStartError
from serve.external_service import ExternalService
from serve.handler import _external_token_started, serve
from serve.http_backend import HTTPBackendClient
from serve.router import Router
from serve.tests.test_http_backend import FakeUpstream, SSE_BODY
from serve.util.ui_state import UIState


class NativeStub:
    def __init__(self):
        self.model = "native"
        self.gpu_indices = [0]
        self.gpu_index = 0
        self.vision_card = None


class ExternalBackendIntegration(unittest.TestCase):
    def setUp(self):
        self.upstream = FakeUpstream()
        self.client = HTTPBackendClient(self.upstream.base_url, "upstream-model", timeout=2)
        self.service = ExternalService(self.client, model="external")
        self.router = Router([self.service])
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.upstream.chat_release.set()
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.upstream.close()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            payload = json.dumps(body).encode() if body is not None else None
            request_headers = {"Content-Type": "application/json", **(headers or {})} if body is not None else headers
            connection.request(method, path, body=payload, headers=request_headers or {})
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    @staticmethod
    def chat(**extra):
        return {"model": "external", "messages": [{"role": "user", "content": "hi"}], **extra}

    def test_forwarding_models_headers_and_native_refusals(self):
        status, body, _ = self.request(
            "POST", "/v1/chat/completions?foo=bar", self.chat(),
            {"X-Test": "kept", "Authorization": "basalt-secret"},
        )
        self.assertEqual(status, 200, body)
        sent = self.upstream.requests[-1]
        self.assertEqual(sent["path"], "/v1/chat/completions?foo=bar")
        self.assertEqual(sent["headers"]["X-Test"], "kept")
        self.assertNotEqual(sent["headers"].get("Authorization"), "basalt-secret")
        self.assertEqual(json.loads(sent["body"])["model"], "upstream-model")

        status, body, _ = self.request("GET", "/v1/models")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["data"][0]["id"], "upstream-model")
        status, body, _ = self.request("GET", "/v1/models/external")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["id"], "upstream-model")

        status, body, _ = self.request("GET", "/v1/status")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["service"], "external_http")
        status, _, _ = self.request("POST", "/v1/trace", {})
        self.assertEqual(status, 409)
        status, _, _ = self.request("GET", "/props")
        self.assertEqual(status, 501)

    def test_streaming_and_upstream_last_speed(self):
        status, body, _ = self.request("POST", "/v1/chat/completions", self.chat(stream=True))
        self.assertEqual(status, 200, body)
        self.assertEqual(body, SSE_BODY)
        metrics = self.service.metrics()
        self.assertTrue(metrics["external"])
        self.assertEqual(metrics["requests"][0]["id"], "upstream-last")
        self.assertAlmostEqual(metrics["requests"][0]["decode_tok_s"], 256 / 1.68, places=1)
        self.assertEqual(metrics["requests"][0]["prompt_tokens"], 100)
        self.assertEqual(metrics["requests"][0]["reused"], 20)

    def test_upstream_stream_error_keeps_http_response(self):
        status, body, _ = self.request("POST", "/v1/chat/completions", self.chat(stream=True, upstream_error=True))
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["error"]["message"], "upstream failed")
        self.assertFalse(body.startswith(b"data:"))

    def test_midstream_error_ends_with_done(self):
        status, body, _ = self.request("POST", "/v1/chat/completions", self.chat(stream=True, stream_eof=True))
        self.assertEqual(status, 200, body)
        self.assertIn(b'"error"', body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"), body)

    def test_external_responses_include_cors(self):
        origin = "https://console.example"
        self.router.shared.cors_origins = [origin]
        for method, path, body in (
            ("POST", "/v1/chat/completions", self.chat()),
            ("POST", "/v1/chat/completions", self.chat(upstream_error=True)),
            ("GET", "/v1/models", None),
        ):
            with self.subTest(method=method, path=path, body=body):
                status, _, headers = self.request(method, path, body, {"Origin": origin})
                self.assertIn(status, (200, 503))
                self.assertEqual(headers.get("Access-Control-Allow-Origin"), origin)

    def test_load_and_unload_controls(self):
        for path, expected in (("/v1/load", "loaded"), ("/v1/unload", "unloaded"), ("/v1/load", "loaded")):
            status, body, _ = self.request("POST", path, {"model": "external"})
            self.assertEqual(status, 200, body)
            self.assertEqual(json.loads(body)["status"], expected)

    def test_unload_refuses_an_active_request(self):
        result = {}

        def call():
            result["response"] = self.request("POST", "/v1/chat/completions", self.chat(delay=True))

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        try:
            self.assertTrue(self.upstream.chat_started.wait(2))
            status, body, _ = self.request("POST", "/v1/unload", {"model": "external"})
            self.assertEqual(status, 409, body)
            self.assertEqual(json.loads(body)["error"]["type"], "model_busy")
            self.assertTrue(self.service.loaded())
        finally:
            self.upstream.chat_release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["response"][0], 200)

    def test_local_speed_fallback(self):
        client = mock.Mock()
        client.metrics_snapshot.side_effect = RuntimeError("stats unavailable")
        service = ExternalService(client, model="external")
        service.begin_request("/v1/chat/completions")
        service.first_token()
        time.sleep(0.01)
        row = service.finish_request(path="/v1/chat/completions", prompt_tokens=10, cached_tokens=2,
                                     completion_tokens=5)
        self.assertIsNotNone(row["prompt_ms"])
        self.assertIsNotNone(row["decode_tok_s"])
        self.assertIsNotNone(row["prefill_tok_s"])
        metrics = service.metrics()
        self.assertEqual(metrics["requests"][0]["output_tokens"], 5)
        self.assertTrue(any(value is not None for value in metrics["history"]["tok_s"]))

    def test_upstream_metrics_poll_uses_a_bounded_timeout(self):
        client = mock.Mock()
        client.metrics_snapshot.return_value = {}
        service = ExternalService(client, model="external")
        service._upstream_snapshot()
        client.metrics_snapshot.assert_called_once_with(timeout=service._METRICS_TIMEOUT_S)

    def test_role_only_chunk_does_not_start_generation(self):
        self.assertFalse(_external_token_started({"choices": [{"delta": {"role": "assistant"}}]}))
        self.assertFalse(_external_token_started({"choices": [{"delta": {}}]}))
        self.assertTrue(_external_token_started({"choices": [{"delta": {"content": "hello"}}]}))
        self.assertTrue(_external_token_started({"choices": [{"delta": {"reasoning_content": "think"}}]}))
        self.assertTrue(_external_token_started({"choices": [{"delta": {"tool_calls": [{"id": "call"}]}}]}))
        self.assertTrue(_external_token_started({"choices": [{"text": "hello"}]}))

    def test_live_prefill_and_upstream_totals_reach_metrics(self):
        client = mock.Mock()
        client.metrics_snapshot.return_value = {
            "live": {"tok_s": 0, "prefill_tok_s_mean": 1200, "prefill_done": 50,
                     "prefill_total": 100, "prefill_s": 0.04, "generated": 0, "gen_s": 0},
            "upstream": {"state": "prefilling", "queued": 2, "ctx_max": 524288,
                         "device": "GPU", "uptime_s": 10},
            "totals": {"requests": 7, "prompt": 1000, "reused": 800, "written": 70,
                       "prompt_ms": 2500, "decode_ms": 1250, "cache_hit_pct": 80},
            "last": {}, "best": {}, "history": {},
        }
        service = ExternalService(client, model="external")
        service._loaded = True
        service.begin_request("/v1/chat/completions")
        run = service.run_state()
        self.assertEqual(run["state"], "reading")
        self.assertEqual(run["prefill_tok_s_mean"], 1200)
        self.assertEqual(run["prefill_done"], 50)
        self.assertEqual(run["prefill_total"], 100)
        metrics = service.metrics()
        self.assertEqual(metrics["live"]["prefill_tok_s_mean"], 1200)
        self.assertEqual(metrics["live"]["prefill_done"], 50)
        self.assertEqual(metrics["totals"]["requests"], 7)
        self.assertEqual(metrics["totals"]["source"], "upstream")
        self.assertEqual(metrics["engine"]["max_context"], 524288)
        self.assertEqual(metrics["upstream"]["device"], "GPU")

    def test_live_speed_history_precedes_stale_upstream_history(self):
        client = mock.Mock()
        client.metrics_snapshot.return_value = {
            "live": {"tok_s": 123.4, "prefill_tok_s_mean": 0},
            "upstream": {"state": "generating"},
            "history": {"tok_s": [10.0], "prefill_tok_s_mean": [20.0]},
        }
        service = ExternalService(client, model="external")
        self.addCleanup(service.close)
        service._loaded = True
        service.begin_request("/v1/chat/completions")
        service.first_token()

        generating = service.metrics()
        self.assertEqual(generating["history"]["tok_s"], [123.4])
        self.assertEqual(generating["history"]["prefill_tok_s_mean"], [None])

        client.metrics_snapshot.return_value = {
            "live": {"tok_s": 0, "prefill_tok_s_mean": 1200},
            "upstream": {"state": "prefilling"},
            "history": {"tok_s": [10.0], "prefill_tok_s_mean": [20.0]},
        }
        service._stats_at = 0
        prefilling = service.metrics()
        self.assertEqual(prefilling["history"]["tok_s"], [123.4, None])
        self.assertEqual(prefilling["history"]["prefill_tok_s_mean"], [None, 1200.0])

        service.finish_request(path="/v1/chat/completions", prompt_tokens=100, cached_tokens=20,
                               completion_tokens=10)
        client.metrics_snapshot.return_value = {
            "live": {"tok_s": 0, "prefill_tok_s_mean": 0},
            "upstream": {"state": "ready"},
            "history": {"tok_s": [10.0], "prefill_tok_s_mean": [20.0]},
        }
        service._stats_at = 0
        idle = service.metrics()
        self.assertEqual(idle["history"]["tok_s"], [123.4, None, 0.0])
        self.assertEqual(idle["history"]["prefill_tok_s_mean"], [None, 1200.0, 0.0])

    def test_hardware_combines_basalt_telemetry_and_upstream_fallback(self):
        gib = 1024 ** 3
        client = mock.Mock()
        client.metrics_snapshot.return_value = {
            "upstream": {
                "device": "NVIDIA Test GPU", "gpu_arch": "sm_120", "uptime_s": 12,
                "tiers": {"vram_total_gb": 16, "vram_free_gb": 4, "vram_used_gb": 12,
                          "vram_dense_gb": 2, "vram_slab_gb": 3, "kv_gb": 1,
                          "ram_arena_gb": 10, "cpu_threads": 6, "cpu_kernel": "AVX-512"},
                "guardrails": {"ram_limit_gib": 32, "ram_avail_gib": 4, "cpu_used_pct": 75,
                               "phys_cores_used": 6, "phys_cores_total": 8},
            },
            "history": {},
        }
        service = ExternalService(client, model="external", gpu=0)
        service._loaded = True
        telemetry = mock.Mock()
        telemetry.snapshot.return_value = {
            "now": {"gpus": [{"index": 0, "mem_used": 8 * gib, "mem_total": 16 * gib, "util": 55}],
                    "cpu": 25, "ram_used": 20 * gib, "ram_total": 64 * gib, "ram_cached": 5 * gib},
            "static": {"gpus": [{"index": 0, "name": "NVIDIA Test GPU", "bus": None}], "cpu_name": "Test CPU"},
            "history": {"gpus": [{"index": 0, "util": [55]}]},
        }
        service.telemetry = telemetry
        self.addCleanup(service.close)
        metrics = service.metrics()
        hardware = metrics["hardware"]
        self.assertTrue(hardware["local_telemetry"])
        self.assertEqual(hardware["cpu_source"], "basalt")
        self.assertEqual(hardware["gpus"][0]["util"], 55)
        self.assertEqual(hardware["gpus"][0]["vram_components"]["dense"], 2 * gib)
        self.assertIsNone(hardware["gpus"][0]["vram_parts"])
        self.assertIsNone(hardware["ram_parts"])
        self.assertEqual(hardware["ram_used"], 20 * gib)
        self.assertEqual(hardware["upstream_ram_used"], 10 * gib)
        self.assertEqual(hardware["cpu"], 25)
        self.assertEqual(hardware["cpu_cores_used"], 6)
        self.assertEqual(metrics["hardware_static"]["cpu_kernel"], "AVX-512")
        self.assertEqual(metrics["history"]["gpus"], [{"index": 0, "util": [55]}])

        remote = ExternalService(client, model="remote")
        self.addCleanup(remote.close)
        remote_hardware = remote.metrics()["hardware"]
        self.assertFalse(remote_hardware["local_telemetry"])
        self.assertEqual(remote_hardware["cpu_source"], "upstream")
        self.assertEqual(remote_hardware["gpus"][0]["mem_used"], 12 * gib)
        self.assertEqual(remote_hardware["ram_used"], 10 * gib)
        self.assertEqual(remote_hardware["cpu"], 75)

    def test_router_samples_only_local_external_gpus(self):
        local = SimpleNamespace(backend_type="http", gpu_indices=[0], loading=False, loaded=lambda: True,
                                engine=SimpleNamespace(asleep=False, unloaded=False))
        remote = SimpleNamespace(backend_type="http", gpu_indices=[], loading=False, loaded=lambda: True,
                                 engine=SimpleNamespace(asleep=False, unloaded=False))
        router = SimpleNamespace(engines=[local, remote])
        self.assertEqual(Router.telemetry_cards(router), [0])

    def test_external_only_router_starts_local_telemetry(self):
        local = SimpleNamespace(backend_type="http", gpu_indices=[0])
        shared = SimpleNamespace(telemetry=None)
        router = SimpleNamespace(engines=[local], shared=shared,
                                 telemetry_extra=lambda: {}, telemetry_cards=lambda: [0])
        with mock.patch("serve.util.telemetry.Telemetry") as telemetry_type:
            sampler = telemetry_type.return_value
            Router.start_telemetry(router)
        self.assertIs(local.telemetry, sampler)
        self.assertIs(shared.telemetry, sampler)

    def test_ui_state_publishes_external_frame(self):
        state = UIState(self.router)
        state.start()
        try:
            deadline = time.monotonic() + 3
            while state.version == 0 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertGreater(state.version, 0)
            self.assertIsNotNone(state.frame)
            self.assertIn(b"event: state", state.frame)
        finally:
            state.close()

    def test_concurrent_requests_use_one_external_slot(self):
        results = {}

        def call(name, **extra):
            results[name] = self.request("POST", "/v1/chat/completions", self.chat(**extra))

        first = threading.Thread(target=call, args=("first",), kwargs={"delay": True}, daemon=True)
        first.start()
        self.assertTrue(self.upstream.chat_started.wait(2))
        second = threading.Thread(target=call, args=("second",), daemon=True)
        second.start()
        time.sleep(0.2)
        chat_requests = [r for r in self.upstream.requests if r["path"].startswith("/v1/chat/completions")]
        self.assertEqual(len(chat_requests), 1)
        self.upstream.chat_release.set()
        first.join(5)
        second.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(results["first"][0], 200)
        self.assertEqual(results["second"][0], 200)
        self.assertEqual(self.service.requests_done, 2)
        self.assertEqual(len({row["id"] for row in self.service.history}), 2)

    def test_remote_gpu_default_does_not_claim_gpu_zero(self):
        self.assertEqual(self.service.gpu_indices, [])
        self.assertEqual(self.router.cards(self.service), frozenset())
        native = NativeStub()
        router = Router([native, self.service], max_loaded=2)
        with router.cv:
            router.active[native] = None
            self.assertEqual(router._victims(self.service), [])
            self.service.gpu_indices = [0]
            self.service.gpu_index = 0
            self.assertIn(native, router._victims(self.service))

    def test_native_empty_gpu_list_keeps_legacy_fallback(self):
        native = NativeStub()
        native.gpu_indices = []
        native.gpu_index = None
        router = Router([native])
        self.assertEqual(router.cards(native), frozenset({0}))


class NativeExternalSwapTests(unittest.TestCase):
    def test_native_and_external_swap_in_both_directions(self):
        from serve.frontend import ChatTemplate
        from serve.service import Service
        from serve.tests.test_router import SwapEngine, TEMPLATE
        from serve.util.text import ByteTokenizer

        upstream = FakeUpstream()
        client = HTTPBackendClient(upstream.base_url, "upstream-model", timeout=2)
        events = []

        class RecordingClient:
            def __getattr__(self, name):
                return getattr(client, name)

            def start(self):
                events.append("external-start")
                return client.start()

            def stop(self):
                events.append("external-stop")
                return client.stop()

        external = ExternalService(RecordingClient(), model="external")
        tokenizer = ByteTokenizer()
        native_engine = SwapEngine(tokenizer, "native", events)
        native = Service(native_engine, tokenizer, ChatTemplate.from_file(TEMPLATE), model_name="native")
        router = Router([native, external])
        httpd = serve(router, port=0)
        try:
            def post(model):
                connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                try:
                    connection.request("POST", "/v1/chat/completions",
                                       body=json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                       headers={"Content-Type": "application/json"})
                    response = connection.getresponse()
                    return response.status, response.read()
                finally:
                    connection.close()

            self.assertEqual(post("native")[0], 200)
            self.assertEqual(post("external")[0], 200)
            self.assertEqual(post("native")[0], 200)
            lifecycle = [event for event in events
                         if event in ("external-start", "external-stop")
                         or isinstance(event, tuple) and event[0] in ("start", "end")]
            self.assertEqual(lifecycle, [("start", "native"), ("end", "native"), "external-start",
                                         "external-stop", ("start", "native")])
        finally:
            router.stop()
            httpd.shutdown()
            httpd.server_close()
            upstream.close()


class ExternalLifecycleTests(unittest.TestCase):
    def test_idle_unload_stops_and_reloads_the_upstream(self):
        client = mock.Mock()
        service = ExternalService(client, model="external")
        service.idle_unload_s = 1
        service._loaded = True
        service.engine.unloaded = False
        service.last_request_at = time.time() - 2
        service.start_idle_unload()
        try:
            deadline = time.time() + 4
            while service.loaded() and time.time() < deadline:
                time.sleep(0.05)
            self.assertFalse(service.loaded())
            client.stop.assert_called_once_with()
            service.load()
            self.assertTrue(service.loaded())
            client.start.assert_called_once_with()
        finally:
            service.stopping.set()
            client.close()

    def test_finishing_request_restarts_the_idle_interval(self):
        service = ExternalService(mock.Mock(), model="external")
        service.begin_request("/v1/chat/completions")
        service.last_request_at = 0
        service.finish_request(path="/v1/chat/completions")
        self.assertGreater(service.last_request_at, 0)

    def test_loading_an_already_loaded_model_restarts_the_idle_interval(self):
        client = mock.Mock()
        service = ExternalService(client, model="external")
        service._loaded = True
        service.last_request_at = 0
        service.load()
        self.assertGreater(service.last_request_at, 0)
        client.start.assert_not_called()

    def test_failed_load_cleans_up_and_stop_prevents_restart(self):
        client = mock.Mock()
        client.wait_until_healthy.side_effect = RuntimeError("not ready")
        service = ExternalService(client, model="external")
        with self.assertRaises(EngineStartError):
            service.load()
        client.stop.assert_called_once_with()
        service.stop()
        with self.assertRaises(EngineDied):
            service.load()
        client.start.assert_called_once_with()

    def test_stop_hook_failure_is_retried_by_close(self):
        client = mock.Mock()
        client.stop.side_effect = [RuntimeError("stop failed"), None]
        service = ExternalService(client, model="external")
        service._loaded = True
        with self.assertRaisesRegex(RuntimeError, "stop failed"):
            service.stop()
        service.close()
        self.assertEqual(client.stop.call_count, 2)
        self.assertEqual(client.close.call_count, 2)

    def test_totals_are_loaded_and_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "totals.json"
            service = ExternalService(mock.Mock(), model="external")
            service.totals_path = str(path)
            service.load_totals()
            service.begin_request("/v1/chat/completions")
            service.finish_request(path="/v1/chat/completions", prompt_tokens=10, cached_tokens=2,
                                   completion_tokens=5)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["requests"], 1)
            self.assertEqual(saved["prompt"], 10)
            self.assertEqual(saved["reused"], 2)
            self.assertEqual(saved["written"], 5)

            restored = ExternalService(mock.Mock(), model="external")
            restored.totals_path = str(path)
            restored.load_totals()
            self.assertEqual(restored.requests_done, 1)
            self.assertEqual(restored.totals["prompt"], 10)
            self.assertEqual(restored.totals["reused"], 2)
            self.assertEqual(restored.totals["written"], 5)


if __name__ == "__main__":
    unittest.main()
