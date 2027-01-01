"""Lifecycle and speed metrics for an external HTTP inference backend.

The native Basalt ``Service`` is token-id based.  This class deliberately does not
try to impersonate its tokenizer or generation protocol.  The HTTP handler uses
``client`` directly for requests; the router uses the small lifecycle/metrics
surface implemented here.
"""
from __future__ import annotations

import collections
import math
import threading
import time

from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.console import hardware_view
from serve.monitor import Monitor
from serve.prometheus import PromStats
from serve.service_core import Outcome, ServiceCore


class _ExternalEngine:
    """Small facade for router/shutdown code that expects an engine object."""

    def __init__(self, service: "ExternalService"):
        self.service = service
        self.load_status: dict = {}
        self.info: dict = {}
        self.console = None
        self.conv_cfg: dict = {}
        self.conversation: dict = {}
        self.conversation_totals = None
        self.max_context = service.max_context
        self.model_path = None
        self.gen = 0
        self.batch = 0
        self.expected_slots = 1
        self.asleep = False
        self.unloaded = True
        self.proc = None
        self.prefill_tok_s_mean = None
        self.progress = None

    def alive(self) -> bool:
        return self.service.loaded()

    def discard(self) -> None:
        self.service.stop()

    def close(self) -> None:
        self.service.close()

    def unload(self) -> None:
        self.service.swap_out()

    def held_mib(self):
        return None

    def clear_cache(self):
        raise ValueError("the external HTTP backend does not expose Basalt cache controls")


class ExternalService:
    """A router service backed by an ``HTTPBackendClient``.

    The client contract is intentionally small: ``start()``, ``stop()``,
    ``wait_until_healthy(timeout)``, ``close()`` and ``metrics_snapshot()``.
    Request forwarding is performed by the HTTP handler through ``client``.
    """

    backend_type = "http"
    _METRICS_TIMEOUT_S = 2.0

    def __init__(self, client, *, model: str, gpu=None, max_context: int = 0):
        self.client = client
        self.model = model
        self.gpu_indices = self._gpu_list(gpu)
        self.gpu_index = self.gpu_indices[0] if self.gpu_indices else None
        self.vision_card = None
        self.vision = None
        self.max_context = int(max_context or 0)
        self.engine = _ExternalEngine(self)
        self.engine.max_context = self.max_context

        self.fifo = threading.Lock()
        self.status_lock = threading.Lock()
        self.status = {"busy": False, "queued": 0}
        self.live_reqs: dict = {}
        self.waiting: dict = {}
        self.request_ctx = threading.local()
        self.monitor = Monitor(self)
        self.history = collections.deque(maxlen=500)
        self.requests_done = 0
        self.started_at = time.time()
        self.last_request_at = None
        self.loading = False
        self.boot_error = None
        self.external_sleep = False
        self.stopping = threading.Event()
        self.on_loaded = None
        self.before_load = None
        self.start_tries = 1
        self.idle_unload_s = 0
        self.idle_sleep_s = 0
        self.min_free_vram_mib = 0
        self.sampling_defaults: dict = {}
        self.more_samplers = False
        self.grammar = False
        self.gbnf_grammar = False
        self.dialect = None
        self.template = None
        self.tok = None
        self.image_ids = None
        self.card = {"gpus": len(self.gpu_indices), "gpu_ids": list(self.gpu_indices)}
        self.kv_formats = None
        self.accounting = self
        self.prom = PromStats()
        self.best: dict = {}
        self.totals_path = None
        self.vram_reserve = None
        self.cost_input_per_million = 0.0
        self.cost_output_per_million = 0.0
        self.cost_cache_write_per_million = None
        self.cost_cache_hit_per_million = None
        self.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
        self.totals_since = int(self.started_at)
        self.last_timings = None
        self._loaded = False
        self._active = 0
        self._current = {"started": None, "first_token": None, "prompt_tokens": 0, "generated": 0}
        self._decode_tps = None
        self._prefill_tps = None
        self._last_decode_tps = None
        self._speed_samples = collections.deque(maxlen=60)
        self._request_seq = 0
        self._stats_cache: dict = {}
        self._stats_at = 0.0
        self._stop_error = None
        self._totals_broken = False
        self._totals_warned = False

    @staticmethod
    def _gpu_list(value) -> list[int]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [part.strip() for part in value.split(",") if part.strip()]
        elif not isinstance(value, list):
            value = [value]
        result = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or int(item) != item:
                raise ValueError(f"external backend gpu must contain integers, got {item!r}")
            if int(item) < 0:
                raise ValueError(f"external backend gpu must be non-negative, got {item!r}")
            result.append(int(item))
        return result

    # ------------------------------------------------------------------ lifecycle
    def loaded(self) -> bool:
        return self._loaded and not self.stopping.is_set()

    def load(self) -> None:
        self.last_request_at = time.time()       # keeps the idle thread from unloading before this request starts
        if self.stopping.is_set():
            raise EngineDied("the server is stopping")
        if self.loaded():
            return
        with self.fifo:
            if self.stopping.is_set():
                raise EngineDied("the server is stopping")
            if self.loaded():
                return
            self.loading = True
            self.boot_error = None
            try:
                self.client.start()
                self.client.wait_until_healthy(timeout=900)
                self._loaded = True
                self.engine.unloaded = False
                if self.on_loaded is not None:
                    self.on_loaded()
            except Exception as exc:
                self._loaded = False
                self.engine.unloaded = True
                self.boot_error = exc
                try:
                    self.client.stop()
                except Exception:
                    pass
                if isinstance(exc, EngineStartError):
                    raise
                raise EngineStartError(str(exc)) from exc
            finally:
                self.loading = False

    def start_load(self) -> None:
        def run():
            try:
                self.load()
            except Exception as exc:
                self.boot_error = exc

        self.loading = True
        threading.Thread(target=run, daemon=True).start()

    def wait_load(self) -> None:
        if self.loading:
            self.load()

    def ensure_loaded(self) -> None:
        """The router's load control uses the same external start/health hook."""
        self.load()

    def load_progress(self):
        return None

    def swap_out(self) -> None:
        with self.fifo:
            self._swap_out_locked()

    def _swap_out_locked(self) -> None:
        """Stop the upstream while `fifo` is held."""
        if not self._loaded:
            return
        try:
            self.client.stop()
        finally:
            self._loaded = False
            self.engine.unloaded = True
            self._active = 0
            self._current = {"started": None, "first_token": None, "prompt_tokens": 0, "generated": 0}
            self.client.close()

    def unload(self, idle_for: float | None = None) -> str:
        if not self._loaded:
            return "not loaded"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            with self.status_lock:
                if self._active or self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self._swap_out_locked()
            return "unloaded"
        finally:
            self.fifo.release()

    def sleep(self, idle_for: float | None = None, fits=None, external: bool = False):
        return Outcome("unsupported", "an external HTTP backend cannot use Basalt native sleep")

    def wake(self) -> str:
        self.load()
        return "awake"

    def stop(self) -> None:
        self.stopping.set()
        try:
            self.client.stop()
        except Exception as exc:
            self._stop_error = exc
            raise
        else:
            self._stop_error = None
        finally:
            self._loaded = False
            self.engine.unloaded = True
            self.client.close()

    def close(self) -> None:
        self.stopping.set()
        try:
            if self._stop_error is not None:
                try:
                    self.client.stop()
                except Exception as exc:
                    self._stop_error = exc
                    raise
                else:
                    self._stop_error = None
        finally:
            self.client.close()

    def start_idle_unload(self, unloader=None) -> None:
        """Stop the upstream after idle_unload_s without requests; the next request starts it again."""
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[server] model unloads after {self.idle_unload_s} s idle", flush=True)
        unload = unloader or self.unload

        def loop():
            while not self.stopping.is_set():
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                if self.stopping.is_set():
                    return
                try:
                    unload(idle_for=self.idle_unload_s)
                except Exception as e:                 # a failed stop hook is retried on the next round
                    print(f"[server] warning: idle unload failed ({e})", flush=True)

        threading.Thread(target=loop, daemon=True).start()

    def start_idle_sleep(self, announce: bool = True, name: str | None = None) -> None:
        return None

    def load_totals(self, pricing_cli=None) -> None:
        # ExternalService has the same accounting fields as ServiceCore; reuse its file format and error handling.
        return ServiceCore.load_totals(self, pricing_cli)

    def _save_totals(self) -> None:
        return ServiceCore._save_totals(self)

    def drop_embeddings(self) -> None:
        return None

    # Native-only controls are refused explicitly instead of leaking AttributeError through the router.
    def vram(self, reserve_mib):
        raise ValueError("an external HTTP backend does not expose Basalt VRAM controls")

    def trace(self):
        raise ValueError("an external HTTP backend does not expose Basalt traces")

    def clear_cache(self):
        raise ValueError("an external HTTP backend does not expose Basalt conversation caches")

    def v1_status(self) -> dict:
        return {
            "service": "external_http",
            "model": self.model,
            "loaded": self.loaded(),
            "loading": self.loading,
            "load": self.load_progress(),
            "asleep": False,
            "external": True,
            "activity": {"requests": self.requests_done, "in_flight": self._active},
        }

    # ------------------------------------------------------------------ model metadata
    def served_names(self) -> list[str]:
        return [self.model]

    def model_entry(self) -> dict:
        state = "loading" if self.loading else "loaded" if self.loaded() else "unloaded"
        row = {
            "id": self.model,
            "object": "model",
            "created": int(self.started_at),
            "owned_by": "basalt",
            "source": "external_http",
            "status": {"value": state},
            "asleep": False,
            "meta": {"n_ctx": self.max_context},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }
        if self.max_context:
            row["context_length"] = self.max_context
        return row

    # ------------------------------------------------------------------ request metrics
    def begin_request(self, path: str, prompt_tokens: int = 0) -> None:
        with self.status_lock:
            self._request_seq += 1
            self._active += 1
            self._current = {
                "started": time.time(),
                "first_token": None,
                "prompt_tokens": int(prompt_tokens or 0),
                "cached_tokens": 0,
                "generated": 0,
                "path": path,
                "id": f"external-{self._request_seq}",
            }
            self.status.update(busy=True, queued=0, started=self._current["started"])
            self.last_request_at = self._current["started"]

    def first_token(self) -> None:
        with self.status_lock:
            if self._current.get("first_token") is None:
                self._current["first_token"] = time.time()

    def note_usage(self, usage: dict) -> None:
        """Keep the current request's usage visible while an upstream stream is still open."""
        if not isinstance(usage, dict):
            return
        with self.status_lock:
            if self._current.get("started") is None:
                return
            for source, target in (("prompt_tokens", "prompt_tokens"), ("cached_tokens", "cached_tokens"),
                                   ("completion_tokens", "generated")):
                value = usage.get(source)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self._current[target] = int(value)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = details.get("cached_tokens")
                if isinstance(cached, (int, float)) and not isinstance(cached, bool):
                    self._current["cached_tokens"] = int(cached)

    def finish_request(self, *, path: str, prompt_tokens: int = 0, cached_tokens: int = 0,
                       completion_tokens: int = 0, prompt_ms: float | None = None,
                       decode_ms: float | None = None, finish: str = "stop", error: str | None = None) -> dict:
        with self.status_lock:
            self._active = max(0, self._active - 1)
            now = time.time()
            self.last_request_at = now
            started = self._current.get("started") or now
            first = self._current.get("first_token")
            duration = max(0.0, now - started)
            decode_s = (decode_ms / 1000.0) if decode_ms is not None else (
                max(0.0, now - first) if first is not None else duration)
            prompt_s = (prompt_ms / 1000.0) if prompt_ms is not None else None
            if prompt_s is None and int(prompt_tokens or 0):
                prompt_s = max(0.0, (first or now) - started)
            ttft_s = (first - started) if first is not None else None
            decode_tps = completion_tokens / decode_s if completion_tokens and decode_s > 0 else None
            read_tokens = max(0, int(prompt_tokens or 0) - int(cached_tokens or 0))
            prefill_tps = read_tokens / prompt_s if read_tokens and prompt_s and prompt_s > 0 else None
            row = {
                "id": self._current.get("id") or f"external-{self._request_seq}",
                "time": started,
                "model": self.model,
                "path": path,
                "output_tokens": int(completion_tokens or 0),
                "decode_tok_s": round(decode_tps, 1) if decode_tps is not None else None,
                "prompt_tokens": int(prompt_tokens or 0),
                "reused": int(cached_tokens or 0),
                "read_tokens": read_tokens,
                "prefill_tok_s": round(prefill_tps, 1) if prefill_tps is not None else None,
                "prompt_ms": round(prompt_s * 1000, 3) if prompt_s is not None else None,
                "decode_ms": round(decode_s * 1000, 3) if decode_s is not None else None,
                "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
                "duration_s": round(duration, 3),
                "finish": finish,
                "error": error,
            }
            self.history.append(row)
            self.requests_done += 1
            if decode_tps is not None:
                self._decode_tps = decode_tps
                self._last_decode_tps = decode_tps
            if prefill_tps is not None:
                self._prefill_tps = prefill_tps
            self.totals["prompt"] += int(prompt_tokens or 0)
            self.totals["reused"] += int(cached_tokens or 0)
            self.totals["written"] += int(completion_tokens or 0)
            if prompt_s is not None:
                self.totals["prompt_ms"] += prompt_s * 1000
            if decode_s is not None:
                self.totals["decode_ms"] += decode_s * 1000
            if completion_tokens and decode_tps is not None and completion_tokens >= 256:
                old = self.best.get("decode")
                if old is None or decode_tps > old["tok_s"]:
                    self.best["decode"] = {"tok_s": round(decode_tps, 1), "id": row["id"],
                                           "time": started, "output_tokens": int(completion_tokens)}
            if read_tokens and prefill_tps is not None and read_tokens >= 4096:
                old = self.best.get("prefill")
                if old is None or prefill_tps > old["tok_s"]:
                    self.best["prefill"] = {"tok_s": round(prefill_tps, 1), "id": row["id"],
                                            "time": started, "read_tokens": read_tokens}
            self.prom.record(finish=finish or "unknown",
                             ttft_s=ttft_s,
                             duration_s=duration, decode_ms=decode_s * 1000 if decode_s is not None else None,
                             output_tokens=int(completion_tokens or 0), drafts_offered=None, drafts_accepted=None)
            self._save_totals()
            if self._active == 0:
                self.status.update(busy=False)
                self._current = {"started": None, "first_token": None, "prompt_tokens": 0, "generated": 0}
            return row

    def _upstream_snapshot(self) -> dict:
        now = time.monotonic()
        if now - self._stats_at >= 1.0:
            try:
                # UI metrics are polled every second. Do not let a stalled upstream stats endpoint block the UI worker
                # for the much longer inference-request timeout; local request measurements remain available as fallback.
                self._stats_cache = self.client.metrics_snapshot(timeout=self._METRICS_TIMEOUT_S) or {}
            except Exception:
                self._stats_cache = {}
            self._stats_at = now
        return self._stats_cache

    @staticmethod
    def _number(value) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            return None
        return float(value)

    def _upstream_speed(self, snapshot=None) -> tuple[float | None, float | None]:
        snap = self._upstream_snapshot() if snapshot is None else snapshot
        try:
            live = snap.get("live", snap)
        except Exception:
            return None, None
        if not isinstance(live, dict):
            return None, None
        decode = live.get("tok_s", live.get("decode_tps"))
        prefill = live.get("prefill_tok_s_mean", live.get("prefill_tps"))
        return self._number(decode), self._number(prefill)

    def _upstream_last_row(self, snapshot: dict) -> dict | None:
        last = snapshot.get("last") if isinstance(snapshot, dict) else None
        if not isinstance(last, dict):
            return None
        decode = last.get("decode_tok_s")
        prefill = last.get("prefill_tps")
        if not any(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (decode, prefill)):
            return None
        prompt = last.get("prompt_tokens") if isinstance(last.get("prompt_tokens"), (int, float)) else 0
        cached = last.get("cached_tokens") if isinstance(last.get("cached_tokens"), (int, float)) else 0
        generated = last.get("gen_tokens") if isinstance(last.get("gen_tokens"), (int, float)) else 0
        prefill_s = last.get("prefill_s") if isinstance(last.get("prefill_s"), (int, float)) else None
        gen_s = last.get("gen_s") if isinstance(last.get("gen_s"), (int, float)) else None
        return {
            "id": "upstream-last",
            "time": self.started_at,
            "model": self.model,
            "path": None,
            "output_tokens": int(generated or 0),
            "decode_tok_s": round(float(decode), 1) if isinstance(decode, (int, float)) else None,
            "prompt_tokens": int(prompt or 0),
            "reused": int(cached or 0),
            "read_tokens": max(0, int(prompt or 0) - int(cached or 0)),
            "prefill_tok_s": round(float(prefill), 1) if isinstance(prefill, (int, float)) else None,
            "prompt_ms": round(float(prefill_s) * 1000, 3) if prefill_s is not None else None,
            "ttft_s": round(float(prefill_s), 3) if prefill_s is not None else None,
            "duration_s": round(float(prefill_s or 0) + float(gen_s or 0), 3)
            if prefill_s is not None or gen_s is not None else None,
            "finish": last.get("finish_reason") or "stop",
            "error": None,
        }

    def _sample_speed(self, decode, prefill) -> None:
        now = time.time()
        self._speed_samples.append((now, decode, prefill))

    def run_state(self, snapshot=None) -> dict:
        snapshot = self._upstream_snapshot() if snapshot is None else snapshot
        decode, prefill = self._upstream_speed(snapshot)
        upstream = snapshot.get("upstream", {}) if isinstance(snapshot, dict) else {}
        upstream_live = snapshot.get("live", {}) if isinstance(snapshot, dict) else {}
        if not isinstance(upstream, dict):
            upstream = {}
        if not isinstance(upstream_live, dict):
            upstream_live = {}
        if decode is None:
            decode = self._decode_tps
        with self.status_lock:
            current = dict(self._current)
            active = self._active
        upstream_state = upstream.get("state")
        if self.loading:
            state = "loading"
        elif active:
            if upstream_state == "prefilling":
                state = "reading"
            elif upstream_state == "generating":
                state = "generating"
            elif current.get("first_token") is None:
                state = "reading"
            else:
                state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        reading = state == "reading"
        generated = current.get("generated")
        if state == "generating":
            upstream_generated = self._number(upstream_live.get("generated"))
            if upstream_generated is not None:
                generated = upstream_generated
        live_prefill = self._number(upstream_live.get("prefill_tok_s_mean")) if reading else None
        if live_prefill is None:
            live_prefill = prefill if reading else None
        prompt_tokens = self._number(current.get("prompt_tokens"))
        if live_prefill is None and reading and prompt_tokens:
            started = current.get("started")
            if started:
                live_prefill = prompt_tokens / max(1e-6, time.time() - started)
        return {
            "state": state,
            "prompt_tokens": current.get("prompt_tokens") if active else None,
            "generated": generated if active else None,
            "elapsed_s": round(time.time() - current["started"], 1) if active and current.get("started") else None,
            "tok_s": round(decode, 1) if state == "generating" and decode is not None else None,
            "phase": "reading" if state == "reading" else "generating" if state == "generating" else None,
            "prefill_tok_s_mean": live_prefill,
            "prefill_done": self._number(upstream_live.get("prefill_done")) if reading else None,
            "prefill_total": self._number(upstream_live.get("prefill_total")) if reading else None,
            "prefill_s": self._number(upstream_live.get("prefill_s")) if reading else None,
        }

    def _tok_s(self) -> float:
        decode, _ = self._upstream_speed()
        return decode or self._decode_tps or 0.0

    def _tok_s_mean(self) -> float:
        return self._tok_s()

    def telemetry_extra(self) -> dict:
        run = self.run_state()
        rate = run.get("tok_s") or 0.0
        return {"tok_s": rate, "prefill_tok_s_mean": run.get("prefill_tok_s_mean"),
                "slot_tok_s": [rate]}

    def slot_stats(self) -> dict:
        with self.status_lock:
            active = self._active
        return {"total": 1, "active": active, "queue_depth": 0}

    def slot_table(self):
        return [], []

    def kv_cells(self, rows=None, info=None) -> dict:
        return {"used_tokens": 0, "capacity_tokens": None}

    def prom_snapshot(self) -> dict:
        return self.prom.snapshot()

    @staticmethod
    def _gib_bytes(value):
        number = ExternalService._number(value)
        return int(number * 1024 ** 3) if number is not None else None

    def _external_hardware(self, snapshot, tel):
        """Combine local Basalt telemetry with the upstream's component breakdown.

        Native expert/KV partitions are deliberately not inferred here.  Local telemetry supplies the machine's
        general readings when this backend has a local GPU; upstream supplies component values when it exposes them.
        """
        upstream = snapshot.get("upstream", {}) if isinstance(snapshot, dict) else {}
        if not isinstance(upstream, dict):
            upstream = {}
        tiers = upstream.get("tiers", {}) if isinstance(upstream.get("tiers"), dict) else {}
        guardrails = upstream.get("guardrails", {}) if isinstance(upstream.get("guardrails"), dict) else {}
        tel = tel if isinstance(tel, dict) else {}
        local = getattr(self, "telemetry", None) is not None

        total = self._gib_bytes(tiers.get("vram_total_gb"))
        free = self._gib_bytes(tiers.get("vram_free_gb"))
        used = self._gib_bytes(tiers.get("vram_used_gb"))
        if used is None and total is not None and free is not None:
            used = max(0, total - free)
        if free is None and total is not None and used is not None:
            free = max(0, total - used)
        dense = self._gib_bytes(tiers.get("vram_dense_gb"))
        slab = self._gib_bytes(tiers.get("vram_slab_gb"))
        kv = self._gib_bytes(tiers.get("kv_gb"))
        components = {"dense": dense, "slab": slab, "kv": kv, "free": free}
        if all(value is None for value in components.values()):
            components = None

        ram_used = self._gib_bytes(tiers.get("ram_arena_gb"))
        ram_limit = self._gib_bytes(guardrails.get("ram_limit_gib"))
        ram_available = self._gib_bytes(guardrails.get("ram_avail_gib"))
        cores_used = ExternalService._number(guardrails.get("phys_cores_used"))
        cores_total = ExternalService._number(guardrails.get("phys_cores_total"))
        threads = ExternalService._number(tiers.get("cpu_threads"))
        if cores_used is None:
            cores_used = threads
        cpu = ExternalService._number(guardrails.get("cpu_used_pct"))
        if cpu is None and cores_used is not None and cores_total:
            cpu = 100 * cores_used / cores_total
        uptime = ExternalService._number(upstream.get("uptime_s"))
        device = upstream.get("device")
        gpu_arch = upstream.get("gpu_arch")
        cpu_kernel = tiers.get("cpu_kernel")
        has_upstream = any(value is not None for value in (
            device, gpu_arch, cpu_kernel, total, free, used, dense, slab, kv,
            ram_used, ram_limit, ram_available, cpu, cores_used, cores_total, threads, uptime,
        ))
        if not local and not has_upstream:
            return {"gpus": []}, {}

        if local:
            now = tel.get("now", {}) if isinstance(tel.get("now"), dict) else {}
            static = tel.get("static", {}) if isinstance(tel.get("static"), dict) else {}
            # Empty native facts mean no expert/KV partitions are invented for an HTTP service.
            hardware = hardware_view(now, static, {}, {}, [])
            hardware["ram_parts"] = None
            hardware_static = dict(static)
        else:
            hardware, hardware_static = {"gpus": []}, {}

        gpu_index = self.gpu_indices[0] if self.gpu_indices else 0
        gpus = hardware.setdefault("gpus", [])
        target = next((g for g in gpus if g.get("index") == gpu_index), None)
        if target is None and not gpus and (device or total is not None or used is not None or components):
            target = {"index": gpu_index, "mem_used": used, "mem_total": total}
            gpus.append(target)
        if target is not None and components is not None:
            target["vram_components"] = components
        if target is not None and device:
            rows = hardware_static.setdefault("gpus", [])
            row = next((g for g in rows if g.get("index") == gpu_index), None)
            if row is None:
                rows.append({"index": gpu_index, "name": device, "bus": None})
            elif not row.get("name"):
                row["name"] = device

        # Keep upstream component values separate from the host's general RAM reading.
        hardware["local_telemetry"] = local
        hardware["cpu_source"] = "basalt" if local else "upstream"
        hardware["ram_label"] = "RAM" if local else "RAM arena"
        for key, value in {
            "cpu_cores_used": cores_used, "cpu_cores_total": cores_total, "cpu_threads": threads,
            "ram_available": ram_available, "upstream_ram_used": ram_used,
            "upstream_ram_total": ram_limit, "uptime_s": uptime,
        }.items():
            if value is not None:
                hardware[key] = value
        if not local:
            for key, value in (("cpu", cpu), ("ram_used", ram_used), ("ram_total", ram_limit)):
                if value is not None:
                    hardware[key] = value
        if cpu_kernel is not None:
            hardware_static["cpu_kernel"] = cpu_kernel
        if gpu_arch is not None:
            hardware_static["gpu_arch"] = gpu_arch
        return hardware, hardware_static

    def metrics(self, include_slots: bool = False) -> dict:
        snapshot = self._upstream_snapshot()
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else None
        if not isinstance(tel, dict):
            tel = {"now": {}, "history": {}, "static": {}}
        run = self.run_state(snapshot)
        decode, prefill = self._upstream_speed(snapshot)
        upstream = snapshot.get("upstream", {}) if isinstance(snapshot, dict) else {}
        if not isinstance(upstream, dict):
            upstream = {}
        ctx_max = self._number(upstream.get("ctx_max"))
        if ctx_max is not None and ctx_max > 0:
            self.max_context = int(ctx_max)
            self.engine.max_context = self.max_context
        if decode is not None:
            self._decode_tps = decode
        if prefill is not None:
            self._prefill_tps = prefill
        sample_decode = run.get("tok_s")
        sample_prefill = run.get("prefill_tok_s_mean")
        if run.get("state") in ("idle", "unloaded", "asleep"):
            sample_decode = self._decode_tps
            sample_prefill = self._prefill_tps
        self._sample_speed(sample_decode, sample_prefill)
        samples = list(self._speed_samples)
        last_snapshot = snapshot.get("last", {}) if isinstance(snapshot, dict) else {}
        if isinstance(last_snapshot, dict):
            last_decode = last_snapshot.get("decode_tok_s")
            if isinstance(last_decode, (int, float)) and not isinstance(last_decode, bool):
                self._last_decode_tps = float(last_decode)
        upstream_best = snapshot.get("best", {}) if isinstance(snapshot, dict) else {}
        if isinstance(upstream_best, dict):
            if upstream_best.get("tok_s") is not None:
                old = self.best.get("decode")
                if old is None or upstream_best["tok_s"] > old["tok_s"]:
                    self.best["decode"] = {"tok_s": upstream_best["tok_s"], "id": "upstream",
                                           "time": self.started_at, "output_tokens": 0}
            if upstream_best.get("prefill_tok_s_mean") is not None:
                old = self.best.get("prefill")
                if old is None or upstream_best["prefill_tok_s_mean"] > old["tok_s"]:
                    self.best["prefill"] = {"tok_s": upstream_best["prefill_tok_s_mean"], "id": "upstream",
                                            "time": self.started_at, "read_tokens": 0}
        upstream_history = snapshot.get("history", {}) if isinstance(snapshot, dict) else {}
        if not isinstance(upstream_history, dict):
            upstream_history = {}
        local_history = tel.get("history", {}) if isinstance(tel.get("history"), dict) else {}
        local_decode = [round(x[1], 2) if x[1] is not None else None for x in samples]
        local_prefill = [round(x[2], 2) if x[2] is not None else None for x in samples]
        # Upstream history is request-based; keep Basalt's time series after requests finish too.
        speed_history = {
            **local_history,
            "tok_s": local_decode if samples else (upstream_history.get("tok_s") or []),
            "prefill_tok_s_mean": local_prefill if samples else (upstream_history.get("prefill_tok_s_mean") or []),
            "slot_tok_s": [[round(x[1], 2) if x[1] is not None else None] for x in samples],
            "gpus": local_history.get("gpus", []),
        }
        with self.status_lock:
            requests = list(self.history)[::-1][:12]
            local_totals = {"since": self.totals_since, "requests": self.requests_done, **self.totals}
        totals = local_totals
        upstream_totals = snapshot.get("totals") if isinstance(snapshot, dict) else {}
        upstream_requests = self._number(upstream_totals.get("requests")) if isinstance(upstream_totals, dict) else None
        if upstream_requests is not None and (upstream_requests > 0 or self.requests_done == 0):
            totals = dict(upstream_totals)
            uptime = self._number(upstream.get("uptime_s"))
            totals["since"] = int(time.time() - uptime) if uptime is not None else self.totals_since
            totals["source"] = "upstream"
        upstream_last = self._upstream_last_row(snapshot)
        if upstream_last is not None:
            requests = [upstream_last, *requests]
        upstream_queued = self._number(upstream.get("queued"))
        live = {
            **run,
            "load": None,
            "queued": upstream_queued if upstream_queued is not None else 0,
            "slots": self.slot_stats(),
            "queue": [],
            "kv": self.kv_cells(),
            "preempted": None,
        }
        engine = {"model": self.model, "max_context": self.max_context}
        for key in ("device", "gpu_arch", "version", "commit", "uptime_s"):
            if upstream.get(key) is not None:
                engine[key] = upstream[key]
        if upstream.get("model"):
            engine["backend_model"] = upstream["model"]
        hardware, hardware_static = self._external_hardware(snapshot, tel)
        result = {
            "external": True,
            "engine": engine,
            "live": live,
            "requests": requests,
            "last": {"decode_tok_s": self._last_decode_tps},
            "best": dict(self.best),
            "experts_map": None,
            "gaps": None,
            "started": int(self.started_at),
            "totals": totals,
            "conversation": {},
            "hardware": hardware,
            "hardware_static": hardware_static,
            "history": speed_history,
        }
        if upstream:
            result["upstream"] = upstream
        if include_slots:
            result["slots"] = []
        return result
