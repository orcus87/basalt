# External HTTP backends

Basalt can serve a model through an OpenAI-compatible HTTP service instead of a local `.basalt` pack. Native model entries and external HTTP entries can be used in the same configuration and router.

## Configuration

```json
{
  "version": 2,
  "engine": { "idle-unload": 1200 },
  "models": [
    { "model": "native.basalt", "alias": "native" },
    {
      "alias": "NimbleChonk",
      "backend": {
        "type": "http",
        "url": "http://127.0.0.1:8081",
        "model": "mistral-5-nano-mxfp4",
        "health": "/health",
        "start": "systemctl --user start nimblechonk.service",
        "stop": "systemctl --user stop nimblechonk.service",
        "gpu": 0
      }
    }
  ],
  "server": { "port": 8080, "max-loaded-models": 1 }
}
```

The `backend` object has a closed set of fields:

| Field | Meaning |
| --- | --- |
| `type` | Must be `http`. |
| `url` | Absolute HTTP(S) base URL, without credentials, query, or fragment. |
| `model` | Model name sent to the upstream service. |
| `health` | Optional health path; defaults to `/health`. |
| `start`, `stop` | Optional lifecycle commands. They are parsed as argv and executed without a shell. |
| `gpu` | Optional local GPU selection. Omit it or use `null` for a remote backend with no local GPU. |

The Basalt-facing name is the entry's `alias`, or `backend.model` when no alias is given. The upstream `model` field is replaced with `backend.model` before forwarding.

Credentials are deliberately kept out of the config file. Basalt reads an upstream key from `BASALT_EXTERNAL_API_KEY` or `BASALT_EXTERNAL_API_KEY_FILE`; credential-like backend fields and credentials embedded in the URL are rejected.

## Request forwarding

- `/v1/chat/completions` and `/v1/completions` are forwarded, including their non-`/v1` aliases. `/v1/models` and `/v1/models/{name}` are forwarded for an external service.
- JSON request bodies are re-encoded with the configured upstream model name. Query strings are preserved.
- Safe end-to-end headers are forwarded. Hop-by-hop headers, client authorization, API keys, and cookies are not forwarded to the upstream.
- Non-streaming responses and SSE streams are supported. Client cancellation closes the upstream connection; upstream HTTP errors retain their status and body where possible.
- Role-only SSE chunks are protocol metadata, not generated output, so they do not prematurely end the prefill phase.
- Other generation APIs, including Responses and Messages, currently return `501` for an external entry.

## Lifecycle and idle unload

`start` runs when Basalt loads the external model, and Basalt polls the configured health endpoint until it is ready. `stop` runs on unload, model swap, and shutdown. The next request loads the model again through `start`.

`idle-unload` is a router lifecycle setting, not a native engine setting. It is inherited by HTTP entries from the top-level `engine` block or the command line, including in an external-only configuration. Other native model/engine settings are not applied to HTTP entries.

The idle timer is refreshed when a request finishes and when the model is loaded. An idle unload waits until there are no active or queued requests. If `backend.stop` is configured, unloading runs that command; without a stop hook, Basalt can mark the model unloaded but cannot stop a remote process itself.

`idle-sleep` and native VRAM, trace, and conversation-cache controls remain unavailable for HTTP backends.

## Metrics and console

When the upstream exposes `/api/stats`, Basalt polls it with a bounded timeout and maps the available NimbleChonk fields:

- live decode and prefill rates, plus current prefill progress (`prefill_done`, `prefill_total`, and `prefill_s`);
- last and best request speeds, speed history, totals, cache hit rate, and average decode;
- context size, device/GPU, uptime, version/commit, and cache/tier metadata.

Local request usage and SSE timestamps provide a fallback when upstream stats are unavailable. For a backend with a local GPU, the Hardware tab combines Basalt's own GPU/CPU/RAM telemetry with upstream component readings (VRAM dense/slab/KV, RAM arena, and CPU cores). Remote backends show only the hardware values supplied by their upstream. Native-only Experts, Slots, and Logs panels stay hidden; external Hardware does not invent expert partitions.

## Current limits

- `max-loaded-models` must remain `1` while an HTTP entry is configured.
- `model-cache-mib` is rejected with HTTP entries.
- A configuration containing only HTTP entries cannot use native `engine` settings. In a mixed configuration, native settings apply to native entries only; `idle-unload` is the exception described above.
- External entries currently use one Basalt request slot.
- Native tokenizer, KV, VRAM, sleep, trace, and conversation-cache behavior is not emulated for an external service.

See [models and the router](models.md) for routing and [metrics](../metrics.md) for the general metrics reference.
