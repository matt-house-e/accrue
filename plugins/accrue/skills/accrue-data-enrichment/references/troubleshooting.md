# Troubleshooting

## Install and environment

- **`pip` is missing.** Use `uv pip install`, or `python -m pip install`.
- **`ImportError` for `anthropic` or `google.genai`.** Install the extra: `pip install "accrue[anthropic]"` or `"accrue[google]"`.
- **`accrue watch` says it needs accrue-ui.** `pip install "accrue[ui]"`.
- **`.env` not picked up.** Accrue reads keys from the environment and does not load `.env`. Load it at the top of the script, by path if the working directory may differ:
  ```python
  from pathlib import Path
  from dotenv import load_dotenv
  load_dotenv(Path(__file__).parent / ".env")
  ```

## During a run

- **"truncated at max_tokens" / "cut off at max_tokens" errors.** Reasoning tokens count against `max_tokens` and can use it up before the JSON is written. Raise `max_tokens` on the step and lower the effort setting (providers.md). On accrue 1.9.1 and earlier the default is 4000; 16000 is a safe start.
- **A warning that the model "does not accept an explicit temperature".** Harmless. Reasoning models and Claude 5.x take no `temperature`, so accrue leaves it out and says so once.
- **Rate-limit (429) errors.** Lower `max_workers` in `EnrichmentConfig`. Accrue retries with backoff, so a few are normal.
- **Rows failing validation on a grounded Gemini step.** Grounding turns Google's strict schema off, so an off-list enum value fails after retries. Use a `web_search()` step feeding an ungrounded step.
- **A second run is paid in full.** Cache entries expire after `cache_ttl` (default one hour). Set `cache_ttl=0` to keep them. Changing a step's prompt, fields, model or `provider_kwargs` also re-runs that step.
- **"Schema is too complex" or "grammar is too large" from Anthropic.** The strict schema has a size limit. Use fewer nested objects and `Literal` enums: put a field's quote and page in one string and split it in code, and check the other enums in code after the run.
- **A later step ignores context from an earlier one.** If the context is a `__` field written by an `LLMStep`, see the chain pattern in patterns.md.
- **`run(confirm=True)` fails with no terminal.** It waits for typed input. Leave it off when an agent or a scheduler runs the script.
- **`retry_failed()` raises `PipelineError`.** It needs `enable_checkpointing=True` on the original run, and the same data and config.
- **`RuntimeError` about a running event loop** (Jupyter, FastAPI). Use `await pipeline.run_async(...)`.

## Restricted environments

For a sandbox VM, a corporate proxy or a mounted filesystem.

- **SOCKS proxy.** `ImportError: Using SOCKS proxy, but the 'socksio' package is not installed`: run `pip install socksio` first.
- **Blocked providers.** Check which APIs are reachable and use only those:
  ```bash
  curl -s -o /dev/null -w "%{http_code}" https://api.anthropic.com/   # 403 = blocked
  curl -s -o /dev/null -w "%{http_code}" https://api.openai.com/
  ```
- **A proxy that re-signs HTTPS** (a `ca-bundle.pem` in the project). Pass a custom HTTP client, and pass `api_key` explicitly with it, read from the environment. Don't use `verify=False`. Current provider SDKs use `httpx2`, older ones `httpx`; `help(anthropic.AsyncAnthropic)` shows which.
  ```python
  import ssl
  try:
      import httpx2 as httpx   # current SDKs
  except ImportError:
      import httpx             # older SDKs
  from accrue import LLMStep
  from accrue.providers import AnthropicClient

  ssl_ctx = ssl.create_default_context(cafile="ca-bundle.pem")
  client = AnthropicClient(
      api_key=key,             # your provider key, read from the environment, never pasted in
      http_client=httpx.AsyncClient(verify=ssl_ctx),
  )
  LLMStep("enrich", fields={...}, model="claude-sonnet-5-5", client=client)
  ```
- **SQLite disk I/O errors** on a mounted folder. Put the cache and checkpoints in local temp space (they won't persist between sessions):
  ```python
  import tempfile
  from accrue import EnrichmentConfig

  tmp = tempfile.mkdtemp(prefix="accrue_")
  config = EnrichmentConfig(cache_dir=tmp, checkpoint_dir=tmp)
  ```
