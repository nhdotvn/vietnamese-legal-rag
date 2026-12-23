"""One HTTP pool for OpenRouter requests during the API lifespan."""
from contextlib import nullcontext
import os

from openai import DefaultHttpxClient, OpenAI

_client: OpenAI | None = None


def warm_openrouter() -> None:
    global _client
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or _client is not None:
        return
    base = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    transport = DefaultHttpxClient()
    try:
        # Establish HTTP/TLS without sending credentials, following redirects or invoking a model.
        transport.head(base, timeout=2, follow_redirects=False)
        _client = OpenAI(api_key=key, base_url=base, http_client=transport, max_retries=0)
    except Exception:
        transport.close()
        raise


def openrouter_client(factory, *, api_key, base_url, timeout, max_retries):
    client = _client
    if client and client.api_key == api_key and str(client.base_url).rstrip("/") == base_url.rstrip("/"):
        # SDK copies share the transport. Only lifespan owns its close.
        return nullcontext(client.with_options(timeout=timeout, max_retries=max_retries))
    # CLI, worker, changed credentials or unavailable warmup.
    return factory(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)


def close_openrouter() -> None:
    global _client
    client, _client = _client, None
    if client is not None:
        client.close()
