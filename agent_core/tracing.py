"""Langfuse tracing setup. Import `observe`, `langfuse` and `propagate_attributes` from here.

Tracing is on when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (plus LANGFUSE_BASE_URL,
e.g. https://cloud.langfuse.com or https://us.cloud.langfuse.com). Without keys it's switched off
quietly and the agent runs exactly as before.
"""
import logging
import os

if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
    os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")

from langfuse import get_client, observe, propagate_attributes  # noqa: E402  (must come after the env check)

__all__ = ["langfuse", "observe", "propagate_attributes", "tracing_enabled"]


def langfuse():
    return get_client()


def tracing_enabled() -> bool:
    return os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() != "false"


if not tracing_enabled():
    # Without keys the SDK logs an auth error on every call; tracing is off on purpose, so hide it.
    # (Set after the import: importing langfuse resets its logger level.)
    logging.getLogger("langfuse").setLevel(logging.CRITICAL)
