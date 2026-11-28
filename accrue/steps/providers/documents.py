"""Shared handling of attachment document blocks for the provider adapters.

An adapter that cannot send every document defines
``_document_problem(messages, model)``, returning why these documents cannot be
sent, or ``None``.  :func:`documents_error` asks it before any API call, so the
row fails alone and nothing is spent.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ...core.exceptions import StepError

PDF = "application/pdf"


def iter_documents(messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield every ``{"type": "document"}`` block in *messages*, in order."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "document":
                yield block


def document_bytes(block: dict[str, Any]) -> bytes:
    """The raw bytes of a document block."""
    data = block.get("data") or b""
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def pdf_problem(messages: list[dict[str, Any]], provider: str) -> str | None:
    """Why *messages* hold a document that is not a sendable PDF, or ``None``."""
    for n, block in enumerate(iter_documents(messages), 1):
        media_type = block.get("media_type") or PDF
        label = block.get("title") or f"attachment {n}"
        if media_type.lower() != PDF:
            return (
                f"'{label}' has media type '{media_type}', and accrue sends only PDFs "
                f"({PDF}) to {provider}"
            )
        if not block.get("data"):
            return f"'{label}' is empty (0 bytes)"
    return None


def documents_error(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    *,
    step_name: str | None = None,
    row_index: int | None = None,
) -> StepError | None:
    """The error for documents *client* cannot send, or ``None`` if it can.

    Args:
        client: Any LLM client.  One without a ``_document_problem`` method
            (Anthropic, custom clients) is not checked.
        messages: Chat messages in accrue's neutral format.
        model: Model the request is for.
        step_name: Step the row belongs to.
        row_index: Row the request is for, when known.
    """
    # Looked up on the class: a mock client answers to any attribute name.
    check = getattr(type(client), "_document_problem", None)
    if check is None or next(iter_documents(messages), None) is None:
        return None
    problem = check(client, messages, model)
    if problem is None:
        return None
    what = "attachments" if row_index is None else f"the attachments of row {row_index}"
    return StepError(
        f"Cannot send {what} to model '{model}': {problem}. Nothing was sent.",
        step_name=step_name,
    )


def check_documents(client: Any, messages: list[dict[str, Any]], model: str, **kwargs: Any) -> None:
    """Raise :func:`documents_error`'s error if there is one."""
    error = documents_error(client, messages, model, **kwargs)
    if error is not None:
        raise error
