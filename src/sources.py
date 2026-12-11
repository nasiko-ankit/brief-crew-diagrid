"""Pure helpers: read search results and a scraped page out of tool output, and the model's JSON.

Tool output is untrusted web content. It only ever reaches a model inside the fence from
prompts.fence, and nothing in it is followed as an instruction.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_RESULTS = 6
MAX_PAGE_CHARS = 12_000
MAX_SNIPPET_CHARS = 300
_URL = re.compile(r"https?://[^\s\"'<>)\]]+")


def search_results(text: str) -> list[dict]:
    """[{title, url, snippet}] from a search tool's output, http(s) URLs only, deduplicated."""
    found: list[dict] = []
    try:
        _collect(json.loads(text), found)
    except (ValueError, TypeError):
        found = [{"title": url, "url": url, "snippet": ""} for url in _URL.findall(text)]
    unique: dict[str, dict] = {}
    for item in found:
        unique.setdefault(item["url"].rstrip("/"), item)
    return list(unique.values())[:MAX_RESULTS]


def _collect(node: Any, out: list[dict]) -> None:
    if isinstance(node, dict):
        url = node.get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            snippet = node.get("description") or node.get("snippet") or node.get("markdown") or ""
            out.append({"title": str(node.get("title") or url)[:200], "url": url,
                        "snippet": str(snippet)[:MAX_SNIPPET_CHARS]})
            return
        for value in node.values():
            _collect(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect(value, out)


def page_text(text: str) -> str:
    """The page's markdown from a scrape tool's output (JSON with a markdown field, or plain text)."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        inner = data.get("data") if isinstance(data.get("data"), dict) else {}
        text = str(data.get("markdown") or inner.get("markdown") or text)
    return text[:MAX_PAGE_CHARS]


def model_json(text: str) -> dict | None:
    """The first JSON object in a model reply (bare or in a ```json fence), or None."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def slug(text: str, limit: int = 40) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:limit].strip("-") or "brief"
