"""Tiny HTTP helpers (standard library only, so providers need no SDKs)."""
from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator
from typing import Any

TIMEOUT_S = 60


def post_json(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def stream_lines(url: str, body: dict[str, Any], headers: dict[str, str]) -> Iterator[str]:
    """Yields the payload of each server-sent-event `data:` line (or each NDJSON line)."""
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith((":", "event:")):
                continue
            yield line[5:].strip() if line.startswith("data:") else line
