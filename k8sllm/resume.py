"""Crash-safe storage of model replies, so an interrupted evaluation loses at most one batch."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path


def fingerprint(*parts) -> str:
    """Hash of everything that determines the replies; a Path contributes its file contents."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.read_bytes() if isinstance(p, Path) else json.dumps(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


class PartialReplies:
    """Append-only jsonl. Rows from a different configuration (key) are ignored on load."""

    def __init__(self, path: Path, key: str) -> None:
        self.path, self.key = path, key
        self.rows: dict[str, dict] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # line cut short by a crash
                if row.get("key") == key:
                    self.rows[row["id"]] = row

    def add(self, rows: Iterable[dict]) -> None:
        with self.path.open("a") as f:
            for row in rows:
                f.write("\n" + json.dumps({**row, "key": self.key}))
                self.rows[row["id"]] = row

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)
