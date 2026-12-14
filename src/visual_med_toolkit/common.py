from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


class PeakRSSMonitor:
    """Sample this process tree's resident memory while a real adapter runs."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            import psutil
            process = psutil.Process(os.getpid())
            processes = [process, *process.children(recursive=True)]
            current = 0
            for child in processes:
                try:
                    current += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.peak_bytes = max(self.peak_bytes, current)
        except Exception:
            # The manifest retains null if platform process accounting is unavailable.
            return

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_seconds)
        self._sample()

    def __enter__(self) -> "PeakRSSMonitor":
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="visual-med-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))

    @property
    def peak_mib(self) -> float | None:
        return round(self.peak_bytes / 2**20, 1) if self.peak_bytes else None
