"""Structured logging, latency tracking and per-request tracing.

Every pipeline stage is wrapped in a :class:`Stage` timer, and the collected
timings plus retrieval statistics form the ``trace`` attached to each answer.
This is what makes the system debuggable in production: you can see exactly how
long embedding, retrieval, reranking and generation took for any request.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record (for log shippers)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure root logging once per process."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    if json_logs:
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)-34s %(message)s",
                              datefmt="%H:%M:%S")
        )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # These libraries are extremely chatty at INFO.
    for noisy in ("urllib3", "httpx", "sentence_transformers", "transformers",
                  "filelock", "PIL", "matplotlib", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Module-level logger accessor."""
    return logging.getLogger(name)


@dataclass
class Stage:
    """Timing and metadata for one pipeline stage."""

    name: str
    duration_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Trace:
    """Collects stage timings and statistics for a single request."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    stages: list[Stage] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.perf_counter)
    _logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("rag.trace"), repr=False
    )
    slow_stage_ms: float = 2000.0
    enabled: bool = True

    @contextmanager
    def stage(self, name: str, **meta: Any) -> Iterator[Stage]:
        """Time a block of work and record it.

        Exceptions are recorded on the stage and re-raised, so a failure is
        still visible in the trace.
        """
        st = Stage(name=name, meta=dict(meta))
        start = time.perf_counter()
        try:
            yield st
        except Exception as exc:  # noqa: BLE001 - recorded then re-raised
            st.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            st.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            if self.enabled:
                self.stages.append(st)
            if st.duration_ms > self.slow_stage_ms:
                self._logger.warning(
                    "slow stage %s took %.0fms (req=%s)", name, st.duration_ms, self.request_id
                )
            else:
                self._logger.debug("stage %s %.1fms %s", name, st.duration_ms, st.meta or "")

    def set(self, **stats: Any) -> None:
        """Attach arbitrary statistics to the trace."""
        self.stats.update(stats)

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "total_ms": self.total_ms,
            "stages": [
                {"name": s.name, "ms": s.duration_ms, **({"error": s.error} if s.error else {}),
                 **({"meta": s.meta} if s.meta else {})}
                for s in self.stages
            ],
            "stats": self.stats,
        }

    def persist(self, path: Path | None) -> None:
        """Append this trace to a JSONL file. Failures are non-fatal."""
        if not path or not self.enabled:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(self.to_dict(), default=str) + "\n")
        except OSError as exc:
            self._logger.debug("could not persist trace: %s", exc)


@contextmanager
def timed(logger: logging.Logger, label: str, level: int = logging.INFO) -> Iterator[None]:
    """Log how long a block took. Convenience for code outside the pipeline."""
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.log(level, "%s took %.1fms", label, (time.perf_counter() - start) * 1000)
