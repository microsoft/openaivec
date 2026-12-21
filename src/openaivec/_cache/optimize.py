import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = []


@dataclass(frozen=True)
class PerformanceMetric:
    duration: float
    batch_size: int
    executed_at: datetime
    exception: BaseException | None = None


@dataclass
class BatchSizeSuggester:
    """Adaptive controller for choosing batch sizes from recent execution data.

    The suggester keeps a bounded history of recent metrics, ignores failed
    samples when adapting, and targets batch durations between
    ``min_duration`` and ``max_duration``. Mixed-size samples are weighted
    by their item counts when estimating the duration of a full batch; growth
    requires at least one full-size measurement. The configured
    ``min_batch_size`` bounds the adaptive target. Short final chunks and
    recursive splits of a rejected request can be smaller.
    """

    current_batch_size: int = 10
    min_batch_size: int = 1
    min_duration: float = 30.0
    max_duration: float = 60.0
    step_ratio_up: float = 0.1
    step_ratio_down: float = 0.2
    max_step: int | None = None
    min_step: int = 1
    sample_size: int = 4
    max_history_size: int | None = 128
    _history: list[PerformanceMetric] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _batch_size_changed_at: datetime | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.min_batch_size <= 0:
            raise ValueError("min_batch_size must be > 0")
        if self.current_batch_size < self.min_batch_size:
            raise ValueError("current_batch_size must be >= min_batch_size")
        if self.sample_size <= 0:
            raise ValueError("sample_size must be > 0")
        if self.max_history_size is not None and self.max_history_size < 1:
            raise ValueError("max_history_size must be > 0")
        if self.max_history_size is not None and self.max_history_size < self.sample_size:
            raise ValueError("max_history_size must be >= sample_size")
        if self.step_ratio_up <= 0:
            raise ValueError("step_ratio_up must be > 0")
        if self.step_ratio_down <= 0:
            raise ValueError("step_ratio_down must be > 0")
        if self.max_step is not None and self.max_step <= 0:
            raise ValueError("max_step must be > 0")
        if self.min_step <= 0:
            raise ValueError("min_step must be > 0")
        if self.min_duration <= 0 or self.max_duration <= 0:
            raise ValueError("min_duration and max_duration must be > 0")
        if self.min_duration >= self.max_duration:
            raise ValueError("min_duration must be < max_duration")

    @contextmanager
    def record(self, batch_size: int):
        """Record one batch execution, trimming old history when configured."""
        start_time = time.perf_counter()
        executed_at = datetime.now(timezone.utc)
        caught_exception: BaseException | None = None
        try:
            yield
        except BaseException as e:
            caught_exception = e
            raise
        finally:
            duration = time.perf_counter() - start_time
            with self._lock:
                self._history.append(
                    PerformanceMetric(
                        duration=duration,
                        batch_size=batch_size,
                        executed_at=executed_at,
                        exception=caught_exception,
                    )
                )
                if self.max_history_size is not None and len(self._history) > self.max_history_size:
                    overflow = len(self._history) - self.max_history_size
                    del self._history[:overflow]

    @property
    def samples(self) -> list[PerformanceMetric]:
        with self._lock:
            selected: list[PerformanceMetric] = []
            for metric in reversed(self._history):
                if metric.exception is not None:
                    continue
                if self._batch_size_changed_at and metric.executed_at < self._batch_size_changed_at:
                    continue
                selected.append(metric)
                if len(selected) >= self.sample_size:
                    break
            return list(reversed(selected))

    def clear_history(self) -> None:
        """Drop all recorded performance metrics."""
        with self._lock:
            self._history.clear()

    def reduce_after_size_error(self, failed_size: int) -> None:
        """Reduce the next automatic batch after a provider request-size error."""
        with self._lock:
            smaller = max(self.min_batch_size, failed_size // 2)
            if smaller < self.current_batch_size:
                self.current_batch_size = smaller
                self._batch_size_changed_at = datetime.now(timezone.utc)

    def suggest_batch_size(self) -> int:
        selected = self.samples

        if len(selected) < self.sample_size:
            with self._lock:
                return self.current_batch_size

        with self._lock:
            current_size = self.current_batch_size
            total_items = sum(m.batch_size for m in selected)
            if total_items <= 0:
                return current_size
            estimated_duration = sum(m.duration for m in selected) * current_size / total_items

            if estimated_duration < self.min_duration and any(m.batch_size >= current_size for m in selected):
                delta = max(self.min_step, int(current_size * self.step_ratio_up))
                if self.max_step is not None:
                    delta = min(delta, self.max_step)
                new_batch_size = current_size + delta
            elif estimated_duration > self.max_duration:
                delta = max(self.min_step, int(current_size * self.step_ratio_down))
                if self.max_step is not None:
                    delta = min(delta, self.max_step)
                new_batch_size = current_size - delta
            else:
                new_batch_size = current_size

            new_batch_size = max(new_batch_size, self.min_batch_size)

            if new_batch_size != self.current_batch_size:
                self._batch_size_changed_at = datetime.now(timezone.utc)
                self.current_batch_size = new_batch_size

            return self.current_batch_size
