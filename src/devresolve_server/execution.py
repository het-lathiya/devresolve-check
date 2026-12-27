"""Bound outstanding synchronous operations, including timed-out workers."""

from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from typing import Callable, TypeVar

from .generation_provider import ProviderError


T = TypeVar("T")


class CapacityExhausted(RuntimeError):
    """All execution slots are still occupied."""


class BoundedExecutor:
    """No waiting queue; a slot is held until its operation actually finishes."""

    def __init__(self, capacity: int, name: str):
        self._slots = BoundedSemaphore(capacity)
        self._name = name

    def call(self, operation: Callable[[], T], timeout: float) -> T:
        if timeout <= 0:
            raise TimeoutError
        if not self._slots.acquire(blocking=False):
            raise CapacityExhausted("Execution capacity exhausted.")
        result = Queue(maxsize=1)

        def invoke():
            try:
                outcome = (True, operation())
            except TimeoutError:
                outcome = (False, "timeout")
            except ProviderError as exc:
                # Preserve only the adapter's sanitized category and retry flag.
                outcome = (False, ProviderError(exc.category, retry=exc.retry))
            except BaseException:
                # A worker failure must never print a raw provider exception.
                outcome = (False, "exception")
            finally:
                self._slots.release()
            result.put(outcome)

        try:
            Thread(target=invoke, name=self._name, daemon=True).start()
        except Exception:
            self._slots.release()
            raise
        try:
            success, value = result.get(timeout=timeout)
        except Empty:
            raise TimeoutError from None
        if not success:
            if value == "timeout":
                raise TimeoutError
            if isinstance(value, ProviderError):
                raise value
            raise RuntimeError("Investigation operation failed.")
        return value


# Independent process-wide capacities keep a stalled provider from starving
# the keyless retrieval path. No threads exist until work is submitted.
LOCAL_EXECUTOR = BoundedExecutor(8, "devresolve-local")
PROVIDER_EXECUTOR = BoundedExecutor(4, "devresolve-provider")
