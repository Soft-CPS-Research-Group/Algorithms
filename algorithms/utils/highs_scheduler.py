"""Protect HiGHS scheduler changes while independent single-thread models run."""

from contextlib import contextmanager
from threading import Condition

_condition = Condition()
_threads = None
_active = 0
_shared = False


@contextmanager
def highs_scheduler(highspy, threads, *, timeout=None):
    global _threads, _active, _shared
    single_thread_model = highspy is not None and threads == 1
    with _condition:
        if not _condition.wait_for(
            lambda: not _active or (_shared and single_thread_model), timeout=timeout
        ):
            raise TimeoutError("Timed out waiting for the shared HiGHS scheduler")
        if not _active:
            if highspy is not None and threads != _threads:
                highspy.Highs.resetGlobalScheduler(True)
                _threads = threads
            _shared = single_thread_model
        _active += 1
    try:
        yield
    finally:
        with _condition:
            _active -= 1
            if not _active:
                _condition.notify_all()
