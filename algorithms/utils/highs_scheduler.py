"""Protect HiGHS scheduler changes while independent single-thread models run."""

from contextlib import contextmanager
from threading import Condition, local

_condition = Condition()
_scheduler = local()
_active = 0
_shared = False


@contextmanager
def highs_scheduler(highspy, threads, *, timeout=None):
    global _active, _shared
    single_thread_model = highspy is not None and threads == 1
    with _condition:
        if not _condition.wait_for(
            lambda: not _active or (_shared and single_thread_model), timeout=timeout
        ):
            raise TimeoutError("Timed out waiting for the shared HiGHS scheduler")
        # HiGHS keeps its executor handle on the calling thread. A site
        # worker cannot reset a previous oracle pool on the main thread.
        # Check each caller, even when joining other single-thread models.
        if highspy is not None and threads != getattr(_scheduler, "threads", None):
            highspy.Highs.resetGlobalScheduler(True)
            _scheduler.threads = threads
        if not _active:
            _shared = single_thread_model
        _active += 1
    try:
        yield
    finally:
        with _condition:
            _active -= 1
            if not _active:
                _condition.notify_all()
