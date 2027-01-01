"""End the workers of a search after an error."""

from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress

from optuna.storages.journal import JournalFileOpenLock, JournalFileSymlinkLock


@contextmanager
def workers_end_with_an_error(
    pool: ProcessPoolExecutor, lock: JournalFileSymlinkLock | JournalFileOpenLock
) -> Generator[None]:
    """End all workers of ``pool`` if the block raises, also during a trial.

    The ``shutdown`` of a pool lets its workers finish their tasks. They would write to
    the journal after the error, also to the one of the next search at the same path.

    Args:
        pool: The pool, which is still open at the end of the block.
        lock: The lock of the journal to which the workers write.
    """
    try:
        yield
    except BaseException:
        locked = False
        try:
            # A worker that is killed during a write would leave its lock in place. If
            # the rank cannot create a lock, the workers cannot write either.
            with suppress(OSError):
                locked = lock.acquire()
        finally:
            workers = list(pool._processes.values())
            for worker in workers:
                worker.kill()
            for worker in workers:
                worker.join()
            if locked:
                lock.release()
        raise
