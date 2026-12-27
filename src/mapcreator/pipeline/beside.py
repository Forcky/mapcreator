"""One stage of a build in a process of its own, beside the others.

Python runs one thread of a process at a time, so two stages in two threads mostly take turns, however many
processors there are. In a second process a stage gets a processor to itself. `Beside` starts one early, since loading
the pipeline's libraries takes it a few seconds, and it waits there until `run`.

The stage's log records come back and are logged here as they'd have been, and so do its result and its failure: the
same type of exception, with the traceback from over there as a note. The other process belongs to this one's process
group and ends when this one does, however that goes, so whatever stops a build stops all of it. It's told which sites
the build has already given up on (`providers.patience`), so that it doesn't wait for them again.

A stage that can't be handed to another process (a test's own function) or a process that won't start (a limit on them)
costs nothing but the time: `run` then runs the stage where it's called.
"""

from __future__ import annotations

import logging
import logging.handlers
import multiprocessing
import os
import pickle
import signal
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import wait

from mapcreator import memory
from mapcreator.providers import patience

log = logging.getLogger(__name__)

ORPHANED = 3  # the exit code of a process whose build has gone
END_WAIT_S = 10.0  # how long one told to end may take before it's only left to end by itself

_SPAWN = multiprocessing.get_context("spawn")  # a fork would copy the build's threads' locks as they happen to stand


class Died(RuntimeError):
    """The other process ended without a word: it crashed, or was killed (out of memory, say)."""


class Beside:
    """`stage(*args)`, to be run in a process of its own, started now."""

    def __init__(self, name: str, stage: Callable[..., dict], args: tuple):
        self.name, self.stage, self.args = name, stage, args
        self._proc = self._conn = None
        try:
            pickle.dumps((stage, args))
        except Exception:  # noqa: BLE001 - whatever its parts raise when they can't be sent
            return
        here, there = _SPAWN.Pipe()
        proc = _SPAWN.Process(target=_serve, args=(there, name, stage, args, _levels()), name=f"stage-{name}",
                              daemon=True)
        try:
            proc.start()
            self._proc, self._conn = proc, here
        except OSError as e:
            log.warning("no process for the %s stage of its own (%s)", name, e)
            here.close()
        finally:
            there.close()  # the other process has its own end; ours would keep the pipe open after it

    def run(self) -> tuple[dict, float]:
        """The stage's result and the seconds it took. Raises what it raised."""
        said = self._answer() if self._conn is not None else None
        if said is None:
            return timed(self.stage, *self.args)
        if isinstance(said, Exception):
            raise said
        return said

    def _answer(self) -> tuple[dict, float] | Exception | None:
        """What the other process made of it, or None if it never started."""
        ready = False
        try:
            self._conn.send(patience.given_up())
            while True:
                kind, *what = self._conn.recv()
                if kind == "ready":
                    ready = True
                elif kind == "log":
                    logging.getLogger(what[0].name).handle(what[0])
                else:
                    return what[0] if kind == "failed" else tuple(what)
        except (EOFError, OSError):
            self._proc.join(END_WAIT_S)
            ended = f"the {self.name} stage's process ended (exit code {self._proc.exitcode})"
            if ready:
                return Died(ended)
            log.warning("%s before it began; running the stage here", ended)
            return None

    def stop(self) -> None:
        """End the other process, whatever it's doing."""
        if self._proc is None:
            return
        self._proc.kill()
        self._proc.join(END_WAIT_S)


def timed(stage: Callable[..., dict], *args) -> tuple[dict, float]:
    """A stage's result and the seconds it took, with what it freed handed back to the system."""
    t0 = time.perf_counter()
    result = stage(*args)
    memory.give_back()
    return result, time.perf_counter() - t0


# -- the other process -------------------------------------------------------------------------------------------------

class _Sender:
    """Sends messages from any thread, one at a time. Also what `logging`'s QueueHandler takes for a queue."""

    def __init__(self, conn):
        self._conn, self._lock = conn, threading.Lock()

    def __call__(self, *message) -> None:
        with self._lock:
            try:
                self._conn.send(message)
            except OSError:
                pass  # the build has gone, and this process is about to follow it

    def put_nowait(self, record: logging.LogRecord) -> None:
        self("log", record)


def _levels() -> dict[str, int]:
    """The level of each logger that has one of its own, the root's under ""."""
    loggers = {n: g for n, g in logging.root.manager.loggerDict.items() if isinstance(g, logging.Logger)}
    return {"": logging.root.level} | {n: g.level for n, g in loggers.items() if g.level}


def _serve(conn, name: str, stage: Callable[..., dict], args: tuple, levels: dict[str, int]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches both, and the build ends this one
    _end_with_the_build()
    send = _Sender(conn)
    logging.root.handlers[:] = [logging.handlers.QueueHandler(send)]
    for logger, level in levels.items():
        logging.getLogger(logger).setLevel(level)
    send("ready")
    try:
        patience.give_up_on(conn.recv())
    except EOFError:
        return  # not needed after all
    try:
        result, seconds = timed(stage, *args)
        peak = memory.peak()
        if peak:
            log.info("the %s stage's process peaked at %.2f GiB", name, peak / 2**30)
        send("done", result, seconds)
    except Exception as e:  # noqa: BLE001 - raised again where the build runs
        send("failed", _portable(e))


def _portable(e: Exception) -> Exception:
    """`e` as it can be raised in another process: itself, or a RuntimeError that says the same if it can't be sent."""
    text = "".join(traceback.format_exception(e))
    try:
        same = pickle.loads(pickle.dumps(e))
        if type(same) is not type(e) or str(same) != str(e):
            raise TypeError
    except Exception:  # noqa: BLE001 - whatever its parts raise when they can't be sent
        same = RuntimeError(f"{type(e).__name__}: {e}")
    same.add_note(f"In the stage's own process:\n{text}")
    return same


def _end_with_the_build() -> None:
    """End this process if the one that started it goes (killed, say), rather than work for nobody."""
    build = multiprocessing.parent_process()

    def watch() -> None:
        wait([build.sentinel])
        os._exit(ORPHANED)

    threading.Thread(target=watch, name="watch-build", daemon=True).start()
