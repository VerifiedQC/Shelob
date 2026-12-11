"""Run one child process so that it AND everything it spawned die together.

``subprocess.run(cmd, timeout=...)`` kills only the direct child on expiry; anything
it spawned is re-parented and keeps running on the circuit that was too big to
finish. The ``--timeout`` wrapper in ``controller/main.py`` uses this instead.

The child is started as the leader of its own session, so its process group id
equals its pid and every descendant inherits that group (nothing in Shelob calls
setsid/setpgid). Killing the GROUP is then one call that cannot miss a descendant.

The group is swept on EVERY way out, not only on timeout:
- timeout: the leader is still alive, the whole tree dies together;
- hard child death (SIGKILL / OOM): anything it spawned never got shut down, so it would orphan too;
- Ctrl-C / terminal close in the wrapper: a child in its own session no longer
  receives the terminal's SIGINT/SIGHUP, so the wrapper must deliver the kill
  itself. SIGTERM and SIGHUP are turned into SystemExit for the duration of the
  child so the sweep runs before the wrapper exits. SIGKILL of the wrapper
  itself cannot be caught; that case still orphans.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from typing import Sequence

# Signals that would otherwise end the wrapper without unwinding (so without the
# group sweep). SIGINT already unwinds as KeyboardInterrupt.
_UNWIND_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


def _exit_on_signal(signum: int, _frame) -> None:
    raise SystemExit(128 + signum)


def kill_process_group(pgid: int) -> bool:
    """SIGKILL every live member of process group ``pgid``.

    Returns False when the group no longer exists -- the normal case after a
    clean child exit, where every descendant has already exited. That is
    "nothing left to kill", not an error being hidden, so it is the one errno
    accepted here; anything else (EPERM, EINVAL) propagates.
    """
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


def run_killable_child(cmd: Sequence[str], timeout: float | None) -> int:
    """Run ``cmd`` to completion or ``timeout`` seconds; return its returncode.

    Raises ``subprocess.TimeoutExpired`` on expiry, like ``subprocess.run``. In
    every case -- return, timeout, KeyboardInterrupt, SIGTERM/SIGHUP -- no
    member of the child's process group is left running afterwards.
    """
    # signal.signal is main-thread only; a caller on another thread keeps the
    # process-wide handlers it already has.
    in_main_thread = threading.current_thread() is threading.main_thread()
    previous: dict[int, object] = {}
    if in_main_thread:
        for signum in _UNWIND_SIGNALS:
            previous[signum] = signal.signal(signum, _exit_on_signal)
    try:
        proc = subprocess.Popen(list(cmd), start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        finally:
            # Group first, reap second: on timeout/interrupt the leader is still
            # alive and must die with its descendants. After a normal exit the
            # leader is already reaped and only survivors (if any) are hit. The
            # pgid cannot be recycled while a member is alive, and an empty
            # group is the ProcessLookupError case above.
            kill_process_group(proc.pid)
            proc.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
