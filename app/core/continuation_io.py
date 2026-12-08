"""Atomic continuation output and best-effort progress publication."""
import os
from pathlib import Path
import tempfile
import time


def _sharing_error(exc):
    return isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)


def _retry(action, deadline):
    delay = .04
    while True:
        try:
            return action()
        except OSError as exc:
            remaining = deadline - time.monotonic()
            if not _sharing_error(exc) or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(.5, delay * 1.7)


def atomic_write(path, writer, *, text=False, timeout=8.):
    """Write once to a unique sibling, then retry atomic replacement.

    Essential outputs raise after bounded retries; callers of telemetry
    explicitly discard transient failures instead. A failed replacement
    never removes the previous valid output.
    """
    path = Path(path)
    deadline = time.monotonic() + max(0., timeout)
    temporary = None
    try:
        def stage():
            nonlocal temporary
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
            temporary = Path(name)
            try:
                stream = os.fdopen(fd, 'w', encoding='utf-8', newline='') if text else os.fdopen(fd, 'wb')
            except BaseException:
                os.close(fd)
                raise
            with stream:
                writer(stream)
                stream.flush()
        _retry(stage, deadline)
        _retry(lambda: os.replace(temporary, path), time.monotonic() + max(0., timeout))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_bytes(path, data, *, timeout=8.):
    atomic_write(path, lambda stream: stream.write(data), timeout=timeout)
