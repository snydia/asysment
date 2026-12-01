"""A monotonic deadline guard.

The clock only covers abnormal slowness (DESIGN section 9).  Normal replies are
built from token counts and deterministic work, never from the current time, so
two runs of the same script give byte-identical JSON.
"""

import time


class Deadline(object):
    def __init__(self, seconds):
        self.seconds = float(seconds)
        self._started = time.monotonic()

    def remaining(self):
        return self.seconds - (time.monotonic() - self._started)

    def expired(self):
        return self.remaining() <= 0.0


def guarded(function, fallback, deadline):
    """Call ``function`` unless the deadline has expired.

    Any exception returns ``fallback``; this is the process-wide "never raise
    inside a reply" rule (DESIGN section 10).
    """
    if deadline is not None and deadline.expired():
        return fallback
    try:
        return function()
    except Exception:
        return fallback
