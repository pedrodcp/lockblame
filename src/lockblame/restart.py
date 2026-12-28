"""Restart the probe server only when a lock needs a different engine."""
from __future__ import annotations


class RestartingProber:
    # goes inside CachedProber, so a cached answer never restarts the server

    def __init__(self, inner, release, on_restart=None):
        self.inner = inner
        self.release = release
        # a port-forward dies with the old pod
        self.on_restart = on_restart

    def run(self, lock, repeat=0):
        if self.release.set_engine(lock) and self.on_restart:
            self.on_restart()
        return self.inner.run(lock, repeat)
