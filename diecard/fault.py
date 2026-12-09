"""Fault-injecting page device used by tests and the demo.

The device emulates exactly 84 pages of 4096 bytes backed by one file,
plus two hardware fault modes mentioned in the task:

* ``kill_on_next_write`` -- the next page write may persist any prefix of
  the page before the process is hard-killed (``SIGKILL``);
* ``bad_pages`` -- reading or writing those physical pages raises OSError
  after a cold restart ("冷开又坏一页").

This module contains test support only; production code supplies any
object implementing ``read(i)`` / ``write(i, page)``.
"""

from __future__ import annotations

import os
import signal
import struct

from .core import PAGE_COUNT, PAGE_SIZE, BLOCK_SIZE

BLOCK_SIZE_I16 = BLOCK_SIZE // 2


class TornWriteError(OSError):
    """Raised after a torn prefix has been persisted in-process.

    Subclasses OSError so callers see the required OSError family, but the
    library treats it as fatal for the write rather than a relocatable
    bad page -- matching a power loss that stops the whole process.
    """


class FilePageDevice:
    """File-backed device with one shot torn-write kill and bad pages."""

    def __init__(self, path, bad_pages=(), kill_page=None, kill_prefix=None,
                 hard_kill=True):
        self.path = path
        self.bad_pages = set(bad_pages)
        self.kill_page = kill_page
        self.kill_prefix = kill_prefix
        self.hard_kill = hard_kill
        self.torn_pages = []
        self._size = PAGE_COUNT * PAGE_SIZE
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.truncate(self._size)
        if os.path.getsize(path) != self._size:
            raise OSError("diecard-test: device file has the wrong size")

    def read(self, i):
        if i in self.bad_pages:
            raise OSError("diecard-test: page %d is unreadable" % i)
        with open(self.path, "rb") as f:
            f.seek(i * PAGE_SIZE)
            page = f.read(PAGE_SIZE)
        if len(page) != PAGE_SIZE:
            raise OSError("diecard-test: short read on page %d" % i)
        return page

    def write(self, i, page):
        if i in self.bad_pages:
            raise OSError("diecard-test: page %d is unwritable" % i)
        if len(page) != PAGE_SIZE:
            raise ValueError("diecard-test: writes must cover a full page")
        with open(self.path, "r+b") as f:
            f.seek(i * PAGE_SIZE)
            if self.kill_page is not None and i == self.kill_page:
                prefix = page[:self.kill_prefix]
                f.write(prefix)
                f.flush()
                os.fsync(f.fileno())
                self.torn_pages.append(i)
                self.kill_page = None
                if self.hard_kill:
                    # hard stop, like power loss: no finally, no atexit
                    os.kill(os.getpid(), signal.SIGKILL)
                # in-process mode: emulate the stop by raising, leaving the
                # torn prefix persisted and the rest of the page untouched
                raise TornWriteError(
                    "diecard-test: torn write on page %d" % i)
            f.write(page)
            f.flush()
            os.fsync(f.fileno())

    # -- helpers used by the subprocess worker -----------------------------

    def add_bad_page(self, page):
        self.bad_pages.add(page)
        return page

    def pick_acked_data_page(self):
        """Pick a physical page belonging to an acknowledged batch."""
        with open(self.path, "rb") as f:
            raw = f.read()
        from .core import _decode
        for i in range(2, PAGE_COUNT):
            dec = _decode(raw[i * PAGE_SIZE:(i + 1) * PAGE_SIZE])
            if dec is not None and dec[0].ptype in (2, 3):  # data / commit
                return i
        raise RuntimeError("no acknowledged page available")


def make_payload(channel, batch):
    """Deterministic 4000-byte little-endian i16 block (2000 samples)."""
    values = [
        ((channel * 1000 + batch * 7 + j) * 37) & 0xFFFF
        for j in range(BLOCK_SIZE_I16)
    ]
    # fold to signed i16 range
    values = [v - 65536 if v >= 32768 else v for v in values]
    return struct.pack("<%dh" % BLOCK_SIZE_I16, *values)
