"""Subprocess worker that hard-stops itself mid page write.

Invoked by the real-process tests (and reusable by the demo)::

    python3 -m diecard.worker <config-json>

The JSON config carries the device path, number of safe batches, the
crash point (commit / checkpoint / marker), an optional torn-write prefix
and an extra physical page marked bad after restart.

The worker prints one JSON line per event, the final one describing the
physical page whose write was interrupted, before SIGKILL terminates the
process with no cleanup.  The parent reopens the same device file.
"""

from __future__ import annotations

import json
import struct
import sys

from . import open as open_card, format as format_card
from .core import T_DATA, T_MARKER
from .fault import FilePageDevice, make_payload


def _commit_pair(card, batch_no):
    c1 = (batch_no * 2) % 16
    c2 = (batch_no * 2 + 7) % 16
    if c2 == c1:
        c2 = (c1 + 1) % 16
    card.commit({
        c1: make_payload(c1, batch_no),
        c2: make_payload(c2, batch_no),
    })
    return c1, c2


def _arm_on_type(dev, ptype, crash, kill_prefix, acked, paused):
    orig_write = dev.write

    def armed_write(i, page):
        # ptype is the unsigned short at header offset 6
        if page[6:8] == ptype:
            dev.kill_page = i
            dev.kill_prefix = kill_prefix
            print(json.dumps({
                "acked": acked, "killed_page": i, "paused": paused,
                "crash": crash,
            }), flush=True)
        return orig_write(i, page)

    dev.write = armed_write


def main(argv):
    cfg = json.loads(argv[1])
    dev = FilePageDevice(cfg["device"])
    if cfg.get("reopen"):
        # the card was formatted and populated by the parent process
        card = open_card(dev)
        safe_batches = card.snapshot()[0]
    else:
        card = format_card(dev, 16)
        safe_batches = int(cfg["safe_batches"])
        for b in range(1, safe_batches + 1):
            _commit_pair(card, b)

    crash = cfg["crash"]
    next_batch = safe_batches + 1
    kill_prefix = int(cfg.get("kill_prefix", 0))

    if crash == "commit":
        _arm_on_type(dev, struct.pack("<H", T_DATA), crash, kill_prefix,
                     safe_batches, False)
        try:
            _commit_pair(card, next_batch)
        except OSError:
            pass
        raise SystemExit(2)  # SIGKILL must reach us first

    # compaction crash points ------------------------------------------------
    if crash == "checkpoint":
        _arm_on_type(dev, struct.pack("<H", T_DATA), crash, kill_prefix,
                     safe_batches, False)

    def pause():
        print(json.dumps({
            "acked": safe_batches, "killed_page": None, "paused": True,
            "crash": crash,
        }), flush=True)
        if crash == "marker":
            _arm_on_type(dev, struct.pack("<H", T_MARKER), crash,
                         kill_prefix, safe_batches, True)

    try:
        card.compact(pause=pause)
    except OSError:
        pass
    raise SystemExit(2)  # a configured crash must kill us first


if __name__ == "__main__":
    main(sys.argv)
