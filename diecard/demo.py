"""End-to-end demonstration of the diecard library.

Scenario (mirrors the task statement):

1. format a zero card, commit blocks carrying the extreme i16 samples
   -32768 and +32767, read them back and compute the peak-to-peak value
   (65535);
2. run a compaction with a real concurrent commit during its write pause;
3. hard-stop a *subprocess* in the middle of a page write (torn prefix),
   mark one more physical page bad on cold restart, reopen the same card,
   prove the acknowledged batches survive, the un-acknowledged tail is
   all-or-nothing, and commits continue with consecutive batch numbers.

Exit status is non-zero if any check fails.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import threading

from diecard import BLOCK_SIZE, CHANNELS, format as format_card, open as open_card
from diecard.fault import FilePageDevice, make_payload

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I16_COUNT = BLOCK_SIZE // 2


def extreme_block(first, second):
    """A 4000-byte block whose first two i16 samples are the extremes."""
    values = [0] * I16_COUNT
    values[0] = first
    values[1] = second
    return struct.pack("<%dh" % I16_COUNT, *values)


def step(title):
    print("\n=== %s ===" % title)


def main():
    workdir = tempfile.mkdtemp(prefix="diecard-demo-")
    device = os.path.join(workdir, "card.bin")
    failures = []

    def check(cond, message):
        print(("  [ok] " if cond else "  [FAIL] ") + message)
        if not cond:
            failures.append(message)

    # -- 1. format, extreme-sample commit and peak-to-peak -----------------
    step("format and commit the i16 extremes")
    card = format_card(FilePageDevice(device), CHANNELS)
    block_lo = extreme_block(-32768, 32767)
    block_hi = extreme_block(32767, -32768)
    batch_no = card.commit({0: block_lo, 1: block_hi})
    check(batch_no == 1, "first commit returned batch number 1")

    last, chans = card.snapshot()
    check(last == 1 and len(chans) == CHANNELS,
          "snapshot reports last batch 1 and 16 channel blocks")
    lo0, hi0 = struct.unpack_from("<hh", chans[0], 0)
    hi1, lo1 = struct.unpack_from("<hh", chans[1], 0)
    check((lo0, hi0) == (-32768, 32767),
          "channel 0 reads back -32768 then 32767")
    check((hi1, lo1) == (32767, -32768),
          "channel 1 reads back 32767 then -32768")

    all_samples = struct.unpack("<%dh" % I16_COUNT, chans[0]) + \
        struct.unpack("<%dh" % I16_COUNT, chans[1])
    peak_to_peak = max(all_samples) - min(all_samples)
    check(peak_to_peak == 65535,
          "peak-to-peak = 32767 - (-32768) = %d" % peak_to_peak)

    # -- 2. compaction with a real concurrent pause commit -----------------
    step("compaction with a concurrent commit during the write pause")
    card.commit({2: make_payload(2, 2), 3: make_payload(3, 2)})
    seen = {}
    pause_entered = threading.Event()
    commit_done = threading.Event()

    def pause_commit():
        # block until the compaction thread reaches its write pause
        pause_entered.wait(timeout=10)
        seen["batch"] = card.commit(
            {4: make_payload(4, 3), 5: make_payload(5, 3)})
        seen["snapshot"] = card.snapshot()
        commit_done.set()

    t = threading.Thread(target=pause_commit)
    t.start()

    def pause():
        pause_entered.set()
        # hold the pause until the other thread's commit and snapshot land
        commit_done.wait(timeout=10)

    reclaimed = card.compact(pause=pause)
    t.join(timeout=10)
    check(not t.is_alive(), "the pause-time commit ran on a real thread")
    check(seen.get("batch") == 3, "pause-time commit got batch 3")
    check(seen.get("snapshot", (None,))[0] == 3,
          "the other thread obtained a snapshot containing the new batch "
          "before compaction was released")
    last, _ = card.snapshot()
    check(last == 3, "compaction preserved every acknowledged batch")
    check(reclaimed == 0,
          "compact() returned batch 0 confirmed at this process's open")

    # -- 3. real subprocess hard stop and cold restart with a bad page -----
    step("subprocess hard stop mid page write, then cold restart")
    acked_before_crash = card.snapshot()[0]
    cfg = {
        "device": device,
        "reopen": True,
        "crash": "commit",
        "kill_prefix": 257,
    }
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "diecard.worker", json.dumps(cfg)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT,
    )
    check(proc.returncode < 0,
          "worker was hard-killed by signal (rc=%s)" % proc.returncode)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line]
    killed_page = events[-1]["killed_page"]
    check(killed_page >= 2, "torn write happened on data page %d"
          % killed_page)

    # "冷开又坏一页": a different page now raises OSError on read/write
    probe = FilePageDevice(device)
    bad_page = probe.pick_acked_data_page()
    if bad_page == killed_page:
        bad_page = killed_page + 1
    restart_dev = FilePageDevice(device, bad_pages={bad_page})
    try:
        restart_dev.read(bad_page)
        check(False, "bad page unexpectedly readable")
    except OSError:
        check(True, "the extra cold-open bad page raises OSError on read")

    reopened = open_card(restart_dev)
    last, chans = reopened.snapshot()
    # the torn batch (acked_before_crash + 1) is wholly present or absent
    check(last in (acked_before_crash, acked_before_crash + 1),
          "un-acknowledged tail batch is all-or-nothing (last=%s)" % last)
    check(chans[0] == block_lo and chans[1] == block_hi,
          "acknowledged extreme-sample blocks survived intact")

    nxt = reopened.commit({6: make_payload(6, last + 1),
                           7: make_payload(7, last + 1)})
    check(nxt == last + 1,
          "commits continue with consecutive batch number %d (no hole)" % nxt)
    again = open_card(FilePageDevice(device, bad_pages={bad_page}))
    check(again.snapshot()[0] == last + 1,
          "a second cold restart sees the continued batch %d"
          % (last + 1))

    step("summary")
    if failures:
        print("DEMO FAILED: %d check(s) failed" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("all checks passed; peak-to-peak value demonstrated: 65535")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
