"""Real-process hard-stop tests.

The diecard.worker child is killed by SIGKILL in the middle of a page
write (optionally persisting only a prefix); the parent reopens the same
device file, marks one more physical page bad, and checks every
durability rule from the task statement.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

from diecard import CHANNELS, format as format_card, open as open_card
from diecard.fault import FilePageDevice, make_payload


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_worker(tmp, crash, safe_batches=3, prefix=128, extra_bad=True):
    device = os.path.join(tmp, "card.bin")
    cfg = {
        "device": device,
        "safe_batches": safe_batches,
        "crash": crash,
        "kill_prefix": prefix,
    }
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "diecard.worker", json.dumps(cfg)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT,
    )
    # SIGKILL => negative return code
    self_fail = proc.returncode >= 0
    events = [json.loads(line) for line in proc.stdout.splitlines() if line]
    killed = events[-1]["killed_page"]
    if self_fail:  # pragma: no cover - surfaced as assertion below
        raise AssertionError(
            "worker was not killed (rc=%s): %s"
            % (proc.returncode, proc.stderr))
    bad = set()
    if extra_bad:
        # pick a different acknowledged page to go bad on cold open
        probe = FilePageDevice(device)
        victim = probe.pick_acked_data_page()
        if victim == killed:
            victim = killed + 1 if killed < 83 else killed - 1
        bad.add(victim)
    return device, killed, bad, events


def expected_channels(up_to):
    chans = [b"\x00" * 4000 for _ in range(CHANNELS)]
    for b in range(1, up_to + 1):
        c1 = (b * 2) % 16
        c2 = (b * 2 + 7) % 16
        chans[c1] = make_payload(c1, b)
        chans[c2] = make_payload(c2, b)
    return tuple(chans)


class HardStopTests(unittest.TestCase):

    def _check_acked_preserved(self, device, bad, acked):
        dev = FilePageDevice(device, bad_pages=bad)
        card = open_card(dev)
        last, chans = card.snapshot()
        self.assertEqual(last, acked)
        self.assertEqual(chans, expected_channels(acked))

        # bad pages really do raise OSError on direct access
        for p in bad:
            with self.assertRaises(OSError):
                dev.read(p)
            with self.assertRaises(OSError):
                dev.write(p, b"\x00" * 4096)

        # work continues: new batches are consecutive, no hole in numbers
        nxt = card.commit({0: make_payload(0, acked + 1),
                           1: make_payload(1, acked + 1)})
        self.assertEqual(nxt, acked + 1)
        again = open_card(FilePageDevice(device, bad_pages=bad))
        self.assertEqual(again.snapshot()[0], acked + 1)
        return card

    def test_kill_during_commit_then_another_page_goes_bad(self):
        for prefix in (0, 1, 33, 777, 2048, 4095):
            with tempfile.TemporaryDirectory() as tmp:
                device, killed, bad, _ = run_worker(
                    tmp, "commit", safe_batches=3, prefix=prefix)
                self.assertNotIn(killed, bad)
                dev = FilePageDevice(device, bad_pages=bad)
                card = open_card(dev)
                last, chans = card.snapshot()
                # un-acknowledged last batch: whole batch present or absent
                self.assertIn(last, (3, 4))
                if last == 3:
                    self.assertEqual(chans, expected_channels(3))
                else:
                    c1 = (4 * 2) % 16
                    c2 = (4 * 2 + 7) % 16
                    self.assertEqual(chans[c1], make_payload(c1, 4))
                    self.assertEqual(chans[c2], make_payload(c2, 4))
                # no gap: next batch number is last+1 and commit keeps going
                nxt = card.commit({5: make_payload(5, last + 1),
                                   6: make_payload(6, last + 1)})
                self.assertEqual(nxt, last + 1)
                again = open_card(FilePageDevice(device, bad_pages=bad))
                self.assertEqual(again.snapshot()[0], last + 1)
                for p in bad:
                    with self.assertRaises(OSError):
                        FilePageDevice(device, bad_pages=bad).read(p)

    def test_kill_during_checkpoint_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            device, killed, bad, events = run_worker(
                tmp, "checkpoint", safe_batches=4, prefix=64)
            self.assertFalse(events[-1]["paused"])
            # compaction never reached its marker: state equals the
            # pre-compaction acknowledged batches
            self._check_acked_preserved(device, bad, 4)

    def test_kill_during_marker_write_after_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            device, killed, bad, events = run_worker(
                tmp, "marker", safe_batches=4, prefix=256)
            self.assertTrue(events[-1]["paused"])
            # marker torn: either old state (4) or, if parity completed,
            # the checkpoint state -- both keep batches 1..4 intact
            dev = FilePageDevice(device, bad_pages=bad)
            card = open_card(dev)
            last, chans = card.snapshot()
            self.assertIn(last, (4,))
            self.assertEqual(chans, expected_channels(4))
            self.assertEqual(card.commit({0: make_payload(0, 5),
                                          1: make_payload(1, 5)}), 5)
            reopened = open_card(FilePageDevice(device, bad_pages=bad))
            self.assertEqual(reopened.snapshot()[0], 5)
            # compaction remains possible after the interrupted one; it
            # returns the batch confirmed durable when this instance opened
            confirmed = reopened.compact()
            self.assertEqual(confirmed, 5)
            third = open_card(FilePageDevice(device, bad_pages=bad))
            self.assertEqual(third.snapshot()[0], 5)
            # and more batches keep landing with consecutive numbers
            self.assertEqual(third.commit({2: make_payload(2, 6),
                                           3: make_payload(3, 6)}), 6)
            fourth = open_card(FilePageDevice(device, bad_pages=bad))
            self.assertEqual(fourth.snapshot()[0], 6)

    def test_no_extra_bad_page_still_recovers_from_torn_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            device, killed, bad, _ = run_worker(
                tmp, "commit", safe_batches=2, prefix=10, extra_bad=False)
            self.assertEqual(bad, set())
            card = open_card(FilePageDevice(device))
            last, _ = card.snapshot()
            self.assertIn(last, (2, 3))
            self.assertEqual(
                card.commit({2: make_payload(2, last + 1),
                             3: make_payload(3, last + 1)}),
                last + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
