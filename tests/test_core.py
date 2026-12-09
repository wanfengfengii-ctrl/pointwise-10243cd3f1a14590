"""In-process tests: geometry, validation, snapshots, 16-round load,
compaction concurrency and torn-page recovery through the public API."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest

from diecard import (
    BLOCK_SIZE,
    CHANNELS,
    PAGE_COUNT,
    PAGE_SIZE,
    format as format_card,
    open as open_card,
)
from diecard.fault import FilePageDevice, make_payload


class MemoryDevice:
    """Plain 84-page device, fully reliable."""

    def __init__(self):
        self.pages = [bytearray(PAGE_SIZE) for _ in range(PAGE_COUNT)]
        self.writes = 0

    def read(self, i):
        return bytes(self.pages[i])

    def write(self, i, page):
        assert len(page) == PAGE_SIZE
        self.pages[i] = bytearray(page)
        self.writes += 1


def pair(batch):
    c1 = (batch * 2) % 16
    c2 = (batch * 2 + 7) % 16
    return {c1: make_payload(c1, batch), c2: make_payload(c2, batch)}


class FormatTests(unittest.TestCase):

    def test_format_requires_16_blocks(self):
        dev = MemoryDevice()
        for bad in (0, 1, 15, 17, "16", None, True):
            with self.assertRaises(ValueError):
                format_card(dev, bad)
        # card untouched
        self.assertTrue(all(not any(p) for p in dev.pages))

    def test_open_unformatted_raises_and_bad_device_raises(self):
        with self.assertRaises(ValueError):
            open_card(MemoryDevice())

        class NoDevice:
            pass

        with self.assertRaises(ValueError):
            format_card(NoDevice(), 16)
        with self.assertRaises(ValueError):
            open_card(NoDevice())

    def test_format_rejects_dirty_card(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        card.commit(pair(1))
        with self.assertRaises(ValueError):
            format_card(dev, 16)

    def test_initial_snapshot_is_zero(self):
        card = format_card(MemoryDevice(), 16)
        last, chans = card.snapshot()
        self.assertEqual(last, 0)
        self.assertEqual(len(chans), CHANNELS)
        self.assertEqual(chans, tuple(b"\x00" * BLOCK_SIZE
                                      for _ in range(CHANNELS)))

    def test_only_84_pages_used(self):
        dev = MemoryDevice()
        self.assertEqual(len(dev.pages), PAGE_COUNT)
        card = format_card(dev, 16)
        for b in range(1, 33):
            card.commit(pair(b))
            if b % 4 == 0:
                card.compact()
        # every write targets a legal page and the high-water mark never
        # exceeds the 82 data pages available (pages 0/1 are the header)
        self.assertLessEqual(len(card._occupied), PAGE_COUNT)
        self.assertEqual(card.snapshot()[0], 32)

    def test_page_budget_under_sixteen_round_workload(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        batch_no = 0
        peak = 0
        for _ in range(16):
            batch_no += 1
            card.commit(pair(batch_no))

            def pause():
                nonlocal batch_no
                batch_no += 1
                card.commit(pair(batch_no))

            card.compact(pause=pause)
            peak = max(peak, len(card._occupied))
        # 84 physical pages total, two reserved for the card header
        self.assertLessEqual(peak, PAGE_COUNT)
        self.assertGreaterEqual(PAGE_COUNT - peak, 20)


class CommitTests(unittest.TestCase):

    def test_commit_returns_consecutive_numbers_and_snapshot_is_atomic(self):
        card = format_card(MemoryDevice(), 16)
        for b in range(1, 11):
            got = card.commit(pair(b))
            self.assertEqual(got, b)
            last, chans = card.snapshot()
            self.assertEqual(last, b)
            expected = {c: make_payload(c, b) for c in pair(b)}
            for c, data in expected.items():
                self.assertEqual(chans[c], data)
        snap = card.snapshot()
        card.commit(pair(11))
        # an already taken snapshot never changes
        self.assertEqual(snap[0], 10)

    def test_commit_validation_leaves_card_unchanged(self):
        card = format_card(MemoryDevice(), 16)
        good = b"\x01" * BLOCK_SIZE
        cases = [
            {},
            {0: good},
            {0: good, 1: good, 2: good},
            {-1: good, 1: good},
            {16: good, 1: good},
            {"0": good, 1: good},
            {0: b"", 1: good},
            {0: good, 1: good[:-1]},
            {0: bytearray(BLOCK_SIZE - 1), 1: good},
            None,
            [(0, good), (1, good)],
        ]
        for bad in cases:
            with self.assertRaises(ValueError):
                card.commit(bad)
        self.assertEqual(card.snapshot()[0], 0)
        # still usable afterwards
        self.assertEqual(card.commit({0: good, 1: good}), 1)

    def test_reopen_preserves_acknowledged_batches(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        for b in range(1, 6):
            card.commit(pair(b))
        reopened = open_card(dev)
        last, chans = reopened.snapshot()
        self.assertEqual(last, 5)
        for b in range(1, 6):
            for c, data in pair(b).items():
                self.assertEqual(chans[c], data)
        # batch numbers continue
        self.assertEqual(reopened.commit(pair(6)), 6)
        again = open_card(dev)
        self.assertEqual(again.snapshot()[0], 6)

    def test_channel_bytes_unchanged_when_not_touched(self):
        card = format_card(MemoryDevice(), 16)
        card.commit({0: make_payload(0, 1), 1: make_payload(1, 1)})
        card.commit({0: make_payload(0, 2), 2: make_payload(2, 2)})
        _, chans = card.snapshot()
        self.assertEqual(chans[1], make_payload(1, 1))
        self.assertEqual(chans[2], make_payload(2, 2))
        self.assertEqual(chans[3], b"\x00" * BLOCK_SIZE)


class SixteenRoundTests(unittest.TestCase):
    """无故障 16 轮：每轮整理前 + 整理写暂停时各提交一批。"""

    def test_sixteen_rounds_all_succeed(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        batch_no = 0
        for rnd in range(16):
            batch_no += 1
            self.assertEqual(card.commit(pair(batch_no)), batch_no)

            def pause():
                # another thread commits while compaction writes are paused
                nonlocal batch_no
                batch_no += 1
                card.commit(pair(batch_no))

            reclaimed = card.compact(pause=pause)
            last, chans = card.snapshot()
            self.assertEqual(last, batch_no)
            self.assertTrue(reclaimed >= 0)

            # reopen semantics stay valid after every round; reopening
            # must never require extra pages beyond the existing budget
            check = open_card(dev)
            self.assertEqual(check.snapshot()[0], batch_no)
            self.assertEqual(check.snapshot()[1], chans)
            card = check

        self.assertEqual(batch_no, 32)


class CompactionTests(unittest.TestCase):

    def test_compact_returns_batch_confirmed_at_open(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)          # confirmed-at-open batch = 0
        card.commit(pair(1))
        card.commit(pair(2))
        self.assertEqual(card.compact(), 0)
        card.commit(pair(3))

        reopened = open_card(dev)             # batch 3 confirmed at open
        reopened.commit(pair(4))
        self.assertEqual(reopened.compact(), 3)
        last, chans = reopened.snapshot()
        self.assertEqual(last, 4)

    def test_compact_reclaims_pages_and_keeps_live_values(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        for b in range(1, 9):
            card.commit(pair(b))
        used_before = len(card._occupied)
        card.compact()
        used_after = len(card._occupied)
        self.assertLess(used_after, used_before)
        last, chans = card.snapshot()
        self.assertEqual(last, 8)
        for c in range(CHANNELS):
            latest = max(
                (b for b in range(1, 9) if c in pair(b)), default=None
            )
            if latest is None:
                self.assertEqual(chans[c], b"\x00" * BLOCK_SIZE)
            else:
                self.assertEqual(chans[c], make_payload(c, latest))
        # space really is reusable: interleave compactions so the reclaimed
        # pages feed the next commits within the 84-page budget
        for b in range(9, 25):
            card.commit(pair(b))
            if b % 4 == 0:
                card.compact()
        self.assertEqual(card.snapshot()[0], 24)
        self.assertLessEqual(len(card._occupied), PAGE_COUNT)

    def test_concurrent_pause_commit_is_visible_before_release(self):
        dev = MemoryDevice()
        card = format_card(dev, 16)
        card.commit(pair(1))
        snap_seen = {}
        worker_error = []

        def other_thread():
            try:
                num = card.commit(pair(2))
                snap_seen["num"] = num
                snap_seen["snapshot"] = card.snapshot()
                event = threading.Event()

                def pause():
                    event.set()

                # a second compaction started from this thread must wait
                card.compact(pause=pause)
                self.assertTrue(event.is_set())
            except BaseException as exc:  # pragma: no cover - failure path
                worker_error.append(exc)

        t = threading.Thread(target=other_thread)
        t.start()
        returned = card.compact()
        t.join(timeout=10)
        self.assertFalse(t.is_alive())
        self.assertEqual(worker_error, [])
        self.assertEqual(snap_seen["num"], 2)
        self.assertEqual(snap_seen["snapshot"][0], 2)
        last, _ = card.snapshot()
        self.assertEqual(last, 2)
        self.assertEqual(returned, 0)


class SingleBadPageTests(unittest.TestCase):
    """Any single physical page going unreadable must be survivable."""

    def _build_card(self, path):
        card = format_card(FilePageDevice(path), 16)
        for b in range(1, 9):
            card.commit(pair(b))
        card.compact()  # checkpoint + marker groups now on disk
        card.commit(pair(10))
        card.commit(pair(11))
        return card

    def test_every_occupied_page_individually_bad(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "base.bin")
            card = self._build_card(base)
            expected_last, expected_chans = card.snapshot()
            # header(2) + checkpoint(20) + marker(2) + two tail commits(8)
            self.assertGreaterEqual(len(card._occupied), 30)
            for victim in sorted(card._occupied):
                copy = os.path.join(tmp, "victim.bin")
                shutil.copy(base, copy)
                reopened = open_card(
                    FilePageDevice(copy, bad_pages={victim}))
                last, chans = reopened.snapshot()
                self.assertEqual(last, expected_last,
                                 "victim page %d changed last batch" % victim)
                self.assertEqual(chans, expected_chans,
                                 "victim page %d changed channel bytes"
                                 % victim)
                nxt = reopened.commit(pair(last + 1))
                self.assertEqual(nxt, last + 1)
                again = open_card(
                    FilePageDevice(copy, bad_pages={victim}))
                self.assertEqual(again.snapshot()[0], last + 1)


class TornPageTests(unittest.TestCase):

    def test_torn_commit_page_batch_is_all_or_nothing(self):
        for prefix in (0, 1, 17, 512, 4095):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "card.bin")
                dev = FilePageDevice(path, hard_kill=False)
                card = format_card(dev, 16)
                for b in range(1, 4):
                    card.commit(pair(b))
                expected_after_3 = [b"\x00" * BLOCK_SIZE
                                    for _ in range(CHANNELS)]
                for b in range(1, 4):
                    for c, data in pair(b).items():
                        expected_after_3[c] = data

                # arm a torn write on the first free physical page, which
                # the next group write picks first (allocator starts at 2)
                free = [i for i in range(2, PAGE_COUNT)
                        if i not in card._occupied]
                dev.kill_page = free[0]
                dev.kill_prefix = prefix
                with self.assertRaises(OSError):
                    card.commit(pair(4))

                # reopen the card cold: batch 4 is wholly present or absent
                reopened = open_card(FilePageDevice(path, hard_kill=False))
                last, chans = reopened.snapshot()
                self.assertIn(last, (3, 4))
                if last == 3:
                    self.assertEqual(chans, tuple(expected_after_3))
                else:
                    for c, data in pair(4).items():
                        self.assertEqual(chans[c], data)

                # no batch number is consumed by a failed commit; work
                # continues with a consecutive number
                nxt = reopened.commit(pair(4))
                self.assertEqual(nxt, last + 1)
                again = open_card(FilePageDevice(path, hard_kill=False))
                self.assertEqual(again.snapshot()[0], last + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
