# diecard

Crash-safe Python library for a stamping-bench sample card: 84 device pages
of 4096 bytes holding 16 channels of 4000-byte little-endian i16 blocks.

## Public API

```python
import diecard

card = diecard.format(device, 16)   # format an all-zero card, return a Card
card = diecard.open(device)         # reopen a formatted card, return a Card

n   = card.commit({0: block0, 1: block1})   # exactly two 4000-byte channels
last, channels = card.snapshot()            # (batch no, 16 raw byte blocks)
confirmed = card.compact(pause=None)        # reclaim superseded pages
```

* `format(d, blocks)` formats an **all-zero** card and returns a library
  instance.  This geometry always requires `blocks == 16`; any other value
  or a non-blank card raises `ValueError` and leaves the card untouched.
* `open(d)` reopens a formatted card and returns a library instance.
* `commit(batch)` takes exactly two `{channel: bytes}` entries with channel
  numbers 0–15 and 4000-byte values, and returns the consecutive batch
  number starting at 1.  A batch becomes visible atomically (all-or-nothing).
  Illegal input raises `ValueError` before any device write.
* `snapshot()` returns `(last_batch_number, tuple_of_16_raw_blocks)`.  The
  initial number is 0 with sixteen zero blocks; an already returned snapshot
  never changes.
* `compact(pause=None)` rewrites the live channel state into a checkpoint and
  reclaims superseded pages.  It returns the batch number that was confirmed
  durable when this instance was opened.  `pause`, if given, is called without
  the internal lock held, after the checkpoint pages are durable and before
  the compaction marker is written; another thread may commit during it.

The device is any object with `read(i)` / `write(i, page)` operating on full
4096-byte pages, page numbers starting at 0.  Only the 84 supplied pages are
ever used; pages 0–1 hold the permanent card header.

## Why torn writes and a dead page are survivable

Every logical write is a **parity group**: k member pages plus one XOR
parity page on distinct physical pages.  Loss of any single physical page —
a read that raises `OSError`, or a page write torn by a hard stop and caught
by the page CRC32 — is reconstructed from the surviving members. A commit is
a 3-member group (two data pages + one commit record) whose record is written
last, so an interrupted commit is recovered as either wholly present or
wholly absent; no batch number is consumed by a failed commit. Compaction
writes a 16-channel checkpoint (four 4-member groups) followed by a marker
group naming the checkpoint base batch and the reclamation watermark.

Monotonic, never-reused group indices keep generations distinct even when a
commit lands during a compaction pause; only physical page slots are reused
after the marker advances the watermark.

## Layout / limits

| Item | Value |
| --- | --- |
| Device pages | 84 × 4096 bytes |
| Channels | 16 × 4000 bytes (little-endian i16, 2000 samples each) |
| Commit cost | 4 physical pages (2 data + commit record + parity) |
| Checkpoint cost | 22 physical pages (16 data + 4 parity + marker + parity) |
| Steady-state occupancy under the 16-round workload | ~27 pages |

## Tests and demo

```bash
python3 -B -m unittest discover -s tests     # exits non-zero on failure
python3 -B -m diecard.demo                   # real threads + subprocess SIGKILL
```

`tests/test_core.py` covers validation, atomic snapshots, the no-fault
16-round workload (a commit before each compaction and another during its
write pause), page-budget limits and in-process torn writes.
`tests/test_hardstop.py` runs `diecard.worker` as a real child process that
is SIGKILLed in the middle of a page write (with several persisted-prefix
lengths), then reopens the same file with an additional unreadable page and
verifies every durability rule from the task statement.

The demo commits blocks carrying the i16 extremes `-32768` and `32767`,
reads them back, and prints the peak-to-peak value `32767 - (-32768) = 65535`,
before exercising the hard-stop/cold-restart scenario.
