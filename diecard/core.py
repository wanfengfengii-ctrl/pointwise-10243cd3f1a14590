"""Core implementation of the diecard library."""

from __future__ import annotations

import struct
import threading
import zlib
from collections import namedtuple

PAGE_COUNT = 84
PAGE_SIZE = 4096
BLOCK_SIZE = 4000
CHANNELS = 16
HDR_SIZE = 32
PAYLOAD_CAP = PAGE_SIZE - HDR_SIZE

MAGIC = 0x44494543          # "DIEC"
VERSION = 1

T_HEADER = 1
T_DATA = 2
T_COMMIT = 3
T_MARKER = 4
T_PARITY = 5

# Fixed 32-byte little-endian header (explicit fields, no padding):
#   0  magic I   4  ver H   6  ptype H   8  flags H  10 gidx H
#  12  seq Q    20 batch i  24 chan i    28 crc I
# The payload length is fixed per page type (see PAYLOAD_LENGTHS), so no
# length word is needed; the CRC covers the whole page with itself zeroed.
_HDR = "<IHHHHQiiI"
_CRC_OFF = 28
HDR_SIZE = 32
assert struct.calcsize(_HDR) == HDR_SIZE

PAYLOAD_LENGTHS = {
    T_HEADER: 6,
    T_DATA: BLOCK_SIZE,
    T_COMMIT: 4 + 4 * CHANNELS,
    T_MARKER: 20,
    T_PARITY: PAYLOAD_CAP,
}

Header = namedtuple("Header", "ptype flags gidx seq batch chan crc")


# --------------------------------------------------------------------------
# page encoding / decoding
# --------------------------------------------------------------------------

def _encode(ptype, gidx, seq, batch, chan, payload, flags=0):
    """Encode one full 4096-byte page."""
    if isinstance(payload, bytearray):
        payload = bytes(payload)
    if len(payload) < PAYLOAD_CAP:
        payload = payload + b"\x00" * (PAYLOAD_CAP - len(payload))
    page = bytearray(PAGE_SIZE)
    struct.pack_into(
        _HDR, page, 0,
        MAGIC, VERSION, ptype, flags, gidx, seq, batch, chan, 0,
    )
    page[HDR_SIZE:] = payload
    crc = zlib.crc32(bytes(page)) & 0xFFFFFFFF
    struct.pack_into("<I", page, _CRC_OFF, crc)
    return bytes(page)


def _decode(page):
    """Return (Header, payload bytes) or None when the page is unusable."""
    if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
        return None
    try:
        (magic, ver, ptype, flags, gidx, seq, batch, chan,
         crc) = struct.unpack_from(_HDR, page, 0)
    except struct.error:
        return None
    if magic != MAGIC or ver != VERSION:
        return None
    if ptype not in PAYLOAD_LENGTHS:
        return None
    zeroed = bytearray(page)
    struct.pack_into("<I", zeroed, _CRC_OFF, 0)
    if (zlib.crc32(bytes(zeroed)) & 0xFFFFFFFF) != crc:
        return None
    length = PAYLOAD_LENGTHS[ptype]
    return Header(ptype, flags, gidx, seq, batch, chan, crc), \
        bytes(page[HDR_SIZE:HDR_SIZE + length])

def _xor_bytes(a, b):
    return bytes(x ^ y for x, y in zip(a, b))


def _header_payload():
    return b"DIE" + bytes([VERSION]) + struct.pack("<H", CHANNELS)


def _commit_payload(batch, chans):
    out = struct.pack("<i", batch)
    row = [-1] * CHANNELS
    for c in chans:
        row[c] = c
    out += struct.pack("<%di" % CHANNELS, *row)
    return out


def _marker_payload(seq, batch):
    return struct.pack("<qiq", seq, batch, 0)


# --------------------------------------------------------------------------
# recovery
# --------------------------------------------------------------------------

class _Group(namedtuple("_Group", "gidx ptype k members parity_phys phys")):
    """A reconstructed parity group.

    members is a list of (slot_gidx, header, payload) ordered by slot;
    phys lists every surviving physical page of the group.
    """


def _recover(dev):
    """Scan the device and rebuild all durable state.

    Returns a dict with keys: formatted, bad, occupied, page_seq,
    next_seq, watermark, channels, last_batch, confirmed.
    """
    records = {}
    bad = set()
    for i in range(PAGE_COUNT):
        try:
            page = dev.read(i)
        except OSError:
            bad.add(i)
            continue
        dec = _decode(page)
        if dec is not None:
            records[i] = dec

    # Members are grouped by their base gidx.  gidx values are allocated
    # monotonically and never reused, so two generations can never share a
    # bucket.  Parity pages store their group's base gidx in hdr.flags.
    member_by_gidx = {}
    parity = {}
    for phys, (hdr, payload) in records.items():
        if hdr.ptype == T_PARITY:
            parity.setdefault(hdr.flags, []).append((phys, hdr, payload))
        else:
            member_by_gidx[hdr.gidx] = (phys, hdr, payload)

    groups = {}
    formatted = False
    claimed = set()

    # card header: gidx 0 (two mirrored copies, no parity required)
    header_slots = [member_by_gidx[g] for g in (0,) if g in member_by_gidx]
    if header_slots and header_slots[0][1].ptype == T_HEADER:
        copies = [v for g, v in member_by_gidx.items()
                  if g in (0, 1) and v[1].ptype == T_HEADER
                  and v[1].seq == 0]
        if copies:
            formatted = True
            phys = [v[0] for v in copies]
            par_list = parity.pop(0, None)
            if par_list:
                phys += [p[0] for p in par_list]
            groups[0] = _Group(0, T_HEADER, len(copies),
                               [(v[1].gidx, v[1], v[2]) for v in copies],
                               None, phys)
            claimed.update(v[1].gidx for v in copies)

    # Discover groups from the parity pages, which anchor each group's base
    # gidx in hdr.flags.  Member pages of a group occupy gidx
    # base..base+k-1; the parity page itself lives at base+k (its gidx is
    # not a member slot).  Groups whose parity page is lost are handled in
    # a second pass over the remaining members.
    groups = {}
    formatted = False
    claimed = set()

    # card header: gidx 0 (mirrored copies, parity optional)
    header_copies = [v for g, v in member_by_gidx.items()
                     if g in (0, 1) and v[1].ptype == T_HEADER
                     and v[1].seq == 0]
    if header_copies:
        formatted = True
        phys = [v[0] for v in header_copies]
        par_list = parity.pop(0, None)
        if par_list:
            phys += [p[0] for p in par_list]
        groups[0] = _Group(0, T_HEADER, len(header_copies),
                           [(v[1].gidx, v[1], v[2]) for v in header_copies],
                           None, phys)
        claimed.update(v[1].gidx for v in header_copies)

    def _build_group(base, k, group_type, par):
        expected = list(range(base, base + k))
        slots = [member_by_gidx[g] for g in expected if g in member_by_gidx]
        present = {v[1].gidx: v for v in slots}
        valid_types = {T_DATA, T_COMMIT} if group_type == T_COMMIT \
            else {group_type}
        if any(v[1].ptype not in valid_types for v in slots):
            return None
        if group_type == T_COMMIT and \
                len([v for v in slots if v[1].ptype == T_DATA]) > 2:
            return None
        seqs = {v[1].seq for v in slots}
        if not seqs:
            # every member lost; only a marker group with a surviving parity
            # page reaches here, and the parity carries the group seq
            if not (group_type == T_MARKER and par and k == 1):
                return None
            seq = par[1].seq
        else:
            if len(seqs) != 1:
                return None
            seq = seqs.pop()
        missing_slots = [g for g in expected if g not in present]
        failures = len(missing_slots) + (0 if par else 1)
        if failures >= 2:
            return None

        rebuilt = []
        for sg in expected:
            if sg in present:
                _, h, pl = present[sg]
                rebuilt.append((sg, h, pl))
                continue
            if not par:
                return None
            x = par[2]
            for other_g in expected:
                if other_g == sg:
                    continue
                _, _oh, opl = present[other_g]
                padded = opl + b"\x00" * (PAYLOAD_CAP - len(opl))
                x = _xor_bytes(x, padded)
            h, pl = _rebuild_member(group_type, sg, base, seq,
                                    present, x)
            if h is None:
                return None
            rebuilt.append((sg, h, pl))

        phys = [s[0] for s in slots]
        if par:
            phys.append(par[0])
        return _Group(base, group_type, k, rebuilt,
                      par[0] if par else None, phys)

    # pass 1: parity-anchored groups, in ascending base-gidx order
    for base in sorted(parity):
        if base in claimed or base == 0:
            continue
        par = parity[base][0]
        par_hdr = par[1]
        # k is encoded structurally: parity gidx == base + k
        k_from_parity = par_hdr.gidx - base
        if k_from_parity not in (1, 3, 4):
            continue
        # Only look at slots belonging to THIS group (base..base+k-1);
        # scanning a fixed 4-wide window would bleed into the next group.
        survivors = [member_by_gidx[g] for g in range(base, base + k_from_parity)
                     if g in member_by_gidx]
        survivor_types = {v[1].ptype for v in survivors}
        if k_from_parity == 1 or T_MARKER in survivor_types:
            k, group_type = 1, T_MARKER
        elif T_COMMIT in survivor_types:
            k, group_type = 3, T_COMMIT
        elif k_from_parity == 3:
            # commit group whose record page is the dead one
            k, group_type = 3, T_COMMIT
        else:
            k, group_type = 4, T_DATA
        grp = _build_group(base, k, group_type, par)
        if grp is not None:
            groups[base] = grp
            claimed.update(range(base, base + k))

    # pass 2: groups whose parity page is itself missing (one fault used on
    # the parity page).  Anchor on the surviving members.
    for gidx in sorted(g for g in member_by_gidx if g not in claimed):
        first = member_by_gidx[gidx]
        ptype0 = first[1].ptype
        if ptype0 in (T_HEADER, T_COMMIT, T_PARITY):
            continue
        if ptype0 == T_MARKER:
            k, group_type = 1, T_MARKER
        else:
            third = member_by_gidx.get(gidx + 2)
            if third is not None and third[1].ptype == T_COMMIT:
                k, group_type = 3, T_COMMIT
            else:
                k, group_type = 4, T_DATA
        grp = _build_group(gidx, k, group_type, None)
        if grp is not None:
            groups[gidx] = grp
            claimed.update(range(gidx, gidx + k))

    # choose the newest marker ------------------------------------------------
    marker = None
    for g in groups.values():
        if g.ptype == T_MARKER:
            if marker is None or g.members[0][1].seq > \
                    marker.members[0][1].seq:
                marker = g

    channels = [b"\x00" * BLOCK_SIZE for _ in range(CHANNELS)]
    occupied = set()
    page_seq = {}
    watermark = 0
    last_batch = 0

    # header pages always occupy their slots
    hg = groups.get(0)
    if hg is not None and hg.ptype == T_HEADER:
        occupied.update(hg.phys)
        for p in hg.phys:
            page_seq[p] = 0

    if marker is not None:
        mh = marker.members[0][1]
        mpl = marker.members[0][2]
        m_seq, m_batch = struct.unpack_from("<qi", mpl, 0)
        if m_seq != mh.seq:
            raise ValueError("diecard: corrupt compaction marker")
        watermark = mh.seq - 1
        last_batch = m_batch
        occupied.update(marker.phys)
        for p in marker.phys:
            page_seq[p] = mh.seq

        # checkpoint groups: the four 4-page DATA groups immediately
        # preceding the marker in monotonic gidx order.
        data_groups = sorted(
            (g for g in groups.values()
             if g.ptype == T_DATA and g.k == 4 and g.gidx < marker.gidx),
            key=lambda g: g.gidx,
        )
        cp_groups = data_groups[-4:]
        if len(cp_groups) != 4:
            raise ValueError("diecard: missing checkpoint after compaction")
        for gi, g in enumerate(cp_groups):
            for slot, h, pl in g.members:
                if h.chan != gi * 4 + (slot - g.gidx) or \
                        len(pl) != BLOCK_SIZE:
                    raise ValueError("diecard: corrupt checkpoint channel")
                channels[h.chan] = pl
            occupied.update(g.phys)
            for p in g.phys:
                page_seq[p] = g.members[0][1].seq

        # Tail commit groups: batches newer than the checkpoint's base
        # batch.  A commit made during the compaction pause lands before
        # the marker in gidx order, so batch number -- not position -- is
        # the reliable discriminator.
        commit_groups = sorted(
            (g for g in groups.values()
             if g.ptype == T_COMMIT
             and g.members[0][1].batch > m_batch),
            key=lambda g: g.gidx,
        )
    else:
        commit_groups = sorted(
            (g for g in groups.values() if g.ptype == T_COMMIT),
            key=lambda g: g.gidx,
        )

    for g in commit_groups:
        commit_slot = next(
            (m for m in g.members if m[1].ptype == T_COMMIT), None
        )
        data_slots = [m for m in g.members if m[1].ptype == T_DATA]
        if commit_slot is None or len(data_slots) != 2 or g.k != 3:
            continue
        _, ch, cpl = commit_slot
        batch = struct.unpack_from("<i", cpl, 0)[0]
        if batch != last_batch + 1:
            break
        chans = struct.unpack_from("<%di" % CHANNELS, cpl, 4)
        ok = True
        seen = set()
        for _, dh, dpl in data_slots:
            if dh.batch != batch or dh.chan not in range(CHANNELS) \
                    or chans[dh.chan] != dh.chan or dh.chan in seen \
                    or len(dpl) != BLOCK_SIZE:
                ok = False
                break
            seen.add(dh.chan)
        if not ok or len(seen) != 2:
            break
        for _, dh, dpl in data_slots:
            channels[dh.chan] = dpl
        occupied.update(g.phys)
        for p in g.phys:
            page_seq[p] = ch.seq
        last_batch = batch

    max_seq = 0
    max_gidx = 0
    for hdr, _pl in records.values():
        if hdr.seq > max_seq:
            max_seq = hdr.seq
        # gidx must advance past every page including parity pages; a dead
        # member page must not cause its gidx to be reused on the next write
        if hdr.gidx > max_gidx:
            max_gidx = hdr.gidx

    return {
        "formatted": formatted,
        "bad": bad,
        "occupied": occupied,
        "page_seq": page_seq,
        "next_seq": max_seq + 1,
        "next_gidx": max_gidx + 1,
        "watermark": watermark,
        "channels": channels,
        "last_batch": last_batch,
        "confirmed": last_batch,
    }


def _rebuild_member(group_type, slot, base, seq, present, payload):
    """Build (header, payload) for a missing group member.

    ``slot`` is the missing member's gidx.  For a commit group (k=3) the
    last slot (base+2) is the commit record and slots base/base+1 are data
    pages; checkpoint groups (k=4) contain only data pages.  A group
    tolerates at most one missing member, so every other member --
    including the commit record when a data page is missing -- survives.
    """
    position = slot - base

    if group_type == T_COMMIT and position == 2:
        # missing commit record: the two data pages identify batch/channels
        sample = next(iter(present.values()))[1]
        batch = sample.batch
        chans = sorted(h.chan for _, h, _ in present.values()
                       if h.ptype == T_DATA)
        return Header(T_COMMIT, 0, slot, seq, batch, -1, 0), \
            _commit_payload(batch, chans)

    if group_type == T_MARKER:
        m_seq, batch = struct.unpack_from("<qi", payload, 0)
        return Header(T_MARKER, 0, slot, m_seq, batch, -1, 0), \
            payload[:20]

    # missing data page --------------------------------------------------
    if group_type == T_COMMIT:
        # commit record survives (single-fault rule); it names both channels
        commit = next(pl for _, h, pl in present.values()
                      if h.ptype == T_COMMIT)
        row = struct.unpack_from("<%di" % CHANNELS, commit, 4)
        pair_chans = [c for c in range(CHANNELS) if row[c] == c]
        present_chans = {h.chan for _, h, _ in present.values()
                         if h.ptype == T_DATA}
        chan = next(c for c in pair_chans if c not in present_chans)
        sample = next(iter(present.values()))[1]
        batch = sample.batch
    else:
        # checkpoint group: four consecutive channels.  Recover the group's
        # base channel from any survivor (its chan minus its in-group slot),
        # then the missing page's channel is base + its slot position.
        any_hdr = next(h for _, h, _ in present.values()
                       if h.ptype == T_DATA)
        base_chan = any_hdr.chan - (any_hdr.gidx - base)
        chan = base_chan + (slot - base)
        batch = any_hdr.batch
    return Header(T_DATA, 0, slot, seq, batch, chan, 0), \
        payload[:BLOCK_SIZE]


# --------------------------------------------------------------------------
# card handle
# --------------------------------------------------------------------------

class Card:
    """An opened diecard library instance."""

    def __init__(self, dev, state):
        self._dev = dev
        self._lock = threading.RLock()
        self._formatted = state["formatted"]
        self._bad = set(state["bad"])
        self._occupied = set(state["occupied"])
        self._page_seq = dict(state["page_seq"])
        self._next_seq = state["next_seq"]
        self._next_gidx = state["next_gidx"]
        self._watermark = state["watermark"]
        self._channels = list(state["channels"])
        self._last_batch = state["last_batch"]
        self._confirmed_at_open = state["confirmed"]

    # -- allocation / io ----------------------------------------------------

    def _alloc(self, n):
        free = [
            i for i in range(2, PAGE_COUNT)
            if i not in self._bad and i not in self._occupied
        ]
        if len(free) < n:
            raise OSError("diecard: no free device pages")
        chosen = free[:n]
        self._occupied.update(chosen)
        return chosen

    def _safe_write(self, phys, page):
        """Write one page, relocating it if the physical page is dead.

        A plain OSError means the physical page itself is unusable, so the
        write is retried on a freshly allocated page.  A torn-write OSError
        (a device-specific subclass) represents a power loss mid write and
        is propagated without retry.
        """
        try:
            self._dev.write(phys, page)
            return phys
        except OSError as exc:
            if type(exc) is not OSError:
                # an OSError subclass (torn-write emulation) is fatal:
                # model a power loss rather than a relocatable bad page
                raise
            with self._lock:
                self._bad.add(phys)
                self._occupied.discard(phys)
                self._page_seq.pop(phys, None)
                (new_phys,) = self._alloc(1)
            self._dev.write(new_phys, page)
            return new_phys

    def _write_group(self, member_specs):
        """member_specs: list of (ptype, batch, chan, payload).

        Writes k member pages plus one parity page on distinct physical
        pages.  Two independent counters are used:

        * ``gidx`` -- monotonically increasing slot identity, never reused
          while the card lives, so concurrent/overlapping generations can
          never collide;
        * ``seq``  -- group base sequence used for physical-page reclamation
          via the compaction watermark.

        Returns (base_gidx, phys_pages).
        """
        k = len(member_specs)
        with self._lock:
            base_gidx = self._next_gidx
            base_seq = self._next_seq
            self._next_gidx += k + 1
            self._next_seq += k + 1
            phys = self._alloc(k + 1)
            for p in phys:
                self._page_seq[p] = base_seq
        pages = []
        for pos, (ptype, batch, chan, payload) in enumerate(member_specs):
            pages.append(_encode(ptype, base_gidx + pos, base_seq,
                                 batch, chan, payload))
        parity_payload = b"\x00" * PAYLOAD_CAP
        for pg in pages:
            parity_payload = _xor_bytes(parity_payload, pg[HDR_SIZE:])
        parity_page = _encode(T_PARITY, base_gidx + k, base_seq, 0, -1,
                              parity_payload, flags=base_gidx)
        actual = []
        for pg, p in zip(pages, phys[:-1]):
            actual.append(self._safe_write(p, pg))
        actual.append(self._safe_write(phys[-1], parity_page))
        return base_gidx, actual

    # -- public API ---------------------------------------------------------

    def commit(self, batch):
        """Atomically commit two channel blocks.

        ``batch`` is a mapping ``{channel: 4000 raw bytes}`` with exactly
        two distinct channels 0..15.  Returns the new consecutive batch
        number, starting at 1.
        """
        if not isinstance(batch, dict) or len(batch) != 2:
            raise ValueError("diecard: batch must contain exactly 2 channels")
        norm = {}
        for chan, data in batch.items():
            if not isinstance(chan, int) or isinstance(chan, bool) \
                    or not 0 <= chan < CHANNELS:
                raise ValueError("diecard: illegal channel number")
            if not isinstance(data, (bytes, bytearray)) \
                    or len(data) != BLOCK_SIZE:
                raise ValueError("diecard: channel data must be %d raw bytes"
                                 % BLOCK_SIZE)
            norm[chan] = bytes(data)

        with self._lock:
            new_batch = self._last_batch + 1
            specs = []
            for chan in sorted(norm):
                specs.append((T_DATA, new_batch, chan, norm[chan]))
            specs.append((T_COMMIT, new_batch, -1,
                          _commit_payload(new_batch, sorted(norm))))
            _gidx, _phys = self._write_group(specs)
            for chan in sorted(norm):
                self._channels[chan] = norm[chan]
            self._last_batch = new_batch
            return new_batch

    def snapshot(self):
        """Return (last batch number, tuple of 16 raw channel bytes).

        Batch 0 with sixteen zero blocks is reported on a fresh card.
        Already returned snapshots never change.
        """
        with self._lock:
            return self._last_batch, tuple(
                bytes(c) for c in self._channels
            )

    def compact(self, pause=None):
        """Reclaim space occupied by superseded batches.

        Returns the batch number that was confirmed durable when this
        instance was opened (0 for a card formatted in this process).
        ``pause`` is invoked without the internal lock held, after all
        checkpoint pages are durable and before the compaction marker is
        written, allowing another thread to commit concurrently.
        """
        with self._lock:
            if not self._formatted:
                raise ValueError("diecard: card is not formatted")
            result = self._confirmed_at_open
            base_batch = self._last_batch
            channels = [bytes(c) for c in self._channels]
            # reserve monotonic gidx for 4 checkpoint groups + marker group
            cp_base_gidx = self._next_gidx
            cp_base_seq = self._next_seq
            self._next_gidx += 4 * 5 + 2
            self._next_seq += 4 * 5 + 2
            # 20 checkpoint pages + marker + marker parity
            reserved = self._alloc(4 * 5 + 2)
            for p in reserved:
                self._page_seq[p] = cp_base_seq

        cp_phys = iter(reserved[:20])
        for gi in range(4):
            g_gidx = cp_base_gidx + gi * 5
            member_pages = []
            for pos in range(4):
                chan = gi * 4 + pos
                member_pages.append(_encode(
                    T_DATA, g_gidx + pos, cp_base_seq,
                    base_batch, chan, channels[chan],
                ))
            parity_payload = b"\x00" * PAYLOAD_CAP
            for pg in member_pages:
                parity_payload = _xor_bytes(parity_payload, pg[HDR_SIZE:])
            parity_page = _encode(T_PARITY, g_gidx + 4, cp_base_seq,
                                  0, -1, parity_payload, flags=g_gidx)
            for pg in member_pages:
                self._safe_write(next(cp_phys), pg)
            self._safe_write(next(cp_phys), parity_page)

        if pause is not None:
            # The lock is released here; a concurrent commit advances both
            # counters, which is why gidx/seq for the marker are re-read
            # below rather than computed from the checkpoint reservation.
            pause()

        with self._lock:
            marker_gidx = self._next_gidx
            marker_seq = self._next_seq
            self._next_gidx += 2
            self._next_seq += 2
            watermark = marker_seq - 1
        marker_page = _encode(
            T_MARKER, marker_gidx, marker_seq, base_batch, -1,
            _marker_payload(marker_seq, base_batch),
        )
        parity_page = _encode(
            T_PARITY, marker_gidx + 1, marker_seq, 0, -1,
            marker_page[HDR_SIZE:], flags=marker_gidx,
        )
        self._safe_write(reserved[20], marker_page)
        self._safe_write(reserved[21], parity_page)

        # Reclaim by rescanning the device and reconciling the in-memory
        # occupancy with the physical pages that belong to a reachable group
        # after the new marker.  This is independent of in-memory seq
        # bookkeeping (absent for pages discovered on reopen) and naturally
        # preserves every pause-time commit, whose groups stay reachable.
        fresh = _recover(self._dev)
        live_phys = fresh["occupied"]
        with self._lock:
            self._watermark = watermark
            self._bad |= fresh["bad"]
            # adopt any live page the in-memory map did not know about
            self._occupied |= live_phys
            self._page_seq.update(fresh["page_seq"])
            for p in list(self._occupied):
                if p < 2 or p in self._bad:
                    continue
                if p not in live_phys:
                    self._occupied.discard(p)
                    self._page_seq.pop(p, None)
        return result


# --------------------------------------------------------------------------
# module-level entry points
# --------------------------------------------------------------------------

def _check_device(d):
    if not all(callable(getattr(d, name, None))
               for name in ("read", "write")):
        raise ValueError("diecard: device needs read(i)/write(i, page)")


def format(d, blocks):
    """Format an all-zero card and return a fresh :class:`Card` instance."""
    _check_device(d)
    if not isinstance(blocks, int) or isinstance(blocks, bool) \
            or blocks != CHANNELS:
        raise ValueError("diecard: this card geometry requires blocks=%d"
                         % CHANNELS)
    for i in range(PAGE_COUNT):
        try:
            page = d.read(i)
        except OSError:
            raise
        if not isinstance(page, (bytes, bytearray)) \
                or len(page) != PAGE_SIZE or any(page):
            raise ValueError("diecard: refusing to format a non-blank card")

    payload = _header_payload()
    p0 = _encode(T_HEADER, 0, 0, 0, -1, payload)
    d.write(0, p0)
    d.write(1, _encode(T_HEADER, 0, 0, 0, -1, payload))
    return open(d)


def open(d):
    """Reopen a formatted card and return a :class:`Card` instance."""
    _check_device(d)
    state = _recover(d)
    if not state["formatted"]:
        raise ValueError("diecard: card is not formatted")
    return Card(d, state)
