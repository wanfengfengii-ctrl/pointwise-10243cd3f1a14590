"""diecard: crash-safe sample-card library.

Public API:
    diecard.format(d, blocks) -> Card
    diecard.open(d)           -> Card
    diecard.Card              -> library instance (commit / snapshot / compact)

The card is 84 device pages of 4096 bytes holding 16 channels of 4000 bytes
each.  Every logical write is stored in a parity group (k member pages plus
one XOR parity page on distinct physical pages) so the loss of any single
physical page -- a read that raises OSError or a page write torn by a hard
stop -- is survivable.
"""

from .core import (
    Card,
    PAGE_COUNT,
    PAGE_SIZE,
    BLOCK_SIZE,
    CHANNELS,
    format,
    open,
)

__all__ = [
    "Card",
    "PAGE_COUNT",
    "PAGE_SIZE",
    "BLOCK_SIZE",
    "CHANNELS",
    "format",
    "open",
]
