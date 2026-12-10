"""Lossless 2-bit packing of observation screens (4 pixels per byte).

The observation screens hold only the 4 Game Boy shades 0, 85, 170 and 255. Packed, a screen of
64 x 80 x 20 takes 25.6 kB (zlib level 1: about 19.5 kB). Unpacking a whole batch is one table
lookup; zlib took about 0.24 ms per screen and 15% of the trainer process on ppo_multi_002.

A screen with another value falls back to zlib, so the packing never loses data. The first byte
tells the format (P: packed, Z: zlib). This module must not import torch: the game workers use it
(see `light_worker`).
"""

from __future__ import annotations

import zlib

import numpy as np

SHADES = np.array([0, 85, 170, 255], np.uint8)
# Byte value -> the 4 shades it holds (lowest 2 bits first).
_UNPACK = SHADES[(np.arange(256)[:, None] >> (2 * np.arange(4))[None, :]) & 3]
# Two packed bytes (little-endian uint16) -> their 8 shades as one uint64. A 1-D take of 8 pixels
# per lookup is about 8x faster than a 2-D gather of the byte table (128 screens: 8 ms).
_byte_pairs = np.arange(65536)
_UNPACK64 = (
    np.ascontiguousarray(
        np.concatenate([_UNPACK[_byte_pairs & 255], _UNPACK[_byte_pairs >> 8]], axis=1)
    )
    .view(np.uint64)
    .reshape(65536)
)
PACKED = b"P"
ZLIB = b"Z"


def pack_screen(screen: np.ndarray) -> bytes:
    """Packed bytes of one uint8 screen; zlib bytes if it holds other values than SHADES."""
    flat = screen.reshape(-1)
    codes = flat >> 6  # 0, 85, 170, 255 -> 0, 1, 2, 3
    if flat.size % 8 or not np.array_equal(SHADES[codes], flat):
        return ZLIB + zlib.compress(screen.tobytes(), 1)
    quads = codes.reshape(-1, 4)
    packed = quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
    return PACKED + packed.astype(np.uint8).tobytes()


def unpack_screens(items: list[bytes], shape: tuple[int, ...]) -> np.ndarray:
    """Screens (n, *shape) of a list of pack_screen results."""
    out = np.empty((len(items), *shape), np.uint8)
    packed = [i for i, item in enumerate(items) if item[:1] == PACKED]
    if packed:
        # pack_screen packs only screens of 8k pixels: the packed size is a whole number of uint16.
        data = np.frombuffer(b"".join(items[i][1:] for i in packed), np.dtype("<u2"))
        if len(packed) == len(items):  # usual case: unpack straight into the result
            np.take(_UNPACK64, data, out=out.reshape(-1).view(np.uint64))
        else:
            out[packed] = np.take(_UNPACK64, data).view(np.uint8).reshape(len(packed), *shape)
    for i, item in enumerate(items):
        if item[:1] == ZLIB:
            out[i] = np.frombuffer(zlib.decompress(item[1:]), np.uint8).reshape(shape)
    return out
