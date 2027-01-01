"""Decode a stored checkpoint file for tests that look inside it, whichever compression it uses."""
from __future__ import annotations

import lzma
import zlib

_XZ_MAGIC = b"\xfd7zXZ\x00"


def decoded_bytes(stored: bytes) -> bytes | None:
    """The decompressed bytes, or None for a file that is stored as it is.

    Journal blob chunks (``blobs-*``) are xz and every other chunk is zlib. A damaged xz file raises, so
    a check for secrets cannot pass by skipping it.
    """
    if stored.startswith(_XZ_MAGIC):
        return lzma.decompress(stored)
    try:
        return zlib.decompress(stored)
    except zlib.error:
        return None
