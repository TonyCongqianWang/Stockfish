"""Extend the published K32H3 network with zero-initialized piece counts."""

import hashlib
import struct
import sys
from pathlib import Path

data = bytearray(Path(sys.argv[1]).read_bytes())
if not hashlib.sha256(data).hexdigest().startswith("36f9fbc7c134"):
    sys.exit("Expected the published nn-36f9fbc7c134.nnue bootstrap network")

# Header, variable description, stack table, then the feature transformer.
ft = 12 + struct.unpack_from("<I", data, 8)[0] + 12 + 2 * 192


def ft_hash(parts):
    h = 0
    for value in parts:
        h = (((h << 1) | (h >> 31)) & 0xFFFFFFFF) ^ value
    return h ^ 2048


base = [0x2C41EAEA, 0x5C80FA69]
delta = ft_hash(base + [0xAB005CEF]) ^ ft_hash(base + [0xC032000A, 0xAB005CEF])
for offset in (4, ft):
    old = struct.unpack_from("<I", data, offset)[0]
    struct.pack_into("<I", data, offset, old ^ delta)

width = 1024
start = ft + 4 + 2 * width + (59808 + 4560) * width
data[start:start] = bytes(30 * width)

name = f"nn-{hashlib.sha256(data).hexdigest()[:12]}.nnue"
Path(name).write_bytes(data)
print(name)
