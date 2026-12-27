"""Build the K32H3P bootstrap net by duplicating the original enemy pawn rows."""

import hashlib
import struct
import sys
from pathlib import Path

data = bytearray(Path(sys.argv[1]).read_bytes())
if not hashlib.sha256(data).hexdigest().startswith("36f9fbc7c134"):
    sys.exit("Expected the published nn-36f9fbc7c134.nnue bootstrap network")

# Header, variable description, stack table, then the feature transformer.
ft = 12 + struct.unpack_from("<I", data, 8)[0] + 12 + 2 * 192
delta = 0xAB005CEF ^ 0xAB5031E6
for offset in (4, ft):
    old = struct.unpack_from("<I", data, offset)[0]
    struct.pack_into("<I", data, offset, old ^ delta)

width = 1024
start = ft + 4 + 2 * width + (59808 + 4560) * width
plane = 64 * width
for king in range(32):
    for slot, block in ((6, 0), (7, 1), (8, 1)):
        src = start + ((32 * block + king) * 11 + 1) * plane
        dst = start + (king * 11 + slot) * plane
        data[dst : dst + plane] = data[src : src + plane]

name = f"nn-{hashlib.sha256(data).hexdigest()[:12]}.nnue"
Path(name).write_bytes(data)
print(name)
