#!/usr/bin/env python3
"""Project a K32H3 net onto the K14H9 input layout.

Gives an untrained net for speed tests and as a starting point for training. King squares which
now share a bucket are averaged, and all new material states start from the block they had before.

Usage: convert_net_k14h9.py nn-f12a5c2e781c.nnue src
"""

import hashlib
import os
import struct
import sys

import numpy as np

L1 = 1024
OLD_SHAPE = (3, 32, 11, 64, L1)  # [no heavy, heavy, enemy queen][king][plane][square]
OTHER_ROWS = 59808 + 4560  # threats and pawn pairs
OLD_FT_HASHES = (0x2C41EAEA, 0x5C80FA69, 0xAB005CEF)
NEW_FT_HASHES = (0x2C41EAEA, 0x5C80FA69, 0x3D92C5B7)

# How often each king square occurs per block, in 1/10000, from evaluated search positions
# fmt: off
KING_FREQUENCY = np.array([
    [  46,   82,   94,  100,   90,  151,  207,  202,
      141,  222,  291,  292,  180,  324,  414,  451,
      235,  412,  447,  565,  283,  422,  613,  696,
      290,  407,  484,  658,  168,  332,  353,  347],
    [  26,   36,   35,   31,   52,   71,   67,   67,
       70,   96,  112,  125,   90,  143,  178,  202,
      133,  255,  292,  295,  271,  450,  502,  515,
      460,  677,  809,  783,  329, 1244,  709,  876],
    [   8,   15,   16,   16,   17,   26,   32,   25,
       22,   31,   29,   25,   21,   26,   26,   26,
       28,   42,   40,   36,  101,  100,   75,   67,
      478,  527,  399,  337,  538, 2796,  847, 3229],
], dtype=np.float32)
# fmt: on


def ft_hash(hashes):
    h = 0
    for x in hashes:
        h = (((h << 1) | (h >> 31)) & 0xFFFFFFFF) ^ x
    return h ^ (2 * L1)


def main(src, out_dir):
    with open(src, "rb") as f:
        data = f.read()

    # version, hash, description, layer stack table
    ft = 12 + struct.unpack_from("<I", data, 8)[0] + 12 + 2 * 192
    old_hash, new_hash = ft_hash(OLD_FT_HASHES), ft_hash(NEW_FT_HASHES)
    if struct.unpack_from("<I", data, ft)[0] != old_hash:
        sys.exit("Unexpected feature transformer hash, not a K32H3 net")

    psq = ft + 4 + 2 * L1 + OTHER_ROWS * L1
    count = int(np.prod(OLD_SHAPE))
    old = np.frombuffer(data, np.int8, count, psq).reshape(OLD_SHAPE)

    # Old king index -> oriented square, with the king on files e to h
    ksq = np.array([(7 - k // 4) * 8 + 7 - k % 4 for k in range(32)])
    rank, file = ksq // 8, ksq % 8 - 4
    buckets = np.array(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 10], [11] * 4]
        + [[12] * 4] * 2
        + [[13] * 4] * 2
    )[rank, file]

    def average(plane, blocks, bucket):
        kings = np.flatnonzero(buckets == bucket)
        w = KING_FREQUENCY[np.ix_(blocks, kings)][..., None, None]
        rows = old[np.ix_(blocks, kings, [plane])][:, :, 0].astype(np.float32)
        return np.rint((w * rows).sum((0, 1)) / w.sum()).astype(np.int8)

    def block(us, them):
        return 2 if them == 2 else int(us > 0 or them > 0)

    # Heavy state (own, enemy) of each stored material state, see K14H9
    minor = [(2, 0), (2, 1), (2, 2), (0, 2), (1, 2)]
    minor += [(0, 0)] * 4 + [(1, 1)] * 4 + [(1, 0)] * 2 + [(0, 1)] * 2
    rook = [(2, 0), (2, 1), (2, 2), (1, 2)] + [(1, 1)] * 4 + [(1, 0)] * 2

    rows = []
    for k in range(14):
        for plane in (2, 3, 4, 5):
            rows += [average(plane, [block(*s)], k) for s in minor]
        rows += [average(6, [block(*s)], k) for s in rook]
        rows += [average(7, [block(*s[::-1])], k) for s in rook]
        rows += [average(8, [block(2, them)], k) for them in range(3)]
        rows += [average(9, [2], k) for _ in range(3)]
        for plane in (0, 1):
            no_heavy, heavy = average(plane, [0], k), average(plane, [1, 2], k)
            rows += [no_heavy] + [heavy] * 3
    piece_weights = np.concatenate(rows).reshape(14, 6528, L1)

    # Both kings shared a plane, and the own king was active in it too
    king_pair = np.zeros((32, 9, 64, L1), np.int8)
    for i in range(32):
        pair = old[:, i, 10].astype(np.int16)
        pair = np.clip(pair + pair[:, ksq[i]][:, None], -127, 127).astype(np.int8)
        pair[:, ksq[i]] = 0
        for h in range(9):
            king_pair[rank[i] * 4 + file[i], h] = pair[block(h // 3, h % 3)]

    # The king pairs are stored after the pieces of their bucket, by own king square
    king_buckets = np.empty(32, int)
    king_buckets[rank * 4 + file] = buckets
    psq_weights = b"".join(
        piece_weights[k].tobytes() + king_pair[king_buckets == k].tobytes()
        for k in range(14)
    )

    header = bytearray(data[:ft])
    net_hash = struct.unpack_from("<I", data, 4)[0]
    struct.pack_into("<I", header, 4, net_hash ^ old_hash ^ new_hash)

    net = b"".join(
        (
            header,
            struct.pack("<I", new_hash),
            data[ft + 4 : psq],
            psq_weights,
            data[psq + count :],
        )
    )
    name = f"nn-{hashlib.sha256(net).hexdigest()[:12]}.nnue"
    with open(os.path.join(out_dir, name), "wb") as f:
        f.write(net)
    print(name, len(net))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
