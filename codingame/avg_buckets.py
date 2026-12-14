#!/usr/bin/env python3
"""Average the 15 per-phase bucket heads of a TrackB (B3/B4) .tnn into a single head.

Shared tensors (lut, dw, dw_b, dtab) pass through; per-net tensors (l1_w, l1_b, l1_gw,
film_g, film_b, l2_w, l2_b, out_w, out_b, dis_w, dis_b) are averaged across nets.
Header nets field is set to 1. Output parses with Tnn5::parse as a 1-net TrackB.
Usage: python avg_buckets.py <in.tnn> <out.tnn>
"""
import struct, sys

def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, "rb").read()
    u = lambda o: struct.unpack_from("<I", raw, o)[0]
    entries, width, l1, l2, nets, flags, globs = u(4), u(8), u(12), u(16), u(20), u(24), u(28)
    dw_pair = raw[:4] == b"T5B4"
    pdim = (2 if dw_pair else 1) * 5 * width
    # (name, per-net block size or None for shared, total count)
    specs = [
        ("lut", None, entries * width), ("dw", None, 6 * width), ("dw_b", None, width),
        ("dtab", None, 25 * pdim),
        ("l1_w", l1 * pdim, nets * l1 * pdim), ("l1_b", l1, nets * l1),
        ("l1_gw", l1 * globs, nets * l1 * globs),
        ("film_g", 25 * l1, nets * 25 * l1), ("film_b", 25 * l1, nets * 25 * l1),
        ("l2_w", l2 * 2 * l1, nets * l2 * 2 * l1), ("l2_b", l2, nets * l2),
        ("out_w", 2 * (l1 + l2), nets * 2 * (l1 + l2)), ("out_b", 1, nets),
    ]
    if flags & 1:
        specs += [("dis_w", 2 * (l1 + l2), nets * 2 * (l1 + l2)), ("dis_b", 1, nets)]
    out = bytearray(raw[:32])
    struct.pack_into("<I", out, 20, 1)  # nets field is at offset 20 (l2 is at 16)
    p = 32
    for name, block, total in specs:
        vals = struct.unpack_from("<%df" % total, raw, p)
        p += 4 * total
        if block is None:
            new = vals
        else:
            new = tuple(sum(vals[b + i] for b in range(0, total, block)) / nets for i in range(block))
        out += struct.pack("<%df" % len(new), *new)
    assert p == len(raw), (p, len(raw))
    open(dst, "wb").write(bytes(out))
    print(f"{src} ({len(raw)}B, nets={nets}) -> {dst} ({len(out)}B, nets=1)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
