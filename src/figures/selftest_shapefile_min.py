"""Self-test for shapefile_min.py and plot_zone_maps.py.

Builds a format-valid 3-polygon shapefile (one polygon has a hole), reads it
back, and checks geometry and attributes survive the round trip. Run:

    python3 src/figures/selftest_shapefile_min.py

To exercise the full map script against the fixture as well:

    TAXI_ZONES_BASE=/tmp/zt/taxi_zones python3 src/figures/plot_zone_maps.py

(that writes out/fig/zones_*.png from fake geometry -- move them aside after).
"""
import struct, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shapefile_min as shp

POLYS = [
    [[(0, 0), (0, 10), (10, 10), (10, 0)], [(3, 3), (7, 3), (7, 7), (3, 7)]],
    [[(12, 0), (20, 0), (16, 9)]],
    [[(0, 12), (0, 20), (9, 20), (9, 12)]],
]
ATTRS = [(1, "Alpha", "Manhattan"), (2, "Beta", "Queens"), (3, "Gamma", "Brooklyn")]


def build(base):
    recs = []
    for i, rings in enumerate(POLYS, 1):
        pts = [p for r in rings for p in r]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        parts, off = [], 0
        for r in rings:
            parts.append(off); off += len(r)
        body = struct.pack("<i", 5) + struct.pack("<4d", min(xs), min(ys), max(xs), max(ys))
        body += struct.pack("<ii", len(rings), len(pts))
        body += struct.pack(f"<{len(parts)}i", *parts)
        for x, y in pts:
            body += struct.pack("<2d", x, y)
        recs.append(struct.pack(">ii", i, len(body) // 2) + body)
    content = b"".join(recs)
    allpts = [p for rings in POLYS for r in rings for p in r]
    hdr = struct.pack(">i", 9994) + b"\0" * 20 + struct.pack(">i", (100 + len(content)) // 2)
    hdr += struct.pack("<ii", 1000, 5)
    hdr += struct.pack("<4d", min(p[0] for p in allpts), min(p[1] for p in allpts),
                               max(p[0] for p in allpts), max(p[1] for p in allpts))
    hdr += struct.pack("<4d", 0, 0, 0, 0)
    pathlib.Path(base + ".shp").write_bytes(hdr + content)

    fields = [(b"LocationID", b"N", 10), (b"zone", b"C", 30), (b"borough", b"C", 20)]
    rlen = 1 + sum(f[2] for f in fields); hlen = 32 + 32 * len(fields) + 1
    db = struct.pack("<BBBBIHH", 3, 126, 1, 1, len(ATTRS), hlen, rlen) + b"\0" * 20
    for nm, ty, ln in fields:
        db += nm.ljust(11, b"\0") + ty + b"\0" * 4 + bytes([ln]) + b"\0" * 15
    db += b"\x0D"
    for lid, zn, bo in ATTRS:
        db += b" " + str(lid).rjust(10).encode() + zn.ljust(30).encode() + bo.ljust(20).encode()
    pathlib.Path(base + ".dbf").write_bytes(db + b"\x1A")


def main():
    with tempfile.TemporaryDirectory() as d:
        base = str(pathlib.Path(d) / "taxi_zones")
        build(base)
        shapes, attrs = shp.read(base)
        assert len(shapes) == 3, shapes
        assert [len(s) for s in shapes] == [2, 1, 1], "ring counts"
        assert shapes[0][1] == [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)], "hole ring"
        assert [a["LocationID"] for a in attrs] == [1, 2, 3], attrs
        assert attrs[0]["zone"] == "Alpha" and attrs[2]["borough"] == "Brooklyn", attrs
    print("shapefile_min self-test: OK")


if __name__ == "__main__":
    main()
