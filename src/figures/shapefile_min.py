"""Minimal ESRI shapefile reader: polygons + dBASE attributes, stdlib only.

Written because geopandas/pyshp are not installable in this environment.
Handles shape types 5/15/25 (Polygon, PolygonZ, PolygonM) and 3/13/23
(PolyLine), plus null shapes. Rings are returned in file order; outer rings
are clockwise and holes counter-clockwise, which matplotlib's default
nonzero winding fill renders correctly.
"""
import struct


def read_shp(path):
    """-> list of records, each a list of rings, each a list of (x, y)."""
    with open(path, "rb") as f:
        b = f.read()
    if struct.unpack(">i", b[0:4])[0] != 9994:
        raise ValueError(f"{path}: not a shapefile (bad magic)")
    end = struct.unpack(">i", b[24:28])[0] * 2          # file length, 16-bit words
    out, p = [], 100
    while p < end:
        _, clen = struct.unpack(">ii", b[p:p+8]); p += 8
        content = b[p:p + clen*2]; p += clen*2
        st = struct.unpack("<i", content[0:4])[0]
        if st == 0:                                      # null shape
            out.append([]); continue
        if st not in (3, 5, 13, 15, 23, 25):
            raise ValueError(f"{path}: unsupported shape type {st}")
        nparts, npts = struct.unpack("<ii", content[36:44])
        q = 44
        parts = list(struct.unpack(f"<{nparts}i", content[q:q+4*nparts])); q += 4*nparts
        xy = struct.unpack(f"<{2*npts}d", content[q:q+16*npts])
        bounds = parts + [npts]
        out.append([[(xy[2*i], xy[2*i+1]) for i in range(bounds[k], bounds[k+1])]
                    for k in range(nparts)])
    return out


def read_dbf(path):
    """-> list of dicts, one per record (deleted records skipped)."""
    with open(path, "rb") as f:
        b = f.read()
    nrec, hlen, rlen = struct.unpack("<IHH", b[4:12])
    fields, p = [], 32
    while b[p] != 0x0D:
        name = b[p:p+11].split(b"\0")[0].decode("latin1")
        ftype = chr(b[p+11]); flen = b[p+16]
        fields.append((name, ftype, flen)); p += 32
    rows = []
    for i in range(nrec):
        off = hlen + i*rlen
        if b[off:off+1] == b"*":                         # deleted
            continue
        rec, q = {}, off + 1
        for name, ftype, flen in fields:
            raw = b[q:q+flen].decode("latin1").strip(); q += flen
            if ftype in "NF":
                try:
                    rec[name] = float(raw) if "." in raw else int(raw)
                except ValueError:
                    rec[name] = None
            else:
                rec[name] = raw
        rows.append(rec)
    return rows


def read(base):
    """base: path without extension -> (shapes, attributes), aligned by index."""
    shapes = read_shp(str(base) + ".shp")
    attrs = read_dbf(str(base) + ".dbf")
    if len(shapes) != len(attrs):
        raise ValueError(f"{base}: {len(shapes)} shapes vs {len(attrs)} records")
    return shapes, attrs
