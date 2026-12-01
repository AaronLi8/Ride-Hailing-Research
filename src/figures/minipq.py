"""Minimal read-only parquet reader: enough to pull a few numeric columns out
of a pyarrow-written file when pyarrow is unavailable.

Supports: SNAPPY / UNCOMPRESSED / GZIP codecs; PLAIN and RLE_DICTIONARY
encodings; INT32 / INT64 / FLOAT / DOUBLE / BYTE_ARRAY physical types;
optional columns with max_def_level == 1. Raises on anything else.
"""
import struct, gzip, io

# ---------- thrift compact protocol ----------
class TC:
    def __init__(self, b, i=0):
        self.b, self.i = b, i
    def byte(self):
        v = self.b[self.i]; self.i += 1; return v
    def varint(self):
        r = s = 0
        while True:
            c = self.byte(); r |= (c & 0x7F) << s
            if not c & 0x80: return r
            s += 7
    def zig(self):
        n = self.varint(); return (n >> 1) ^ -(n & 1)
    def binary(self):
        n = self.varint(); v = self.b[self.i:self.i+n]; self.i += n; return v
    def dbl(self):
        v = struct.unpack("<d", self.b[self.i:self.i+8])[0]; self.i += 8; return v

    def skip(self, t):
        if t in (1, 2): return
        if t == 3: self.byte()
        elif t in (4, 5, 6): self.zig()
        elif t == 7: self.dbl()
        elif t == 8: self.binary()
        elif t in (9, 10):
            n, et = self.list_head()
            for _ in range(n): self.skip(et)
        elif t == 11:
            n = self.varint()
            if n:
                kv = self.byte(); kt, vt = kv >> 4, kv & 0xF
                for _ in range(n): self.skip(kt); self.skip(vt)
        elif t == 12: self.struct(lambda *a: None)
        else: raise ValueError(f"thrift type {t}")

    def list_head(self):
        h = self.byte(); n, et = (h >> 4) & 0xF, h & 0xF
        if n == 15: n = self.varint()
        return n, et

    def struct(self, on):
        """on(field_id, type, self) -> True if it consumed the value."""
        fid = 0
        while True:
            h = self.byte()
            if h == 0: return
            d, t = (h & 0xF0) >> 4, h & 0x0F
            fid = self.zig() if d == 0 else fid + d
            if not on(fid, t, self): self.skip(t)

def _rec(tc, fields):
    """fields: {id: ('i'|'s'|'l'|'b'|callable)} -> dict"""
    out = {}
    def on(fid, t, c):
        f = fields.get(fid)
        if f is None: return False
        if f == 'i': out[fid] = c.zig()
        elif f == 's': out[fid] = c.binary().decode('utf-8', 'replace')
        elif f == 'b': out[fid] = (t == 1)
        elif f == 'raw': out[fid] = c.binary()
        elif f == 'li':
            n, et = c.list_head(); out[fid] = [c.zig() for _ in range(n)]
        elif f == 'ls':
            n, et = c.list_head()
            out[fid] = [c.binary().decode('utf-8', 'replace') for _ in range(n)]
        elif callable(f): out[fid] = f(c)
        else: return False
        return True
    tc.struct(on)
    return out

def _list_of(tc, fn):
    n, et = tc.list_head()
    return [fn(tc) for _ in range(n)]

SCHEMA_F = {1: 'i', 2: 'i', 3: 'i', 4: 's', 5: 'i', 6: 'i'}
STATS_F  = {1: 'raw', 2: 'raw', 3: 'i', 4: 'i', 5: 'raw', 6: 'raw'}

def _colmeta(tc):
    return _rec(tc, {1: 'i', 2: 'li', 3: 'ls', 4: 'i', 5: 'i', 6: 'i', 7: 'i',
                     9: 'i', 10: 'i', 11: 'i',
                     12: lambda c: _rec(c, STATS_F)})

def _chunk(tc):
    return _rec(tc, {1: 's', 2: 'i', 3: lambda c: _colmeta(c)})

def _rowgroup(tc):
    return _rec(tc, {1: lambda c: _list_of(c, _chunk), 2: 'i', 3: 'i'})

def footer(path):
    with open(path, 'rb') as f:
        f.seek(-8, 2); tail = f.read(8)
        assert tail[4:] == b'PAR1', "not a parquet file"
        flen = struct.unpack("<I", tail[:4])[0]
        f.seek(-8 - flen, 2); raw = f.read(flen)
    md = _rec(TC(raw), {1: 'i', 3: 'i', 6: 's',
                        2: lambda c: _list_of(c, lambda d: _rec(d, SCHEMA_F)),
                        4: lambda c: _list_of(c, _rowgroup)})
    return md

# ---------- snappy raw ----------
def snappy(b):
    tc = TC(b); n = tc.varint()
    out = bytearray(); i = tc.i; L = len(b)
    while i < L:
        tag = b[i]; i += 1; ty = tag & 3
        if ty == 0:
            ln = tag >> 2
            if ln >= 60:
                k = ln - 59
                ln = int.from_bytes(b[i:i+k], 'little'); i += k
            ln += 1
            out += b[i:i+ln]; i += ln
        else:
            if ty == 1:
                ln = 4 + ((tag >> 2) & 7)
                off = ((tag >> 5) << 8) | b[i]; i += 1
            elif ty == 2:
                ln = (tag >> 2) + 1
                off = int.from_bytes(b[i:i+2], 'little'); i += 2
            else:
                ln = (tag >> 2) + 1
                off = int.from_bytes(b[i:i+4], 'little'); i += 4
            p = len(out) - off
            if off >= ln:
                out += out[p:p+ln]
            else:
                for j in range(ln): out.append(out[p+j])
    assert len(out) == n, f"snappy len {len(out)} != {n}"
    return bytes(out)

def decompress(b, codec):
    if codec == 0: return b
    if codec == 1: return snappy(b)
    if codec == 2: return gzip.decompress(b)
    raise ValueError(f"codec {codec} unsupported")

# ---------- RLE / bit-packed hybrid ----------
def rle_hybrid(b, width, count, pos=0):
    """Decode `count` values of `width` bits. Returns (values, new_pos)."""
    vals = []
    if width == 0:
        return [0] * count, pos
    while len(vals) < count:
        tc = TC(b, pos); h = tc.varint(); pos = tc.i
        if h & 1:                                   # bit-packed run
            ngroups = h >> 1; n = ngroups * 8
            nbytes = ngroups * width
            chunk = b[pos:pos+nbytes]; pos += nbytes
            acc = bits = 0; mask = (1 << width) - 1
            for byte in chunk:
                acc |= byte << bits; bits += 8
                while bits >= width:
                    vals.append(acc & mask); acc >>= width; bits -= width
                    if len(vals) >= count: break
                if len(vals) >= count: break
            del vals[count:]
        else:                                       # RLE run
            n = h >> 1
            nbytes = (width + 7) // 8
            v = int.from_bytes(b[pos:pos+nbytes], 'little'); pos += nbytes
            vals.extend([v] * min(n, count - len(vals)))
    return vals, pos

def _bitwidth(n):
    return n.bit_length()

# ---------- page reading ----------
PH_F = {1: 'i', 2: 'i', 3: 'i',
        5: lambda c: _rec(c, {1: 'i', 2: 'i', 3: 'i', 4: 'i'}),
        7: lambda c: _rec(c, {1: 'i', 2: 'i', 3: 'b'}),
        8: lambda c: _rec(c, {1: 'i', 2: 'i', 3: 'i', 4: 'i', 5: 'i', 6: 'i', 7: 'b'})}

PLAIN_FMT = {1: ('<i', 4), 2: ('<q', 8), 4: ('<f', 4), 5: ('<d', 8)}

def _plain(buf, ptype, n, tlen=0):
    if ptype in PLAIN_FMT:
        f, w = PLAIN_FMT[ptype]
        return list(struct.unpack("<" + f[1] * n, buf[:w * n]))
    if ptype == 6:                                  # BYTE_ARRAY
        out = []; i = 0
        for _ in range(n):
            ln = struct.unpack("<I", buf[i:i+4])[0]; i += 4
            out.append(buf[i:i+ln]); i += ln
        return out
    if ptype == 0:                                  # BOOLEAN bit-packed
        return [(buf[k >> 3] >> (k & 7)) & 1 for k in range(n)]
    raise ValueError(f"plain type {ptype}")

def read_column(path, md, rg_idx, col_name, max_def=1):
    """Return list of values (None for nulls) for one column of one row group."""
    rg = md[4][rg_idx]
    ch = next(c for c in rg[1] if '.'.join(c[3][3]) == col_name)
    cm = ch[3]
    ptype, codec, nvals = cm[1], cm[4], cm[5]
    dict_off = cm.get(11)
    start = dict_off if dict_off else cm[9]
    total = cm[7]
    with open(path, 'rb') as f:
        f.seek(start); blob = f.read(total)

    dictionary = None; out = []; p = 0
    while len(out) < nvals and p < len(blob):
        tc = TC(blob, p); ph = _rec(tc, PH_F); p = tc.i
        csz, usz = ph[3], ph[2]
        raw = blob[p:p+csz]; p += csz
        page = decompress(raw, codec)
        assert len(page) == usz, f"page {len(page)} != {usz}"

        if ph[1] == 2:                              # dictionary page
            dh = ph[7]
            dictionary = _plain(page, ptype, dh[1])
            continue
        if ph[1] == 0:                              # data page v1
            dh = ph[5]; n = dh[1]; enc = dh[2]
            q = 0
            if max_def > 0:
                assert dh[3] == 3, f"deflevel enc {dh[3]} (expected RLE)"
                dl = struct.unpack("<I", page[0:4])[0]; q = 4
                defs, _ = rle_hybrid(page[q:q+dl], _bitwidth(max_def), n)
                q += dl
            else:
                defs = [1] * n
            body = page[q:]
        elif ph[1] == 3:                            # data page v2
            dh = ph[8]; n = dh[1]; enc = dh[4]
            rl_len, dl_len = dh[6], dh[5]
            q = rl_len
            if dl_len:
                defs, _ = rle_hybrid(page[q:q+dl_len], _bitwidth(max_def), n)
            else:
                defs = [1] * n
            q += dl_len
            body = page[q:]
        else:
            continue

        nnon = sum(1 for d in defs if d == max_def)
        if enc == 0:                                # PLAIN
            vv = _plain(body, ptype, nnon)
        elif enc in (8, 2):                         # RLE_DICTIONARY / PLAIN_DICTIONARY
            assert dictionary is not None, "dict page missing"
            w = body[0]
            idx, _ = rle_hybrid(body, w, nnon, pos=1)
            vv = [dictionary[k] for k in idx]
        else:
            raise ValueError(f"encoding {enc} unsupported")

        it = iter(vv)
        out.extend(next(it) if d == max_def else None for d in defs)
    return out[:nvals]

def rg_stats(md, rg_idx, col_name):
    rg = md[4][rg_idx]
    ch = next((c for c in rg[1] if '.'.join(c[3][3]) == col_name), None)
    return (ch[3].get(12) or {}) if ch else {}


def read_all(path, md, col_name, max_def=1):
    """Concatenate one column across EVERY row group. Use this, not
    read_column(..., 0, ...), unless you know the file has a single group."""
    out = []
    for i in range(len(md[4])):
        out.extend(read_column(path, md, i, col_name, max_def))
    return out
