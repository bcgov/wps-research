#!/usr/bin/env python3
"""envi2zarr.py: lossless ENVI <-> Zarr conversion, keeping all metadata.

Usage:
    ENVI -> Zarr   envi2zarr.py input.bin [output.zarr] [options]
    Zarr -> ENVI   envi2zarr.py input.zarr [output.bin] [options]
                   (direction is chosen automatically: a folder input is Zarr;
                    --to-envi forces Zarr -> ENVI)
    Round trip     envi2zarr.py input.bin  --test
                   envi2zarr.py input.zarr --test

Options:
    --workers N          parallel workers (default: all hardware threads available)
    --chunk N            Zarr spatial chunk size, pixels (default 2048)
    --zarr-format 2|3    Zarr spec version for ENVI -> Zarr (default 2)
    --clevel N           zstd level (default 3)
    --write-nan-chunks   also store chunks that are entirely NaN
    --verify             check every pixel after a conversion (default: 32 samples)
    --test-dir DIR       where --test puts its intermediate files
                         (default: a new folder next to the input)
    --keep-test-files    keep all --test files (by default the intermediate is
                         deleted as soon as the end product exists, and
                         everything is deleted once the test has finished)

Examples (the four main cases):

  1. ENVI -> Zarr
       python3 envi2zarr.py 20261011_mrap.bin 20261011_mrap.zarr

  2. Zarr -> ENVI  (writes 20261011_mrap_from_zarr.bin + .hdr)
       python3 envi2zarr.py 20261011_mrap.zarr 20261011_mrap_from_zarr.bin

  3. ENVI round-trip test
       python3 envi2zarr.py 20261011_mrap.bin --test
     In a new test folder next to the input: ENVI -> roundtrip.zarr ->
     roundtrip.bin; roundtrip.zarr is then deleted; then every pixel of
     roundtrip.bin is compared with the original .bin (bit-for-bit for every
     non-NaN value, NaN in the same pixels), and the two .hdr files must be
     functionally identical (same fields, same values; order and whitespace
     ignored). The test folder is deleted afterwards.
     Peak extra space: the Zarr (~40% of the .bin for 20261011_mrap) plus a
     full-size copy of the .bin.

  4. Zarr round-trip test
       python3 envi2zarr.py 20261011_mrap.zarr --test
     In a new test folder next to the input: Zarr -> roundtrip.bin ->
     roundtrip.zarr; roundtrip.bin (+ .hdr) is then deleted; then the original
     and final Zarr are compared: every pixel, the coordinate arrays, every
     attribute, and the stored ENVI header (functionally). For a Zarr not made by
     this script, every original pixel must be present, identical, at its location
     in the final Zarr, and all original metadata must be preserved. The test
     folder is deleted afterwards.

  Add --keep-test-files to 3 or 4 to keep the test folder and everything in it.

ENVI -> Zarr output layout (xarray / rioxarray / GDAL friendly):
    data (band, y, x)   x, y (pixel centres, metres)   band (1..n)
    spatial_ref (crs_wkt + GeoTransform)
    root attrs: envi_header_raw (verbatim .hdr), envi_header (parsed fields),
                envi_embedded_header_b64 (bytes before the pixels, if header offset > 0)

Zarr -> ENVI:
  * Zarr made by this script: the original .bin layout (data type, byte order,
    interleave, header offset bytes) and the original header fields are restored.
  * Any other Zarr: every raster array (2-D or more) in every group becomes one or
    more bands. Leading dimensions (time, band, ...) are flattened into bands. ENVI
    needs one grid for all bands, so arrays at coarser resolution are resampled to
    the FINEST resolution by nearest neighbour (no new values are invented: each
    coarse pixel is repeated, e.g. one 20 m pixel -> 2 x 2 10 m pixels). The output
    covers the union of all arrays' extents; uncovered pixels are nodata. All Zarr
    attributes go into a <output>.zarr_metadata.json sidecar, which is read back
    into the Zarr attributes if the ENVI file is converted to Zarr again.

Compression is LOSSLESS: Blosc container, zstd codec, byte-shuffle filter.
Shuffle only reorders bytes before zstd; decompression returns the exact bytes.
Chunks that are entirely nodata (NaN) are not written (they read back as NaN);
--write-nan-chunks stores them too, so NaN bit patterns are preserved exactly.
"""
import argparse
import base64
import importlib
import json
import math
import os
import random
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore", message="Consolidated metadata")

# --------------------------------------------------------------------------- deps
# numpy is NEVER installed or upgraded by this script.
import numpy as np
NPV = np.__version__
NP2 = int(NPV.split(".")[0]) >= 2


def _purge(*mods):
    for k in list(sys.modules):
        if any(k == m or k.startswith(m + ".") for m in mods):
            del sys.modules[k]


def _pip(*reqs):
    """pip install into this interpreter, pinning numpy to the installed version
    so pip can never upgrade or downgrade it (it fails instead)."""
    cmd = [sys.executable, "-m", "pip", "install", "--break-system-packages",
           *reqs, f"numpy=={NPV}"]
    print("[envi2zarr] " + " ".join(cmd[1:]), file=sys.stderr)
    subprocess.check_call(cmd)
    importlib.invalidate_caches()
    us = site.getusersitepackages()
    if os.path.isdir(us) and us not in sys.path:
        site.addsitedir(us)


# zarr-python 3 requires numpy>=2; zarr-python 2.18 works with numpy 1.x.
ZARR_REQ = "zarr>=3" if NP2 else "zarr>=2.18,<3"
try:
    import zarr
    if not NP2 and int(zarr.__version__.split(".")[0]) >= 3:
        raise ImportError("zarr 3 installed but numpy < 2")
except Exception as e:  # missing, or incompatible with this numpy
    print(f"[envi2zarr] zarr not usable ({type(e).__name__}: {e}); "
          f"installing {ZARR_REQ} for numpy {NPV}", file=sys.stderr)
    _purge("zarr", "numcodecs")
    _pip(ZARR_REQ)
    import zarr
import numcodecs  # noqa: E402  (installed as a zarr dependency)

ZV3 = int(zarr.__version__.split(".")[0]) >= 3

# ENVI 'data type' code <-> numpy dtype (without byte order)
ENVI_DTYPE = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 6: "c8", 9: "c16",
              12: "u2", 13: "u4", 14: "i8", 15: "u8"}
NP_TO_ENVI = {v: k for k, v in ENVI_DTYPE.items()}
# attributes that legitimately differ between two conversions of the same data
VOLATILE_ATTRS = {"converted_utc", "source_file", "source_header", "converter"}


def hw_threads():
    """Hardware threads this process may run on (512 on heartofgold)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def say(*x):
    print(*x, flush=True)


# --------------------------------------------------------------------------- header
def header_pairs(text):
    """Parse ENVI header text -> list of [key (original spelling), raw value].
    Brace values {...} may span lines and nest; they are kept verbatim."""
    text = text.replace("\r\n", "\n")
    if not text.lstrip().startswith("ENVI"):
        raise ValueError("not an ENVI header (first word is not ENVI)")
    i, n, pairs = text.index("ENVI") + 4, len(text), []
    while i < n:
        while i < n and text[i] in " \t\n":
            i += 1
        if i >= n:
            break
        nl = text.find("\n", i)
        nl = n if nl < 0 else nl
        if text[i] == ";":                      # comment line
            i = nl + 1
            continue
        eq = text.find("=", i)
        if eq < 0 or eq > nl:                   # line without '=': ignore
            i = nl + 1
            continue
        key = text[i:eq].strip()
        j = eq + 1
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == "{":
            depth, k = 0, j
            while k < n:
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            value, i = text[j:min(k, n - 1) + 1], k + 1
        else:
            k = text.find("\n", j)
            k = n if k < 0 else k
            value, i = text[j:k].rstrip(), k + 1
        pairs.append([key, value])
    return pairs


def norm_key(k):
    return " ".join(k.lower().split())


def hdr_dict(pairs):
    return {norm_key(k): v for k, v in pairs}


def brace_list(value):
    """'{a, b, c}' -> ['a','b','c'], splitting on top-level commas only."""
    v = value.strip()
    if not (v.startswith("{") and v.endswith("}")):
        return [v]
    v = v[1:-1]
    out, depth, cur = [], 0, []
    for ch in v:
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return out


def parsed_header(fields):
    """JSON-friendly version of every header field."""
    out = {}
    for k, v in fields.items():
        if k == "coordinate system string":
            out[k] = v.strip()[1:-1].strip() if v.strip().startswith("{") else v
        elif v.strip().startswith("{"):
            out[k] = brace_list(v)
        else:
            out[k] = v
    return out


def write_header(path, pairs):
    with open(path, "w") as fh:
        fh.write("ENVI\n")
        for k, v in pairs:
            fh.write(f"{k} = {v}\n")


def set_field(pairs, key, value):
    """Set a header field, keeping the original text if it is functionally equal."""
    value = str(value)
    for p in pairs:
        if norm_key(p[0]) == key:
            if norm_value(p[1], key) != norm_value(value, key):
                p[1] = value
            return
    pairs.append([key, value])


def _norm_scalar(s):
    s = " ".join(s.split())
    s = re.sub(r"\s*([,\[\]\(\)=])\s*", r"\1", s)
    try:
        x = float(s)
        return "nan" if math.isnan(x) else x
    except ValueError:
        return s


CASE_INSENSITIVE_FIELDS = {"interleave"}   # ENVI reads BSQ == bsq


def norm_value(v, key=None):
    """Functional form of a header value: whitespace-insensitive, numbers compared
    as numbers (1 == 1.0), brace lists compared item by item, in order;
    case-insensitive for enumerated fields such as interleave."""
    v = v.strip()
    if key in CASE_INSENSITIVE_FIELDS:
        v = v.lower()
    if v.startswith("{") and v.endswith("}"):
        return tuple(_norm_scalar(x) for x in brace_list(v))
    return _norm_scalar(v)


def compare_headers(pairs_a, pairs_b):
    """List of functional differences between two headers ([] = identical)."""
    a = {norm_key(k): norm_value(v, norm_key(k)) for k, v in pairs_a}
    b = {norm_key(k): norm_value(v, norm_key(k)) for k, v in pairs_b}
    diffs = []
    for k in a:
        if k not in b:
            diffs.append(f"field '{k}' missing from output")
        elif a[k] != b[k]:
            diffs.append(f"field '{k}' differs:\n      input : {a[k]}\n      output: {b[k]}")
    for k in b:
        if k not in a:
            diffs.append(f"field '{k}' only in output")
    return diffs


def geotransform(f):
    """GDAL geotransform from ENVI 'map info'. ENVI ref pixel is 1-based and
    (1,1) is the upper-left CORNER of the upper-left pixel."""
    if "map info" not in f:
        return None
    mi = brace_list(f["map info"])
    refx, refy = float(mi[1]), float(mi[2])
    e, nn = float(mi[3]), float(mi[4])
    dx, dy = float(mi[5]), float(mi[6])
    rot = 0.0
    for item in mi[7:]:
        if item.lower().startswith("rotation"):
            rot = float(item.split("=")[1])
    x0 = e - (refx - 1.0) * dx
    y0 = nn + (refy - 1.0) * dy
    if rot:
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        return (x0, dx * c, dy * s, y0, dx * s, -dy * c), rot, dx, dy
    return (x0, dx, 0.0, y0, 0.0, -dy), 0.0, dx, dy


# --------------------------------------------------------------------------- ENVI raster
def envi_paths(p):
    """Accept x.bin / x.hdr / x -> (bin path, hdr path)."""
    if p.endswith(".hdr"):
        base = p[:-4]
        for cand in (base + ".bin", base, base + ".img", base + ".dat", base + ".raw"):
            if os.path.isfile(cand):
                return cand, p
        return base + ".bin", p
    hdr = os.path.splitext(p)[0] + ".hdr"
    if not os.path.exists(hdr) and os.path.exists(p + ".hdr"):
        hdr = p + ".hdr"
    return p, hdr


def band_view(mm, inter):
    """View of an ENVI memmap in (band, y, x) order, for any interleave."""
    return {"bsq": lambda: mm, "bil": lambda: mm.transpose(1, 0, 2),
            "bip": lambda: mm.transpose(2, 0, 1)}[inter]()


def mm_shape(inter, nb, ny, nx):
    return {"bsq": (nb, ny, nx), "bil": (ny, nb, nx), "bip": (ny, nx, nb)}[inter]


class Envi:
    def __init__(self, path, mode="r"):
        self.bin, self.hdr = envi_paths(path)
        self.raw = open(self.hdr, "r", errors="replace").read()
        self.pairs = header_pairs(self.raw)
        f = self.f = hdr_dict(self.pairs)
        self.nx, self.ny = int(f["samples"]), int(f["lines"])
        self.nb = int(f.get("bands", 1))
        self.code = int(f["data type"])
        self.endian = ">" if int(f.get("byte order", 0)) == 1 else "<"
        self.dtype = np.dtype(self.endian + ENVI_DTYPE[self.code])
        self.offset = int(f.get("header offset", 0))
        self.inter = f.get("interleave", "bsq").strip().lower()
        if self.inter not in ("bsq", "bil", "bip"):
            sys.exit(f"unsupported interleave: {self.inter}")
        need = self.offset + self.nx * self.ny * self.nb * self.dtype.itemsize
        have = os.path.getsize(self.bin)
        if have < need:
            sys.exit(f"{self.bin}: {have} bytes, header implies {need}")
        self.size = have
        self.mm = np.memmap(self.bin, self.dtype, mode, self.offset,
                            mm_shape(self.inter, self.nb, self.ny, self.nx))
        self.v = band_view(self.mm, self.inter)

    def embedded(self):
        if not self.offset:
            return b""
        with open(self.bin, "rb") as fh:
            return fh.read(self.offset)


# --------------------------------------------------------------------------- helpers
def tiles(nb, ny, nx, ch, cw):
    return [(b, r0, min(r0 + ch, ny), c0, min(c0 + cw, nx))
            for b in range(nb) for r0 in range(0, ny, ch) for c0 in range(0, nx, cw)]


def run_tasks(fn, tasks, workers, label):
    """Run fn over tasks in a thread pool with a progress line; results in order."""
    t0, total, done = time.time(), len(tasks), 0
    res = [None] * total
    if not total:
        return res
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            res[futs[fut]] = fut.result()
            done += 1
            if done % max(1, total // 200) == 0 or done == total:
                el = time.time() - t0
                print(f"\r  {label}: {done}/{total} {100 * done / total:5.1f}%  "
                      f"ETA {el * (total - done) / done / 60:.1f} min   ",
                      end="", flush=True)
    say(f"\n  {label} done in {(time.time() - t0) / 60:.1f} min")
    return res


def compare(src, dst, dtype):
    """(ok, n_nan_pattern_diffs). Floats: every non-NaN value bit-identical and NaN
    in exactly the same pixels; NaNs whose bit pattern (sign/payload) differs are
    counted, not failed. Integers: exact."""
    dtype = np.dtype(dtype).newbyteorder("=")
    x = np.ascontiguousarray(src, dtype=dtype)
    y = np.ascontiguousarray(dst, dtype=dtype)
    if x.shape != y.shape:
        return False, 0
    if dtype.kind == "f":
        ub = np.dtype(f"u{dtype.itemsize}")
        xn, yn = np.isnan(x), np.isnan(y)
        if not np.array_equal(xn, yn):
            return False, 0
        xb, yb = x.view(ub), y.view(ub)
        return bool(np.array_equal(xb[~xn], yb[~xn])), int(np.count_nonzero(xb[xn] != yb[xn]))
    if dtype.kind == "c":
        return bool(np.array_equal(x, y, equal_nan=True)), 0
    return bool(np.array_equal(x, y)), 0


def sample_tiles(task_list, n=32, seed=0):
    rng = random.Random(seed)
    return task_list if len(task_list) <= n else rng.sample(task_list, n)


def nan_note(n):
    if n:
        say(f"  note: {n} NaN pixels came back with a different NaN bit pattern (e.g. "
            "-nan 0xFFC00000 -> standard NaN 0x7FC00000). They are still NaN, in the "
            "same pixels; this happens because all-NaN chunks are not stored. Use "
            "--write-nan-chunks to preserve NaN bit patterns too.")


def zarr_format_of(path):
    return 3 if os.path.exists(os.path.join(path, "zarr.json")) else 2


def open_zarr_read(path):
    if zarr_format_of(path) == 3 and not ZV3:
        sys.exit(f"{path} is Zarr format 3, which needs zarr-python>=3 (numpy>=2); "
                 f"you have zarr {zarr.__version__}, numpy {NPV}.")
    return zarr.open_group(path, mode="r")


def jsonable(x):
    """Make zarr attrs / numpy values JSON-safe (NaN/inf as strings)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, complex):
        return [jsonable(x.real), jsonable(x.imag)]
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


def dims_of(arr):
    d = arr.attrs.get("_ARRAY_DIMENSIONS")
    if d:
        return list(d)
    dn = getattr(getattr(arr, "metadata", None), "dimension_names", None)
    return list(dn) if dn else None


def nodes_of(g, prefix=""):
    """[(path, kind, obj, parent_group)] for every group and array, recursively."""
    out = [(prefix or "/", "group", g, None)] if not prefix else []
    for name, a in sorted(g.arrays(), key=lambda t: t[0]):
        out.append((f"{prefix}/{name}", "array", a, g))
    for name, sub in sorted(g.groups(), key=lambda t: t[0]):
        out.append((f"{prefix}/{name}", "group", sub, g))
        out += nodes_of(sub, f"{prefix}/{name}")
    return out


def zarr_metadata(path):
    """Every attribute + array description in a Zarr store, as JSON-safe dict."""
    g = open_zarr_read(path)
    meta = {"zarr_format": zarr_format_of(path), "nodes": {}}
    for p, kind, obj, _ in nodes_of(g):
        d = {"kind": kind, "attrs": jsonable(dict(obj.attrs))}
        if kind == "array":
            d.update(shape=list(obj.shape), dtype=str(obj.dtype),
                     chunks=list(obj.chunks), fill_value=jsonable(obj.fill_value),
                     dims=dims_of(obj))
        meta["nodes"][p] = d
    return meta


# --------------------------------------------------------------------------- ENVI -> Zarr
def envi_to_zarr(inp, out, a, zarr_format=None, check=None):
    """check: None -> from a.verify ('full' or 'sample'); or 'none'."""
    zarr_format = zarr_format or a.zarr_format
    check = check or ("full" if a.verify else "sample")
    if zarr_format == 3 and not ZV3:
        sys.exit(f"Zarr format 3 needs zarr-python>=3, which needs numpy>=2 "
                 f"(you have numpy {NPV}, zarr {zarr.__version__}). Use --zarr-format 2.")
    if os.path.exists(out):
        sys.exit(f"output exists: {out} (remove it first)")
    E = Envi(inp)
    f, nx, ny, nb = E.f, E.nx, E.ny, E.nb
    out_dtype = E.dtype.newbyteorder("=")   # store native order; values unchanged

    fill = None
    if "data ignore value" in f:
        s = f["data ignore value"].strip().lower()
        try:
            fill = float("nan") if s == "nan" else float(s)
            if out_dtype.kind in "iu":
                fill = int(fill)
        except ValueError:
            fill = None
    zfill = fill if fill is not None else (float("nan") if out_dtype.kind == "f" else 0)

    gtr = geotransform(f)
    wkt = None
    if "coordinate system string" in f:
        wkt = f["coordinate system string"].strip()
        if wkt.startswith("{"):
            wkt = wkt[1:-1].strip()
    band_names = brace_list(f["band names"]) if "band names" in f else \
        [f"Band {i + 1}" for i in range(nb)]

    chunks = (1, min(a.chunk, ny), min(a.chunk, nx))
    if zarr_format == 3:
        comp = zarr.codecs.BloscCodec(cname="zstd", clevel=a.clevel,
                                      shuffle="shuffle", typesize=out_dtype.itemsize)
    else:
        comp = numcodecs.Blosc(cname="zstd", clevel=a.clevel,
                               shuffle=numcodecs.Blosc.SHUFFLE)
    if ZV3:
        zarr.config.set({"async.concurrency": max(16, a.workers * 2),
                         "threading.max_workers": a.workers,
                         "array.write_empty_chunks": a.write_nan_chunks})
        g = zarr.open_group(out, mode="w", zarr_format=zarr_format)
    else:
        g = zarr.open_group(out, mode="w")

    def mk(name, shape, chunks_, dt, dims, fill_value, compressors=None):
        if ZV3:
            kw = dict(name=name, shape=shape, chunks=chunks_, dtype=dt,
                      fill_value=fill_value)
            if compressors is not None:
                kw["compressors"] = compressors
            if zarr_format == 3:
                kw["dimension_names"] = dims
            arr = g.create_array(**kw)
        else:  # zarr-python 2.x
            kw = dict(shape=shape, chunks=chunks_ if shape else True, dtype=dt,
                      fill_value=fill_value, write_empty_chunks=a.write_nan_chunks)
            if compressors is not None:
                kw["compressor"] = compressors
            arr = g.create_dataset(name, **kw)
        if zarr_format == 2:
            arr.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        return arr

    root = {
        "source_file": os.path.abspath(E.bin),
        "source_header": os.path.abspath(E.hdr),
        "converter": os.path.basename(__file__),
        "converted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "envi_header_raw": E.raw,
        "envi_header": parsed_header(f),
        "Conventions": "CF-1.8",
    }
    if E.offset:
        root["envi_embedded_header_b64"] = base64.b64encode(E.embedded()).decode()
    side = os.path.splitext(E.bin)[0] + ".zarr_metadata.json"
    if os.path.exists(side):          # ENVI made from a generic Zarr by this script
        root["zarr_source_metadata"] = json.load(open(side))
    g.attrs.update(root)

    if gtr is not None:
        gt, rot, dx, dy = gtr
        if rot:
            say(f"warning: map info has rotation={rot}; x/y coordinates describe the "
                "unrotated grid, use GeoTransform for exact geolocation.")
        ax = mk("x", (nx,), (nx,), "f8", ("x",), float("nan"))
        ax[:] = gt[0] + (np.arange(nx) + 0.5) * dx
        ax.attrs.update({"standard_name": "projection_x_coordinate",
                         "long_name": "x coordinate of projection (pixel centre)",
                         "units": "metre", "axis": "X"})
        ay = mk("y", (ny,), (ny,), "f8", ("y",), float("nan"))
        ay[:] = gt[3] - (np.arange(ny) + 0.5) * dy
        ay.attrs.update({"standard_name": "projection_y_coordinate",
                         "long_name": "y coordinate of projection (pixel centre)",
                         "units": "metre", "axis": "Y"})
    abd = mk("band", (nb,), (nb,), "i4", ("band",), 0)
    abd[:] = np.arange(1, nb + 1, dtype="i4")
    abd.attrs["band_names"] = band_names

    sr = mk("spatial_ref", (), (), "i4", (), 0)
    sra = {}
    if wkt:
        sra.update({"crs_wkt": wkt, "spatial_ref": wkt})
    if gtr is not None:
        sra["GeoTransform"] = " ".join(repr(float(v)) for v in gtr[0])
    try:  # optional: richer CRS info if pyproj is around (not required)
        import pyproj
        crs = pyproj.CRS.from_wkt(wkt)
        sra.update(crs.to_cf())
        sra["crs_wkt"] = crs.to_wkt()
        sra["esri_wkt"] = wkt
        epsg = crs.to_epsg(min_confidence=70)
        if epsg:
            sra["epsg"] = epsg
    except Exception:
        pass
    sr.attrs.update(sra)

    data = mk("data", (nb, ny, nx), chunks, out_dtype, ("band", "y", "x"), zfill,
              compressors=comp)
    da = {"grid_mapping": "spatial_ref", "coordinates": "spatial_ref",
          "band_names": band_names, "long_name": "; ".join(band_names),
          "envi_data_type": E.code, "envi_interleave_source": E.inter,
          "envi_byte_order_source": 1 if E.endian == ">" else 0}
    if fill is not None:
        da["nodata"] = "nan" if isinstance(fill, float) and math.isnan(fill) else fill
    if wkt:
        da["_CRS"] = {"wkt": wkt}                # GDAL Zarr driver reads this
    for ke, ko in (("data gain values", "envi_gain"), ("data offset values", "envi_offset")):
        if ke in f:
            try:
                da[ko] = [float(v) for v in brace_list(f[ke])]
            except ValueError:
                pass
    data.attrs.update(da)

    gb = nx * ny * nb * E.dtype.itemsize / 1e9
    say(f"ENVI -> Zarr: {E.bin}: {nb} x {ny} x {nx} {E.dtype} {E.inter} ({gb:.1f} GB)\n"
        f"  -> {out} [zarr v{zarr_format}, chunks {chunks}, {a.workers} workers, "
        f"lossless blosc/zstd-{a.clevel}+shuffle]")
    numcodecs.blosc.use_threads = False   # our threads already fill the cores
    tl = tiles(nb, ny, nx, chunks[1], chunks[2])

    def work(t):
        b, r0, r1, c0, c1 = t
        data[b, r0:r1, c0:c1] = np.ascontiguousarray(E.v[b, r0:r1, c0:c1], dtype=out_dtype)

    t0 = time.time()
    run_tasks(work, tl, a.workers, "write")
    say(f"  average {gb / (time.time() - t0):.2f} GB/s")
    zarr.consolidate_metadata(out)

    if check != "none":
        r = zarr.open_group(out, mode="r")["data"]
        ck = tl if check == "full" else sample_tiles(tl)
        res = run_tasks(lambda t: compare(E.v[t[0], t[1]:t[2], t[3]:t[4]],
                                          r[t[0], t[1]:t[2], t[3]:t[4]], out_dtype),
                        ck, a.workers, f"verify ({'all' if check == 'full' else len(ck)} chunks)")
        bad = [t for t, (ok, _) in zip(ck, res) if not ok]
        if bad:
            sys.exit(f"  VERIFY FAILED in {len(bad)} chunks, e.g. {bad[:3]}")
        say("  verify OK: lossless - every non-NaN value bit-identical, NaN in the same "
            "pixels" + ("" if check == "full" else " (sampled; --verify checks all)"))
        nan_note(sum(n for _, n in res))
    sz = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(out) for fn in fns)
    say(f"  output size {sz / 1e9:.2f} GB ({100 * sz / E.size:.0f}% of input)")
    return out


# --------------------------------------------------------------------------- Zarr -> ENVI
def is_own_zarr(g):
    return "envi_header_raw" in g.attrs and "data" in [n for n, _ in g.arrays()]


def write_envi(out_bin, pairs, odt, inter, nb, ny, nx, embedded=b"", offset=0):
    """Create .bin (pre-sized, with embedded header bytes) + .hdr; return Envi (r+)."""
    hdr = os.path.splitext(out_bin)[0] + ".hdr"
    for p in (out_bin, hdr):
        if os.path.exists(p):
            sys.exit(f"output exists: {p} (remove it first)")
    with open(out_bin, "wb") as fh:
        fh.write(embedded.ljust(offset, b"\0") if offset else b"")
        fh.truncate(offset + nb * ny * nx * odt.itemsize)
    write_header(hdr, pairs)
    return Envi(out_bin, mode="r+")


def own_zarr_to_envi(inp, out_bin, a, check):
    g = open_zarr_read(inp)
    d = g["data"]
    nb, ny, nx = d.shape
    pairs = header_pairs(g.attrs["envi_header_raw"])
    f = hdr_dict(pairs)
    code = int(f.get("data type", NP_TO_ENVI.get(d.dtype.str[1:], 4)))
    if np.dtype(ENVI_DTYPE[code]) != d.dtype.newbyteorder("="):   # data changed type
        code = NP_TO_ENVI[d.dtype.newbyteorder("=").str[1:]]
    border = int(f.get("byte order", 0))
    inter = f.get("interleave", "bsq").strip().lower()
    emb = base64.b64decode(g.attrs["envi_embedded_header_b64"]) \
        if "envi_embedded_header_b64" in g.attrs else b""
    offset = int(f.get("header offset", 0))
    if offset and len(emb) != offset:
        say(f"  note: header offset {offset} but embedded bytes not stored; writing zeros")
    for k, v in (("samples", nx), ("lines", ny), ("bands", nb), ("data type", code),
                 ("byte order", border), ("interleave", inter), ("header offset", offset)):
        set_field(pairs, k, v)
    odt = np.dtype((">" if border else "<") + ENVI_DTYPE[code])
    say(f"Zarr -> ENVI: {inp}: {nb} x {ny} x {nx} {d.dtype}\n  -> {out_bin} "
        f"[{odt} {inter}, original header fields restored, {a.workers} workers]")
    E = write_envi(out_bin, pairs, odt, inter, nb, ny, nx, emb, offset)
    tl = tiles(nb, ny, nx, d.chunks[1], d.chunks[2])

    def work(t):
        b, r0, r1, c0, c1 = t
        E.v[b, r0:r1, c0:c1] = d[b, r0:r1, c0:c1]

    run_tasks(work, tl, a.workers, "write")
    E.mm.flush()
    if check != "none":
        ck = tl if check == "full" else sample_tiles(tl)
        res = run_tasks(lambda t: compare(d[t[0], t[1]:t[2], t[3]:t[4]],
                                          E.v[t[0], t[1]:t[2], t[3]:t[4]], d.dtype),
                        ck, a.workers, "verify")
        if not all(ok for ok, _ in res):
            sys.exit("  VERIFY FAILED")
        say("  verify OK: every pixel value identical"
            + ("" if check == "full" else " (sampled; --verify checks all)"))
    return out_bin


# ---- generic Zarr: find rasters, georeference, resample to finest grid
def _find_crs(arr, parent, root):
    for at in (dict(arr.attrs),):
        gm = at.get("grid_mapping")
        if gm and parent is not None and gm in [n for n, _ in parent.arrays()]:
            ga = dict(parent[gm].attrs)
            for k in ("crs_wkt", "spatial_ref"):
                if ga.get(k):
                    return ga[k], ga.get("GeoTransform")
        crs = at.get("_CRS")
        if isinstance(crs, dict) and crs.get("wkt"):
            return crs["wkt"], None
    for src in (dict(arr.attrs), dict(parent.attrs) if parent is not None else {},
                dict(root.attrs)):
        for k in ("crs_wkt", "spatial_ref", "proj:wkt2", "proj:wkt"):
            if isinstance(src.get(k), str) and src[k].strip():
                return src[k], None
        for k in ("proj:epsg", "epsg", "horizontal_CRS_code"):
            if src.get(k):
                return f"EPSG:{str(src[k]).split(':')[-1]}", None
    return None, None


def _regular(c):
    c = np.asarray(c, dtype="f8")
    if c.ndim != 1 or len(c) < 2:
        return None
    d = np.diff(c)
    return float(d.mean()) if np.allclose(d, d[0], rtol=1e-6, atol=1e-9) else None


def scan_rasters(g):
    """Rasters = arrays with >=2 dims that aren't coordinates. Returns list of dicts."""
    nodes = nodes_of(g)
    coord_names = set()
    for p, kind, obj, parent in nodes:
        if kind == "array":
            ds = dims_of(obj) or []
            coord_names.update(str(obj.attrs.get("coordinates", "")).split())
            if obj.ndim == 1 and ds and ds[0] == p.split("/")[-1]:
                coord_names.add(ds[0])
    out = []
    for p, kind, obj, parent in nodes:
        name = p.split("/")[-1]
        if kind != "array" or obj.ndim < 2 or name in coord_names:
            continue
        key = obj.dtype.newbyteorder("=").str[1:] if obj.dtype.kind in "biufc" else None
        if key is None:
            say(f"  skipping {p}: dtype {obj.dtype} has no ENVI equivalent")
            continue
        ds = dims_of(obj)
        h, w = obj.shape[-2:]
        geo = None
        wkt, gtxt = _find_crs(obj, parent, g)
        if ds and parent is not None:
            names = [n for n, _ in parent.arrays()]
            yd, xd = ds[-2], ds[-1]
            if xd in names and yd in names and parent[xd].shape == (w,) and parent[yd].shape == (h,):
                xc, yc = parent[xd][:], parent[yd][:]
                dx, dy = _regular(xc), _regular(yc)
                if dx and dy:
                    geo = (float(xc[0]) - dx / 2, dx, float(yc[0]) - dy / 2, dy)
        if geo is None and gtxt:
            gt = [float(v) for v in str(gtxt).split()]
            if gt[2] == 0 and gt[4] == 0:
                geo = (gt[0], gt[1], gt[3], gt[5])
        lead = obj.shape[:-2]
        names_attr = obj.attrs.get("band_names")
        nlead = int(np.prod(lead)) if lead else 1
        bnames = []
        for k in range(nlead):
            idx = tuple(int(i) for i in np.unravel_index(k, lead)) if lead else ()
            if isinstance(names_attr, list) and len(names_attr) == nlead:
                nm = str(names_attr[k])
            else:
                nm = p.lstrip("/") + (f"[{','.join(map(str, idx))}]" if lead else "")
            bnames.append((idx, nm.replace(",", ";")))
        out.append(dict(path=p, arr=obj, h=h, w=w, geo=geo, wkt=wkt, bands=bnames,
                        fill=obj.fill_value))
    return out


def plan_grid(rasters):
    """Target grid at the finest resolution over the union of extents."""
    if all(r["geo"] is None for r in rasters):
        H = max(r["h"] for r in rasters)
        W = max(r["w"] for r in rasters)
        for r in rasters:   # no georeferencing: assume all arrays span the same area
            r["geo"] = (0.0, W / r["w"], 0.0, -H / r["h"])
        return dict(X0=0.0, DX=1.0, Y0=0.0, DY=-1.0, W=W, H=H, georef=False)
    if any(r["geo"] is None for r in rasters):
        bad = [r["path"] for r in rasters if r["geo"] is None]
        sys.exit(f"some arrays have georeferencing and some don't: {bad}")
    crs = {r["wkt"] for r in rasters if r["wkt"]}
    if len(crs) > 1:
        sys.exit("arrays are in different coordinate systems; reprojection is not "
                 "supported (resampling is only between resolutions of one grid)")
    DX = min(abs(r["geo"][1]) for r in rasters)
    DY = min(abs(r["geo"][3]) for r in rasters)
    xs, ys = [], []
    for r in rasters:
        x0, dx, y0, dy = r["geo"]
        xs += [x0, x0 + r["w"] * dx]
        ys += [y0, y0 + r["h"] * dy]
    X0, Y0 = min(xs), max(ys)
    W = int(round((max(xs) - X0) / DX))
    H = int(round((Y0 - min(ys)) / DY))
    return dict(X0=X0, DX=DX, Y0=Y0, DY=-DY, W=W, H=H, georef=True,
                wkt=next(iter(crs)) if crs else None)


def _src_index(G, r, r0, r1, c0, c1):
    """Nearest source row/col for target pixel centres; -1 where outside the source."""
    x0, dx, y0, dy = r["geo"]
    xs = G["X0"] + (np.arange(c0, c1) + 0.5) * G["DX"]
    ys = G["Y0"] + (np.arange(r0, r1) + 0.5) * G["DY"]
    ci = np.floor((xs - x0) / dx).astype(np.int64)
    ri = np.floor((ys - y0) / dy).astype(np.int64)
    ci[(ci < 0) | (ci >= r["w"])] = -1
    ri[(ri < 0) | (ri >= r["h"])] = -1
    return ri, ci


def resample_tile(G, r, idx, r0, r1, c0, c1, odt, fill):
    out = np.full((r1 - r0, c1 - c0), fill, dtype=odt)
    ri, ci = _src_index(G, r, r0, r1, c0, c1)
    vr, vc = ri >= 0, ci >= 0
    if not vr.any() or not vc.any():
        return out
    a0, a1 = ri[vr].min(), ri[vr].max() + 1
    b0, b1 = ci[vc].min(), ci[vc].max() + 1
    win = np.asarray(r["arr"][idx + (slice(a0, a1), slice(b0, b1))])
    out[np.ix_(vr, vc)] = win[np.ix_(ri[vr] - a0, ci[vc] - b0)]
    return out


def stack_type_fill(rasters):
    """Common ENVI data type for all bands, and the nodata used outside an array."""
    odt = np.result_type(*[r["arr"].dtype for r in rasters])
    if odt == np.bool_:
        odt = np.dtype("u1")
    elif odt == np.int8:
        odt = np.dtype("i2")
    elif odt == np.float16:
        odt = np.dtype("f4")
    odt = odt.newbyteorder("<")
    fills = {jsonable(r["fill"]) for r in rasters}
    if odt.kind in "fc":
        fill = np.nan
    else:
        fill = rasters[0]["fill"] if len(fills) == 1 and rasters[0]["fill"] is not None else 0
    return odt, fill


def crs_for_envi(wkt):
    """ESRI WKT1 for the 'coordinate system string' if pyproj can make it."""
    if not wkt:
        return None
    try:
        import pyproj
        return pyproj.CRS.from_user_input(wkt).to_wkt("WKT1_ESRI")
    except Exception:
        return wkt if not wkt.upper().startswith("EPSG:") else None


def generic_zarr_to_envi(inp, out_bin, a, check):
    g = open_zarr_read(inp)
    rasters = scan_rasters(g)
    if not rasters:
        sys.exit(f"{inp}: no raster arrays (2-D or more) found")
    G = plan_grid(rasters)
    odt, fill = stack_type_fill(rasters)
    covers = all(abs(r["geo"][0] - G["X0"]) < 1e-9 * max(1, abs(G["X0"])) and
                 r["w"] * abs(r["geo"][1]) >= G["W"] * G["DX"] - 1e-6 and
                 r["h"] * abs(r["geo"][3]) >= G["H"] * abs(G["DY"]) - 1e-6 for r in rasters)
    fills = {jsonable(r["fill"]) for r in rasters}
    bands = [(r, idx, nm) for r in rasters for idx, nm in r["bands"]]
    nb, ny, nx = len(bands), G["H"], G["W"]
    pairs = [["description", "{Converted from Zarr " + os.path.abspath(inp)
              + " by " + os.path.basename(__file__)
              + "; all arrays resampled by nearest neighbour to the finest grid}"],
             ["samples", str(nx)], ["lines", str(ny)], ["bands", str(nb)],
             ["header offset", "0"], ["file type", "ENVI Standard"],
             ["data type", str(NP_TO_ENVI[odt.str[1:]])], ["interleave", "bsq"],
             ["byte order", "0"]]
    if G["georef"]:
        pairs.append(["map info", "{Arbitrary, 1, 1, %r, %r, %r, %r}"
                      % (G["X0"], G["Y0"], G["DX"], abs(G["DY"]))])
        cs = crs_for_envi(G.get("wkt"))
        if cs:
            pairs.append(["coordinate system string", "{" + cs + "}"])
    if odt.kind in "fc" or not covers or len(fills) == 1:
        pairs.append(["data ignore value", "nan" if odt.kind in "fc" else str(fill)])
    pairs.append(["band names", "{" + ",\n".join(nm for _, _, nm in bands) + "}"])
    say(f"Zarr -> ENVI (generic): {inp}: {len(rasters)} arrays -> {nb} bands on a "
        f"{ny} x {nx} grid (pixel {G['DX']:g} x {abs(G['DY']):g}), {odt}\n  -> {out_bin}")
    for r in rasters:
        fx, fy = abs(r["geo"][1]) / G["DX"], abs(r["geo"][3]) / abs(G["DY"])
        say(f"    {r['path']}: {r['h']} x {r['w']}"
            + (f"  (upsampled x{fx:g} x {fy:g}, nearest neighbour)" if (fx, fy) != (1, 1) else ""))
    meta = zarr_metadata(inp)
    meta["envi_conversion"] = {
        "target_grid": {k: jsonable(v) for k, v in G.items() if k != "wkt"},
        "bands": [{"band": i + 1, "name": nm, "source_array": r["path"],
                   "leading_index": list(idx),
                   "upsample_x": abs(r["geo"][1]) / G["DX"],
                   "upsample_y": abs(r["geo"][3]) / abs(G["DY"])}
                  for i, (r, idx, nm) in enumerate(bands)],
        "resampling": "nearest", "fill": jsonable(fill)}
    E = write_envi(out_bin, pairs, odt, "bsq", nb, ny, nx)
    with open(os.path.splitext(out_bin)[0] + ".zarr_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    c = a.chunk
    tl = tiles(nb, ny, nx, c, c)

    def work(t):
        b, r0, r1, c0, c1 = t
        r, idx, _ = bands[b]
        E.v[b, r0:r1, c0:c1] = resample_tile(G, r, idx, r0, r1, c0, c1, odt, fill)

    run_tasks(work, tl, a.workers, "write")
    E.mm.flush()
    if check != "none":
        ok, n = check_generic(inp, out_bin, a, full=(check == "full"))
        if not ok:
            sys.exit("  VERIFY FAILED")
    return out_bin


def open_stack(path):
    """(read(b, r0, r1, c0, c1), dtype, ny, nx, (X0, Y0) or None) for the band
    stack in an ENVI file or in a Zarr made by this script."""
    if os.path.isdir(path):
        g = open_zarr_read(path)
        d = g["data"]
        gt = g["spatial_ref"].attrs.get("GeoTransform") \
            if "spatial_ref" in [n for n, _ in g.arrays()] else None
        org = None
        if gt:
            v = [float(x) for x in str(gt).split()]
            org = (v[0], v[3])
        return (lambda b, r0, r1, c0, c1: np.asarray(d[b, r0:r1, c0:c1])), \
            d.dtype, d.shape[1], d.shape[2], org
    E = Envi(path)
    gx = geotransform(E.f)
    return (lambda b, r0, r1, c0, c1: E.v[b, r0:r1, c0:c1]), E.dtype, E.ny, E.nx, \
        ((gx[0][0], gx[0][3]) if gx else None)


def check_generic(zarr_path, target_path, a, full=True):
    """Every source pixel of every source array must appear, bit-identical, at its
    location in the target stack (an ENVI file, or a Zarr made from it). This is
    independent of the resampling code: it maps each source pixel centre forward
    into the target grid."""
    g = open_zarr_read(zarr_path)
    rasters = scan_rasters(g)
    G = plan_grid(rasters)
    read, odt, tny, tnx, org = open_stack(target_path)
    odt = np.dtype(odt)
    if G["georef"] and org:   # use the grid actually written in the target
        G.update(X0=org[0], Y0=org[1])
    bands = [(r, idx) for r in rasters for idx, _ in r["bands"]]
    _, fill = stack_type_fill(rasters)
    ok1, nd1 = True, 0
    if (tny, tnx) != (G["H"], G["W"]):
        say(f"  VERIFY FAILED: target grid {tny} x {tnx}, expected {G['H']} x {G['W']}")
        return False, 0
    # pass 1: EVERY target pixel equals its nearest original pixel (nodata outside)
    tl = tiles(len(bands), tny, tnx, 1024, 1024)
    ck1 = tl if full else sample_tiles(tl)

    def chk1(t):
        b, r0, r1, c0, c1 = t
        r, idx = bands[b]
        exp = resample_tile(G, r, idx, r0, r1, c0, c1, odt.newbyteorder("="), fill)
        return compare(exp, read(b, r0, r1, c0, c1), odt)

    res1 = run_tasks(chk1, ck1, a.workers,
                     f"verify every output pixel ({'all' if full else len(ck1)} tiles)")
    ok1 = all(o for o, _ in res1)
    nd1 = sum(n for _, n in res1)
    # pass 2 (independent of the resampling code): every original pixel, mapped
    # forward from its centre, appears identical in the target
    tasks, b = [], 0
    for r in rasters:
        for idx, _ in r["bands"]:
            for r0 in range(0, r["h"], 1024):
                for c0 in range(0, r["w"], 1024):
                    tasks.append((b, r, idx, r0, min(r0 + 1024, r["h"]), c0, min(c0 + 1024, r["w"])))
            b += 1
    ck = tasks if full else sample_tiles(tasks)

    def chk(t):
        b, r, idx, r0, r1, c0, c1 = t
        x0, dx, y0, dy = r["geo"]
        tx = np.floor((x0 + (np.arange(c0, c1) + 0.5) * dx - G["X0"]) / G["DX"]).astype(np.int64)
        ty = np.floor((y0 + (np.arange(r0, r1) + 0.5) * dy - G["Y0"]) / G["DY"]).astype(np.int64)
        if tx.min() < 0 or ty.min() < 0 or tx.max() >= tnx or ty.max() >= tny:
            return False, 0
        src = np.asarray(r["arr"][idx + (slice(r0, r1), slice(c0, c1))])
        y0_, x0_ = int(ty.min()), int(tx.min())
        win = read(b, y0_, int(ty.max()) + 1, x0_, int(tx.max()) + 1)
        tgt = win[np.ix_(ty - y0_, tx - x0_)]
        return compare(src.astype(odt.newbyteorder("=")), tgt, odt)

    res = run_tasks(chk, ck, a.workers,
                    f"verify every source pixel ({'all' if full else len(ck)} tiles)")
    ok = ok1 and all(o for o, _ in res)
    say(("  verify OK: every output pixel holds its original (nearest-neighbour) value "
         "or nodata, and every original pixel is present, identical, at its location"
         if ok else "  VERIFY FAILED: "
         + ("some output pixels differ from their original values" if not ok1
            else "some original pixels differ"))
        + ("" if full else " (sampled; --verify checks all)"))
    return ok, nd1 + sum(n for _, n in res)


def zarr_to_envi(inp, out_bin, a, check=None):
    check = check or ("full" if a.verify else "sample")
    g = open_zarr_read(inp)
    if is_own_zarr(g):
        return own_zarr_to_envi(inp, out_bin, a, check)
    return generic_zarr_to_envi(inp, out_bin, a, check)


# --------------------------------------------------------------------------- tests
def compare_envi(e1, e2, a):
    A, B = Envi(e1), Envi(e2)
    probs = []
    if (A.nb, A.ny, A.nx) != (B.nb, B.ny, B.nx):
        probs.append(f"shape differs: {(A.nb, A.ny, A.nx)} vs {(B.nb, B.ny, B.nx)}")
        return probs, 0
    if A.dtype != B.dtype:
        probs.append(f"data type differs: {A.dtype} vs {B.dtype}")
    if A.embedded() != B.embedded():
        probs.append("embedded header bytes (before the pixels) differ")
    tl = tiles(A.nb, A.ny, A.nx, 2048, 2048)
    res = run_tasks(lambda t: compare(A.v[t[0], t[1]:t[2], t[3]:t[4]],
                                      B.v[t[0], t[1]:t[2], t[3]:t[4]], A.dtype),
                    tl, a.workers, "compare every pixel")
    bad = [t for t, (ok, _) in zip(tl, res) if not ok]
    if bad:
        probs.append(f"pixel values differ in {len(bad)} of {len(tl)} tiles, e.g. "
                     f"(band, rows, cols) {bad[0]}")
    return probs, sum(n for _, n in res)


def compare_attrs(da, db, where):
    out = []
    for k in sorted(set(da) | set(db)):
        if k in VOLATILE_ATTRS or k == "envi_header_raw":
            continue
        if k not in db:
            out.append(f"{where}: attribute '{k}' missing after round trip")
        elif k not in da:
            out.append(f"{where}: attribute '{k}' only after round trip")
        elif jsonable(da[k]) != jsonable(db[k]):
            out.append(f"{where}: attribute '{k}' differs")
    return out


def du(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(path) for fn in fns)


def drop_intermediate(paths, a, what):
    """Delete the middle product of a round trip (unless --keep-test-files)."""
    if a.keep_test_files:
        return
    paths = [p for p in paths if os.path.exists(p)]
    sz = sum(du(p) for p in paths)
    for p in paths:
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    say(f"  deleted intermediate {what} ({sz / 1e9:.2f} GB freed) before comparing\n")


def test_dir_for(inp, a):
    parent = a.test_dir or os.path.dirname(os.path.abspath(inp.rstrip("/")))
    os.makedirs(parent, exist_ok=True)
    base = os.path.basename(inp.rstrip("/"))
    return tempfile.mkdtemp(prefix=f"{base}_roundtrip_test_", dir=parent)


def report(title, probs, nan_diff):
    say("\n" + "=" * 72)
    if probs:
        say(f"TEST FAILED: {title}")
        for p in probs:
            say("  - " + p)
    else:
        say(f"TEST PASSED: {title}")
    nan_note(nan_diff)
    say("=" * 72)
    return 0 if not probs else 1


def test_envi(inp, a):
    td = test_dir_for(inp, a)
    z, e2 = os.path.join(td, "roundtrip.zarr"), os.path.join(td, "roundtrip.bin")
    say(f"TEST: ENVI -> Zarr -> ENVI, intermediate files in {td}\n")
    try:
        envi_to_zarr(inp, z, a, check="none")
        say("")
        zarr_to_envi(z, e2, a, check="none")
        say("")
        drop_intermediate([z], a, "Zarr")
        A = Envi(inp)
        B = Envi(e2)
        hd = compare_headers(A.pairs, B.pairs)
        say(f"  header: {len(hdr_dict(A.pairs))} fields in input, "
            f"{len(hdr_dict(B.pairs))} in output, {len(hd)} functional differences")
        probs, nd = compare_envi(inp, e2, a)
        probs = [f"header {d}" for d in hd] + probs
        rc = report("every pixel value in the output ENVI file matches the input, and "
                    "the .hdr files are functionally identical (same fields, same values)"
                    if not probs else "ENVI -> Zarr -> ENVI", probs, nd)
        if not probs and not nd:
            say("  (pixel data is bit-for-bit identical, NaN bit patterns included)")
    finally:
        if a.keep_test_files:
            say(f"  kept test files in {td}")
        else:
            shutil.rmtree(td, ignore_errors=True)
    return rc


def test_zarr(inp, a):
    td = test_dir_for(inp, a)
    e, z2 = os.path.join(td, "roundtrip.bin"), os.path.join(td, "roundtrip.zarr")
    fmt = zarr_format_of(inp)
    say(f"TEST: Zarr -> ENVI -> Zarr, intermediate files in {td}\n")
    probs, nd = [], 0
    try:
        own = is_own_zarr(open_zarr_read(inp))
        zarr_to_envi(inp, e, a, check="none")
        say("")
        envi_to_zarr(e, z2, a, zarr_format=fmt, check="none")
        say("")
        eb = os.path.splitext(e)[0]
        drop_intermediate([e, eb + ".hdr", eb + ".zarr_metadata.json"], a, "ENVI")
        g1, g2 = open_zarr_read(inp), open_zarr_read(z2)
        if own:
            d1, d2 = g1["data"], g2["data"]
            if d1.shape != d2.shape or d1.dtype != d2.dtype:
                probs.append(f"data array shape/dtype differ: {d1.shape} {d1.dtype} vs "
                             f"{d2.shape} {d2.dtype}")
            else:
                if d1.chunks != d2.chunks:
                    probs.append(f"chunking differs: {d1.chunks} vs {d2.chunks} "
                                 "(use the same --chunk as the original)")
                tl = tiles(d1.shape[0], d1.shape[1], d1.shape[2], d1.chunks[1], d1.chunks[2])
                res = run_tasks(lambda t: compare(d1[t[0], t[1]:t[2], t[3]:t[4]],
                                                  d2[t[0], t[1]:t[2], t[3]:t[4]], d1.dtype),
                                tl, a.workers, "compare every pixel")
                bad = [t for t, (ok, _) in zip(tl, res) if not ok]
                nd = sum(n for _, n in res)
                if bad:
                    probs.append(f"pixel values differ in {len(bad)} chunks, e.g. {bad[0]}")
            n1 = {p: o for p, k, o, _ in nodes_of(g1)}
            n2 = {p: o for p, k, o, _ in nodes_of(g2)}
            for p in sorted(set(n1) | set(n2)):
                if p not in n2:
                    probs.append(f"{p} missing after round trip")
                elif p not in n1:
                    probs.append(f"{p} only after round trip")
                else:
                    probs += compare_attrs(dict(n1[p].attrs), dict(n2[p].attrs), p)
                    if p in ("/x", "/y", "/band") and not np.array_equal(n1[p][:], n2[p][:]):
                        probs.append(f"{p} coordinate values differ")
            hd = compare_headers(header_pairs(g1.attrs["envi_header_raw"]),
                                 header_pairs(g2.attrs["envi_header_raw"]))
            probs += [f"stored ENVI header {d}" for d in hd]
            title = ("every pixel value and every attribute (except conversion "
                     "time/paths) identical after Zarr -> ENVI -> Zarr")
        else:
            say("  input Zarr was not made by this script: checking that every original "
                "pixel is present, identical, at its location in the final Zarr (arrays "
                "at coarser resolution were upsampled, so the array layout itself cannot "
                "be identical), and that all original metadata is preserved.")
            ok, nd = check_generic(inp, z2, a, full=True)
            if not ok:
                probs.append("some original pixels differ in the final Zarr")
            m1 = zarr_metadata(inp)
            m2 = g2.attrs.get("zarr_source_metadata", {})
            if jsonable(m1["nodes"]) != jsonable(m2.get("nodes")):
                probs.append("original Zarr metadata not preserved in zarr_source_metadata")
            else:
                say(f"  metadata OK: all {len(m1['nodes'])} original groups/arrays' "
                    "attributes and descriptions preserved (attribute zarr_source_metadata)")
            title = ("every source pixel and all metadata preserved through "
                     "Zarr -> ENVI -> Zarr")
        rc = report(title if not probs else "Zarr -> ENVI -> Zarr", probs, nd)
    finally:
        if a.keep_test_files:
            say(f"  kept test files in {td}")
        else:
            shutil.rmtree(td, ignore_errors=True)
    return rc


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="ENVI .bin/.hdr, or a .zarr folder")
    ap.add_argument("output", nargs="?", help="output path (default: derived from input)")
    ap.add_argument("--to-envi", action="store_true", help="force Zarr -> ENVI")
    ap.add_argument("--test", action="store_true",
                    help="round trip (ENVI->Zarr->ENVI or Zarr->ENVI->Zarr) and verify")
    ap.add_argument("--test-dir", help="folder for --test intermediate files")
    ap.add_argument("--keep-test-files", action="store_true")
    ap.add_argument("--chunk", type=int, default=2048,
                    help="spatial chunk size in pixels (default 2048)")
    ap.add_argument("--workers", type=int, default=hw_threads(),
                    help=f"parallel workers (default: all available hardware threads, "
                    f"here {hw_threads()})")
    ap.add_argument("--write-nan-chunks", action="store_true",
                    help="also store chunks that are entirely NaN")
    ap.add_argument("--zarr-format", type=int, choices=(2, 3), default=2,
                    help="Zarr spec version for ENVI -> Zarr (default 2)")
    ap.add_argument("--clevel", type=int, default=3, help="zstd level (default 3)")
    ap.add_argument("--verify", action="store_true",
                    help="check every pixel after converting (default: 32 samples)")
    a = ap.parse_args()
    say(f"[envi2zarr] numpy {NPV}, zarr-python {zarr.__version__}, "
        f"numcodecs {numcodecs.__version__}, {a.workers} workers")

    inp = a.input.rstrip("/")
    is_zarr = a.to_envi or os.path.isdir(inp)
    if a.test:
        if a.output:
            sys.exit("--test takes only an input")
        sys.exit(test_zarr(inp, a) if is_zarr else test_envi(inp, a))
    if is_zarr:
        out = a.output or os.path.splitext(inp)[0] + "_from_zarr.bin"
        if out.endswith(".hdr"):
            out = out[:-4] + ".bin"
        elif not os.path.splitext(out)[1]:
            out += ".bin"
        zarr_to_envi(inp, out, a)
    else:
        b, _ = envi_paths(inp)
        envi_to_zarr(b, a.output or os.path.splitext(b)[0] + ".zarr", a)


if __name__ == "__main__":
    main()
