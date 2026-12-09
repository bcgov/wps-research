#!/usr/bin/env python3
"""20261209 envi2zarr.py: convert an ENVI raster (.bin + .hdr) to Zarr, keeping all metadata.

Usage:
    envi2zarr.py input.bin [output.zarr] [--chunk 2048] [--workers NCPU]
                 [--zarr-format 3] [--clevel 3] [--verify]

Output layout (xarray / rioxarray / GDAL friendly):
    output.zarr/
        data          (band, y, x)  the raster itself, same dtype as the ENVI file
        x             (x,)          easting of pixel centres  [m]
        y             (y,)          northing of pixel centres [m]
        band          (band,)       1..nbands
        spatial_ref   ()            CRS holder: crs_wkt + GeoTransform (CF grid_mapping)

    Root group attributes:
        envi_header_raw   the .hdr file, verbatim (lossless)
        envi_header       every header field, parsed ({...} lists become JSON lists)
    'data' attributes: band_names, _FillValue/nodata, grid_mapping, _CRS (GDAL), etc.

Reads the .bin through a memory map. Work is split into one task per output
chunk (default 2048x2048 float32 = 16 MB), so RAM use is roughly
workers x 2 x chunk size (~16 GB at 512 workers), not the file size.
Compression is LOSSLESS: Blosc container, zstd codec, byte-shuffle filter.
Shuffle only reorders bytes before zstd; decompression returns the exact bytes.
Chunks that are entirely nodata (NaN) are not written at all (they read back as
NaN); use --write-nan-chunks to store them too (bit-exact NaN payloads).

Default workers = number of hardware threads available to this process
(os.sched_getaffinity, i.e. respects taskset/cgroup limits; falls back to
os.cpu_count()).
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore", message="Consolidated metadata")
from concurrent.futures import ThreadPoolExecutor, as_completed


import importlib
import site

# numpy is NEVER installed or upgraded by this script.
import numpy as np
NPV = np.__version__
NP2 = int(NPV.split(".")[0]) >= 2


def _purge(*mods):
    for k in list(sys.modules):
        if any(k == m or k.startswith(m + ".") for m in mods):
            del sys.modules[k]


def _pip(*reqs):
    """pip install into this interpreter, pinning numpy to the version already
    installed so pip can never upgrade/downgrade it (it fails instead)."""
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

# ENVI 'data type' code -> numpy dtype (without byte order)
ENVI_DTYPE = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 6: "c8", 9: "c16",
              12: "u2", 13: "u4", 14: "i8", 15: "u8"}


# --------------------------------------------------------------------------- header
def read_header(hdr_path):
    """Return (raw_text, dict). Brace values {a, b, c} -> list of strings;
    'band names' style lists keep embedded spaces; WKT strings are kept whole."""
    raw = open(hdr_path, "r", errors="replace").read()
    text = raw.replace("\r\n", "\n")
    if not text.lstrip().startswith("ENVI"):
        raise ValueError(f"{hdr_path}: not an ENVI header")
    fields, i, n = {}, text.index("ENVI") + 4, len(text)
    while i < n:
        eq = text.find("=", i)
        if eq < 0:
            break
        key = text[i:eq].strip().lower()
        j = eq + 1
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == "{":           # brace value, may span lines, may nest
            depth, k = 0, j
            while k < n:
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            value = text[j:k + 1]
            i = k + 1
        else:
            k = text.find("\n", j)
            k = n if k < 0 else k
            value = text[j:k].strip()
            i = k + 1
        if key:
            fields[key] = value
        # skip to next line start
        nl = text.find("\n", i)
        if nl >= 0 and text[i:nl].strip() == "":
            i = nl + 1
    return raw, fields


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
    """JSON-friendly version of every header field (lossless alongside the raw text)."""
    out = {}
    for k, v in fields.items():
        if k == "coordinate system string":
            out[k] = v.strip()[1:-1].strip() if v.strip().startswith("{") else v
        elif v.strip().startswith("{"):
            out[k] = brace_list(v)
        else:
            out[k] = v
    return out


def geotransform(fields, nx, ny):
    """GDAL geotransform from ENVI 'map info'. ENVI ref pixel is 1-based and
    (1,1) is the upper-left CORNER of the upper-left pixel."""
    if "map info" not in fields:
        return None
    mi = brace_list(fields["map info"])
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
        return (x0, dx * c, dy * s, y0, dx * s, -dy * c), rot
    return (x0, dx, 0.0, y0, 0.0, -dy), 0.0


def hw_threads():
    """Hardware threads this process may run on (512 on heartofgold)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="ENVI .bin (the .hdr is found next to it)")
    ap.add_argument("output", nargs="?", help="output .zarr directory "
                    "(default: input name with .zarr)")
    ap.add_argument("--chunk", type=int, default=2048,
                    help="spatial chunk size in pixels (default 2048; band chunk is 1)")
    ap.add_argument("--workers", type=int, default=hw_threads(),
                    help=f"parallel chunk writers (default: all available hardware "
                    f"threads, here {hw_threads()})")
    ap.add_argument("--write-nan-chunks", action="store_true",
                    help="also store chunks that are entirely NaN (bigger output, "
                    "but NaN bit patterns are preserved exactly everywhere)")
    ap.add_argument("--zarr-format", type=int, choices=(2, 3), default=2,
                    help="Zarr spec version (default 2: widest reader support; "
                    "3 needs zarr-python>=3, i.e. numpy>=2)")
    ap.add_argument("--clevel", type=int, default=3, help="zstd level (default 3)")
    ap.add_argument("--verify", action="store_true",
                    help="re-read the whole output and compare bit-for-bit with input "
                    "(default: spot-check 32 random windows)")
    a = ap.parse_args()
    if a.zarr_format == 3 and not ZV3:
        sys.exit(f"--zarr-format 3 needs zarr-python>=3, which needs numpy>=2 "
                 f"(you have numpy {NPV}, zarr {zarr.__version__}). Use --zarr-format 2.")
    print(f"[envi2zarr] numpy {NPV}, zarr-python {zarr.__version__}, "
          f"numcodecs {numcodecs.__version__}")

    binp = a.input
    hdr = os.path.splitext(binp)[0] + ".hdr"
    if not os.path.exists(hdr):
        hdr = binp + ".hdr"
    out = a.output or os.path.splitext(binp)[0] + ".zarr"
    if os.path.exists(out):
        sys.exit(f"output exists: {out} (remove it first)")

    raw, f = read_header(hdr)
    nx, ny, nb = int(f["samples"]), int(f["lines"]), int(f.get("bands", 1))
    code = int(f["data type"])
    endian = ">" if int(f.get("byte order", 0)) == 1 else "<"
    dtype = np.dtype(endian + ENVI_DTYPE[code])
    offset = int(f.get("header offset", 0))
    inter = f.get("interleave", "bsq").strip().lower()

    need = offset + nx * ny * nb * dtype.itemsize
    have = os.path.getsize(binp)
    if have < need:
        sys.exit(f"{binp}: {have} bytes, header implies {need}")

    if inter == "bsq":
        mm = np.memmap(binp, dtype, "r", offset, (nb, ny, nx))
        strip = lambda b, r0, r1: mm[b, r0:r1, :]
    elif inter == "bil":
        mm = np.memmap(binp, dtype, "r", offset, (ny, nb, nx))
        strip = lambda b, r0, r1: mm[r0:r1, b, :]
    elif inter == "bip":
        mm = np.memmap(binp, dtype, "r", offset, (ny, nx, nb))
        strip = lambda b, r0, r1: mm[r0:r1, :, b]
    else:
        sys.exit(f"unsupported interleave: {inter}")

    out_dtype = dtype.newbyteorder("=")   # store native order; values unchanged

    # nodata
    fill = None
    if "data ignore value" in f:
        s = f["data ignore value"].strip().lower()
        fill = float("nan") if s == "nan" else float(s)
        if out_dtype.kind in "iu":
            fill = int(fill)
    zfill = fill if fill is not None else (float("nan") if out_dtype.kind == "f" else 0)

    gt_rot = geotransform(f, nx, ny)
    wkt = None
    if "coordinate system string" in f:
        wkt = f["coordinate system string"].strip()
        if wkt.startswith("{"):
            wkt = wkt[1:-1].strip()

    band_names = brace_list(f["band names"]) if "band names" in f else \
        [f"Band {i + 1}" for i in range(nb)]
    hdr_parsed = parsed_header(f)

    # ---- codecs
    c = min(a.chunk, ny, nx)
    chunks = (1, min(a.chunk, ny), min(a.chunk, nx))
    if a.zarr_format == 3:
        comp = zarr.codecs.BloscCodec(cname="zstd", clevel=a.clevel,
                                      shuffle="shuffle", typesize=out_dtype.itemsize)
    else:
        comp = numcodecs.Blosc(cname="zstd", clevel=a.clevel,
                               shuffle=numcodecs.Blosc.SHUFFLE)

    if ZV3:
        zarr.config.set({"async.concurrency": max(16, a.workers * 2),
                         "threading.max_workers": a.workers,
                         "array.write_empty_chunks": a.write_nan_chunks})
        g = zarr.open_group(out, mode="w", zarr_format=a.zarr_format)
    else:
        g = zarr.open_group(out, mode="w")

    def mk(name, shape, chunks_, dt, dims, fill_value, compressors=None):
        if ZV3:
            kw = dict(name=name, shape=shape, chunks=chunks_, dtype=dt,
                      fill_value=fill_value)
            if compressors is not None:
                kw["compressors"] = compressors
            if a.zarr_format == 3:
                kw["dimension_names"] = dims
            arr = g.create_array(**kw)
        else:  # zarr-python 2.x
            kw = dict(shape=shape, chunks=chunks_ if shape else True, dtype=dt,
                      fill_value=fill_value, write_empty_chunks=a.write_nan_chunks)
            if compressors is not None:
                kw["compressor"] = compressors
            arr = g.create_dataset(name, **kw)
        if a.zarr_format == 2:
            arr.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        return arr

    # ---- root attrs
    g.attrs.update({
        "source_file": os.path.abspath(binp),
        "source_header": os.path.abspath(hdr),
        "converter": "envi_to_zarr_claude_v3.py",
        "converted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "envi_header_raw": raw,
        "envi_header": hdr_parsed,
        "Conventions": "CF-1.8",
    })

    # ---- coordinates
    if gt_rot is not None:
        gt, rot = gt_rot
        if rot:
            print(f"warning: map info has rotation={rot}; x/y coordinates are "
                  "written for the unrotated grid, use GeoTransform for exact geo.",
                  file=sys.stderr)
        mi = brace_list(f["map info"])
        dx, dy = float(mi[5]), float(mi[6])
        x = gt[0] + (np.arange(nx) + 0.5) * dx
        y = gt[3] - (np.arange(ny) + 0.5) * dy
        ax = mk("x", (nx,), (nx,), "f8", ("x",), float("nan"))
        ax[:] = x
        ax.attrs.update({"standard_name": "projection_x_coordinate",
                         "long_name": "x coordinate of projection (pixel centre)",
                         "units": "metre", "axis": "X"})
        ay = mk("y", (ny,), (ny,), "f8", ("y",), float("nan"))
        ay[:] = y
        ay.attrs.update({"standard_name": "projection_y_coordinate",
                         "long_name": "y coordinate of projection (pixel centre)",
                         "units": "metre", "axis": "Y"})
    abd = mk("band", (nb,), (nb,), "i4", ("band",), 0)
    abd[:] = np.arange(1, nb + 1, dtype="i4")
    abd.attrs["band_names"] = band_names

    sr = mk("spatial_ref", (), (), "i4", (), 0)
    sr_attrs = {}
    if wkt:
        sr_attrs.update({"crs_wkt": wkt, "spatial_ref": wkt})
    if gt_rot is not None:
        sr_attrs["GeoTransform"] = " ".join(repr(float(v)) for v in gt_rot[0])
    try:  # optional: richer CRS info if pyproj is around (not required)
        import pyproj
        crs = pyproj.CRS.from_wkt(wkt)
        sr_attrs.update(crs.to_cf())
        sr_attrs["crs_wkt"] = crs.to_wkt()      # WKT2
        sr_attrs["esri_wkt"] = wkt               # original, unchanged
        epsg = crs.to_epsg(min_confidence=70)
        if epsg:
            sr_attrs["epsg"] = epsg
    except Exception:
        pass
    sr.attrs.update(sr_attrs)

    # ---- main array
    data = mk("data", (nb, ny, nx), chunks, out_dtype, ("band", "y", "x"), zfill,
              compressors=comp)
    dattrs = {
        "grid_mapping": "spatial_ref",
        "coordinates": "spatial_ref",
        "band_names": band_names,
        "long_name": "; ".join(band_names),
        "envi_data_type": code,
        "envi_interleave_source": inter,
    }
    if fill is not None:
        dattrs["nodata"] = fill if not (isinstance(fill, float) and math.isnan(fill)) else "nan"
    if wkt:
        dattrs["_CRS"] = {"wkt": wkt}           # GDAL Zarr driver reads this
    for k_env, k_out in (("data gain values", "envi_gain"),
                         ("data offset values", "envi_offset")):
        if k_env in f:
            dattrs[k_out] = [float(v) for v in brace_list(f[k_env])]
    data.attrs.update(dattrs)

    # ---- copy pixels: one task per output chunk, so every chunk is written by
    # exactly one task (no races) and per-task memory is one chunk.
    # Blosc's own internal threads are switched off: our worker threads already
    # saturate the cores, and nested threading just adds contention.
    numcodecs.blosc.use_threads = False
    ch, cw = chunks[1], chunks[2]
    tasks = [(b, r0, min(r0 + ch, ny), c0, min(c0 + cw, nx))
             for b in range(nb) for r0 in range(0, ny, ch) for c0 in range(0, nx, cw)]
    t0, done, total = time.time(), 0, len(tasks)
    gb_total = nx * ny * nb * dtype.itemsize / 1e9
    print(f"{binp}: {nb} x {ny} x {nx} {dtype} {inter} ({gb_total:.1f} GB) -> {out} "
          f"[zarr v{a.zarr_format}, chunks {chunks}, {a.workers} workers]")

    def work(t):
        b, r0, r1, c0, c1 = t
        blk = np.ascontiguousarray(strip(b, r0, r1)[:, c0:c1], dtype=out_dtype)
        data[b, r0:r1, c0:c1] = blk
        return t

    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(work, t) for t in tasks]):
            fut.result()
            done += 1
            if done % max(1, total // 200) == 0 or done == total:
                el = time.time() - t0
                rate = gb_total * done / total / el
                eta = el * (total - done) / done
                print(f"\r  {done}/{total} chunks  {100 * done / total:5.1f}%  "
                      f"{rate:.2f} GB/s  ETA {eta / 60:.1f} min   ", end="", flush=True)
    el = time.time() - t0
    print(f"\n  copy done in {el / 60:.1f} min ({gb_total / el:.2f} GB/s average)")

    zarr.consolidate_metadata(out)

    # ---- verify
    r = zarr.open_group(out, mode="r")["data"]
    ubits = np.dtype(f"u{out_dtype.itemsize}")

    def compare(src, dst):
        """Return (ok, n_nan_pattern_diffs). Floats: every non-NaN value must be
        bit-identical and NaN must be in exactly the same pixels; NaNs whose bit
        pattern (sign/payload) differs are counted, not failed."""
        x = np.ascontiguousarray(src, dtype=out_dtype)
        y = np.ascontiguousarray(dst, dtype=out_dtype)
        if out_dtype.kind == "f":
            xn, yn = np.isnan(x), np.isnan(y)
            if not np.array_equal(xn, yn):
                return False, 0
            xb, yb = x.view(ubits), y.view(ubits)
            ok = np.array_equal(xb[~xn], yb[~xn])
            return ok, int(np.count_nonzero(xb[xn] != yb[xn]))
        if out_dtype.kind == "c":
            return np.array_equal(x, y, equal_nan=True), 0
        return np.array_equal(x, y), 0
    if a.verify:
        print("  verifying all pixels ...")
        def chk(t):
            b, r0, r1, c0, c1 = t
            return compare(strip(b, r0, r1)[:, c0:c1], r[b, r0:r1, c0:c1])
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(chk, tasks))
        bad = [t for t, (ok, _) in zip(tasks, res) if not ok]
        nan_diff = sum(n for _, n in res)
    else:
        rng, bad, nan_diff = random.Random(0), [], 0
        for _ in range(32):
            b = rng.randrange(nb)
            h, w = min(512, ny), min(512, nx)
            r0, c0 = rng.randrange(ny - h + 1), rng.randrange(nx - w + 1)
            ok, n = compare(strip(b, r0, r0 + h)[:, c0:c0 + w], r[b, r0:r0 + h, c0:c0 + w])
            nan_diff += n
            if not ok:
                bad.append((b, r0, c0))
    if bad:
        sys.exit(f"  VERIFY FAILED at {len(bad)} locations, e.g. {bad[:3]}")
    print("  verify OK: lossless - every non-NaN value bit-identical, NaN in exactly "
          "the same pixels" + ("" if a.verify else
                               "\n    (checked 32 random 512x512 windows; "
                               "use --verify to check every pixel)"))
    if nan_diff:
        print(f"  note: {nan_diff} NaN pixels came back with a different NaN bit pattern "
              "(e.g. -nan 0xFFC00000 -> standard NaN 0x7FC00000). They are still NaN; "
              "this happens because all-NaN chunks are not stored. Use "
              "--write-nan-chunks if you need NaN bit patterns preserved too.")

    sz = sum(os.path.getsize(os.path.join(dp, fn))
             for dp, _, fns in os.walk(out) for fn in fns)
    print(f"  output size {sz / 1e9:.1f} GB ({100 * sz / have:.0f}% of input)")


if __name__ == "__main__":
    main()
