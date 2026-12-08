"""Fetch only the parts of a mirror zip that an L2 build reads.

The mirror's L2A zips are ~1 GB each and STORED (uncompressed), so any
member can be read with HTTP range requests. An L2 build reads four
bands (B12, B11, B09, B08) plus the product and tile metadata -- about a
sixth of the archive. Those members are written on the ramdisk under
their original relative paths:

    /ram/s2_mirror/<scene id>/<scene>.SAFE/MTD_MSIL2A.xml
    /ram/s2_mirror/<scene id>/<scene>.SAFE/GRANULE/.../MTD_TL.xml
    /ram/s2_mirror/<scene id>/<scene>.SAFE/GRANULE/.../IMG_DATA/R20m/..._B12_20m.jp2
    ...

so GDAL's SENTINEL2 driver opens them exactly as it opens a local zip
(bands it cannot find are skipped). A bundle is reference-counted and
deleted when its last user releases it: nothing is kept once the
composite has been built.
"""

import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

S3_BASE_URL = 'https://sentinel-products-ca-mirror.s3.amazonaws.com'
SUBDIR = 's2_mirror'
CHUNK = 8 * 1024 * 1024
SCENE_PARALLEL = 16
GLOBAL_CONNECTIONS = 32
RETRIES = 4
TIMEOUT_S = 60
TAIL_BYTES = 128 * 1024

WANTED_SUFFIXES = ('_B12_20m.jp2', '_B11_20m.jp2', '_B09_60m.jp2',
                   '_B08_10m.jp2')
WANTED_BASENAMES = ('MTD_MSIL2A.xml', 'MTD_TL.xml')

_conn_sem = threading.BoundedSemaphore(GLOBAL_CONNECTIONS)
_lock = threading.Lock()
_scene_locks = {}
_refs = {}


class FetchError(RuntimeError):
    pass


def ram_root() -> str:
    try:
        from .aoi_stack import RAM_DIR
    except Exception:
        RAM_DIR = '/ram'
    if os.path.isdir(RAM_DIR) and os.access(RAM_DIR, os.W_OK):
        return os.path.join(RAM_DIR, SUBDIR)
    return os.path.join(tempfile.gettempdir(), SUBDIR)


def bundle_dir(sid: str) -> str:
    return os.path.join(ram_root(), sid)


# ------------------------------------------------------------ HTTP range

def _get_range(url: str, start: int, end: int = None, etag: str = '',
               suffix: int = 0):
    """(body, headers) for bytes start..end inclusive (or the last
    *suffix* bytes), retried; the length is checked."""
    rng = f'bytes=-{suffix}' if suffix else f'bytes={start}-{end}'
    hdrs = {'Range': rng}
    if etag:
        hdrs['If-Match'] = f'"{etag}"'
    last = None
    for attempt in range(RETRIES):
        try:
            with _conn_sem:
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                    if r.status != 206:
                        raise FetchError(f'HTTP {r.status} for a range '
                                         f'request')
                    body = r.read()
                    headers = dict(r.headers.items())
            if not suffix and len(body) != end - start + 1:
                raise FetchError(f'short read: {len(body)} of '
                                 f'{end - start + 1} bytes')
            return body, headers
        except urllib.error.HTTPError as exc:
            if exc.code == 412:
                raise FetchError('the zip changed on the mirror while '
                                 'it was being read')
            last = exc
        except Exception as exc:
            last = exc
        time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    raise FetchError(f'range {rng} failed: {type(last).__name__}: {last}')


class _RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote object, for zipfile."""

    def __init__(self, url, size, etag, tail):
        self._url, self._size, self._etag = url, size, etag
        self._pos = 0
        self._cache = (size - len(tail), tail)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, off, whence=0):
        if whence == 0:
            self._pos = off
        elif whence == 1:
            self._pos += off
        else:
            self._pos = self._size + off
        self._pos = max(0, self._pos)
        return self._pos

    def read(self, n=-1):
        if self._pos >= self._size:
            return b''
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(n, self._size - self._pos)
        c0, cb = self._cache
        if c0 <= self._pos and self._pos + n <= c0 + len(cb):
            out = cb[self._pos - c0:self._pos - c0 + n]
        else:
            want = max(n, 64 * 1024)
            end = min(self._size, self._pos + want) - 1
            body, _h = _get_range(self._url, self._pos, end, self._etag)
            self._cache = (self._pos, body)
            out = body[:n]
        self._pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def _safe_rel(name: str) -> str:
    """Member name as a relative path, or '' if it could escape."""
    rel = os.path.normpath(name.replace('\\', '/'))
    if rel.startswith('/') or rel == '..' or rel.startswith('../') or \
            os.path.isabs(rel) or ':' in rel:
        return ''
    return rel


def _wanted(name: str) -> bool:
    base = name.rsplit('/', 1)[-1]
    return base in WANTED_BASENAMES or base.endswith(WANTED_SUFFIXES)


def _fetch_member(url, etag, info, dest, pool):
    """Write one member to *dest*, verified by size and CRC-32."""
    hdr, _h = _get_range(url, info.header_offset,
                         info.header_offset + 29, etag)
    if hdr[:4] != b'PK\x03\x04':
        raise FetchError(f'{info.filename}: bad local header')
    n_name = int.from_bytes(hdr[26:28], 'little')
    n_extra = int.from_bytes(hdr[28:30], 'little')
    data_off = info.header_offset + 30 + n_name + n_extra
    csize = info.compress_size
    part = dest + '.part'
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    raw = part if info.compress_type == zipfile.ZIP_STORED else part + '.z'
    with open(raw, 'wb') as f:
        f.truncate(csize)
    spans = [(a, min(csize, a + CHUNK) - 1) for a in range(0, csize, CHUNK)]

    def _one(span):
        a, b = span
        body, _hh = _get_range(url, data_off + a, data_off + b, etag)
        fd = os.open(raw, os.O_WRONLY)
        try:
            os.pwrite(fd, body, a)
        finally:
            os.close(fd)
        return len(body)

    got = sum(pool.map(_one, spans)) if spans else 0
    if got != csize:
        raise FetchError(f'{info.filename}: {got} of {csize} bytes')
    if raw != part:
        if info.compress_type != zipfile.ZIP_DEFLATED:
            raise FetchError(f'{info.filename}: unsupported compression '
                             f'{info.compress_type}')
        dec = zlib.decompressobj(-15)
        with open(raw, 'rb') as fi, open(part, 'wb') as fo:
            while True:
                blk = fi.read(1 << 20)
                if not blk:
                    break
                fo.write(dec.decompress(blk))
            fo.write(dec.flush())
        os.remove(raw)
    crc = 0
    with open(part, 'rb') as f:
        while True:
            blk = f.read(CHUNK)
            if not blk:
                break
            crc = zlib.crc32(blk, crc)
    if os.path.getsize(part) != info.file_size or \
            (crc & 0xFFFFFFFF) != info.CRC:
        raise FetchError(f'{info.filename}: size/CRC check failed')
    os.replace(part, dest)
    return info.file_size


def _download(sid: str, key: str, out_dir: str, log=None) -> dict:
    url = f'{S3_BASE_URL}/{key}'
    t0 = time.time()
    tail, headers = _get_range(url, 0, suffix=TAIL_BYTES)
    cr = headers.get('Content-Range') or headers.get('content-range') or ''
    try:
        size = int(cr.rsplit('/', 1)[-1])
    except ValueError:
        raise FetchError(f'no object size in Content-Range {cr!r}')
    etag = (headers.get('ETag') or headers.get('etag') or '').strip('"')
    zf = zipfile.ZipFile(_RangeFile(url, size, etag, tail))
    members = [i for i in zf.infolist() if _wanted(i.filename)]
    bands = [i for i in members if i.filename.endswith(WANTED_SUFFIXES)]
    if not any(i.filename.endswith('MTD_MSIL2A.xml') for i in members) \
            or len(bands) < len(WANTED_SUFFIXES):
        raise FetchError(f'{sid}: the zip lacks the expected bands or '
                         f'metadata ({len(bands)} band file(s))')
    total = 0
    with ThreadPoolExecutor(max_workers=SCENE_PARALLEL) as pool:
        for info in sorted(members, key=lambda i: i.file_size):
            rel = _safe_rel(info.filename)
            if not rel:
                raise FetchError(f'unsafe member name {info.filename!r}')
            dest = os.path.join(out_dir, rel)
            if os.path.commonpath([os.path.abspath(dest),
                                   os.path.abspath(out_dir)]) != \
                    os.path.abspath(out_dir):
                raise FetchError(f'unsafe member name {info.filename!r}')
            total += _fetch_member(url, etag, info, dest, pool)
    mtd = [i.filename for i in members
           if i.filename.endswith('MTD_MSIL2A.xml')]
    mtd.sort(key=len)
    meta = {'scene': sid, 'key': key, 'etag': etag, 'zip_bytes': size,
            'bytes': total, 'members': [i.filename for i in members],
            'mtd': mtd[0], 'fetched_at': time.time(),
            'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, 'bundle.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f)
    if log:
        log(f'fetched {total / 1048576:.0f} MB of {size / 1048576:.0f} MB '
            f'in {meta["seconds"]:.0f}s')
    return meta


def _bundle_ok(out_dir: str):
    p = os.path.join(out_dir, 'bundle.json')
    try:
        with open(p, encoding='utf-8') as f:
            meta = json.load(f)
        for m in meta.get('members') or []:
            if not os.path.isfile(os.path.join(out_dir, _safe_rel(m))):
                return None
        return meta
    except (OSError, ValueError):
        return None


def acquire(sid: str, key: str, log=None) -> str:
    """Path of the scene's MTD_MSIL2A.xml on the ramdisk, fetching the
    needed members first. Pair every call with release(sid)."""
    with _lock:
        lk = _scene_locks.setdefault(sid, threading.Lock())
    with lk:
        out_dir = bundle_dir(sid)
        meta = _bundle_ok(out_dir)
        if meta is None:
            shutil.rmtree(out_dir, ignore_errors=True)
            os.makedirs(out_dir, exist_ok=True)
            try:
                meta = _download(sid, key, out_dir, log)
            except Exception:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise
        with _lock:
            _refs[sid] = _refs.get(sid, 0) + 1
        return os.path.join(out_dir, _safe_rel(meta['mtd']))


def release(sid: str) -> None:
    """Drop one reference; the bundle is deleted with the last one."""
    with _lock:
        lk = _scene_locks.setdefault(sid, threading.Lock())
    with lk:
        with _lock:
            n = _refs.get(sid, 0) - 1
            if n > 0:
                _refs[sid] = n
                return
            _refs.pop(sid, None)
        shutil.rmtree(bundle_dir(sid), ignore_errors=True)


def cleanup_stale() -> int:
    """Remove bundles left by an earlier run (nothing references them)."""
    root = ram_root()
    n = 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in names:
        with _lock:
            if _refs.get(name):
                continue
        p = os.path.join(root, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    if n:
        sys.stderr.write(f'[s2_fetch] removed {n} stale scene bundle(s) '
                         f'from {root}\n')
    return n
