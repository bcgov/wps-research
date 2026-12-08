"""Index of the Sentinel-2 L2A scenes on the Canadian AWS mirror.

The mirror (``sentinel-products-ca-mirror``, anonymous S3) stores L2A
products by sensing day: ``Sentinel-2/S2MSI2A/yyyy/mm/dd/<scene>.zip``.
This module keeps a persistent index of those day folders, restricted
to BC tiles, one JSON file per day:

    <out_root>/.s2_mirror/L2A/<yyyy>/<yyyymmdd>.json

keyed by scene ID (the zip name without ``.zip``). Each scene carries
its tile, size, ETag and, once read, its cloud percentage. A day is
listed with one request; a day at least RECENT_DAYS old does not change
and is not listed again.

All work against the mirror runs on one server-wide queue, newest day
first, served by a fixed pool of workers. Interactive requests (the
Date select menu) outrank fire-creation prefetch, which outranks the
province-wide metadata query.

The single-file cloud cache this replaces
(``<year>_mapping_results/.cloud_cover/cloud_cover.json``) is imported
once, read-only, and left where it is.
"""

import glob
import heapq
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

BUCKET = 'sentinel-products-ca-mirror'
S3_BASE_URL = f'https://{BUCKET}.s3.amazonaws.com'
L2A_PREFIX = 'Sentinel-2/S2MSI2A'
FLOOR_DATE = '20230101'
INDEX_VERSION = 1
LEGACY_CACHE_VERSION = 2

CLS_INTERACTIVE = 0
CLS_BACKGROUND = 1
CLS_CRAWL = 2

RECENT_DAYS = 2
RECENT_RELIST_S = 30 * 60
LIST_RETRY_S = 5 * 60
CLOUD_RETRY_S = 60 * 60
LIST_TIMEOUT_S = 30
AUTO_UPDATE_EVERY_S = 6 * 3600
# Bands an L2 recent build fetches, as a share of the whole zip.
BAND_FRACTION_EST = 0.17

_SCENE_RE = re.compile(
    r'^(S2[A-Z])_MSIL2A_(\d{8}T\d{6})_N\d{4}_R\d{3}_'
    r'(T[0-9]{2}[A-Z]{3})_(\d{8}T\d{6})$', re.IGNORECASE)

try:
    from .state import CLOUD_COVER_WORKERS as N_WORKERS
except Exception:
    N_WORKERS = 8

_root = ''
_lock = threading.RLock()
_cv = threading.Condition(_lock)
_cache = OrderedDict()          # day -> record
_dirty = set()
_heap = []
_seq = itertools.count()
_queued = {}                    # job -> class
_running = {}                   # job -> class
_list_jobs = {}                 # day -> queued/running list jobs
_cloud_jobs = {}                # (day, tile) -> queued/running cloud jobs
_interest = {}                  # day -> {tile: class}, cloud wanted once listed
_crawl_days = set()
_workers = []
_threads_started = set()
_listing_locks = {}
_bc_tiles = None
_requests = {}                  # progress key -> request record
_state = None
_log_lock = threading.Lock()


# ------------------------------------------------------------- helpers

def canon_tile(tile) -> str:
    """'10UFB' or 't10ufb' -> 'T10UFB'."""
    t = str(tile or '').strip().upper()
    if re.fullmatch(r'[0-9]{2}[A-Z]{3}', t):
        return 'T' + t
    return t


def parse_scene(sid: str):
    """Fields of an L2A scene ID, or None if it is not one."""
    m = _SCENE_RE.match(str(sid or ''))
    if not m:
        return None
    return {'sat': m.group(1).upper(), 'sensing': m.group(2).upper(),
            'tile': m.group(3).upper(), 'proc': m.group(4).upper()}


def today_utc() -> str:
    return datetime.now(timezone.utc).strftime('%Y%m%d')


def _shift(day: str, n: int) -> str:
    d = datetime.strptime(day, '%Y%m%d') + timedelta(days=n)
    return d.strftime('%Y%m%d')


def _days_desc(start: str, end: str) -> list:
    """Days from *start* down to *end*, inclusive."""
    out = []
    if not start or not end or start < end:
        return out
    d = datetime.strptime(start, '%Y%m%d')
    stop = datetime.strptime(end, '%Y%m%d')
    while d >= stop:
        out.append(d.strftime('%Y%m%d'))
        d -= timedelta(days=1)
    return out


def all_days(floor: str = FLOOR_DATE) -> list:
    """Every day from today back to *floor*, newest first."""
    return _days_desc(today_utc(), floor)


def parse_cloud_xml(xml_text: str) -> float:
    root = ET.fromstring(xml_text)
    for path in ('.//CLOUDY_PIXEL_PERCENTAGE',
                 './/{*}CLOUDY_PIXEL_PERCENTAGE',
                 './/Cloud_Coverage_Assessment',
                 './/{*}Cloud_Coverage_Assessment'):
        el = root.find(path)
        if el is not None and el.text:
            return float(el.text)
    raise RuntimeError('CLOUDY_PIXEL_PERCENTAGE not found')


def _bc() -> set:
    """BC tile IDs ('T10UFB'), or an empty set meaning 'no filter'."""
    global _bc_tiles
    if _bc_tiles is not None:
        return _bc_tiles
    tiles = set()
    try:
        from .l2_recent import all_bc_tiles
        tiles |= {canon_tile(t) for t in all_bc_tiles()}
    except Exception as exc:
        sys.stderr.write(f'[s2_mirror] BC tile shapefile unreadable: '
                         f'{exc}\n')
    try:
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        gid_py = os.path.normpath(
            os.path.join(here, '..', '..', '..', 'py', 'gid.py'))
        if os.path.isfile(gid_py):
            spec = importlib.util.spec_from_file_location(
                '_wps_gid', gid_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tiles |= {canon_tile(t) for t in mod.bc()}
    except Exception as exc:
        sys.stderr.write(f'[s2_mirror] gid.bc() unavailable: {exc}\n')
    _bc_tiles = tiles
    return _bc_tiles


# ---------------------------------------------------------- root/state

def init(shared_root: str, log=None) -> None:
    """Point the index at <shared_root>/.s2_mirror and import the old
    single-file cloud cache(s) found under that root."""
    global _root
    if not shared_root:
        return
    root = os.path.join(shared_root, '.s2_mirror')
    with _lock:
        if _root == root:
            return
        _root = root
        os.makedirs(os.path.join(root, 'L2A'), exist_ok=True)
    legacy = sorted(glob.glob(os.path.join(
        shared_root, '*_mapping_results', '.cloud_cover',
        'cloud_cover.json')))
    try:
        n = import_legacy(legacy)
        msg = (f'[s2_mirror] index at {root}; imported {n} cloud figure(s) '
               f'from {len(legacy)} older cache file(s)')
    except Exception as exc:
        msg = f'[s2_mirror] legacy cloud cache not imported: {exc}'
    sys.stderr.write(msg + '\n')
    if log:
        try:
            log(msg)
        except Exception:
            pass
    _ensure_threads()


def ensure_root_from_cache_root(cache_root: str) -> None:
    """Fallback when init() was not called: cache_root is
    <out_root>/<year>_mapping_results/.cloud_cover."""
    if _root or not cache_root:
        return
    shared = os.path.dirname(os.path.dirname(os.path.abspath(cache_root)))
    init(shared)


def index_root() -> str:
    return _root


def _state_path() -> str:
    return os.path.join(_root, 'state.json') if _root else ''


def _load_state() -> dict:
    global _state
    with _lock:
        if _state is None:
            _state = {}
            p = _state_path()
            if p and os.path.isfile(p):
                try:
                    with open(p, encoding='utf-8') as f:
                        v = json.load(f)
                    if isinstance(v, dict):
                        _state = v
                except (OSError, ValueError) as exc:
                    sys.stderr.write(f'[s2_mirror] {p} unreadable: {exc}\n')
        return _state


def _save_state() -> None:
    p = _state_path()
    if not p:
        return
    with _lock:
        text = json.dumps(_load_state(), indent=1)
    _atomic_write(p, text)


def _atomic_write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}_{threading.get_ident()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)


# ------------------------------------------------------ day records

def _day_path(day: str) -> str:
    return os.path.join(_root, 'L2A', day[:4], f'{day}.json')


def _new_record(day: str) -> dict:
    return {'version': INDEX_VERSION, 'day': day, 'listed_at': 0,
            'complete': False, 'list_error': '', 'list_error_at': 0,
            'scenes': {}, 'legacy_tile_cloud': {}}


def _load_record(day: str):
    if not _root:
        return None
    p = _day_path(day)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding='utf-8') as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or not isinstance(
                rec.get('scenes', {}), dict):
            raise ValueError('not an index record')
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'[s2_mirror] {p} unreadable ({exc}); set '
                         f'aside as .bad\n')
        try:
            os.replace(p, p + '.bad')
        except OSError:
            pass
        return None
    base = _new_record(day)
    base.update(rec)
    return base


def _get(day: str, create: bool = False):
    """The record for *day* (caller holds _lock)."""
    rec = _cache.get(day)
    if rec is not None:
        _cache.move_to_end(day)
        return rec
    rec = _load_record(day)
    if rec is None and create:
        rec = _new_record(day)
    if rec is not None:
        _cache[day] = rec
    return rec


def _mark_dirty(day: str) -> None:
    _dirty.add(day)


def flush_now() -> int:
    """Write every changed day record; returns how many were written."""
    if not _root:
        return 0
    with _lock:
        days = list(_dirty)
        _dirty.clear()
        texts = {d: json.dumps(_cache[d], separators=(',', ':'))
                 for d in days if d in _cache}
    n = 0
    for d, text in texts.items():
        try:
            _atomic_write(_day_path(d), text)
            n += 1
        except OSError as exc:
            sys.stderr.write(f'[s2_mirror] could not write {d}: {exc}\n')
            with _lock:
                _dirty.add(d)
    return n


def _flush_loop():
    while True:
        time.sleep(2.0)
        try:
            flush_now()
            _note_crawl_finished()
        except Exception as exc:
            sys.stderr.write(f'[s2_mirror] flush failed: {exc}\n')


def _is_fresh(rec, day: str) -> bool:
    if not rec or not rec.get('listed_at'):
        return False
    if rec.get('complete'):
        return True
    return (time.time() - float(rec['listed_at'])) < RECENT_RELIST_S


def _list_failed_recently(rec) -> bool:
    t = (rec or {}).get('list_error_at') or 0
    return bool(t) and (time.time() - float(t)) < LIST_RETRY_S


def _needs_cloud(sc) -> bool:
    if sc.get('cloud') is not None:
        return False
    t = sc.get('cloud_err_at') or 0
    return not (t and (time.time() - float(t)) < CLOUD_RETRY_S)


# ------------------------------------------------------------ listing

def _list_prefix_http(prefix: str, timeout: float = LIST_TIMEOUT_S) -> list:
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    out, token = [], ''
    for _ in range(50):
        q = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            q['continuation-token'] = token
        url = f'{S3_BASE_URL}/?{urllib.parse.urlencode(q)}'
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read()
        root = ET.fromstring(body)
        for c in root.findall('s3:Contents', ns):
            out.append({
                'key': c.findtext('s3:Key', '', ns) or '',
                'size': int(c.findtext('s3:Size', '0', ns) or 0),
                'etag': (c.findtext('s3:ETag', '', ns) or '').strip('"'),
                'modified': c.findtext('s3:LastModified', '', ns) or ''})
        if (root.findtext('s3:IsTruncated', '', ns) or '').lower() != 'true':
            break
        token = root.findtext('s3:NextContinuationToken', '', ns) or ''
        if not token:
            break
    return out


def _list_prefix_s3fs(prefix: str) -> list:
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    out = []
    for e in fs.ls(f'{BUCKET}/{prefix}', detail=True):
        name = str(e.get('name') or e.get('Key') or '')
        key = name[len(BUCKET) + 1:] if name.startswith(BUCKET + '/') \
            else name
        out.append({'key': key,
                    'size': int(e.get('size') or e.get('Size') or 0),
                    'etag': str(e.get('ETag', '') or '').strip('"'),
                    'modified': str(e.get('LastModified', '') or '')})
    return out


def _assign_legacy(rec) -> None:
    """Give a single-scene tile its imported legacy figure."""
    legacy = rec.get('legacy_tile_cloud') or {}
    if not legacy:
        return
    per_tile = {}
    for sid, sc in rec['scenes'].items():
        per_tile.setdefault(sc.get('tile'), []).append(sid)
    for tile, sids in per_tile.items():
        v = legacy.get(tile)
        if len(sids) != 1 or not isinstance(v, (int, float)):
            continue
        sc = rec['scenes'][sids[0]]
        if sc.get('cloud') is None:
            sc['cloud'] = round(float(v), 2)
            sc['cloud_at'] = time.time()
            sc['cloud_src'] = 'legacy'


def _apply_listing(day: str, objs: list) -> None:
    bc = _bc()
    now = time.time()
    with _lock:
        rec = _get(day, create=True)
        old = rec.get('scenes') or {}
        new = {}
        for o in objs:
            key = str(o.get('key') or '')
            name = key.rsplit('/', 1)[-1]
            if not name.lower().endswith('.zip'):
                continue
            sid = name[:-4]
            p = parse_scene(sid)
            if not p or (bc and p['tile'] not in bc):
                continue
            ent = {'tile': p['tile'], 'sat': p['sat'],
                   'sensing': p['sensing'], 'proc': p['proc'],
                   'key': key, 'size': int(o.get('size') or 0),
                   'etag': str(o.get('etag') or ''),
                   'modified': str(o.get('modified') or '')}
            prev = old.get(sid) or {}
            same = (not prev.get('etag')) or prev.get('etag') == ent['etag']
            if same and prev.get('cloud') is not None:
                ent['cloud'] = prev['cloud']
                ent['cloud_at'] = prev.get('cloud_at', now)
                ent['cloud_src'] = prev.get('cloud_src', '')
            elif same and prev.get('cloud_err_at'):
                ent['cloud_err'] = prev.get('cloud_err', '')
                ent['cloud_err_at'] = prev['cloud_err_at']
            new[sid] = ent
        rec['scenes'] = new
        _assign_legacy(rec)
        rec['listed_at'] = now
        rec['complete'] = day <= _shift(today_utc(), -RECENT_DAYS)
        rec['list_error'] = ''
        rec['list_error_at'] = 0
        _mark_dirty(day)


def _listing_lock(day: str):
    with _lock:
        lk = _listing_locks.get(day)
        if lk is None:
            lk = _listing_locks[day] = threading.Lock()
        return lk


def list_day_now(day: str, timeout: float = LIST_TIMEOUT_S) -> bool:
    """List one day folder now unless it is already fresh."""
    if not _root:
        return False
    with _listing_lock(day):
        with _lock:
            if _is_fresh(_get(day), day):
                return True
        prefix = f'{L2A_PREFIX}/{day[:4]}/{day[4:6]}/{day[6:8]}/'
        try:
            try:
                objs = _list_prefix_http(prefix, timeout)
            except Exception as http_exc:
                try:
                    objs = _list_prefix_s3fs(prefix)
                except Exception:
                    raise http_exc
        except Exception as exc:
            with _lock:
                rec = _get(day, create=True)
                rec['list_error'] = f'{type(exc).__name__}: {exc}'[:300]
                rec['list_error_at'] = time.time()
                _mark_dirty(day)
            return False
        _apply_listing(day, objs)
        return True


def ensure_listed(days, workers: int = 8):
    """List every day in *days* that is not fresh; (ok, failed)."""
    with _lock:
        todo = [d for d in days if not _is_fresh(_get(d), d)]
    if not todo:
        return len(days), 0
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) \
            as ex:
        for res in ex.map(list_day_now, todo):
            if res:
                ok += 1
            else:
                bad += 1
    return len(days) - len(todo) + ok, bad


# --------------------------------------------------------- cloud cover

def _read_scene_cloud(key: str) -> float:
    """One scene's cloud percentage, read from MTD_MSIL2A.xml inside the
    remote zip without downloading it."""
    from osgeo import gdal
    name = key.rsplit('/', 1)[-1]
    safe = name[:-4] + '.SAFE' if name.endswith('.zip') else name + '.SAFE'
    vsi = f'/vsizip//vsicurl/{S3_BASE_URL}/{key}/{safe}/MTD_MSIL2A.xml'
    f = gdal.VSIFOpenL(vsi, 'rb')
    if f is None:
        raise RuntimeError(f'cannot open {vsi}')
    try:
        gdal.VSIFSeekL(f, 0, 2)
        size = gdal.VSIFTellL(f)
        gdal.VSIFSeekL(f, 0, 0)
        data = gdal.VSIFReadL(1, size, f)
    finally:
        gdal.VSIFCloseL(f)
    return parse_cloud_xml(data.decode('utf-8', 'replace'))


def record_scene_cloud(sid: str, pct, src: str = 'zip') -> None:
    """Store a cloud figure read elsewhere (a local zip, a download)."""
    p = parse_scene(sid)
    if not p or not isinstance(pct, (int, float)) or not _root:
        return
    day = p['sensing'][:8]
    bc = _bc()
    with _lock:
        rec = _get(day, create=True)
        sc = rec['scenes'].get(sid)
        if sc is None:
            if bc and p['tile'] not in bc:
                return
            sc = rec['scenes'][sid] = {
                'tile': p['tile'], 'sat': p['sat'], 'sensing': p['sensing'],
                'proc': p['proc'],
                'key': (f'{L2A_PREFIX}/{day[:4]}/{day[4:6]}/{day[6:8]}/'
                        f'{sid}.zip'),
                'size': 0, 'etag': '', 'modified': ''}
        if sc.get('cloud') is None:
            sc['cloud'] = round(float(pct), 2)
            sc['cloud_at'] = time.time()
            sc['cloud_src'] = src
            sc.pop('cloud_err', None)
            sc.pop('cloud_err_at', None)
            _mark_dirty(day)


def _tile_day_cloud(rec, tile: str):
    """Mean cloud over a tile's acquisitions that day (latest processing
    of each), else the imported legacy figure, else None."""
    best = {}
    for sc in rec['scenes'].values():
        if sc.get('tile') != tile or not isinstance(sc.get('cloud'),
                                                    (int, float)):
            continue
        k = sc.get('sensing', '')
        if k not in best or sc.get('proc', '') > best[k][0]:
            best[k] = (sc.get('proc', ''), float(sc['cloud']))
    if best:
        return sum(v[1] for v in best.values()) / len(best)
    v = (rec.get('legacy_tile_cloud') or {}).get(tile)
    return float(v) if isinstance(v, (int, float)) else None


def coverage(days, tiles) -> dict:
    """{day: (mean, n_tiles_with_figure, n_tiles)} for known days."""
    tiles = sorted({canon_tile(t) for t in (tiles or []) if t})
    out = {}
    with _lock:
        for day in days or []:
            rec = _get(day)
            if rec is None:
                continue
            vals = [v for v in (_tile_day_cloud(rec, t) for t in tiles)
                    if v is not None]
            if vals:
                out[day] = (sum(vals) / len(vals), len(vals), len(tiles))
    return out


def pending_days(days, tiles) -> list:
    """Days that still need a listing or a cloud read, newest first."""
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    out = []
    with _lock:
        for day in sorted({d for d in (days or []) if d}, reverse=True):
            rec = _get(day)
            if not _is_fresh(rec, day):
                if not _list_failed_recently(rec):
                    out.append(day)
                continue
            for sc in rec['scenes'].values():
                if sc.get('tile') in tiles and _needs_cloud(sc):
                    out.append(day)
                    break
    return out


# -------------------------------------------------------------- queue

def _count(job, delta: int) -> None:
    if job[0] == 'list':
        k, table = job[1], _list_jobs
    else:
        k, table = (job[1], job[3]), _cloud_jobs
    n = table.get(k, 0) + delta
    if n > 0:
        table[k] = n
    else:
        table.pop(k, None)


def _enqueue(job, cls: int) -> bool:
    """Queue *job* (caller holds _lock); False if already queued at the
    same or a better class, or running."""
    if job in _running:
        return False
    prev = _queued.get(job)
    if prev is not None and prev <= cls:
        return False
    if prev is None:
        _count(job, +1)
    _queued[job] = cls
    heapq.heappush(_heap, (cls, -int(job[1]), next(_seq), job))
    _ensure_threads()
    _cv.notify()
    return True


def _worker():
    while True:
        with _cv:
            while True:
                while not _heap:
                    _cv.wait()
                cls, _nd, _s, job = heapq.heappop(_heap)
                if _queued.get(job) != cls:
                    continue                      # superseded entry
                del _queued[job]
                _running[job] = cls
                break
        try:
            if job[0] == 'list':
                _run_list(job[1])
            else:
                _run_cloud(job[1], job[2])
        except Exception as exc:
            sys.stderr.write(f'[s2_mirror] {job}: {type(exc).__name__}: '
                             f'{exc}\n')
        finally:
            with _cv:
                _running.pop(job, None)
                _count(job, -1)
                _cv.notify_all()


def _run_list(day: str) -> None:
    ok = list_day_now(day)
    with _lock:
        wanted = _interest.pop(day, {})
        crawl = day in _crawl_days
        _crawl_days.discard(day)
        if not ok:
            return
        rec = _get(day) or {'scenes': {}}
        for sid, sc in rec['scenes'].items():
            if not _needs_cloud(sc):
                continue
            t = sc.get('tile')
            if t in wanted:
                _enqueue(('cloud', day, sid, t), wanted[t])
            elif crawl:
                _enqueue(('cloud', day, sid, t), CLS_CRAWL)


def _run_cloud(day: str, sid: str) -> None:
    with _lock:
        sc = ((_get(day) or {}).get('scenes') or {}).get(sid)
        if not sc or not _needs_cloud(sc):
            return
        key = sc.get('key', '')
    try:
        pct = _read_scene_cloud(key)
    except Exception as exc:
        with _lock:
            sc2 = ((_get(day) or {}).get('scenes') or {}).get(sid)
            if sc2 is not None:
                sc2['cloud_err'] = f'{type(exc).__name__}: {exc}'[:300]
                sc2['cloud_err_at'] = time.time()
                _mark_dirty(day)
        return
    with _lock:
        sc2 = ((_get(day) or {}).get('scenes') or {}).get(sid)
        if sc2 is not None:
            sc2['cloud'] = round(float(pct), 2)
            sc2['cloud_at'] = time.time()
            sc2['cloud_src'] = 'mirror'
            sc2.pop('cloud_err', None)
            sc2.pop('cloud_err_at', None)
            _mark_dirty(day)


def _ensure_threads() -> None:
    if not _root:
        return
    with _lock:
        if 'flush' not in _threads_started:
            _threads_started.add('flush')
            threading.Thread(target=_flush_loop, daemon=True,
                             name='s2mirror-flush').start()
        while len(_workers) < max(1, int(N_WORKERS)):
            th = threading.Thread(target=_worker, daemon=True,
                                  name=f's2mirror-{len(_workers)}')
            _workers.append(th)
            th.start()


def request(days, tiles, cls: int = CLS_INTERACTIVE) -> int:
    """Queue whatever *days* x *tiles* still needs; returns jobs queued."""
    if not _root:
        return 0
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    n = 0
    with _lock:
        for day in days or []:
            rec = _get(day)
            if not _is_fresh(rec, day):
                if _list_failed_recently(rec):
                    continue
                want = _interest.setdefault(day, {})
                for t in tiles:
                    if t not in want or cls < want[t]:
                        want[t] = cls
                if _enqueue(('list', day), cls):
                    n += 1
                continue
            for sid, sc in rec['scenes'].items():
                t = sc.get('tile')
                if t in tiles and _needs_cloud(sc):
                    if _enqueue(('cloud', day, sid, t), cls):
                        n += 1
    return n


def busy(days, tiles) -> bool:
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    with _lock:
        for day in days or []:
            if _list_jobs.get(day):
                return True
            for t in tiles:
                if _cloud_jobs.get((day, t)):
                    return True
    return False


# ------------------------------------------- progress (cloud_cover API)

def start_request(key: str, tiles, days, log=None,
                  cls: int = CLS_INTERACTIVE) -> bool:
    """Queue a cloud-cover request and track it under *key*."""
    tiles = sorted({canon_tile(t) for t in (tiles or []) if t})
    days = sorted({d for d in (days or [])
                   if re.fullmatch(r'\d{8}', str(d or ''))}, reverse=True)
    n = request(days, tiles, cls)
    now = time.time()
    with _lock:
        prev = _requests.get(key)
        if prev and busy(prev['days'], prev['tiles']):
            merged = sorted(set(prev['days']) | set(days), reverse=True)
            prev.update({'days': merged, 'total': len(merged),
                         'tiles': sorted(set(prev['tiles']) | set(tiles))})
            rq = prev
        else:
            rq = _requests[key] = {'tiles': tiles, 'days': days,
                                   'total': len(days), 'started': now,
                                   'finished_at': 0, 'last': None}
        if n == 0 and not busy(rq['days'], rq['tiles']):
            rq['last'] = dict(_summary(rq), finished_at=now,
                              note='all requested dates already answered')
            rq['finished_at'] = now
    if log:
        try:
            log(f'[cloud] {len(days)} day(s) for {len(tiles)} tile(s): '
                f'{n} job(s) queued')
        except Exception:
            pass
    return n > 0


def request_busy(key: str) -> bool:
    with _lock:
        rq = _requests.get(key)
    return bool(rq) and busy(rq['days'], rq['tiles'])


def request_progress(key: str) -> dict:
    with _lock:
        rq = _requests.get(key)
    if not rq or not busy(rq['days'], rq['tiles']):
        return {}
    pend = pending_days(rq['days'], rq['tiles'])
    total = int(rq['total'])
    done = max(0, total - len(pend))
    elapsed = max(0.0, time.time() - float(rq['started']))
    eta = None
    if done >= 3 and total > done and elapsed > 0:
        eta = round((elapsed / done) * (total - done), 1)
    s = _summary(rq)
    return {'done': done, 'total': total, 'started': rq['started'],
            'errors': s['failed'], 'tiles': len(rq['tiles']),
            'day': pend[0] if pend else '', 'elapsed_s': round(elapsed, 1),
            'eta_s': eta}


def request_last_run(key: str) -> dict:
    with _lock:
        rq = _requests.get(key)
    if not rq:
        return {}
    if busy(rq['days'], rq['tiles']):
        return dict(rq.get('last') or {})
    if not rq.get('finished_at'):
        now = time.time()
        with _lock:
            rq['last'] = dict(_summary(rq), finished_at=now)
            rq['finished_at'] = now
    return dict(rq.get('last') or {})


def _summary(rq) -> dict:
    tiles = set(rq['tiles'])
    with_data = no_products = failed = 0
    error = ''
    with _lock:
        for day in rq['days']:
            rec = _get(day)
            if rec is not None and any(
                    _tile_day_cloud(rec, t) is not None for t in tiles):
                with_data += 1
                continue
            if not _is_fresh(rec, day):
                if _list_failed_recently(rec):
                    failed += 1
                    error = error or rec.get('list_error', '')
                continue
            mine = [sc for sc in rec['scenes'].values()
                    if sc.get('tile') in tiles]
            if not mine:
                no_products += 1
            elif all(sc.get('cloud_err_at') for sc in mine):
                failed += 1
                error = error or mine[0].get('cloud_err', '')
    return {'attempted': len(rq['days']), 'with_data': with_data,
            'no_products': no_products, 'failed': failed, 'error': error}


# ---------------------------------------- queries used by the L2 build

def dates_for_tiles(tiles, floor: str = FLOOR_DATE,
                    request_cls=CLS_INTERACTIVE) -> dict:
    """Scenes on the mirror for *tiles*, per listed day, plus how much of
    [floor, today] is still unlisted. Queues listing (and cloud reads for
    these tiles) for whatever is missing when *request_cls* is set."""
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    days = all_days(floor)
    out, unlisted, failed = {}, 0, 0
    with _lock:
        for d in days:
            rec = _get(d)
            if rec is None or not rec.get('listed_at'):
                if _list_failed_recently(rec):
                    failed += 1
                else:
                    unlisted += 1
                continue
            for sid, sc in rec['scenes'].items():
                if sc.get('tile') in tiles:
                    out.setdefault(d, []).append(
                        {'scene': sid, 'tile': sc['tile'],
                         'size': int(sc.get('size') or 0)})
    if request_cls is not None:
        request(days, tiles, request_cls)
    return {'dates': out, 'unlisted': unlisted, 'failed': failed,
            'total': len(days), 'busy': busy(days, tiles)}


def newest_scene_day(tiles, not_before: str = '',
                     floor: str = FLOOR_DATE, window: int = 10) -> str:
    """Newest day after *not_before* with a scene on any of *tiles*,
    listing days as needed; '' if none (or the mirror is unreachable)."""
    if not _root:
        return ''
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    lo = floor
    if not_before and re.fullmatch(r'\d{8}', not_before):
        lo = max(floor, _shift(not_before, 1))
    day = today_utc()
    while day >= lo:
        win = _days_desc(day, max(lo, _shift(day, -(window - 1))))
        if not win:
            break
        ok, bad = ensure_listed(win)
        if bad and ok == 0:
            sys.stderr.write(f'[s2_mirror] listing {win[-1]}..{win[0]} '
                             f'failed; newest mirror date unknown\n')
            return ''
        with _lock:
            for d in win:
                rec = _get(d)
                if rec and rec.get('listed_at') and any(
                        sc.get('tile') in tiles
                        for sc in rec['scenes'].values()):
                    return d
        day = _shift(win[-1], -1)
    return ''


def mirror_candidates(tile: str, start_day: str = '', exclude=(),
                      floor: str = FLOOR_DATE, window: int = 14, log=None):
    """Mirror scenes of *tile* on or before *start_day*, newest first, as
    the compositor's (sort_key, acq8, tile, 'mirror:<key>') tuples.
    Days are listed a window at a time, only as far back as consumed.
    *exclude* holds sensing times (YYYYMMDDTHHMMSS) already on hand."""
    tile = canon_tile(tile)
    exclude = {str(x).upper() for x in (exclude or ())}
    day = min(start_day or today_utc(), today_utc())
    fails = 0
    while day >= floor:
        win = _days_desc(day, max(floor, _shift(day, -(window - 1))))
        if not win:
            return
        ok, bad = ensure_listed(win)
        if bad and ok == 0:
            fails += 1
            if fails >= 2:
                if log:
                    log(f'  {tile}: the mirror could not be listed for '
                        f'{win[-1]}..{win[0]}; no older mirror scenes')
                return
        else:
            fails = 0
        rows = []
        with _lock:
            for d in win:
                rec = _get(d)
                if not rec or not rec.get('listed_at'):
                    continue
                for sid, sc in rec['scenes'].items():
                    if sc.get('tile') != tile:
                        continue
                    if str(sc.get('sensing', '')).upper() in exclude:
                        continue
                    rows.append((f"{sc['sensing']}_{sc['proc']}",
                                 sc['sensing'][:8], tile,
                                 'mirror:' + sc['key']))
        rows.sort(key=lambda r: r[0], reverse=True)
        for r in rows:
            yield r
        day = _shift(win[-1], -1)


# ---------------------------------------------- metadata query (crawl)

def _crawl_job_count() -> int:
    return (sum(1 for c in _queued.values() if c == CLS_CRAWL)
            + sum(1 for c in _running.values() if c == CLS_CRAWL))


def start_crawl(days=None) -> dict:
    """Queue listing and cloud reads for every BC scene back to the
    floor date, at the lowest priority."""
    if not _root:
        return status()
    days = list(days) if days is not None else all_days()
    with _lock:
        st = _load_state()
        st['crawl_started_at'] = time.time()
        st['crawl_running'] = True
        for d in days:
            rec = _get(d)
            if not _is_fresh(rec, d):
                _crawl_days.add(d)
                _enqueue(('list', d), CLS_CRAWL)
                continue
            for sid, sc in rec['scenes'].items():
                if _needs_cloud(sc):
                    _enqueue(('cloud', d, sid, sc.get('tile')), CLS_CRAWL)
    _save_state()
    return status()


def _note_crawl_finished() -> None:
    with _lock:
        st = _load_state()
        if not st.get('crawl_running') or _crawl_job_count():
            return
        st['crawl_running'] = False
        st['crawl_completed_at'] = time.time()
    _save_state()


_stats_cache = {'at': 0.0, 'v': None}


def _index_stats() -> dict:
    if _stats_cache['v'] is not None and \
            time.time() - _stats_cache['at'] < 5.0:
        return _stats_cache['v']
    days = all_days()
    listed = scenes = clouded = 0
    with _lock:
        for d in days:
            rec = _get(d)
            if not rec or not rec.get('listed_at'):
                continue
            listed += 1
            for sc in rec['scenes'].values():
                scenes += 1
                if sc.get('cloud') is not None:
                    clouded += 1
    v = {'days_total': len(days), 'days_listed': listed,
         'scenes_total': scenes, 'scenes_with_cloud': clouded}
    _stats_cache.update(at=time.time(), v=v)
    return v


def status() -> dict:
    _note_crawl_finished()
    with _lock:
        st = dict(_load_state())
        crawl_jobs = _crawl_job_count()
        queued, running = len(_queued), len(_running)
    out = {'root': _root, 'floor': FLOOR_DATE,
           'queue': queued, 'running_jobs': running,
           'auto_update': bool(st.get('auto_update', False)),
           'crawl': {'running': bool(crawl_jobs),
                     'queued_jobs': crawl_jobs,
                     'started_at': st.get('crawl_started_at', 0),
                     'completed_at': st.get('crawl_completed_at', 0)}}
    if _root:
        out['crawl'].update(_index_stats())
    return out


def set_auto_update(on: bool) -> dict:
    with _lock:
        _load_state()['auto_update'] = bool(on)
    _save_state()
    return status()


def _auto_update_loop():
    while True:
        try:
            with _lock:
                st = _load_state()
                due = (st.get('auto_update') and time.time()
                       - float(st.get('auto_update_last', 0) or 0)
                       >= AUTO_UPDATE_EVERY_S)
                if due:
                    st['auto_update_last'] = time.time()
            if due:
                _save_state()
                # Every day back to the floor: days already complete
                # cost nothing, so this lists the new (and still-recent)
                # days, retries any that failed, and reads the cloud
                # cover of scenes that have none yet.
                start_crawl()
                sys.stderr.write('[s2_mirror] auto-update: queued new '
                                 'and outstanding days\n')
        except Exception as exc:
            sys.stderr.write(f'[s2_mirror] auto-update failed: {exc}\n')
        time.sleep(600)


def start_auto_update() -> None:
    """Background check for the persistent 'auto-update metadata' flag."""
    with _lock:
        if 'auto_update' in _threads_started or not _root:
            return
        _threads_started.add('auto_update')
    threading.Thread(target=_auto_update_loop, daemon=True,
                     name='s2mirror-auto-update').start()


# ------------------------------------------------------ legacy import

def import_legacy(paths) -> int:
    """Copy the figures of the old single-file cloud cache(s) into the
    per-day records, once per file version. The files are not changed."""
    if not _root:
        return 0
    with _lock:
        done = _load_state().setdefault('legacy_imported', {})
    total = 0
    for p in paths or []:
        try:
            sig = f'{os.path.getsize(p)}:{int(os.path.getmtime(p))}'
        except OSError:
            continue
        if done.get(p) == sig:
            continue
        try:
            with open(p, encoding='utf-8') as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f'[s2_mirror] {p} unreadable: {exc}\n')
            continue
        if not isinstance(data, dict):
            continue
        if int(data.get('_version', 1) or 1) < LEGACY_CACHE_VERSION:
            with _lock:
                done[p] = sig
            continue
        by_day = {}
        for k, v in data.items():
            m = re.fullmatch(r'(T[0-9]{2}[A-Z]{3}):(\d{8})', str(k))
            if not m:
                continue
            pct = v.get('pct') if isinstance(v, dict) else v
            if isinstance(pct, (int, float)) and not isinstance(pct, bool):
                by_day.setdefault(m.group(2), {})[m.group(1)] = float(pct)
        with _lock:
            for day, vals in by_day.items():
                rec = _get(day, create=True)
                lt = rec.setdefault('legacy_tile_cloud', {})
                for t, pct in vals.items():
                    if t not in lt:
                        lt[t] = round(pct, 2)
                        total += 1
                if rec.get('listed_at'):
                    _assign_legacy(rec)
                _mark_dirty(day)
            done[p] = sig
    flush_now()
    _save_state()
    return total


def legacy_figures(days, tiles) -> dict:
    """{(tile, day): pct} still held only as imported legacy figures."""
    tiles = {canon_tile(t) for t in (tiles or []) if t}
    out = {}
    with _lock:
        for d in days or []:
            rec = _get(d)
            for t, v in ((rec or {}).get('legacy_tile_cloud') or {}).items():
                if t in tiles and isinstance(v, (int, float)):
                    out[(t, d)] = float(v)
    return out


# ------------------------------------------------------- backfill log

def backfill_log(line: str) -> None:
    """Append one line to <index root>/backfill.log."""
    if not _root:
        return
    try:
        stamp = datetime.now().isoformat(timespec='seconds')
        with _log_lock:
            with open(os.path.join(_root, 'backfill.log'), 'a',
                      encoding='utf-8') as f:
                f.write(f'{stamp} {line}\n')
    except OSError:
        pass
