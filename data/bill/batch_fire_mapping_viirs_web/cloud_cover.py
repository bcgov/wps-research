"""Sentinel-2 cloud cover percentages for an AOI's tiles.

An importable adaptation of ``sentinel2_extract_cloud_cover_tiles.py``:
same discovery over the Canadian mirror, same metadata extraction, same
per-product result cache. What changes is the shape -- no argument
parsing, no plotting, no printing -- and where the cache lives: under
the server's output root on real disk, so it survives restarts and the
ramdisk being cleared.

Only the L2A level is queried. The cloud percentage is a property of the
Sentinel-2 acquisition, not of what we later build from it, so the same
figure applies whether the operator is choosing an L2-recent start date
or a MRAP composite to clip -- both are asking "was it clear that day".

Everything here is best-effort. The network may be unreachable, the
mirror may be slow, a product's metadata may be malformed; none of that
should ever stop a date list from being shown. Failures are recorded as
"unknown" and retried on a later call.

Storage: the figures now live in the per-day, per-scene mirror index
(``s2_mirror``: ``<out_root>/.s2_mirror/L2A/<yyyy>/<yyyymmdd>.json``),
and the work runs on its shared queue. The public functions below keep
their signatures and return shapes and delegate to it. The single-file
cache (``<year>_mapping_results/.cloud_cover/cloud_cover.json``) is
imported into the index once and never modified; its helpers (_load,
_key, _products_for_day) are kept for the code that still reads it.
"""

import json
import os
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET

BUCKET = 'sentinel-products-ca-mirror'
S3_BASE_URL = f'https://{BUCKET}.s3.amazonaws.com'
LEVEL_PREFIXES = {
    'L1C': 'Sentinel-2/S2MSI1C',
    'L2A': 'Sentinel-2/S2MSI2A',
}
LEVEL_METADATA = {
    'L1C': 'MTD_MSIL1C.xml',
    'L2A': 'MTD_MSIL2A.xml',
}
L2A_PREFIX = LEVEL_PREFIXES['L2A']

# Parallelism for the mirror (used by the s2_mirror queue).
try:
    from .state import CLOUD_COVER_WORKERS as N_WORKERS
except Exception:
    N_WORKERS = 8

# How long a "no products found" answer stays trusted (legacy cache).
_EMPTY_TTL_S = 6 * 3600


def _mirror(cache_root: str = ''):
    from . import s2_mirror
    if cache_root:
        s2_mirror.ensure_root_from_cache_root(cache_root)
    return s2_mirror


def last_run(key: str) -> dict:
    """How the last completed request for *key* ended, or {}."""
    return _mirror().request_last_run(key)


def key_for(tiles) -> str:
    """The progress/last-run key for a tile set.

    Callers must use THIS rather than joining their own list: the
    module canonicalises tile IDs ('10UFB' -> 'T10UFB') before keying,
    so an endpoint joining the raw shapefile spelling looked up a key
    that never existed -- progress and last-run came back empty for
    ever, which is why the dialog polled without end and the bars never
    resolved from "still retrieving" to "nothing on record".
    """
    return ','.join(sorted(set(canon_tile(t) for t in (tiles or []) if t)))


def progress(key: str) -> dict:
    """Current retrieval progress for *key*, or {} if none."""
    return _mirror().request_progress(key)


# ---------------------------------------------------------------- cache

def cache_path(cache_root: str) -> str:
    """Where the per-tile cloud figures live, on real disk."""
    return os.path.join(cache_root, 'cloud_cover.json')


def _load(cache_root: str) -> dict:
    try:
        with open(cache_path(cache_root), encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        if int(data.get('_version', 1)) < CACHE_VERSION:
            sys.stderr.write(
                f'[cloud] discarding cache written by an older version '
                f'({len(data)} entries): its tile matching was wrong, '
                f'so its "no products" answers cannot be trusted\n')
            return {}
        return data
    except (OSError, ValueError):
        return {}


def _save(cache_root: str, data: dict) -> None:
    p = cache_path(cache_root)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        data = dict(data)
        data['_version'] = CACHE_VERSION
        tmp = p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp, p)
    except OSError as exc:
        sys.stderr.write(f'[cloud] could not save cache: {exc}\n')


# Cache format. Bumped when a change would make older entries wrong
# rather than merely incomplete -- entries from an earlier version are
# then ignored instead of being trusted.
#
# v2: tile IDs are canonicalised. v1 compared the shapefile's '10UFB'
# against the 'T10UFB' in product filenames, so nothing ever matched
# and every tile-day was recorded as "no products". Those entries have
# to be discarded, not kept: they say the mirror has nothing, which is
# false.
CACHE_VERSION = 2


def canon_tile(tile: str) -> str:
    """'10UFB' or 't10ufb' -> 'T10UFB' (the form used in filenames).

    The app's own tile lists come from the shapefile WITHOUT the leading
    T; Sentinel-2 product names carry it. Both are correct in their own
    context, so everything here converts to one form before comparing.
    """
    t = str(tile or '').strip().upper()
    if re.fullmatch(r'[0-9]{2}[A-Z]{3}', t):
        return 'T' + t
    return t


def _key(tile: str, day: str) -> str:
    return f'{canon_tile(tile)}:{day}'


# ------------------------------------------------------- metadata parse

def _extract_cloud_from_xml(xml_text: str) -> float:
    root = ET.fromstring(xml_text)
    for path in ('.//CLOUDY_PIXEL_PERCENTAGE',
                 './/{*}CLOUDY_PIXEL_PERCENTAGE',
                 './/Cloud_Coverage_Assessment',
                 './/{*}Cloud_Coverage_Assessment'):
        el = root.find(path)
        if el is not None and el.text:
            return float(el.text)
    raise RuntimeError('CLOUDY_PIXEL_PERCENTAGE not found')


def _safe_folder(zip_filename: str) -> str:
    if zip_filename.endswith('.zip'):
        return zip_filename[:-4] + '.SAFE'
    return zip_filename + '.SAFE'


def _read_vsi(vsi_path: str) -> bytes:
    from osgeo import gdal
    f = gdal.VSIFOpenL(vsi_path, 'rb')
    if f is None:
        raise RuntimeError(f'cannot open {vsi_path}')
    try:
        gdal.VSIFSeekL(f, 0, 2)
        size = gdal.VSIFTellL(f)
        gdal.VSIFSeekL(f, 0, 0)
        return gdal.VSIFReadL(1, size, f)
    finally:
        gdal.VSIFCloseL(f)


def tile_matches_utm_zone(tile_id: str, utm_zone) -> bool:
    """As in the original: prefix match, case-insensitive, '' = keep."""
    if not utm_zone:
        return True
    return (tile_id or '').upper().startswith(str(utm_zone).upper())


def _cloud_for_product(s3_path: str, level: str = 'L2A') -> float:
    """Read one product's cloud percentage straight out of the ZIP.

    Same trick as the original: GDAL's /vsizip//vsicurl/ reads the one
    metadata file over HTTP without downloading the archive, which is
    the difference between a second and several hundred megabytes.
    """
    zip_name = s3_path.split('/')[-1]
    path_no_bucket = s3_path[len(BUCKET) + 1:]
    url = f'{S3_BASE_URL}/{path_no_bucket}'
    meta = LEVEL_METADATA.get(level, LEVEL_METADATA['L2A'])
    vsi = f'/vsizip//vsicurl/{url}/{_safe_folder(zip_name)}/{meta}'
    return _extract_cloud_from_xml(_read_vsi(vsi).decode('utf-8'))


# ------------------------------------------------------------ discovery

def _tile_of(product_path: str) -> str:
    for part in product_path.split('/')[-1].split('_'):
        if part.startswith('T') and len(part) == 6:
            return part
    return ''


def _list_via_http(prefix: str) -> list:
    """List one prefix using the bucket's public REST API.

    The original script uses s3fs. Depending on it here would make a
    missing package silently disable the whole feature on a server that
    is otherwise fine, so this speaks to the same bucket over plain
    HTTP and keeps s3fs as a fallback rather than a requirement.
    """
    import urllib.parse
    import urllib.request
    keys = []
    token = ''
    for _ in range(20):                      # bounded: ~20k objects
        q = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            q['continuation-token'] = token
        url = f'{S3_BASE_URL}/?{urllib.parse.urlencode(q)}'
        with urllib.request.urlopen(url, timeout=60) as r:
            body = r.read()
        root = ET.fromstring(body)
        ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
        for c in root.findall('.//s3:Contents/s3:Key', ns):
            if c.text:
                keys.append(c.text)
        trunc = root.find('.//s3:IsTruncated', ns)
        nxt = root.find('.//s3:NextContinuationToken', ns)
        if (trunc is None or (trunc.text or '').lower() != 'true'
                or nxt is None or not nxt.text):
            break
        token = nxt.text
    return keys


def _list_via_s3fs(prefix: str) -> list:
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    return [k[len(BUCKET) + 1:] if k.startswith(BUCKET + '/') else k
            for k in fs.ls(f'{BUCKET}/{prefix}')]


def _products_for_day(day: str, tiles, level: str = 'L2A',
                      utm_zone=None) -> list:
    """Products on the mirror for one day, restricted to *tiles*."""
    root = LEVEL_PREFIXES.get(level, L2A_PREFIX)
    prefix = f'{root}/{day[:4]}/{day[4:6]}/{day[6:8]}/'
    keys = None
    first_err = None
    for lister in (_list_via_http, _list_via_s3fs):
        try:
            keys = lister(prefix)
            break
        except Exception as exc:
            if first_err is None:
                first_err = f'{type(exc).__name__}: {exc}'
    if keys is None:
        raise RuntimeError(f'listing {day}: {first_err}')
    out = []
    for key in keys:
        if not key.endswith('.zip'):
            continue
        t = _tile_of(key)
        if t and t in tiles and tile_matches_utm_zone(t, utm_zone):
            out.append(f'{BUCKET}/{key}')
    return out


# ----------------------------------------------------------- public API

def cached_coverage(cache_root: str, tiles, days) -> dict:
    """``{day: (mean, n_with_data, n_tiles)}`` from the cache alone.

    Averaged over the tiles that HAVE a figure, not only over days
    where every tile does. Sentinel-2 does not image every tile on
    every pass, so an AOI spanning four tiles routinely has two or
    three of them on a given day -- and requiring all four meant those
    days never resolved, were re-queried on every run, and sat striped
    for ever.

    The count travels with the mean so the caller can say what the
    average is over rather than implying full coverage.
    """
    return _mirror(cache_root).coverage(days, tiles)


def cached_percentages(cache_root: str, tiles, days) -> dict:
    """``{day: percent}`` -- the mean only, for callers that want it."""
    return {d: v[0]
            for d, v in cached_coverage(cache_root, tiles, days).items()}


def pending_days(cache_root: str, tiles, days) -> list:
    """Days that would actually be looked up, newest first.

    The caller needs this to decide whether to wait: a day whose tiles
    are all recorded as "no product" is answered, even though it has no
    number, and treating it as outstanding is what made the dialog poll
    for ever.
    """
    return _mirror(cache_root).pending_days(days, tiles)


def fetch_percentages(cache_root: str, tiles, days,
                      log=None, level: str = 'L2A',
                      workers: int = None, single_thread: bool = False,
                      use_cache: bool = True, utm_zone=None) -> dict:
    """Fill in whatever is missing, then return everything known.

    Incremental by construction: a scene already in the index is never
    read again. Queues the work on the shared mirror queue and waits for
    it. (level, workers, single_thread and use_cache are accepted for
    compatibility; the queue decides parallelism and L2A is the only
    level indexed.)
    """
    tiles = sorted(set(canon_tile(t) for t in (tiles or []) if t))
    tiles = [t for t in tiles if tile_matches_utm_zone(t, utm_zone)]
    days = sorted(set(d for d in (days or []) if d), reverse=True)
    if not tiles or not days:
        return {}
    m = _mirror(cache_root)
    key = key_for(tiles)
    m.start_request(key, tiles, days, log)
    while m.request_busy(key):
        time.sleep(0.5)
    return cached_percentages(cache_root, tiles, days)


def fetch_in_background(cache_root: str, tiles, days, key: str,
                        log=None) -> bool:
    """Queue the missing figures for *key*; True if any work was queued.

    Requests for the same key join: work already queued or running is
    not queued twice.
    """
    return _mirror(cache_root).start_request(key, tiles, days, log)


def is_fetching(key: str) -> bool:
    return _mirror().request_busy(key)
