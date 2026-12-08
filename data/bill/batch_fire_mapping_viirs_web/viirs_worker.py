"""VIIRS prepare worker.

A user submits a fire-creation request → this module enqueues a
background thread that runs the per-fire VIIRS pipeline:

  1. accumulate per-granule .shp from the year-wide shared dir → cumulative .shp
  2. rasterize cumulative .shp onto the year's reference raster (full extent)
  3. derive a tight crop from the rasterized fire pixels (+ padding)
  4. crop the year's raster to that bbox; re-rasterize VIIRS onto crop
  5. generate previews; mark READY

Download + shapify are no longer per-fire stages — they happen once at
server boot in :mod:`year_viirs`. The worker only consumes the pre-built
shared shapefile dir, so per-fire prepare is seconds rather than minutes.

Cancellation is cooperative: the worker checks ``fire.cancel_event``
between stages. Each fire's cache_dir is wiped on cancel.

Module-level dispatch queue caps concurrency at
``state.viirs_concurrent_jobs`` (default 1)."""

import datetime
import os
import re
import shutil
import signal
import sys
import threading
import time
from queue import Empty, Queue
from typing import Optional

import numpy as np
from osgeo import gdal

# Matches the "[k/N]" prefix accumulate.py emits per date-group iteration.
_ACC_PROGRESS_RE = re.compile(r'^\[(\d+)/(\d+)\]')

gdal.UseExceptions()

from .state import AppState, FireInfo, FireStatus

# Bound by ``init`` from app.init_app
state: AppState = None
_save_fire_state = None
_push_notification = None


def init(app_state, save_fire_state_cb, push_notification_cb):
    global state, _save_fire_state, _push_notification
    state = app_state
    _save_fire_state = save_fire_state_cb
    _push_notification = push_notification_cb
    _ensure_dispatcher()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class WorkerError(RuntimeError):
    """Raised by stage code with a user-facing error message."""


class WorkerCancelled(BaseException):
    """Internal control-flow signal for cooperative cancel."""


# ---------------------------------------------------------------------------
# Stage progress tracking
# ---------------------------------------------------------------------------

# Order matters — UI uses indices. We dropped the standalone
# 'rasterizing' stage when we removed the full-extent rasterize: bounds
# are now derived directly from the cumulative shapefile, so 'cropping'
# absorbs the only rasterize that's still needed (a fast one onto the
# small cropped frame).
STAGES = (
    # 'downloading_viirs' is first now that granules are fetched
    # per-AOI at confirm time rather than province-wide at startup;
    # without it here _set_progress would report stage_idx 0 and the
    # UI's stage pills would not light up for the download.
    'downloading_viirs',
    'accumulating',
    'cropping',
)


def _set_progress(fire: FireInfo, stage: str, *, detail: str = '',
                  fraction: Optional[float] = None) -> None:
    """Write a progress snapshot under state.lock."""
    try:
        idx = STAGES.index(stage) + 1
    except ValueError:
        idx = 0
    snapshot = {
        'stage': stage,
        'stage_idx': idx,
        'total_stages': len(STAGES),
        'detail': detail,
        'updated_at': time.time(),
        # Which phase wrote this. The fire list uses it to refuse detail
        # left over from an earlier phase -- a tile count from the AOI
        # build lingered well into clustering, describing work that had
        # finished minutes earlier.
        'kind': 'prepare',
    }
    if fraction is not None:
        try:
            snapshot['fraction'] = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            pass

    # ETA and staleness.
    #
    # "cropping (5/5) AOI stack: extracted T10UGA 3/3 tiles" says what
    # is happening but not whether it is progressing -- an identical
    # line appears whether the step finished a second ago or wedged ten
    # minutes ago. Carrying the start time, the time of the last
    # CHANGE, and a projected finish lets the UI answer both "how long"
    # and "is this stuck".
    with state.lock:
        prev = getattr(fire, 'progress', None) or {}
        now = time.time()
        started = prev.get('started_at') or now
        # A new stage restarts the clock: per-stage rates differ by
        # orders of magnitude, so projecting across them is misleading.
        if prev.get('stage') != stage:
            started = now
        snapshot['started_at'] = started

        changed = (prev.get('stage') != stage
                   or prev.get('detail') != detail
                   or prev.get('fraction') != snapshot.get('fraction'))
        snapshot['last_change_at'] = (
            now if changed else (prev.get('last_change_at') or now))

        frac = snapshot.get('fraction')
        elapsed = max(0.0, now - started)
        if frac and frac > 0.02 and elapsed > 2.0:
            total = elapsed / frac
            snapshot['eta_s'] = max(0.0, total - elapsed)
            snapshot['elapsed_s'] = elapsed
        elif prev.get('stage') == stage and prev.get('eta_s') is not None:
            # Keep the last estimate across updates that carry no
            # fraction, rather than flickering the ETA away.
            snapshot['eta_s'] = max(
                0.0, prev['eta_s'] - (now - (prev.get('updated_at') or now)))
            snapshot['elapsed_s'] = elapsed
        else:
            snapshot['elapsed_s'] = elapsed

        fire.progress = snapshot


# ---------------------------------------------------------------------------
# Tight bounds from rasterized VIIRS bin
# ---------------------------------------------------------------------------

def _tight_bounds_from_viirs_bin(viirs_bin: str, padding: float):
    """Return (xmin, ymin, xmax, ymax) in the raster CRS, tightened to
    the bbox of nonzero pixels in viirs_bin and expanded by
    ``padding * max_dim_in_pixels``.

    Retained for backwards compatibility / tests. New code should use
    :func:`_tight_bounds_from_shapefile`, which avoids the full-extent
    rasterize that produces *viirs_bin* in the first place."""
    ds = gdal.Open(viirs_bin, gdal.GA_ReadOnly)
    if ds is None:
        raise WorkerError(f'Cannot open VIIRS bin: {viirs_bin}')
    try:
        arr = ds.GetRasterBand(1).ReadAsArray()
        gt = ds.GetGeoTransform()
        W, H = ds.RasterXSize, ds.RasterYSize
    finally:
        ds = None

    nz = np.nonzero(arr)
    if nz[0].size == 0:
        raise WorkerError('VIIRS hint has no fire pixels.')
    py_lo, py_hi = int(nz[0].min()), int(nz[0].max())
    px_lo, px_hi = int(nz[1].min()), int(nz[1].max())

    fire_max_dim = max(px_hi - px_lo, py_hi - py_lo)
    p = max(1, int(round(padding * fire_max_dim))) if padding > 0 else 0
    px_lo = max(0, px_lo - p)
    px_hi = min(W - 1, px_hi + p)
    py_lo = max(0, py_lo - p)
    py_hi = min(H - 1, py_hi + p)

    xmin = gt[0] + px_lo * gt[1]
    xmax = gt[0] + (px_hi + 1) * gt[1]
    ymax = gt[3] + py_lo * gt[5]   # gt[5] is negative
    ymin = gt[3] + (py_hi + 1) * gt[5]
    return xmin, ymin, xmax, ymax


# Default in viirs.utils.rasterize.rasterize_shapefile — the buffer that
# would otherwise have been baked into the full-extent rasterize, applied
# here in CRS units so we can skip the rasterize entirely.
_RASTERIZE_BUFFER_M = 375.0


def _invalidate_stale_rasterize(shp_path: str, output_dir: str) -> None:
    """Drop the cached rasterize bin if the cumulative shapefile is newer.

    ``viirs.utils.rasterize.rasterize_shapefile`` short-circuits when its
    output ``.bin`` already exists — fast on repeat runs, but silently
    keeps stale output when the shapefile got re-generated with new
    points (e.g. additional VIIRS days arrived after the original
    prepare, or a fire-name reuse pulled in different geometry).

    This helper compares mtimes and removes the .bin/.hdr/.aux.xml when
    the shapefile is newer, so the next ``rasterize_shapefile`` call
    re-rasterizes from current data.
    """
    if not shp_path or not os.path.isdir(output_dir):
        return
    basename = os.path.splitext(os.path.basename(shp_path))[0]
    out_bin = os.path.join(output_dir, f'{basename}.bin')
    if not os.path.isfile(out_bin):
        return
    try:
        shp_mtime = os.path.getmtime(shp_path)
        bin_mtime = os.path.getmtime(out_bin)
    except OSError:
        return
    if shp_mtime <= bin_mtime:
        return
    for ext in ('.bin', '.hdr', '.bin.aux.xml'):
        try:
            os.remove(os.path.join(output_dir, f'{basename}{ext}'))
        except FileNotFoundError:
            pass
        except OSError:
            pass


def _tight_bounds_from_shapefile(acc_shp: str, ref_raster: str,
                                  padding: float,
                                  buffer_m: float = _RASTERIZE_BUFFER_M):
    """Derive the same tight crop bounds as ``_tight_bounds_from_viirs_bin``
    directly from the cumulative VIIRS shapefile, skipping the full-extent
    rasterize.

    Algorithm: read ``gdf.total_bounds`` (the geometry envelope in the
    shapefile's CRS — which is already the reference raster's CRS, set by
    ``accumulate``), expand by ``buffer_m`` to match the buffer that
    ``rasterize_shapefile`` would have applied, snap to the reference
    raster's pixel grid, then expand by ``padding * fire_max_dim`` pixels
    just like the rasterized version. Result is byte-equivalent modulo a
    sub-pixel rounding difference."""
    import geopandas as gpd

    gdf = gpd.read_file(acc_shp)
    if gdf.empty:
        raise WorkerError(
            'No VIIRS fire features in cumulative shapefile.')

    ds = gdal.Open(ref_raster, gdal.GA_ReadOnly)
    if ds is None:
        raise WorkerError(f'Cannot open reference raster: {ref_raster}')
    try:
        gt = ds.GetGeoTransform()
        W, H = ds.RasterXSize, ds.RasterYSize
    finally:
        ds = None

    sx_min, sy_min, sx_max, sy_max = (float(v) for v in gdf.total_bounds)
    sx_min -= buffer_m
    sy_min -= buffer_m
    sx_max += buffer_m
    sy_max += buffer_m

    # Convert CRS bounds → pixel indices using the inverse geotransform.
    # gt[5] is negative for north-up rasters, so sy_max maps to the
    # smaller pixel row (top) and sy_min to the larger (bottom).
    px_lo = int(np.floor((sx_min - gt[0]) / gt[1]))
    px_hi = int(np.ceil((sx_max - gt[0]) / gt[1])) - 1
    py_lo = int(np.floor((sy_max - gt[3]) / gt[5]))
    py_hi = int(np.ceil((sy_min - gt[3]) / gt[5])) - 1

    px_lo = max(0, px_lo)
    px_hi = min(W - 1, px_hi)
    py_lo = max(0, py_lo)
    py_hi = min(H - 1, py_hi)

    if px_hi < px_lo or py_hi < py_lo:
        raise WorkerError(
            'VIIRS shapefile lies outside the reference raster extent.')

    fire_max_dim = max(px_hi - px_lo, py_hi - py_lo)
    p = max(1, int(round(padding * fire_max_dim))) if padding > 0 else 0
    px_lo = max(0, px_lo - p)
    px_hi = min(W - 1, px_hi + p)
    py_lo = max(0, py_lo - p)
    py_hi = min(H - 1, py_hi + p)

    xmin = gt[0] + px_lo * gt[1]
    xmax = gt[0] + (px_hi + 1) * gt[1]
    ymax = gt[3] + py_lo * gt[5]
    ymin = gt[3] + (py_hi + 1) * gt[5]
    return xmin, ymin, xmax, ymax


def _verify_viirs_bin_nonzero(path: str) -> None:
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise WorkerError(f'Cannot open VIIRS bin: {path}')
    try:
        arr = ds.GetRasterBand(1).ReadAsArray()
    finally:
        ds = None
    if arr is None or np.nansum(arr) == 0:
        raise WorkerError(
            'No VIIRS fire pixels in bbox during the chosen date range.')


def _read_dims(path: str):
    """(width, height) of an ENVI/GDAL raster.

    gdal.Open() returns None rather than raising when a file is
    missing, unreadable, or still being written -- the last is a real
    possibility here, since this runs immediately after the AOI stack
    is built. Dereferencing that None raised deep inside the
    background worker and surfaced on the fire list as an unpacking
    error with no indication of which file was at fault.

    Raises AoiStackError naming the path instead, so the fire's error
    message says what actually went wrong.
    """
    from .aoi_stack import AoiStackError
    if not path:
        raise AoiStackError('no raster path given for dimension read')
    if not os.path.isfile(path):
        raise AoiStackError(f'raster does not exist: {path}')
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise AoiStackError(
            f'GDAL could not open {path} '
            f'({os.path.getsize(path) if os.path.isfile(path) else 0} '
            f'bytes) -- it may be incomplete or missing its header')
    try:
        w, h = ds.RasterXSize, ds.RasterYSize
        if not w or not h:
            raise AoiStackError(
                f'{path} reports a degenerate size {w}x{h}')
        return w, h
    finally:
        ds = None


def _compute_viirs_area_ha(viirs_bin: str) -> float:
    """Approximate fire-pixel area (hectares) from the rasterized hint."""
    ds = gdal.Open(viirs_bin, gdal.GA_ReadOnly)
    if ds is None:
        return 0.0
    try:
        arr = ds.GetRasterBand(1).ReadAsArray()
        gt = ds.GetGeoTransform()
    finally:
        ds = None
    if arr is None:
        return 0.0
    px_area_m2 = abs(gt[1] * gt[5])
    n_fire_px = int(np.count_nonzero(arr))
    return round(n_fire_px * px_area_m2 / 10000.0, 2)


# ---------------------------------------------------------------------------
# Year-wide VIIRS shp dir lookup
# ---------------------------------------------------------------------------

def _year_shp_dir_for(fire: FireInfo) -> str:
    """Return the per-year shared VIIRS shp dir, or raise WorkerError."""
    by_year = getattr(state, 'viirs_shp_dirs_by_year', None) or {}
    shp_dir = by_year.get(fire.fire_year)
    if not shp_dir:
        from . import year_viirs
        shp_dir = year_viirs.year_shp_dir(state, fire.fire_year)
    if not shp_dir or not os.path.isdir(shp_dir):
        raise WorkerError(
            f'Year-wide VIIRS data missing for {fire.fire_year} '
            f'(expected at {shp_dir!r}). Restart the server to run '
            f'the bootstrap download.')
    return shp_dir


def _seeded_shp_matches_fire(shp_path: str, fire: FireInfo) -> bool:
    """Verify a cached cumulative shapefile actually belongs to *fire*.

    The previous version trusted any ``VIIRS_VNP14IMG_*.shp`` in
    ``cache_dir`` to match the fire — but a stale shapefile from a
    previous prepare (e.g. after a partial cancel, a crash mid-run, or
    a fire-name reuse) would silently feed the wrong point set into
    tight-bounds derivation. The result was a crop targeting the wrong
    AOI, which is the most credible explanation for "fire mapping
    sometimes works, sometimes doesn't".

    Two cheap checks:
      1. The filename's start/end timestamps fall inside the fire's
         viirs_start_date / viirs_end_date. The accumulate writer
         encodes actual detection datetimes into the basename
         (``VIIRS_VNP14IMG_<startdt>_<enddt>``).
      2. The geometry envelope of the shapefile lies inside the fire's
         bbox_native (with a 1-pixel slack to absorb the rasterize
         buffer). If the seeded shapefile spans points far outside the
         user's bbox, it was meant for a different fire.

    Returns True iff both checks pass. Either failure → fall through
    to a fresh accumulate.
    """
    # 1) Filename date-range check
    try:
        stem = os.path.splitext(os.path.basename(shp_path))[0]
        # 'VIIRS_VNP14IMG_<startdt>_<enddt>'
        parts = stem.split('_')
        if len(parts) < 4:
            return False
        # The compact form (YYYYMMDDTHHMM or YYYYMMDD) starts at parts[2].
        start_tok = parts[2]
        end_tok = parts[3]
        # Trim any time component so we're comparing at day resolution.
        start_day = start_tok[:8]
        end_day = end_tok[:8]
    except (IndexError, AttributeError):
        return False

    if not (fire.viirs_start_date and fire.viirs_end_date):
        return False
    fire_start_compact = fire.viirs_start_date.replace('-', '')
    fire_end_compact = fire.viirs_end_date.replace('-', '')
    if start_day < fire_start_compact or end_day > fire_end_compact:
        return False

    # 2) Geometry envelope must lie inside the fire's bbox_native.
    bb = fire.bbox_native
    if bb is None or len(bb) != 4:
        return False
    try:
        import geopandas as gpd
        gdf = gpd.read_file(shp_path)
    except Exception:
        return False
    if gdf.empty:
        # Empty seed contributes nothing — drop and re-accumulate.
        return False
    try:
        sx_min, sy_min, sx_max, sy_max = (
            float(v) for v in gdf.total_bounds)
    except (TypeError, ValueError):
        return False
    fxmin, fymin, fxmax, fymax = (float(v) for v in bb)
    # 30 m slack — a single pixel either way is well below buffer_m=375.
    slack = 30.0
    if (sx_min < fxmin - slack or sx_max > fxmax + slack
            or sy_min < fymin - slack or sy_max > fymax + slack):
        return False
    return True


def _fast_accumulate_from_index(fire: FireInfo, cache_dir: str):
    """Query the year-wide GPKG index for *fire*'s bbox + date window and
    write a cumulative shapefile matching the slow path's output contract
    (basename ``VIIRS_VNP14IMG_<startdt>_<enddt>``, columns
    ``det_dt``/``age_days``/...). Returns the .shp path on success, or
    ``None`` when the index is unavailable / unreadable so the caller can
    fall back to ``viirs.utils.accumulate``.

    Raises :class:`WorkerError` if the index exists but yields no features
    in the bbox+date window — same user-facing semantics as the slow path
    when the year-wide tree is empty for that query.
    """
    from . import year_viirs
    save_dir = year_viirs.year_viirs_dir(state, fire.fire_year)
    index_path = year_viirs.year_index_path(save_dir)
    if not os.path.isfile(index_path):
        return None

    try:
        import geopandas as gpd
        import pandas as pd
    except ImportError:
        return None

    if not (fire.viirs_start_date and fire.viirs_end_date and fire.bbox_native):
        return None

    bbox = tuple(float(v) for v in fire.bbox_native)
    start_compact = fire.viirs_start_date.replace('-', '') + '0000'
    end_compact = fire.viirs_end_date.replace('-', '') + '2359'

    try:
        gdf = gpd.read_file(index_path, bbox=bbox, layer='viirs')
    except Exception as exc:
        sys.stderr.write(
            f'[viirs_worker] year-index read failed ({exc!r}); '
            f'falling back to per-granule walk\n')
        return None

    if 'det_dt' not in gdf.columns:
        return None

    # Date filter in pandas — bbox already pruned the spatial population
    # via the GPKG R-tree.
    mask = (gdf['det_dt'] >= start_compact) & (gdf['det_dt'] <= end_compact)
    gdf = gdf[mask].copy()
    if gdf.empty:
        raise WorkerError(
            'No VIIRS fire pixels in bbox / date range. '
            'Try a larger bbox or a wider date window.')

    # Reconstruct datetime, sort, derive age_days exactly like accumulate.
    gdf['detection_datetime'] = pd.to_datetime(
        gdf['det_dt'], format='%Y%m%d%H%M')
    gdf.drop(columns=['det_dt'], inplace=True)
    gdf.sort_values('detection_datetime', inplace=True)
    gdf.reset_index(drop=True, inplace=True)

    fixed_start_dt = gdf['detection_datetime'].iloc[0]
    batch_end_dt = gdf['detection_datetime'].iloc[-1]
    gdf['age_days'] = (
        (batch_end_dt - gdf['detection_datetime']).dt.total_seconds()
        / 86400.0).round(2)

    out = gdf.copy()
    out['det_dt'] = out['detection_datetime'].dt.strftime('%Y-%m-%d %H:%M')
    out.drop(columns=['detection_datetime'], inplace=True)

    # DBF 10-char column truncation, mirroring accumulate._shorten_columns.
    rename = {c: c[:10] for c in out.columns
              if c != 'geometry' and len(c) > 10}
    if rename:
        out.rename(columns=rename, inplace=True)

    start_tag = fixed_start_dt.strftime('%Y%m%dT%H%M')
    end_tag = batch_end_dt.strftime('%Y%m%dT%H%M')
    stem = f'VIIRS_VNP14IMG_{start_tag}_{end_tag}'
    out_path = os.path.join(cache_dir, f'{stem}.shp')
    out.to_file(out_path)
    _set_progress(fire, 'accumulating',
                  detail=f'index hit: {len(out)} features',
                  fraction=1.0)
    return out_path


def accumulate_for_fire(fire: FireInfo, cache_dir: str,
                        ref_raster: str) -> str:
    """Run ``viirs.utils.accumulate`` for *fire* against the year-wide shp
    dir, writing the cumulative shapefile into cache_dir. Returns the
    cumulative .shp path. Raises WorkerError on no-features.

    Idempotent **and** validating: when a cumulative
    ``VIIRS_VNP14IMG_*.shp`` is already present at the top of
    *cache_dir* (e.g. seeded by the create handler after the user
    clicked Preview Hint, or a leftover from a prior prepare), this
    function checks the shapefile's filename date-range and geometry
    envelope against the fire's ``viirs_start_date``,
    ``viirs_end_date``, and ``bbox_native``. A matching seed is reused;
    a mismatched seed is removed (along with its sidecar files) and a
    fresh accumulate runs.

    Wires accumulate's progress_cb into ``_set_progress`` so the UI gets
    sub-stage updates ("date 5/12: ...") while the per-day shapefile
    loads run, and so cancel is observed inside the inner loop instead
    of waiting for accumulate to return."""
    import glob
    seeded = sorted(glob.glob(
        os.path.join(cache_dir, 'VIIRS_VNP14IMG_*.shp')))
    for shp in list(seeded):
        if _seeded_shp_matches_fire(shp, fire):
            return shp
        # Stale seed — wipe shapefile + sidecars so the fresh accumulate
        # below can write into cache_dir without colliding on a basename
        # that happens to match the new run's date range.
        stem = os.path.splitext(shp)[0]
        for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
            try:
                os.remove(stem + ext)
            except FileNotFoundError:
                pass
            except OSError as exc:
                sys.stderr.write(
                    f'[viirs_worker] could not remove stale seed '
                    f'{stem + ext}: {exc}\n')

    # Fast path: query the year-wide GeoPackage index built by
    # year_viirs.build_year_index. Single bbox-pushdown read instead of
    # opening hundreds of per-granule .shp files. Falls back to the
    # per-granule walk when the index hasn't been built yet (older
    # deployments) or the read fails.
    fast_path = _fast_accumulate_from_index(fire, cache_dir)
    if fast_path is not None:
        return fast_path

    from viirs.utils.accumulate import accumulate
    shp_dir = _year_shp_dir_for(fire)

    start_compact = fire.viirs_start_date.replace('-', '')
    end_compact = fire.viirs_end_date.replace('-', '')

    cancel_event = fire.cancel_event

    def _accumulate_cb(msg: str) -> None:
        # Cooperative cancel: accumulate emits one log line per date
        # group + setup lines. Raising here unwinds out of accumulate.
        if cancel_event is not None and cancel_event.is_set():
            raise WorkerCancelled()
        # Pluck "[k/N]" out of accumulate's log lines so the UI shows
        # progress within the accumulating stage. Setup lines (no
        # bracket prefix) become detail text but don't carry a fraction.
        m = _ACC_PROGRESS_RE.match(msg.strip())
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            frac = (k / n) if n > 0 else None
            _set_progress(fire, 'accumulating',
                          detail=f'date {k}/{n}', fraction=frac)
        else:
            # Setup / summary lines — pass the trimmed message as detail
            # without a fraction so the bar holds its position.
            stripped = msg.strip()
            if stripped.startswith('[INFO]'):
                stripped = stripped[len('[INFO]'):].strip()
            if stripped:
                _set_progress(fire, 'accumulating', detail=stripped[:100])

    try:
        acc_paths = accumulate(
            shp_dir=shp_dir,
            start_str=start_compact,
            end_str=end_compact,
            reference_raster=ref_raster,
            output_dir=cache_dir,
            final_only=True,
            bbox=fire.bbox_native,
            progress_cb=_accumulate_cb,
        )
    except WorkerCancelled:
        raise
    except Exception as exc:
        raise WorkerError(f'accumulate failed: {exc}')
    if not acc_paths:
        raise WorkerError(
            'No VIIRS fire pixels in bbox / date range. '
            'Try a larger bbox or a wider date window.')
    return acc_paths[-1]


# ---------------------------------------------------------------------------
# Worker thread body
# ---------------------------------------------------------------------------

def _viirs_worker(fire: FireInfo) -> None:
    """Run the full VIIRS prepare pipeline for *fire*. Sets fire.status
    on completion / failure / cancel."""
    cache_dir = os.path.join(state.output_root, '.web_cache',
                             fire.fire_numbe)
    os.makedirs(cache_dir, exist_ok=True)
    fire.cache_dir = cache_dir
    fire.cancel_event = fire.cancel_event or threading.Event()

    ref_raster = state.rasters_by_year.get(fire.fire_year) \
        or state.raster_path

    try:
        # ---- Stage 0: fetch VIIRS for THIS AOI only ----
        # The province-wide download that used to run at server startup
        # is gone (it dominated boot time). Instead each confirmed fire
        # pulls the granules its own bbox + date window needs, which is
        # a tiny fraction of the province and finishes in seconds.
        # Output is mirrored into the fire console so the user can
        # watch it after confirming the AOI.
        _set_progress(fire, 'downloading_viirs',
                      detail='downloading VIIRS for this AOI')
        try:
            from . import year_viirs as _yv
            from .overview import _bbox_to_wgs84

            ds_ref = gdal.Open(ref_raster, gdal.GA_ReadOnly)
            crs_wkt = ds_ref.GetProjection() if ds_ref else ''
            ds_ref = None
            bx0, by0, bx1, by1 = fire.bbox_native
            w_, s_, e_, n_ = _bbox_to_wgs84(crs_wkt, bx0, by0, bx1, by1)

            start_dt = datetime.datetime.strptime(
                fire.viirs_start_date, '%Y-%m-%d')
            end_dt = datetime.datetime.strptime(
                fire.viirs_end_date, '%Y-%m-%d')

            def _console(msg):
                fire.console_log.append(msg.rstrip())

            fire.console_log.append(
                f'  Fetching VIIRS for this AOI '
                f'({fire.viirs_start_date} → {fire.viirs_end_date}) ...')
            _yv.refresh_aoi_viirs(
                state, fire.fire_year, (w_, s_, e_, n_),
                start_dt, end_dt, ref_raster,
                label=fire.fire_numbe, log_cb=_console)
        except Exception as exc:
            # Never fatal: whatever is already on disk (including
            # everything fetched under the old province-wide scheme) is
            # still usable, and red-wins covers the no-VIIRS case.
            sys.stderr.write(
                f'[viirs_worker] {fire.fire_numbe}: AOI VIIRS refresh '
                f'failed ({exc}) — continuing with data already on '
                f'disk.\n')
            fire.console_log.append(
                f'  VIIRS AOI download failed ({exc}); using data '
                f'already on disk.')
        if fire.cancel_event.is_set():
            raise WorkerCancelled()

        # ---- Stage 1: accumulate VIIRS from year-wide shp dir ----
        # This is best-effort: if no VIIRS fire pixels exist in the
        # user's bbox + date range, the fire still proceeds — the user
        # can switch to "red wins" hint mode on the fire mapping page.
        acc_shp = None
        viirs_cropped = None
        _set_progress(fire, 'accumulating',
                      detail='aggregating shapefiles')
        try:
            acc_shp = accumulate_for_fire(fire, cache_dir, ref_raster)
        except WorkerError as exc:
            sys.stderr.write(
                f'[viirs_worker] {fire.fire_numbe}: VIIRS accumulate '
                f'returned no data ({exc}) — proceeding without VIIRS '
                f'hint.\n')
        if fire.cancel_event.is_set():
            raise WorkerCancelled()

        # ---- Stage 2: build the 12-band stack for the user's AOI ----
        # Previously this cut the AOI out of a pre-built province-wide
        # stack on the ramdisk. That stack is gone; the equivalent
        # product is now generated directly from the median composite
        # and the latest MRAP mosaic, reading only the AOI window.
        _set_progress(fire, 'cropping',
                      detail='building 12-band AOI stack on ramdisk',
                      fraction=0.05)
        from .aoi_stack import ensure_aoi_stack, AoiStackError

        def _stack_progress(detail, frac):
            _set_progress(fire, 'cropping',
                          detail=f'AOI stack: {detail}',
                          fraction=0.05 + 0.20 * float(frac))

        # An explicit request wins; otherwise the newest Sentinel-2
        # acquisition over this AOI, which is what "L2 recent" means.
        # With auto-refresh L2 on, "newest" includes the AWS mirror and
        # the build may take scenes from it; if that fails, the newest
        # local acquisition is built from local zips instead.
        _explicit_l2 = getattr(fire, 'l2_start_date', '') or ''
        _initial_l2_date = _explicit_l2
        _local_l2_date = ''
        _is_l2 = (getattr(fire, 'post_source', 'l2') or 'l2') == 'l2'
        if not _initial_l2_date and _is_l2:
            try:
                from .prepare import l2_reference_date
                _local_l2_date = l2_reference_date(fire)
                _initial_l2_date = _local_l2_date
                if getattr(fire, 'auto_refresh_l2', False):
                    _initial_l2_date = (l2_reference_date(
                        fire, use_mirror=True) or _local_l2_date)
            except Exception as _rexc:
                sys.stderr.write(
                    f'[viirs_worker] {fire.fire_numbe}: L2 reference '
                    f'date unavailable ({_rexc}); building the default\n')
        try:
            from .prepare import l2_mirror_allowed
            _l2_mirror = _is_l2 and l2_mirror_allowed(fire, _explicit_l2)
        except Exception:
            _l2_mirror = False

        def _build_primary(l2_date, allow_mirror):
            return ensure_aoi_stack(
                fire.fire_numbe, fire.bbox_native,
                progress_cb=_stack_progress,
                instance_key=getattr(state, 'shared_root', '') or '',
                post_source=getattr(fire, 'post_source', 'l2') or 'l2',
                ref_raster=ref_raster,
                log_cb=lambda m: fire.console_log.append(m.rstrip()),
            # Date the L2 product by the DATA it contains.
            #
            # An empty start date produces <prefix>_l2.bin, whose key
            # is taken from the MOSAIC date in the filename -- so a
            # composite built from the 21 September acquisition was
            # listed as 23 September, the date of the province-wide
            # mosaic that happened to be newest. Naming the acquisition
            # makes the file <prefix>_l2_d<acq>.bin, and the date shown
            # in Sources is then the date of the imagery in it.
            l2_start_date=l2_date,
            l2_allow_mirror=allow_mirror)

        try:
            stack_info = _build_primary(_initial_l2_date, _l2_mirror)
        except AoiStackError as exc:
            if not (_l2_mirror and not _explicit_l2 and _local_l2_date):
                raise WorkerError(f'AOI stack build failed: {exc}')
            fire.console_log.append(
                f'  L2 {_initial_l2_date} with mirror scenes failed '
                f'({exc}); building {_local_l2_date} from local zips')
            try:
                stack_info = _build_primary(_local_l2_date, False)
            except AoiStackError as exc2:
                raise WorkerError(f'AOI stack build failed: {exc2}')
        crop_bin = stack_info['path']

        # Cloud cover for this AOI's tiles over every date on the
        # mirror, read in the background so the Date select menu has
        # it when it is opened.
        try:
            from .prepare import prefetch_mirror_metadata
            prefetch_mirror_metadata(fire)
        except Exception:
            pass

        # The second default product, built HERE and synchronously.
        #
        # A new fire must end up with both an MRAP composite and an L2
        # recent product. Doing this in a background thread near the
        # end of the worker left too many ways to miss it, and missing
        # it is exactly what happened: fires were created with an L2
        # product and no MRAP composite of any date. The clip from the
        # province-wide mosaic is a windowed read, so the cost of doing
        # it inline is small compared with the L2 composite that has
        # just finished.
        #
        # Reference dates are independent: the MRAP composite is dated
        # by the newest <date>_mrap.bin in /data/mrap_bc, the L2 recent
        # product by the newest Sentinel-2 acquisition over this AOI.
        # Whichever of the two the primary build above already made is
        # skipped rather than rebuilt.
        try:
            fire.crop_bin = crop_bin        # so the enumeration sees it
            from .prepare import ensure_default_products
            _res = ensure_default_products(
                fire, ref_raster=ref_raster,
                instance_key=getattr(state, 'shared_root', '') or '',
                log=lambda m: fire.console_log.append(m))
            fire.console_log.append(
                f'[defaults] MRAP reference {_res["mrap"] or "unknown"}, '
                f'L2 reference {_res["l2"] or "unknown"}; '
                f'built {", ".join(_res["built"]) or "nothing"}'
                + (f'; already present {", ".join(_res["skipped"])}'
                   if _res['skipped'] else ''))
            sys.stderr.write(
                f'[viirs_worker] {fire.fire_numbe}: default products -- '
                f'MRAP ref {_res["mrap"] or "?"}, L2 ref '
                f'{_res["l2"] or "?"}, built {_res["built"] or "none"}, '
                f'present {_res["skipped"] or "none"}\n')
        except Exception as _dexc:
            msg = (f'[defaults] second default product failed: '
                   f'{type(_dexc).__name__}: {_dexc}')
            fire.console_log.append(msg)
            sys.stderr.write(
                f'[viirs_worker] {fire.fire_numbe}: {msg}\n')

        if fire.cancel_event.is_set():
            raise WorkerCancelled()

        # Rasterize VIIRS onto the cropped extent (if we have data).
        if acc_shp and os.path.isfile(acc_shp):
            _set_progress(fire, 'cropping',
                          detail='rasterizing VIIRS onto the AOI grid',
                          fraction=0.5)
            try:
                from viirs.utils.rasterize import rasterize_shapefile
                crop_rast_dir = os.path.join(cache_dir, '_viirs_crop')
                os.makedirs(crop_rast_dir, exist_ok=True)
                _invalidate_stale_rasterize(acc_shp, crop_rast_dir)
                viirs_cropped = rasterize_shapefile(
                    shp_path=acc_shp,
                    ref_image=crop_bin,
                    output_dir=crop_rast_dir,
                    buffer_m=_RASTERIZE_BUFFER_M,
                )
                if viirs_cropped and os.path.isfile(viirs_cropped):
                    try:
                        _verify_viirs_bin_nonzero(viirs_cropped)
                    except WorkerError:
                        sys.stderr.write(
                            f'[viirs_worker] {fire.fire_numbe}: '
                            f'rasterized VIIRS has no fire pixels — '
                            f'proceeding without VIIRS hint.\n')
                        viirs_cropped = None
                else:
                    viirs_cropped = None
            except Exception as exc:
                sys.stderr.write(
                    f'[viirs_worker] {fire.fire_numbe}: VIIRS rasterize '
                    f'failed ({exc}) — proceeding without.\n')
                viirs_cropped = None
        if fire.cancel_event.is_set():
            raise WorkerCancelled()

        # Generate previews from the crop.
        _set_progress(fire, 'cropping',
                      detail='rendering previews and hint',
                      fraction=0.75)
        from .preview import generate_all_previews
        views = generate_all_previews(crop_bin, cache_dir, fire.fire_numbe)
        # Record the crop's georeferencing against these previews so
        # split-view sync can align them with results rendered at a
        # different padding.
        try:
            from .mapping import record_base_preview_geo
            record_base_preview_geo(cache_dir, crop_bin)
        except Exception:
            pass

        crop_w, crop_h = _read_dims(crop_bin)
        sample_size = max(state.min_samples, min(
            state.max_samples,
            int(round(crop_w * crop_h * state.sample_rate))))

        # Set fire.cache_dir so _overlay_mask_on_post can resolve it.
        fire.cache_dir = cache_dir

        def _render_generic_hint(mask_path):
            """Write previews/hint.png for whichever mask is active.

            'Hint perimeter' is only offered in the view menu when this
            file exists, so it must be produced during creation --
            whatever the hint source -- rather than as a side effect of
            a later interaction.
            """
            if not mask_path or not os.path.isfile(mask_path):
                return False
            try:
                from .mapping import _overlay_mask_on_post
                _overlay_mask_on_post(
                    fire, mask_path, 'hint', (0.0, 0.8, 0.2))
                return os.path.isfile(
                    os.path.join(cache_dir, 'previews', 'hint.png'))
            except Exception as exc:
                sys.stderr.write(
                    f'[viirs_worker] hint overlay generation failed: '
                    f'{exc}\n')
                return False

        # The generic previews/hint.png is rendered further below, once
        # the ACTIVE hint is known. It used to be written here and only
        # when VIIRS existed -- so with red-wins as the default hint
        # (the normal case now that VIIRS downloading is off) the file
        # was never created at fire creation, the 'hint' view was
        # therefore never registered, and "Hint perimeter" only
        # appeared in the menu after some later action happened to
        # render it.

        # With VIIRS downloading disabled, a fire whose AOI has no        # granules already on disk would otherwise land in READY with
        # an empty hint and fail at map time with "No hint mask
        # available". Build the red-wins (post) hint up front instead,
        # so the fire is immediately mappable and the UI opens with a
        # working hint selected. The user can still switch modes.
        # Red wins (post) is the default hint, so build it up front
        # whether or not VIIRS exists. VIIRS remains available via the
        # hint buttons when it was downloaded for this AOI.
        _hint_bin = ''
        _hint_mode = 'redwins_post'
        _perimeter_type = 'none'
        if True:
            try:
                from .prepare import build_redwins_hint_for_fire
                fire.crop_bin = crop_bin
                fire.cache_dir = cache_dir
                _rw_path, _rw_err = build_redwins_hint_for_fire(
                    fire, 'redwins_post')
                if _rw_path:
                    _hint_bin = _rw_path
                    _hint_mode = 'redwins_post'
                    _perimeter_type = 'redwins_post'
                    fire.console_log.append(
                        '  Hint: "Red wins (post)" (default).')
                elif viirs_cropped:
                    # Red wins failed but VIIRS is available: use it
                    # rather than leaving the fire without a hint.
                    #
                    # Say WHY loudly. "Red wins (post)" is the default,
                    # so a fire opening on VIIRS looks like the default
                    # was ignored when in fact the default could not be
                    # built for this AOI.
                    _why = _rw_err or 'no reason given'
                    fire.console_log.append(
                        '  NOTE: the default hint "Red wins (post)" '
                        'could not be built (' + str(_why) + '); '
                        'falling back to VIIRS.')
                    _hint_bin = viirs_cropped
                    _hint_mode = 'viirs'
                    _perimeter_type = 'viirs'
                    fire.console_log.append(
                        f'  Red-wins hint could not be built '
                        f'({_rw_err}); falling back to the VIIRS hint.')
                else:
                    fire.console_log.append(
                        f'  No VIIRS data for this AOI, and the red-wins '
                        f'hint could not be built ({_rw_err}).')
            except Exception as exc:
                sys.stderr.write(
                    f'[viirs_worker] {fire.fire_numbe}: red-wins '
                    f'fallback failed: {exc}\n')

        # Render the generic hint overlay now that the active hint is
        # settled, so 'Hint perimeter' is selectable from the moment
        # the fire opens.
        _render_generic_hint(_hint_bin)
        # Register the view whenever a hint MASK exists, not only when
        # the generic hint.png rendered. The preview endpoint serves
        # hint_<mode>.png for an explicit ?hint=, so the view works
        # either way -- gating on the render meant a single failed
        # overlay hid "Hint perimeter" from the menu entirely until
        # some later action happened to produce the file.
        if _hint_bin and 'hint' not in views:
            views.append('hint')

        with state.lock:
            fire.crop_bin = crop_bin
            fire.viirs_bin = viirs_cropped or ''
            fire.hint_bin = _hint_bin
            fire.crop_w = crop_w
            fire.crop_h = crop_h
            fire.padding_used = 0.0
            fire.sample_size = sample_size
            fire.acc_start = fire.viirs_start_date
            fire.acc_end = fire.viirs_end_date
            fire.perimeter_type = _perimeter_type
            fire.hint_mode = _hint_mode
            fire.available_views = views
            # Measure whichever hint is ACTUALLY in use. This only ever
            # measured the VIIRS raster, so with red-wins as the
            # default hint the panel always read "Hint Size: 0.0 ha"
            # even when a large mask was plainly visible.
            # The HINT area, into its own field. fire_size_ha is the
            # BCWS perimeter area and must not be touched here.
            fire.hint_size_ha = (
                _compute_viirs_area_ha(_hint_bin) if _hint_bin else 0.0)
            if _hint_bin and fire.crop_w and fire.crop_h:
                # A hint covering most of the AOI is legal but rarely
                # useful as a seed -- worth saying so rather than
                # letting a poor result look like a parameter problem.
                try:
                    px = fire.hint_size_ha * 10000.0 / (20.0 * 20.0)
                    frac = px / float(fire.crop_w * fire.crop_h)
                    fire.console_log.append(
                        f'  Hint covers {frac:.1%} of the AOI '
                        f'({fire.fire_size_ha:,.0f} ha).')
                    if frac > 0.5:
                        fire.console_log.append(
                            '  NOTE: the hint covers more than half the '
                            'AOI. Red wins is a coarse rule; consider a '
                            'tighter AOI or the other red-wins mode if '
                            'mapping results look poor.')
                except Exception:
                    pass
            fire.status = FireStatus.READY
            fire.is_new = True
            fire.progress = {}
            fire.error_msg = ''

        # Snapshot the previews for the source this fire was built
        # with, then build the other one in the background so the first
        # toggle in the UI is instant rather than a full rebuild.
        try:
            from .prepare import (_stash_previews, prebuild_other_source,
                                  pregenerate_all_hints)
            # Render every hint mode for this source BEFORE stashing so
            # the stash is complete and hint toggles are cache hits.
            pregenerate_all_hints(fire)
            # Stash against the stack THIS worker rendered, captured
            # when the worker started -- not against crop_bin, which
            # the operator may have moved on to another product while
            # this ran.
            _stash_previews(fire, getattr(fire, 'post_source', 'l2'),
                            path=crop_bin)

            # Did both defaults actually land?
            #
            # The build above reports its own outcome, but a product
            # can still be absent for reasons that produced no
            # exception -- so check the disk and say so plainly on the
            # fire's console, where it is visible without reading the
            # server log.
            try:
                from .prepare import (existing_product_keys,
                                      mrap_reference_date)
                _keys = existing_product_keys(fire)
                if not any(k.startswith('mrap_p') for k in _keys):
                    fire.console_log.append(
                        f'[defaults] WARNING: this fire has no MRAP '
                        f'composite. Products present: '
                        f'{sorted(_keys) or "none"}. Newest mosaic '
                        f'date: {mrap_reference_date() or "none found"}')
                if not any(k.startswith('l2_') for k in _keys):
                    fire.console_log.append(
                        f'[defaults] WARNING: this fire has no L2 '
                        f'recent product. Products present: '
                        f'{sorted(_keys) or "none"}')
            except Exception as _vexc:
                fire.console_log.append(
                    f'[defaults] could not verify the default '
                    f'products: {type(_vexc).__name__}: {_vexc}')

            # Build the vector overlays now rather than on first open.
            # This reads the tile shapefile, reprojects every
            # intersecting footprint and rasterizes the per-tile masks
            # -- seconds of work that was previously paid for by the
            # user sitting on "Preparing fire data...". The result is
            # cached beside the stack, so opening the fire is a file
            # read.
            try:
                from .fire_overlays import build_fire_overlays
                ov = build_fire_overlays(state, fire)
                fire.console_log.append(
                    f'  Pre-built map overlays: '
                    f'{len(ov.get("tiles", []))} tile outline(s), '
                    f'{len(ov.get("bcws", {}).get("polygons", []))} BCWS '
                    f'polygon(s), '
                    f'{len(ov.get("bcws", {}).get("points", []))} point(s).')
            except Exception as exc:
                sys.stderr.write(
                    f'[viirs_worker] overlay pre-build skipped: {exc}\n')
            threading.Thread(
                target=prebuild_other_source, args=(fire,),
                daemon=True).start()
        except Exception as exc:
            sys.stderr.write(
                f'[viirs_worker] preview stash/prebuild skipped: '
                f'{exc}\n')

        if _save_fire_state is not None:
            _save_fire_state()
        if _push_notification is not None:
            try:
                viirs_note = (
                    '' if viirs_cropped
                    else ' (no VIIRS data — use red wins for hint)')
                _push_notification(
                    None, 'success',
                    'Fire prepared',
                    f'{fire.fire_numbe} is ready to map.{viirs_note}',
                    fire=fire.fire_numbe)
            except Exception:
                pass

    except WorkerCancelled:
        with state.lock:
            fire.status = FireStatus.PENDING
            fire.progress = {}
        shutil.rmtree(cache_dir, ignore_errors=True)
        # Cancel handler removes the FireInfo from state.fires.

    except WorkerError as exc:
        with state.lock:
            fire.status = FireStatus.ERROR
            fire.error_msg = str(exc)
            fire.progress = {}
        if _save_fire_state is not None:
            _save_fire_state()
        if _push_notification is not None:
            try:
                _push_notification(
                    None, 'error', 'Prepare failed',
                    f'{fire.fire_numbe}: {exc}',
                    fire=fire.fire_numbe)
            except Exception:
                pass

    except Exception as exc:
        sys.stderr.write(
            f'[viirs_worker] unexpected error in {fire.fire_numbe}: '
            f'{exc!r}\n')
        with state.lock:
            fire.status = FireStatus.ERROR
            fire.error_msg = f'unexpected error: {exc}'
            fire.progress = {}
        if _save_fire_state is not None:
            _save_fire_state()

    finally:
        with state.lock:
            state.viirs_jobs.pop(fire.fire_numbe, None)
            # A fire must never be left sitting on PREPARING.
            #
            # Any exception that is not WorkerError/WorkerCancelled
            # unwinds past the handlers above without touching the
            # status, so the job disappears from the queue while the
            # list keeps saying "preparing" forever, with nothing to say
            # why. Turning that into an ERROR with the last stage makes
            # the failure visible and the fire retryable.
            if fire.status == FireStatus.PREPARING:
                last = ''
                try:
                    last = (fire.progress or {}).get('stage', '') or ''
                except Exception:
                    last = ''
                fire.status = FireStatus.ERROR
                fire.error_msg = (
                    'Preparation stopped unexpectedly'
                    + (f' during "{last}"' if last else '')
                    + '. See the console for the last step reached.')
                fire.progress = {}
                fire.console_log.append(
                    '  ERROR: preparation stopped unexpectedly'
                    + (f' during "{last}".' if last else '.'))
                sys.stderr.write(
                    f'[viirs_worker] {fire.fire_numbe}: left PREPARING '
                    f'after the worker exited (last stage: '
                    f'{last or "unknown"}); marked ERROR\n')
        if _save_fire_state is not None:
            try:
                _save_fire_state()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Module-level FIFO dispatcher
# ---------------------------------------------------------------------------

_dispatch_queue: 'Queue[FireInfo]' = Queue()
_dispatcher_started = False
_dispatcher_lock = threading.Lock()


def _ensure_dispatcher():
    """Lazy-start the dispatch thread on first init()."""
    global _dispatcher_started
    with _dispatcher_lock:
        if _dispatcher_started:
            return
        n = max(1, int(getattr(state, 'viirs_concurrent_jobs', 1) or 1))
        for i in range(n):
            t = threading.Thread(
                target=_dispatch_loop, daemon=True,
                name=f'viirs-dispatch-{i}')
            t.start()
        _dispatcher_started = True


def _dispatch_loop():
    while True:
        try:
            fire = _dispatch_queue.get(timeout=60)
        except Empty:
            continue
        if fire is None:
            continue
        try:
            _viirs_worker(fire)
        except Exception as exc:
            # Anything escaping _viirs_worker used to be logged to
            # stderr only, leaving the fire stuck in PREPARING with a
            # spinner forever -- or showing a raw exception string on
            # the list with no clue which stage failed. Record a
            # readable error against the fire AND log the traceback,
            # so the list is honest and the log is diagnosable.
            import traceback
            tb = traceback.format_exc()
            sys.stderr.write(
                f'[viirs_worker] preparation of '
                f'{getattr(fire, "fire_numbe", "?")} failed: '
                f'{type(exc).__name__}: {exc}\n{tb}\n')
            try:
                # Match how this module already reports errors (see the
                # status assignments above) rather than importing a
                # helper that lives in app.py and would create a cycle.
                msg = str(exc).strip() or type(exc).__name__
                with state.lock:
                    fire.status = FireStatus.ERROR
                    fire.error_msg = (
                        f'Preparation failed '
                        f'({type(exc).__name__}): {msg}. See the '
                        f'server log for the full traceback.')
                    fire.progress = {}
                if _save_fire_state is not None:
                    _save_fire_state()
            except Exception as exc2:
                sys.stderr.write(
                    f'[viirs_worker] could not record the failure: '
                    f'{exc2!r}\n')
        finally:
            _dispatch_queue.task_done()


def submit_fire(fire: FireInfo) -> None:
    """Enqueue *fire* for VIIRS prepare. Should be called *after* the
    fire has been added to state.fires under state.lock with status
    PREPARING. The dispatcher will pick it up FIFO."""
    if state is None:
        raise RuntimeError('viirs_worker not initialised')
    _ensure_dispatcher()
    with state.lock:
        state.viirs_jobs[fire.fire_numbe] = None
    _dispatch_queue.put(fire)


def cancel_fire(fire: FireInfo) -> bool:
    """Signal cancel to a running prepare. Idempotent."""
    if state is None:
        return False
    if fire.cancel_event is None:
        fire.cancel_event = threading.Event()
    fire.cancel_event.set()
    with state.lock:
        proc = state.viirs_subprocs.get(fire.fire_numbe)
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return True
