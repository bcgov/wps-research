"""Per-fire state management for the VIIRS-web interface.

Differs from the polygon-driven sibling: fires are user-created from a
drawn bbox + date range. There is no polygon shapefile; fire identity
is the user-supplied name."""

import math
import os
import re
import threading
from collections import deque
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

CONSOLE_LOG_MAX_LINES = 2000

# Regex for user-supplied fire names. Reused for path-traversal validation.
# Must start with alnum; remaining chars from a small safe set; max 64.
FIRE_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$')


def record_artifact(fire, path: str, kind: str = '') -> None:
    """Note that *path* belongs to *fire*.

    Called wherever the application creates something for a fire, so
    the record -- not a filename pattern -- decides what deletion
    removes. Idempotent, and never raises: a manifest is bookkeeping,
    and failing to note a path must not fail the work that created it.
    """
    try:
        if not path:
            return
        p = os.path.abspath(path)
        lst = getattr(fire, 'artifacts', None)
        if lst is None:
            fire.artifacts = lst = []
        for e in lst:
            if isinstance(e, dict) and e.get('path') == p:
                return
        lst.append({'path': p, 'kind': kind or '',
                    'at': round(time.time(), 3)})
    except Exception:
        pass


def fire_artifact_paths(fire) -> list:
    """Absolute paths this fire owns, newest first."""
    out = []
    for e in (getattr(fire, 'artifacts', None) or []):
        if isinstance(e, dict) and e.get('path'):
            out.append(e['path'])
        elif isinstance(e, str):
            out.append(e)
    return sorted(set(out), reverse=True)


def _is_valid_fire_name(name: str) -> bool:
    """Return True iff *name* is a safe user-supplied fire identifier.

    Rejects empty, oversized, traversal substring (..), path separators,
    and anything outside the FIRE_NAME_RE alphabet."""
    if not isinstance(name, str) or not name:
        return False
    if '..' in name or '/' in name or '\\' in name:
        return False
    return bool(FIRE_NAME_RE.fullmatch(name))


class FireStatus(str, Enum):
    PENDING = "pending"
    PREPARING = "preparing"
    READY = "ready"
    MAPPING = "mapping"
    MAPPED = "mapped"
    ACCEPTED = "accepted"
    ERROR = "error"


def classified_names(fire) -> list:
    """Candidate filenames for a fire's classified mask, best first.

    The mapping CLI names its output after the INPUT image:
    ``<image>.bin_classified.bin``. That image used to be
    ``<cache>/<FIRE>_crop.bin``, so the whole codebase hardcoded
    ``<FIRE>_crop.bin_classified.bin``.

    The image is now the per-AOI stack on the ramdisk
    (``<date>_stack_<fire>_<hash>[_l2].bin``), so the CLI writes
    ``<date>_stack_<fire>_<hash>[_l2].bin_classified.bin`` and every
    lookup for the old name misses. The symptom is subtle and
    expensive: mapping succeeds, the mask is written, but the result
    overlay cannot be found, so agreement comes back -1 and the run is
    reported as FAILED.

    Legacy names are kept in the list so fires mapped before the
    ramdisk change still resolve.
    """
    names = []
    crop = getattr(fire, 'crop_bin', '') or ''
    if crop:
        names.append(os.path.basename(crop) + '_classified.bin')
    fn = getattr(fire, 'fire_numbe', '')
    names += [f'{fn}_crop.bin_classified.bin',
              f'{fn}_crop_classified.bin',
              f'{fn}_classified.bin']
    # De-duplicate, preserving order.
    seen = set()
    return [n for n in names if not (n in seen or seen.add(n))]


def find_classified(fire, search_dirs) -> str:
    """First existing classified mask for *fire* across *search_dirs*."""
    for d in search_dirs:
        if not d:
            continue
        for n in classified_names(fire):
            cand = os.path.join(d, n)
            if os.path.isfile(cand):
                return cand
    return ''


@dataclass
class FireInfo:
    """Tracks per-fire state through the web workflow."""
    fire_numbe: str
    fire_year: int
    fire_size_ha: float
    # Area of the HINT mask, measured per preparation.
    #
    # Separate from fire_size_ha, which is the BCWS perimeter area for
    # the incident. They were one field, so every preparation -- and,
    # once hints became per-product, every background hint build --
    # overwrote the published perimeter area with whatever the current
    # mask happened to cover. That is why the list's figures moved
    # about and dropped to zero while nobody was editing anything.
    hint_size_ha: float = 0.0
    # Everything this fire owns on disk, recorded as it is created.
    #
    # The authoritative answer to "what belongs to this record", so
    # deletion removes exactly that and nothing else. Globs remain only
    # as a safety net for fires created before this existed; they can
    # never distinguish this record from an earlier one that reused the
    # name, which is precisely how a deleted fire came back.
    artifacts: list = field(default_factory=list)

    status: FireStatus = FireStatus.PENDING
    error_msg: str = ""

    # Paths set during prepare
    cache_dir: str = ""
    crop_bin: str = ""
    hint_bin: str = ""
    perim_bin: str = ""
    viirs_bin: str = ""

    # Crop info
    crop_w: int = 0
    crop_h: int = 0
    padding_used: float = 0.0

    # Accumulation dates
    acc_start: str = ""
    acc_end: str = ""
    perimeter_type: str = ""
    # Default hint is red wins (post): VIIRS downloading is disabled, so
    # most AOIs have no VIIRS coverage and a 'viirs' default would leave
    # them unmappable until the user noticed and switched.
    hint_mode: str = "redwins_post"
    # Drop B8 (and B8A) from the stack handed to the ML stage and from
    # the imagery export. Default ON: B8 adds little for burn
    # discrimination relative to the SWIR bands and costs sampling
    # width. Visualisations and overviews are unaffected -- none of
    # them use B8 -- so this only changes what the classifier sees.
    exclude_b8: bool = True
    # KGC run control. kgc_cancel is polled by the runner's output
    # loop; kgc_proc is the live subprocess so a cancel can terminate
    # it promptly rather than waiting for the next line of output.
    kgc_cancel: bool = False
    kgc_proc: object = None
    # Withhold whole eras from the classifier and the imagery export.
    # Both default ON: the post bands plus a hint carry most of the
    # burn signal, and a narrower stack samples faster. Visualisations
    # are unaffected -- these only change what the model receives.
    exclude_pre_fire: bool = True
    exclude_diff: bool = True
    # Keep ONLY the difference/anomaly bands. Stronger than the era
    # exclusions and mutually exclusive with exclude_diff, which the
    # band selector resolves.
    diff_only: bool = False
    # Remove classified pixels outside the BCWS perimeter polygons.
    clip_to_bcws: bool = False
    # Directory this record wrote when accepted. Empty means this
    # record never accepted anything, so any directory bearing its name
    # belongs to some other fire and must not be removed with it.
    accepted_dir: str = ""
    # Start date for the L2-recent composite (YYYYMMDD).
    # Empty means 'the most recent available', which is what
    # every fire built before this feature used.
    l2_start_date: str = ""
    # Keep the newest L2 product current from local zips AND the AWS
    # mirror ("auto-refresh L2"). On for fires created from now on; a
    # fire saved before the setting existed loads with it off.
    auto_refresh_l2: bool = False
    # Deleted from the list. Distinct from `hidden`, which is a
    # reversible admin action: a removed fire has had its products
    # purged, must not appear anywhere, and must not hold its name.
    removed: bool = False
    # Hand-picked band indices (0-based into the AOI stack). When set,
    # this replaces the checkbox rules entirely; toggling any checkbox
    # clears it.
    band_override: list = field(default_factory=list)
    # Scaling applied to the SELECTED bands before clustering and
    # export. Display is deliberately unaffected.
    scaling: dict = field(default_factory=dict)
    # Clip the selected hint to the BCWS perimeter polygons.
    restrict_hint_bcws: bool = False
    # Last KGC parameters used, so re-opening a fire shows the values
    # that produced its result rather than the defaults.
    kgc_params: dict = field(default_factory=dict)
    # Opaque per-fire GUI state (which views, split, sync, eraser
    # size...). The server does not interpret it; it only needs to
    # survive a reload, and keeping it per fire means a fire re-opens
    # looking as it was left.
    ui_state: dict = field(default_factory=dict)
    # Which post imagery the stack is built from:
    #   'l2'   -- most recent L2A tiles over the AOI (default; recent,
    #             may contain cloud)
    #   'mrap' -- province-wide cloud-screened MRAP composite
    post_source: str = "l2"
    # What the USER selected. post_source is briefly flipped by the
    # background prebuild; this is not, so readers always get a stable
    # answer regardless of when they land.
    user_post_source: str = "l2"
    prebuilding: bool = False
    # Epoch seconds when the fire was created. Drives the newest-first
    # ordering in the fire list; 0 for fires created before this field
    # existed, which sort last.
    created_at: float = 0.0

    # Sampling (computed from crop dims)
    sample_size: int = 0

    # Preview images available
    available_views: list = field(default_factory=list)

    # Mapping results
    last_comparison: str = ""
    last_params: dict = field(default_factory=dict)
    ml_area_ha: float = -1.0  # -1 = not computed

    # Tracking
    previously_accepted: bool = False
    hidden: bool = False
    notes: str = ""
    agreement_pct: float = -1.0   # -1 = not computed
    previously_accepted_agreement_pct: float = -1.0
    # Which source layer the accepted result was produced from.
    #
    # Carried separately from the run list because an accepted result
    # outlives the run that made it: the fire moves on to other
    # products, and Run 0 -- the previously accepted result shown for
    # comparison -- must be attributed to the layer it actually came
    # from, not to whatever is loaded when the comparison is drawn.
    previously_accepted_product: str = ''
    console_log: deque = field(
        default_factory=lambda: deque(maxlen=CONSOLE_LOG_MAX_LINES))
    serial_results: list = field(default_factory=list)
    serial_settings: list = field(default_factory=list)
    recommended_override: Optional[list] = None

    serial_canceled: bool = False
    serial_prev_status: Optional[FireStatus] = None
    serial_accept_promoted: bool = False
    serial_accept_event: Optional[threading.Event] = None

    # Live progress snapshot. For VIIRS prepare the stage values are
    # 'downloading_viirs', 'shapifying', 'accumulating', 'rasterizing',
    # 'cropping' (in order). For mapping/serial they are the fire_mapping
    # CLI's own stage names.
    progress: dict = field(default_factory=dict)

    last_cancel_reason: str = ""
    rebrush_dirty: bool = False

    # ---------- VIIRS-web additions ----------

    # User-drawn bbox in the raster's native CRS — VIIRS download AOI.
    bbox_native: Optional[tuple] = None       # (x_min, y_min, x_max, y_max)
    # Same bbox in WGS84 — for LAADS DAAC URL.
    bbox_wgs84: Optional[tuple] = None        # (W, S, E, N)
    # User-entered date range (YYYY-MM-DD strings).
    viirs_start_date: str = ""
    viirs_end_date: str = ""
    # Flips True the moment the fire reaches READY for the first time.
    # Flips False when a logged-in user opens its detail page. Drives the
    # "new" badge in the fire list.
    is_new: bool = False
    # Cancel signal for the VIIRS prepare worker. Set by the cancel
    # endpoint, polled by the worker between stages.
    cancel_event: Optional[threading.Event] = None


# ---------------------------------------------------------------------
# Parallelism
# ---------------------------------------------------------------------
# Sized from the machine, capped per stage, and overridable by
# environment variable so a smaller box (or a busy one) can be dialled
# back without editing code.
#
# The caps are not arbitrary. More workers helps only where a stage is
# actually parallel and not already saturating something else:
#
#   product builds  -- separate output files, but each build is itself
#                      threaded inside GDAL and holds a full AOI in
#                      memory, so a handful at once uses the machine
#                      without thrashing it.
#   tile extraction -- ZIP reads, mostly disk and decompression.
#   cloud cover     -- remote HTTP against one mirror; the limit here
#                      is politeness and the mirror's tolerance, not
#                      our cores.
#   previews        -- independent PNG renders, cheap and CPU-bound.

import os as _os


def _cpu_count() -> int:
    try:
        return len(_os.sched_getaffinity(0))
    except AttributeError:
        return _os.cpu_count() or 8


def _env_workers(name: str, default: int, cap: int) -> int:
    try:
        v = int(_os.environ.get(name, '') or 0)
        if v > 0:
            return v
    except ValueError:
        pass
    return max(1, min(default, cap))


CPU_COUNT = _cpu_count()

# Stack builds run concurrently; each one is heavy.
PRODUCT_BUILD_WORKERS = _env_workers(
    'FIRE_PRODUCT_BUILD_WORKERS', max(2, CPU_COUNT // 32), 16)
# ZIP reads and per-tile extraction.
TILE_EXTRACT_WORKERS = _env_workers(
    'FIRE_TILE_EXTRACT_WORKERS', max(4, CPU_COUNT // 8), 32)
# Remote metadata reads against the mirror.
CLOUD_COVER_WORKERS = _env_workers(
    'FIRE_CLOUD_COVER_WORKERS', max(8, CPU_COUNT // 16), 24)
# Independent PNG renders.
PREVIEW_WORKERS = _env_workers(
    'FIRE_PREVIEW_WORKERS', max(4, CPU_COUNT // 16), 12)


def describe_parallelism() -> str:
    return (f'{CPU_COUNT} cpu(s); builds={PRODUCT_BUILD_WORKERS}, '
            f'tiles={TILE_EXTRACT_WORKERS}, '
            f'cloud={CLOUD_COVER_WORKERS}, '
            f'previews={PREVIEW_WORKERS}')


class AppState:
    """Global application state shared across all routes."""

    def __init__(self):
        self.lock = threading.RLock()
        self.fires: dict[str, FireInfo] = {}

        # Raster info (active year)
        self.raster_path: str = ""
        self.raster_crs: str = ""
        self.raster_gt = None
        self.raster_W: int = 0
        self.raster_H: int = 0

        # Paths
        self.output_root: str = ""
        self.project_root: str = ""
        self.cli_script: str = ""

        # Multi-year registry
        self.active_year: int = 0
        self.shared_root: str = ""
        self.rasters_by_year: dict = {}     # {year: abs raster path}
        self.outdirs_by_year: dict = {}     # {year: abs per-year out dir}

        # Overview PNG + sidecar JSON paths per year
        self.overview_png_by_year: dict = {}   # {year: abs png path}
        # Low-resolution pyramid level (2000px tall) served to the
        # new-fire page first so the map appears before the full-size
        # overview has finished downloading.
        self.overview_low_png_by_year: dict = {}  # {year: abs png path}
        self.overview_meta_by_year: dict = {}  # {year: abs json path}

        # Year-wide VIIRS shp dirs (downloaded + shapified once at boot;
        # per-fire prepare just runs ``accumulate`` against this dir).
        self.viirs_shp_dirs_by_year: dict = {}  # {year: abs dir}

        self.settings_file: str = ""

        # Defaults
        self.padding: float = 0.1
        self.sample_rate: float = 0.05
        self.min_samples: int = 500
        self.max_samples: int = 30000
        self.max_aoi_fraction: float = 0.10  # max AOI as fraction of full-res image area

        # LAADS DAAC token (read once at startup)
        self.laads_token: str = ""
        self.viirs_download_workers: int = 16
        self.viirs_shapify_workers: int = 8
        # 2 by default so a second AOI can be created and prepared
        # while the first is still building -- the queue already
        # backgrounds the work, but a single dispatch thread made
        # concurrent creation serial in practice. Raise further only
        # with care: each job holds a full AOI stack in /ram and
        # competes for the same disk during L2 extraction.
        self.viirs_concurrent_jobs: int = 2

        # Registry of running VIIRS prepare workers, keyed by fire name.
        # Mirrors _serial_procs / _rebrush_procs shape so cancel handlers
        # can use the same pattern. Each entry is the worker ``Thread``;
        # in-flight subprocesses (e.g. shapify) are tracked separately
        # via Popen handles in viirs_worker.
        self.viirs_jobs: dict = {}        # {fire_name: threading.Thread}
        self.viirs_subprocs: dict = {}    # {fire_name: subprocess.Popen}

        # Authentication — two roles
        # Admin sign-in requires BOTH of these. The username was
        # previously collected by the form and then ignored, so
        # the password alone was the whole credential.
        self.admin_username: str = 'admin'
        self.admin_password: Optional[str] = None
        self.user_password: Optional[str] = None

        # Sessions
        self.sessions: dict = {}
        self.session_file: str = ""

        # IP access control
        self.approved_ips: dict = {}
        self.blocked_ips: dict = {}
        self.pending_ips: dict = {}
        # Retained only so an access_control.yaml written before
        # revocation was folded into blocking can still be read and
        # migrated at start-up. Nothing writes it any more: blocking is
        # the single denial state.
        self.revoked_ips: dict = {}
        self.ip_file: str = ""

        # Recommended settings
        self.recommended_settings: list = []
        self.k_runs_per_setting: int = 3
        self.k_jitter: int = 1

        # Queue tracking
        self.current_job: Optional[dict] = None
        self.waiting_jobs: list = []

        self.stage_timings: dict = {}
        self.notifications: dict = {}
        self.broadcast_cursor: dict = {}
        self.broadcast_counter: int = 0
        self.notification_counter: int = 0

        self.cache_retention: dict = {
            'max_gb': 20.0,
            'max_age_days': 30,
            'sweep_interval_hours': 6,
            'enabled': True,
        }
        self.cache_last_sweep: float = 0.0
        self.batch_status: Optional[dict] = None
        # Background product builds, per fire. Server-side so a batch
        # survives the operator closing the dialog or moving to another
        # fire; the per-fire lock keeps separate fires concurrent.
        self.product_builds: dict = {}

        self.trust_proxy: bool = False
        self.insecure_no_auth: bool = False
        self.allowed_origins: set = set()

        self.login_attempts: dict = {}
        self.fire_state_load_failed: bool = False

    # ------------------------------------------------------------------
    # Fire registry rebuild from disk (no polygon source)
    # ------------------------------------------------------------------

    def init_fires_from_disk(self):
        """Rebuild the fire registry from the per-year output dir.

        Sources:
          1. ``<output_root>/<NAME>/<NAME>_params.yaml`` — accepted fires.
          2. ``<output_root>/.web_cache/<NAME>/`` — in-flight or stale
             fires (no live worker on cold start, so these flip to ERROR).
        """
        import yaml

        if not self.output_root or not os.path.isdir(self.output_root):
            return

        # Pass 1: accepted fires (canonical dir)
        for name in sorted(os.listdir(self.output_root)):
            if not _is_valid_fire_name(name):
                continue
            # A name that was deleted stays deleted.
            #
            # This scan adopts any directory under the output root that
            # looks like a fire and carries a completion marker -- so a
            # results directory left by an EARLIER run of the same
            # incident silently resurrected the fire the operator had
            # just removed. The graveyard is the record of intent and
            # outranks whatever is lying on disk.
            try:
                if name in (self.deleted_fires or {}):
                    sys.stderr.write(
                        '[fires] %s: a directory for this name exists '
                        'but the fire was deleted; not reviving it\n'
                        % name)
                    continue
            except Exception:
                pass
            fire_dir = os.path.join(self.output_root, name)
            if not os.path.isdir(fire_dir):
                continue
            comp = os.path.join(fire_dir, f'{name}_comparison.png')
            if not os.path.isfile(comp):
                continue
            fire = FireInfo(
                fire_numbe=name,
                fire_year=int(self.active_year or 0),
                fire_size_ha=0.0,
                status=FireStatus.ACCEPTED,
                perimeter_type='viirs',
            )
            params_path = os.path.join(fire_dir, f'{name}_params.yaml')
            if os.path.isfile(params_path):
                try:
                    with open(params_path, encoding='utf-8') as pf:
                        pdoc = yaml.safe_load(pf) or {}
                    fi = pdoc.get('fire') or {}
                    try:
                        fire.fire_size_ha = float(
                            fi.get('fire_size_ha', 0) or 0)
                    except (TypeError, ValueError):
                        fire.fire_size_ha = 0.0
                    if not math.isfinite(fire.fire_size_ha):
                        fire.fire_size_ha = 0.0
                    try:
                        fire.hint_size_ha = float(
                            fi.get('hint_size_ha', 0) or 0)
                    except (TypeError, ValueError):
                        fire.hint_size_ha = 0.0
                    try:
                        fire.agreement_pct = float(
                            fi.get('agreement_pct', -1) or -1)
                    except (TypeError, ValueError):
                        fire.agreement_pct = -1.0
                    try:
                        fire.ml_area_ha = float(
                            fi.get('ml_area_ha', -1) or -1)
                    except (TypeError, ValueError):
                        fire.ml_area_ha = -1.0
                    fire.notes = str(fi.get('notes', '') or '')
                    inputs = pdoc.get('inputs') or {}
                    pt = str(inputs.get('perimeter_type', 'viirs')
                             or 'viirs')
                    fire.perimeter_type = pt or 'viirs'
                    acc = pdoc.get('accumulation') or {}
                    fire.viirs_start_date = str(
                        acc.get('start_date', '') or '')
                    fire.viirs_end_date = str(
                        acc.get('end_date', '') or '')
                    fire.acc_start = fire.viirs_start_date
                    fire.acc_end = fire.viirs_end_date
                    bbox = pdoc.get('bbox') or {}
                    if isinstance(bbox.get('native'), list) \
                            and len(bbox['native']) == 4:
                        fire.bbox_native = tuple(
                            float(v) for v in bbox['native'])
                    if isinstance(bbox.get('wgs84'), list) \
                            and len(bbox['wgs84']) == 4:
                        fire.bbox_wgs84 = tuple(
                            float(v) for v in bbox['wgs84'])
                    last_params = {}
                    _context_sections = {
                        'fire', 'run', 'inputs', 'crop', 'sampling',
                        'accumulation', 'bbox',
                    }
                    for section, payload in pdoc.items():
                        if section in _context_sections:
                            continue
                        if isinstance(payload, dict):
                            for k, v in payload.items():
                                last_params[k] = v
                    fire.last_params = last_params
                except Exception:
                    pass
            self.fires[name] = fire

        # Pass 2: in-flight / stale fires from .web_cache
        cache_root = os.path.join(self.output_root, '.web_cache')
        if os.path.isdir(cache_root):
            for name in sorted(os.listdir(cache_root)):
                if not _is_valid_fire_name(name):
                    continue
                if name in self.fires:
                    continue
                cache_dir = os.path.join(cache_root, name)
                if not os.path.isdir(cache_dir):
                    continue
                fire = FireInfo(
                    fire_numbe=name,
                    fire_year=int(self.active_year or 0),
                    fire_size_ha=0.0,
                    status=FireStatus.ERROR,
                    error_msg='interrupted; retry create',
                    cache_dir=cache_dir,
                    perimeter_type='viirs',
                )
                self.fires[name] = fire

        # Restore notes overlay if present
        notes_path = os.path.join(self.output_root, 'notes.yaml')
        if os.path.isfile(notes_path):
            try:
                with open(notes_path, encoding='utf-8') as nf:
                    notes_data = yaml.safe_load(nf) or {}
                for fn, note_text in notes_data.items():
                    if fn in self.fires and note_text:
                        self.fires[fn].notes = str(note_text)
            except Exception:
                pass
