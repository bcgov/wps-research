"""Per-fire preview / status / abort routes (prepare, console, progress).

This is one slice of FireHandler. Methods reference module-level
helpers from ``app`` via top-of-file imports; ``state`` is rebound
in :func:`init` so it tracks the live :class:`AppState` instance
created by ``app.init_app``.
"""

import datetime
import glob
import json
import mimetypes
import os
import re
import shutil
import tempfile
import signal
import subprocess
import traceback
import zipfile
import sys
import threading

# Download archives. One background builder per fire works through the
# NEWEST requested selection (Sources checkboxes change what goes in);
# each archive is built under its own lock, so the status poll and a
# Download click never write the same file at once.
_DL_STATE_LOCK = threading.Lock()
_DL_WANT = {}            # fire -> (sig, plan, result_dir)
_DL_RUNNING = set()      # fires with a builder thread
_DL_SIG_LOCKS = {}       # (fire, sig) -> lock


def _dl_sig_lock(fire_numbe, sig):
    with _DL_STATE_LOCK:
        lk = _DL_SIG_LOCKS.get((fire_numbe, sig))
        if lk is None:
            if len(_DL_SIG_LOCKS) > 256:
                _DL_SIG_LOCKS.clear()
            lk = _DL_SIG_LOCKS[(fire_numbe, sig)] = threading.Lock()
        return lk


def _dl_extra_keys(path):
    """Product keys ticked in the Sources panel, from ?extra=a,b,c."""
    try:
        from urllib.parse import urlparse, parse_qs
        raw = (parse_qs(urlparse(path).query).get('extra') or [''])[0]
    except Exception:
        raw = ''
    out = []
    for k in (raw or '').split(','):
        k = k.strip()
        if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', k) and k not in out:
            out.append(k)
    return out[:50]


# fire -> product keys whose deletion is still running in the background.
_SOURCES_DELETING = {}
_SOURCES_DELETING_LOCK = threading.Lock()
import time
from urllib.parse import urlparse, unquote, parse_qs

import numpy as np
from osgeo import gdal

from ..state import AppState, FireInfo, FireStatus
from ..auth import (
    _hash_token, _normalize_ip, _check_login_rate, _record_failed_login,
    _sweep_expired_sessions, _SESSION_MAX_AGE,
)
from ..notifications import (
    _save_notifications, _load_notifications, _prune_notifications_unlocked,
    _push_notification, _pop_notifications,
)
from ..cache_retention import (
    _save_cache_retention, _load_cache_retention, _dir_bytes_and_mtime,
    _cache_scan, _cache_sweep, _cache_sweep_loop, _cache_sweep_lock,
)
from ..progress import (
    _STAGE_MARKERS, _STAGE_ORDER_FULL, _STAGE_ORDER_RESUME, _STAGE_LABELS,
    _STAGE_TIMINGS_MAX_SAMPLES, _STAGE_FALLBACK,
    _detect_stage, _save_stage_timings, _load_stage_timings,
    _record_stage_duration, _stage_median, _estimate_full_run_seconds,
    _ProgressTracker, _progress_snapshot, _ETA_FUDGE, _ETA_FLOOR_S,
)
from ..mapping import (
    _compute_ml_area, _overlay_mask_on_post, _generate_result_preview,
    _compute_agreement,
)
from ..persistence import (
    _save_sessions, _save_settings, _save_notes, _save_ip_list,
    _save_fire_state, _load_fire_state,
    _save_active_year, _switch_year,
)
from ..brush import (
    _class_brush_exe, _read_envi_mask, _write_envi_mask_like,
    _run_class_brush_only, _align_mask_to_crop_frame,
    _render_comparison_png, _render_ml_classification_png,
    _render_brush_comparison_png,
)
from ..templates import _html_escape, render_template
from ..validation import _PARAM_SPEC, _validate_param, _validate_embed_bands
from ..mapping_cmd import _build_mapping_cmd
from ..io_utils import _atomic_yaml_dump
from ..preview import generate_all_previews
from ..prepare import switch_hint_mode, switch_post_source

# Late-bound to avoid a circular-import: app imports the mixins, then
# app.init_app calls each mixin's ``init`` which re-assigns ``state`` and
# the inter-handler helpers/registries that live in ``app.py``.
state: AppState = None
_HERE = None
_gpu_lock = None
_gpu_queue_lock = None
_gpu_queue = None
_batch_thread = None
_SUBPROCESS_SILENCE_TIMEOUT = None
_batch_cancel = None
_serial_procs = None
_serial_procs_lock = None
_rebrush_procs = None
_rebrush_procs_lock = None
_accept_in_progress = None
_accept_in_progress_lock = None
_accept_file_lock = None
_set_fire_status = None
_terminate_serial_proc = None
_stream_subprocess = None
_get_recommended_settings = None
_clone_setting = None
_batch_map_worker = None
_serial_map_worker = None
_jitter_hdbscan = None
_prepare_fire_sync = None
_accept_fire_sync = None
_ensure_brush_comparison_in_cache = None
# These two stay in app.py because they need ``global`` rebinding.
# They are referenced through ``import_app_globals`` only as needed.


def init(app_state, helpers):
    """Bind shared helpers and the live AppState into this mixin module.

    ``helpers`` is the namespace dict published by ``app.init_app``;
    we copy each name into our module globals so unmodified method
    bodies (which reference bare names like ``state`` or ``_gpu_lock``)
    look them up here at call time.
    """
    g = globals()
    g['state'] = app_state
    for name, value in helpers.items():
        g[name] = value


class FireRoutes:
    """Per-fire preview / status / abort routes (prepare, console, progress)."""


    # -- Fire API --

    def handle_api_prepare(self, fire_numbe):
        # Timed end to end. The client reports its own round trip; the
        # difference between the two is network. If this number is
        # small and the client's is large, the wait is transfer, not
        # server work -- which is the distinction that has been hard to
        # make from the outside.
        _t0 = time.time()
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return

        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return
        padding = body.get('padding')

        prev_status = fire.status

        needs_prepare = fire.status in (
            FireStatus.PENDING, FireStatus.ERROR)
        # Re-prepare accepted/mapped fires with no previews yet, or
        # whose previews/post.png went missing on disk (e.g. operator
        # manually wiped .web_cache while the server was running). The
        # in-memory available_views list isn't enough — _load_fire_state
        # filters it on startup, but a wipe after startup would leave
        # the in-memory list stale.
        # READY was missing from this list, which is how a fire could
        # sit at "ready", open fine, and then report
        # 'View "Post-fire" not available' with no way to recover:
        # nothing ever re-checked its files.
        #
        # Rather than forcing a full re-prepare for any discrepancy,
        # verify_and_repair_fire() fixes what it can cheaply -- an
        # empty view list is re-derived from the directory, missing
        # previews are regenerated from the existing stack -- and only
        # asks for a full rebuild when the stack itself is gone (which
        # is expected after a reboot, since stacks live on /ram).
        if fire.status in (FireStatus.READY, FireStatus.ACCEPTED,
                           FireStatus.MAPPED):
            try:
                from ..prepare import verify_and_repair_fire
                rep = verify_and_repair_fire(fire)
                if rep.get('needs_full_rebuild'):
                    needs_prepare = True
                if rep.get('actions'):
                    sys.stderr.write(
                        f'[verify] {fire_numbe}: '
                        f'{"; ".join(rep["actions"])}\n')
            except Exception as exc:
                sys.stderr.write(
                    f'[verify] {fire_numbe}: check failed '
                    f'({type(exc).__name__}: {exc}); falling back to '
                    f'the previous file test\n')
                post_png = (os.path.join(fire.cache_dir, 'previews',
                                         'post.png')
                            if fire.cache_dir else '')
                if (not fire.available_views
                        or not post_png
                        or not os.path.isfile(post_png)):
                    needs_prepare = True
        padding_changed = (padding is not None
                           and fire.padding_used != float(padding))
        if padding_changed:
            needs_prepare = True
        if fire.status == FireStatus.PREPARING:
            self._send_json({'status': 'preparing'})
            return

        if needs_prepare:
            with _gpu_lock:
                _prepare_fire_sync(fire_numbe, padding)
            fire = state.fires[fire_numbe]
            if fire.status == FireStatus.READY and prev_status in (
                    FireStatus.ACCEPTED, FireStatus.MAPPED):
                if padding_changed:
                    # User changed params — treat as fresh start
                    fire.previously_accepted = (
                        prev_status == FireStatus.ACCEPTED)
                    if (fire.previously_accepted
                            and fire.agreement_pct >= 0):
                        fire.previously_accepted_agreement_pct = (
                            fire.agreement_pct)
                    fire.last_comparison = ''
                else:
                    # Initial page load — just regenerating previews
                    fire.status = prev_status

        fire = state.fires[fire_numbe]
        if fire.status == FireStatus.ERROR:
            self._send_json(
                {'status': 'error', 'error': fire.error_msg}, 500)
            return

        # Check for comparison images (cache dir only for re-prepared
        # fires; cache + canonical for untouched accepted fires)
        has_comparison = False
        has_brush = False
        canonical = os.path.join(state.output_root, fire_numbe)

        if fire.last_comparison and os.path.isfile(fire.last_comparison):
            has_comparison = True
        elif not fire.previously_accepted:
            for d in (fire.cache_dir, canonical):
                if not d:
                    continue
                comp = os.path.join(d, f'{fire_numbe}_comparison.png')
                if os.path.isfile(comp):
                    fire.last_comparison = comp
                    has_comparison = True
                    break

        if not fire.previously_accepted:
            for d in (fire.cache_dir, canonical):
                if not d:
                    continue
                brush = os.path.join(
                    d, f'{fire_numbe}_brush_comparison.png')
                if os.path.isfile(brush):
                    has_brush = True
                    break

        sys.stderr.write(
            f'[perf] /prepare {fire_numbe}: '
            f'{(time.time() - _t0) * 1000:.0f} ms server-side '
            f'(status={fire.status.value}, '
            f'views={len(fire.available_views)})\n')
        sys.stderr.flush()
        # The runs in the Results list, so the page can check a
        # remembered selection before its first pane asks for it.
        with state.lock:
            _run_ids = [r.get('run_id')
                        for r in (getattr(fire, 'serial_results', None)
                                  or [])
                        if isinstance(r, dict)
                        and r.get('run_id') is not None]
        self._send_json({
            'status': fire.status.value,
            'views': fire.available_views,
            'crop_w': fire.crop_w,
            'crop_h': fire.crop_h,
            'sample_size': fire.sample_size,
            'perimeter_type': fire.perimeter_type,
            'hint_mode': fire.hint_mode,
            # Which L2 composite is loaded. The client puts
            # this in every L2 preview URL so a date switch
            # cannot be served from another date's cache.
            'l2_start_date': getattr(fire, 'l2_start_date',
                                     '') or '',
            # Every product that EXISTS for this AOI, for the source
            # selectors. Only built products are listed: choosing one
            # must never kick off a multi-minute build from a dropdown,
            # which is what the Date select dialog is for.
            'products': self._built_products(fire_numbe, fire),
            # Which product the fire is actually on, so the selector
            # can show it without the client re-deriving it.
            'product_key': self._loaded_product_key(fire),
            # The product the operator selected. Differs from
            # product_key only while a background render has the fire
            # pointed elsewhere; the selector follows THIS.
            'user_product_key': self._chosen_product_key(fire),
            # Report what the USER is on, not the transient value the
            # background prebuild may currently be sitting at -- that
            # race made a new fire open on MRAP instead of L2.
            'post_source': (getattr(fire, 'user_post_source', '')
                            or getattr(fire, 'post_source', 'l2')
                            or 'l2'),
            'acc_start': fire.acc_start,
            'acc_end': fire.acc_end,
            'has_comparison': has_comparison,
            'has_brush_comparison': has_brush,
            'previously_accepted': fire.previously_accepted,
            'ml_area_ha': fire.ml_area_ha,
            # Everything the page restores when a fire is re-opened:
            # split view, both panes' views and products, the Results
            # selection, the parameter boxes and the band checkboxes.
            # The page reads all of it from THIS reply. It had been added
            # to /diagnose instead, so every visit opened at defaults.
            'ui_state': dict(getattr(fire, 'ui_state', None) or {}),
            'kgc_params': dict(getattr(fire, 'kgc_params', None) or {}),
            'scaling': dict(getattr(fire, 'scaling', None) or {}),
            'band_override': list(
                getattr(fire, 'band_override', None) or []),
            'exclude_b8': bool(getattr(fire, 'exclude_b8', True)),
            'exclude_pre_fire': bool(
                getattr(fire, 'exclude_pre_fire', True)),
            'exclude_diff': bool(getattr(fire, 'exclude_diff', True)),
            'diff_only': bool(getattr(fire, 'diff_only', False)),
            'clip_to_bcws': bool(getattr(fire, 'clip_to_bcws', False)),
            'restrict_hint_bcws': bool(
                getattr(fire, 'restrict_hint_bcws', False)),
            'serial_run_ids': _run_ids,
        })

    def handle_api_hint_mode(self, fire_numbe):
        """Switch the hint mask between viirs / red-wins (post) / red-wins (diff)."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return
        mode = body.get('mode', 'viirs')
        result = switch_hint_mode(fire, mode)
        if not result.get('ok'):
            # 409 for "already running": a client can tell that apart
            # from a real failure and simply wait, whereas 400 reads as
            # "your request was wrong".
            self._send_json(
                {'error': result.get('error', 'unknown'),
                 'busy': bool(result.get('busy'))},
                409 if result.get('busy') else 400)
            return
        self._send_json({
            'ok': True,
            'perimeter_type': fire.perimeter_type,
            'hint_mode': fire.hint_mode,
            # Which L2 composite is loaded. The client puts
            # this in every L2 preview URL so a date switch
            # cannot be served from another date's cache.
            'l2_start_date': getattr(fire, 'l2_start_date',
                                     '') or '',
        })

    def handle_api_post_source(self, fire_numbe):
        """Switch between L2-recent and MRAP post imagery."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return
        source = body.get('source', 'l2')
        # An explicit date makes the left selector authoritative: the
        # product it names becomes the one classified and exported.
        # A product key names one specific composite, including which
        # night's MRAP mosaic it was built from.
        _product = body.get('product', None)
        if _product is not None:
            _product = str(_product).strip()
            if not re.fullmatch(r'(mrap|l2)(_p\d{8}|_d\d{8})?',
                                _product or ''):
                _product = None
        _date = body.get('l2_date', None)
        if _date is not None:
            _date = str(_date).strip()
            if _date in ('latest', 'most_recent'):
                _date = ''
            if _date and not re.fullmatch(r'\d{8}', _date):
                _date = None
        # Record the user's intent BEFORE attempting the switch.
        #
        # The attempt can return busy while a background prebuild holds
        # the lock, and that prebuild finishes by switching the fire
        # back to what it believes the user wants. If intent is only
        # recorded after success, the prebuild reads the OLD intent and
        # undoes the very switch the user is waiting on -- the source
        # flips to MRAP and then flips back, which is the reported
        # first-click failure.
        # A deleted product can only be named by stale state -- a late
        # retry, another tab -- since no list offers it. Refused before
        # any of the fire's remembered choices are touched, so it cannot
        # be switched to, and so built again. (Date select lifts the
        # deletion when the operator really wants it back.)
        if _product:
            try:
                from ..prepare import product_tombstone as _pt
                _was_deleted = bool(_pt(fire, _product))
            except Exception:
                _was_deleted = False
            if _was_deleted:
                self._send_json({'error': f'{_product} was deleted',
                                 'deleted': True}, 404)
                return
        if source in ('l2', 'mrap'):
            fire.user_post_source = source
            if _date is not None:
                fire.user_l2_date = _date
        if _product:
            fire.user_post_source = source
            result = switch_post_source(fire, source, product=_product)
            if result.get('ok'):
                # What the OPERATOR chose, as opposed to what happens to
                # be loaded. The preview endpoint builds other products
                # by switching the fire there and back, so the loaded
                # product is briefly something nobody asked for -- and a
                # client refresh landing in that window would adopt it
                # and appear to revert the selection.
                from ..prepare import product_key_for_path
                fire.user_product = (
                    product_key_for_path(getattr(fire, 'crop_bin', ''))
                    or _product)
        else:
            result = switch_post_source(fire, source, l2_date=_date)
        if result.get('ok'):
            try:
                from ..prepare import set_user_post_source
                set_user_post_source(fire, source)
            except Exception:
                fire.user_post_source = source
        if not result.get('ok'):
            # "Busy" is not a refusal: another switch or the background
            # prebuild holds this fire. 409 makes the client wait and
            # retry, and a newer request supersedes it -- stepping
            # through sources while a fire is being prepared used to get
            # one 400 per step and the steps were lost.
            self._send_json({'error': result.get('error', 'unknown'),
                             'busy': bool(result.get('busy'))},
                            409 if result.get('busy') else 400)
            return
        # The selectors read this: a switch is often the first moment
        # a newly built product is complete on disk.
        try:
            result['products'] = self._built_products(fire_numbe, fire)
            result['l2_start_date'] = getattr(fire, 'l2_start_date',
                                              '') or ''
            result['product_key'] = self._loaded_product_key(fire)
            result['user_product_key'] = self._chosen_product_key(fire)
        except Exception as exc:
            sys.stderr.write(f'[products] not attached to switch '
                             f'response: {exc}\n')
        self._send_json(result)

    def handle_api_fire_manifest(self, fire_numbe):
        """The fire's complete record: its files and its settings.

        So there is one URL to look at when something is missing, and
        no guessing about where a product was restored from.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            from ..manifest import (load, manifest_path, stack_entries,
                                    mirror_to_store)
            man = load(fire)
            # Where the two copies live, so the answer to "where does
            # this come from" is in the response itself.
            man['_paths'] = {
                'authoritative': manifest_path(fire),
                'durable_copy': mirror_to_store(fire),
                'fire_state_yaml': os.path.join(
                    getattr(state, 'output_root', '') or '',
                    'fire_state.yaml'),
            }
            # Which recorded stacks are actually present right now.
            present, missing = [], []
            for p in stack_entries(fire):
                (present if os.path.isfile(p) else missing).append(p)
            man['_stacks_present'] = present
            man['_stacks_missing'] = missing
            self._send_json(man)
        except Exception as exc:
            sys.stderr.write(f'[manifest] read failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_fire_overlays(self, fire_numbe):
        """Vector overlays (S2 tile grid + BCWS) in crop pixel coords."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            from ..fire_overlays import build_fire_overlays
            from ..prepare import stack_path_for_product
            _q = parse_qs(urlparse(self.path).query)
            _prod = (_q.get('prod') or [''])[0].strip()
            _crop = ''
            if _prod and re.fullmatch(
                    r'(mrap|l2)(_p\d{8}|_d\d{8})?', _prod):
                _crop = stack_path_for_product(fire, _prod)
                if not _crop:
                    sys.stderr.write(
                        '[persist] overlays %s: no stack for %s; '
                        'using the loaded product\n'
                        % (fire_numbe, _prod))
            self._send_json(build_fire_overlays(state, fire,
                                                crop_path=_crop))
        except Exception as exc:
            sys.stderr.write(
                f'[overlays] {fire_numbe}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def _coverage_cache_path(self, fire, product_key: str) -> str:
        """Durable home for one product's per-acquisition coverage.

        Under the fire's cache directory on real disk, named by
        PRODUCT, so each dated composite keeps its own and none can
        overwrite another.
        """
        cache = getattr(fire, 'cache_dir', '') or ''
        if not cache or not product_key:
            return ''
        if not re.fullmatch(r'(mrap|l2)(_p\d{8}|_d\d{8})?',
                            product_key):
            return ''
        return os.path.join(cache, 'coverage',
                            f'{product_key}_dates.json')

    _PREVIEW_RENDER_LOCKS: dict = {}
    _PREVIEW_RENDER_GUARD = threading.Lock()

    @classmethod
    def _preview_render_lock(cls, fire_numbe: str, key: str):
        """One lock per (fire, product), so parallel warms cooperate.

        Without it, several browser tabs warming at once would render
        the same product's previews several times over.
        """
        name = f'{fire_numbe}:{key}'
        with cls._PREVIEW_RENDER_GUARD:
            lk = cls._PREVIEW_RENDER_LOCKS.get(name)
            if lk is None:
                lk = cls._PREVIEW_RENDER_LOCKS[name] = threading.Lock()
            return lk

    def handle_api_build_products(self, fire_numbe):
        """Queue a batch of product builds and return immediately.

        The client used to drive a batch by issuing one blocking
        request per date, which meant closing the dialog or leaving the
        fire abandoned the rest. Building server-side means the work
        survives navigation, and because the per-fire lock still
        serialises it, batches for DIFFERENT fires run concurrently
        without extra machinery.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return
        wanted = body.get('products') or []
        keys = [k for k in wanted
                if isinstance(k, str)
                and re.fullmatch(r'(mrap|l2)(_p\d{8}|_d\d{8})?', k)]
        if not keys:
            self._send_json({'error': 'No valid product keys'}, 400)
            return

        # Newest first, and skip anything already built: rebuilding
        # produces an identical file at a cost of minutes.
        have = {p['key'] for p in self._built_products(fire_numbe, fire)
                if p.get('built')}
        todo = [k for k in sorted(set(keys), reverse=True)
                if k not in have]
        skipped = len(set(keys)) - len(todo)
        # Say what was asked for and what will actually be built.
        #
        # "Nothing happened" has two very different causes -- the
        # request was skipped as already-built, or it was queued and
        # failed -- and they are indistinguishable from the outside.
        sys.stderr.write(
            '[build] %s: requested %s | already built: %s | queuing: '
            '%s\n'
            % (fire_numbe, ', '.join(sorted(set(keys))) or '-',
               ', '.join(sorted(k for k in set(keys) if k in have))
               or 'none',
               ', '.join(todo) or 'nothing'))

        with state.lock:
            jobs = getattr(state, 'product_builds', None)
            if jobs is None:
                jobs = state.product_builds = {}
            cur = jobs.get(fire_numbe)
            if cur and cur.get('running'):
                # Merge into the run already going rather than starting
                # a second one against the same fire.
                cur['queue'] = list(dict.fromkeys(
                    list(cur.get('queue', [])) + todo))
                cur['total'] = cur['done'] + len(cur['queue'])
                self._send_json({'queued': len(todo),
                                 'skipped': skipped, 'merged': True})
                return
            jobs[fire_numbe] = {
                'running': True, 'queue': list(todo), 'done': 0,
                'total': len(todo), 'current': '', 'started': time.time(),
                'durations': [], 'errors': [],
            }

        from ..prepare import switch_post_source, product_parts

        def _build_one(key):
            # Asked for explicitly: a deletion of this product no longer
            # applies (see prepare.tombstone_products).
            try:
                from ..prepare import untombstone_product
                untombstone_product(fire, key)
            except Exception:
                pass
            """Build ONE product's stack. Never touches the fire."""
            t0 = time.time()
            src, start, post = product_parts(key)
            try:
                from ..aoi_stack import ensure_aoi_stack
                from ..prepare import (note_product_state,
                                       clear_product_state,
                                       stage_for_stack_detail,
                                       prep_stage_label)

                # Report progress against THIS product's key.
                #
                # Deliberately not fire.progress: that is one slot per
                # FIRE, shared by every product being built and by a
                # mapping run, so reading a stage from it would show
                # one product's work -- or a KGC run's -- on another
                # product's row. The note store is keyed by product,
                # so this cannot describe anything but `key`.
                def _stage_cb(detail, frac=0.0):
                    try:
                        # Detail and fraction, not just the stage name:
                        # the label alone left the row saying
                        # "Reading Sentinel-2 data" for minutes on end.
                        note_product_state(
                            fire_numbe, key, 'building', detail or '',
                            frac=frac,
                            stage=stage_for_stack_detail(detail or ''))
                    except Exception:
                        pass

                note_product_state(fire_numbe, key, 'building', '')
                from ..prepare import l2_mirror_allowed
                info = ensure_aoi_stack(
                    fire_numbe, fire.bbox_native,
                    progress_cb=_stage_cb,
                    instance_key=getattr(state, 'shared_root', '') or '',
                    post_source=src,
                    ref_raster=(state.rasters_by_year.get(fire.fire_year)
                                or state.raster_path),
                    l2_start_date=(start if src == 'l2' else ''),
                    mrap_date=(post if src == 'mrap' else ''),
                    l2_allow_mirror=(src == 'l2' and l2_mirror_allowed(
                        fire, start)))
                path = (info or {}).get('path', '')

                # Did we build the product that was ASKED for?
                #
                # ensure_aoi_stack() decides the output name from the
                # dates it resolves. If it ever falls back to a
                # different date -- a missing source mosaic, a default
                # applied somewhere -- the file it returns is a
                # perfectly good stack for the WRONG product, and the
                # requested key simply never appears. Reporting that as
                # an error names the problem instead of leaving an
                # operator to wonder why a date they asked for is
                # missing.
                from ..prepare import product_key_for_path as _pkfp
                _made = _pkfp(path) if path else ''
                if _made and _made != key:
                    clear_product_state(fire_numbe, key)
                    return key, '', (
                        f'built {_made} instead of {key} -- the '
                        f'requested date could not be produced'
                    ), time.time() - t0

                # And does it cover this AOI? A stack that does not
                # will be withheld from the selector, so treat it as a
                # failure here rather than a silent disappearance.
                #
                # The log line names the file, its grid and the verdict,
                # so "the build said it worked but the product is not in
                # the menu" can be answered from the log alone.
                try:
                    from ..aoi_stack import (stack_covers_bbox,
                                             existing_hdr)
                    _cov = stack_covers_bbox(path, fire.bbox_native)
                    sys.stderr.write(
                        '[build] %s: %s -> %s (hdr=%s, rebuilt=%s, '
                        'covers_aoi=%s)\n'
                        % (fire_numbe, key, os.path.basename(path),
                           os.path.basename(existing_hdr(path) or 'NONE'),
                           (info or {}).get('rebuilt'), _cov))
                    if _cov is False:
                        clear_product_state(fire_numbe, key)
                        return key, '', (
                            'the stack built for this date does not '
                            'cover the fire AOI'
                        ), time.time() - t0
                except Exception:
                    pass

                # Make it switch-ready here, not on first switch.
                try:
                    from ..prepare import warm_product_artifacts
                    warm_product_artifacts(fire, path)
                except Exception as wexc:
                    sys.stderr.write(
                        f'[build] {fire_numbe}: {key} built but not '
                        f'warmed: {wexc}\n')
                # Built and warmed: this product has nothing pending,
                # so its row goes quiet. Only THIS key is cleared.
                clear_product_state(fire_numbe, key)
                return key, path, None, time.time() - t0
            except Exception as exc:
                note_product_state(fire_numbe, key, 'building',
                                   'failed')
                return key, '', f'{type(exc).__name__}: {exc}', \
                    time.time() - t0

        def _run():
            job = state.product_builds.get(fire_numbe) or {}
            # Build the stacks in PARALLEL, and without switching.
            #
            # Each product is a separate output file, so they do not
            # contend: the only reason the old loop was serial is that
            # it switched the fire to each product in turn, which
            # mutates shared state and held the per-fire lock. Building
            # the stacks directly lets the machine do several at once
            # -- which on a box with this many cores is the difference
            # between one date at a time and the whole batch.
            #
            # Conservative by default: each build is itself threaded
            # inside GDAL, so more workers here is not automatically
            # faster, and memory per build is not small.
            from ..state import PRODUCT_BUILD_WORKERS
            workers = max(1, min(PRODUCT_BUILD_WORKERS,
                                 len(job.get('queue') or []) or 1))
            sys.stderr.write(
                f'[build] {fire_numbe}: {len(job.get("queue") or [])} '
                f'product(s), {workers} at a time\n')
            from concurrent.futures import ThreadPoolExecutor
            while True:
                with state.lock:
                    if job.get('cancelled') \
                            or fire_numbe not in state.fires:
                        sys.stderr.write(
                            f'[build] {fire_numbe}: cancelled\n')
                        break
                    q = job.get('queue') or []
                    if not q:
                        break
                    batch = [q.pop(0) for _ in range(min(workers,
                                                         len(q)))]
                    job['current'] = ', '.join(batch)
                try:
                    with ThreadPoolExecutor(
                            max_workers=len(batch)) as ex:
                        for key, path, err, dt in ex.map(_build_one,
                                                         batch):
                            if err:
                                job['errors'].append(f'{key}: {err}')
                                sys.stderr.write(
                                    f'[build] {fire_numbe} {key}: '
                                    f'{err}\n')
                            else:
                                sys.stderr.write(
                                    f'[build] {fire_numbe}: {key} ready '
                                    f'in {dt:.0f}s '
                                    f'({os.path.basename(path)})\n')
                            with state.lock:
                                job['done'] = int(job.get('done', 0)) + 1
                                job['durations'].append(dt)
                except Exception as exc:
                    with state.lock:
                        job['errors'].append(f'{batch}: {exc}')
                    sys.stderr.write(
                        f'[build] {fire_numbe}: batch failed: {exc}\n')
            with state.lock:
                job['running'] = False
                job['current'] = ''
            try:
                from ..persistence import _save_fire_state
                _save_fire_state()
                from ..durable import mirror_in_background
                mirror_in_background()
            except Exception:
                pass

        threading.Thread(target=_run, daemon=True,
                         name=f'build-{fire_numbe}').start()
        self._send_json({'queued': len(todo), 'skipped': skipped,
                         'merged': False})

    @staticmethod
    def _product_states_payload(fire_numbe):
        """Live per-product notes, as {key: {state, text}}."""
        try:
            from ..prepare import (product_states_for_fire,
                                   product_state_text)
            return {k: {'state': n.get('state', ''),
                        'text': product_state_text(n)}
                    for k, n in (product_states_for_fire(fire_numbe)
                                 or {}).items()}
        except Exception:
            return {}

    def handle_api_build_status(self, fire_numbe):
        """Progress of the background batch, if one is running."""
        fire_numbe = unquote(fire_numbe)
        job = (getattr(state, 'product_builds', None) or {}).get(
            fire_numbe)
        if not job:
            self._send_json({'running': False})
            return
        durs = list(job.get('durations') or [])
        avg = (sum(durs) / len(durs)) if durs else 0.0
        remaining = max(0, int(job.get('total', 0))
                        - int(job.get('done', 0)))
        eta = (avg * remaining) if (avg and remaining) else None
        # The stage detail the builder is already recording. Without
        # it a multi-minute build reports only "1 of 2", which cannot
        # be told apart from a stuck one.
        fire = state.fires.get(fire_numbe)
        pr = (getattr(fire, 'progress', None) or {}) if fire else {}
        self._send_json({
            'running': bool(job.get('running')),
            'done': job.get('done', 0),
            'total': job.get('total', 0),
            'current': job.get('current', ''),
            'queued': list(job.get('queue') or [])[:12],
            'errors': list(job.get('errors') or [])[:5],
            'eta_s': None if eta is None else round(eta, 1),
            'elapsed_s': round(time.time()
                               - float(job.get('started', time.time())), 1),
            'avg_s': round(avg, 1) if avg else None,
            # Stage of the build currently running.
            'stage': pr.get('stage_label') or pr.get('stage', ''),
            'stage_idx': pr.get('stage_idx'),
            'stage_total': pr.get('total_stages'),
            'detail': pr.get('detail', ''),
            'stage_fraction': pr.get('stage_fraction'),
            'fraction': pr.get('fraction'),
            'stage_eta_s': pr.get('eta_s'),
            # Whose progress the stage fields describe. fire.progress
            # is written by the prepare path AND by a mapping run, so
            # a consumer that labels them "Building" must check this
            # before believing them.
            'stage_kind': pr.get('kind', ''),
            # Per-PRODUCT state, keyed by product. The stage fields
            # above come from fire.progress, which is one slot for the
            # whole fire; these are the ones a row may safely read.
            # A staticmethod: reached through self. The bare name raised
            # NameError, so build_status never returned per-product
            # states and Date-select rows got no detail at all.
            'product_states': self._product_states_payload(fire_numbe),
        })

    def handle_api_products(self, fire_numbe):
        """Just the product list -- cheap enough to poll.

        /prepare answers this too, but it also assembles status, views,
        params and coverage, which is far more work than a page needs
        merely to notice that a new composite finished. A small
        dedicated endpoint means the selectors can stay current without
        anyone reloading, whoever or whatever built the product.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        self._send_json({
            'products': self._built_products(fire_numbe, fire),
            'product_key': self._loaded_product_key(fire),
            'user_product_key': self._chosen_product_key(fire),
            'post_source': getattr(fire, 'post_source', 'l2') or 'l2',
            'l2_start_date': getattr(fire, 'l2_start_date', '') or '',
        })

    def handle_api_sources_delete(self, fire_numbe):
        """Delete the selected products, and only those.

        Everything removed is addressed by the product KEY: the stack
        and its sidecars on the ramdisk and in the durable store, that
        product's preview directory, its hint masks, its coverage
        sidecar, and any classification result derived from it. The
        fire's other products, its AOI and its record are untouched,
        and the manifest loses exactly the lines for what went.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return                      # _read_body already answered
        keys = [k for k in (body.get('keys') or [])
                if isinstance(k, str)
                and re.fullmatch(r'(mrap|l2)(_[pd]\d{8})?', k)]
        if not keys:
            self._send_json({'error': 'no products named'}, 400)
            return

        # Only BUILT products can be deleted. The Sources panel now
        # lists unbuilt ones too, and deletion is addressed by key --
        # so deleting an unbuilt 'l2' while it is being built would
        # remove the build's own partial files and previews from under
        # it. Such keys are refused, not silently dropped.
        unbuilt_refused = []
        try:
            _built_keys = {p2.get('key') for p2 in
                           self._built_products(fire_numbe, fire)
                           if p2.get('key')
                           and p2.get('built') is not False}
            # Also a product that is not in the normal listing but has
            # files on disk or a withheld/retired row: an off-grid stack,
            # the leftovers of a build that failed. Those rows used to be
            # refused as "not built", so they came straight back. Still
            # refused: a key with nothing on disk (a placeholder) and one
            # that is being built right now.
            from ..prepare import (product_states_for_fire,
                                   ACTIVE_PRODUCT_STATES)
            _notes = product_states_for_fire(fire_numbe) or {}
            _on_disk = set(self._product_artifacts(fire_numbe, fire))
            _noted = {k for k, n in _notes.items()
                      if n.get('state') in ('withheld', 'retired')}
            _busy = {k for k, n in _notes.items()
                     if n.get('state') in ACTIVE_PRODUCT_STATES}
            _deletable = _built_keys | ((_on_disk | _noted) - _busy)
            unbuilt_refused = [k for k in keys if k not in _deletable]
            keys = [k for k in keys if k in _deletable]
        except Exception as exc:
            sys.stderr.write(
                f'[sources] {fire_numbe}: product scan failed before '
                f'delete ({exc}); deleting nothing\n')
            self._send_json({'error': 'could not confirm which products '
                                      'are built; nothing was deleted',
                             'refused': keys}, 409)
            return
        if unbuilt_refused:
            sys.stderr.write(
                f'[sources] {fire_numbe}: refusing to delete unbuilt '
                f'{unbuilt_refused}\n')
        if not keys:
            self._send_json({'error': 'those products are not built yet; '
                                      'there is nothing to delete',
                             'refused': unbuilt_refused}, 409)
            return

        # Never delete the product the fire is currently loaded on:
        # the panes are showing it, and Map Fire and Download use it.
        try:
            from ..prepare import product_key_for_path
            cur = product_key_for_path(
                getattr(fire, 'crop_bin', '') or '') or ''
        except Exception:
            cur = ''
        # Deleting the loaded product is allowed: move off it first.
        #
        # Refusing meant a product could be viewed but never removed,
        # which is precisely the case for a redundant layer an operator
        # has just looked at to confirm it is redundant. The fire is
        # switched to the newest OTHER product before anything is
        # removed, so the panes and Map Fire keep a valid source.
        refused = []
        target = ''
        if cur in keys:
            _order = [p2.get('key') for p2 in
                      self._built_products(fire_numbe, fire)
                      if p2.get('key') and p2.get('built') is not False]
            others = [k for k in _order if k not in keys]
            if not others:
                self._send_json(
                    {'error': 'this is the only product left; deleting '
                              'it would leave the fire with nothing to '
                              'display',
                     'refused': [cur]}, 409)
                return
            # The fire moves to the product the page is switching the
            # pane to -- the next one DOWN the Sources list -- or, without
            # one, the next after it in listing order, else the nearest
            # before it. (It used to jump to the newest product, and
            # refused the whole deletion whenever that switch was busy,
            # which is most of the time while anything is building.)
            want = str(body.get('switch_to') or '')
            if want in others:
                target = want
            else:
                _i = _order.index(cur) if cur in _order else -1
                after = [k for k in _order[_i + 1:] if k in others]
                before = [k for k in _order[:max(_i, 0)] if k in others]
                target = (after[0] if after
                          else (before[-1] if before else others[0]))

        def _work(keys=keys):
            try:
                if target:
                    # Never delete what the fire is loaded on: switch it off
                    # first, waiting while another switch or a background
                    # build holds the fire, as long as that takes.
                    from ..prepare import (switch_post_source, product_parts,
                                           product_key_for_path as _pk)
                    ok = False
                    for _attempt in range(600):
                        if (_pk(getattr(fire, 'crop_bin', '') or '')
                                or '') not in keys:
                            ok = True          # the page already switched it
                            break
                        try:
                            _s2, _start2, _post2 = product_parts(target)
                            res = switch_post_source(
                                fire, _s2,
                                l2_date=(_start2 if _s2 == 'l2' else ''),
                                product=target)
                        except Exception as exc:
                            res = {'ok': False, 'error': str(exc)}
                        if (res or {}).get('ok'):
                            ok = True
                            sys.stderr.write(
                                '[sources] %s: switched to %s so %s could '
                                'be deleted\n' % (fire_numbe, target, cur))
                            break
                        if not (res or {}).get('busy'):
                            sys.stderr.write(
                                f'[sources] {fire_numbe}: could not switch '
                                f'off {cur}: {(res or {}).get("error")}\n')
                            break
                        time.sleep(1.0)
                    if not ok:
                        refused.append(cur)
                        keys = [k for k in keys if k != cur]
                        sys.stderr.write(
                            f'[sources] {fire_numbe}: KEPT {cur} -- the fire '
                            f'is still loaded on it\n')
                import glob as _g
                import shutil as _sh
                from ..prepare import stack_path_for_product
                from ..durable import store_dir
                removed, freed = [], 0

                def _rm(path):
                    nonlocal freed
                    try:
                        if os.path.isdir(path):
                            for r, _d, fs2 in os.walk(path):
                                for f2 in fs2:
                                    try:
                                        freed += os.path.getsize(
                                            os.path.join(r, f2))
                                    except OSError:
                                        pass
                            if os.path.basename(path).startswith('previews'):
                                # Never pulled from under a render in flight.
                                from ..preview_fs import rmtree as _pf_rmtree
                                _pf_rmtree(path)
                            else:
                                _sh.rmtree(path, ignore_errors=True)
                            removed.append(path)
                        elif os.path.isfile(path):
                            try:
                                freed += os.path.getsize(path)
                            except OSError:
                                pass
                            os.remove(path)
                            removed.append(path)
                    except OSError as exc:
                        sys.stderr.write(f'[sources] remove {path}: {exc}\n')

                store = store_dir()
                # Every file of each product, found now (after the switch
                # above): the stack under every leading date it was built
                # with, in the ramdisk AND the durable store, with all its
                # sidecars, orphaned build buffers, temp and partial files
                # and clustering scratch. Deleting only the one path the
                # product resolved to left its other files behind to come
                # back as rows. A live build lock is left alone.
                _arts = self._product_artifacts(fire_numbe, fire)
                for key in keys:
                    for f in sorted(_arts.get(key) or []):
                        if f.endswith('.lock'):
                            continue
                        _rm(f)
                    # Previews, hints and the coverage sidecar for this product.
                    _rm(os.path.join(fire.cache_dir, f'previews_{key}'))
                    for h in _g.glob(os.path.join(fire.cache_dir, '_redwins',
                                                  f'*_{key}_hint.*')):
                        _rm(h)
                    _rm(os.path.join(fire.cache_dir, 'coverage',
                                     f'{key}_dates.json'))
                    # Classification results derived from THIS product only.
                    try:
                        kept = []
                        for r in list(getattr(fire, 'serial_results', None)
                                      or []):
                            if str(r.get('product') or '') == key:
                                for p2 in (r.get('classified'), r.get('raw')):
                                    if p2:
                                        _rm(p2)
                                _rm(os.path.join(
                                    fire.cache_dir, 'previews',
                                    f'serial_{r.get("run_id")}.png'))
                            else:
                                kept.append(r)
                        fire.serial_results = kept
                    except Exception as exc:
                        sys.stderr.write(
                            f'[sources] results for {key}: {exc}\n')
                    # Its status notes go too: a withheld/retired note is
                    # what put a row back under the raw product name.
                    try:
                        from ..prepare import clear_product_state
                        clear_product_state(fire_numbe, key)
                    except Exception:
                        pass
                    sys.stderr.write(
                        f'[sources] {fire_numbe}: deleted {key} '
                        f'({len(_arts.get(key) or [])} file(s) on disk)\n')

                # The manifest loses exactly those paths.
                try:
                    from ..manifest import load as _mload, save as _msave
                    man = _mload(fire)
                    gone = set(os.path.abspath(p2) for p2 in removed)
                    before = len(man.get('entries') or [])
                    # Every entry of a deleted product, not only the paths
                    # removed just now: an entry for another of its files
                    # (another leading date) is a record that could offer
                    # it again.
                    from ..prepare import product_key_for_path as _pkp
                    _dk = set(keys)
                    man['entries'] = [
                        e for e in (man.get('entries') or [])
                        if os.path.abspath(e.get('path') or '') not in gone
                        and (e.get('key') or _pkp(e.get('path') or ''))
                        not in _dk]
                    _msave(fire, man)
                    sys.stderr.write(
                        '[sources] %s: manifest %d -> %d entries\n'
                        % (fire_numbe, before, len(man['entries'])))
                except Exception as exc:
                    sys.stderr.write(f'[sources] manifest update: {exc}\n')

                try:
                    from ..persistence import _save_fire_state
                    _save_fire_state()
                except Exception:
                    pass
                sys.stderr.write(
                    '[sources] %s: deletion finished -- %s; %d file(s), '
                    '%.1f MB freed%s\n'
                    % (fire_numbe, ', '.join(keys) or 'nothing',
                       len(removed), freed / 1048576.0,
                       (f'; kept {refused}' if refused else '')))
            except Exception as exc:
                sys.stderr.write(f'[sources] {fire_numbe}: background '
                                 f'deletion failed: {exc}\n')
            finally:
                with _SOURCES_DELETING_LOCK:
                    left = (_SOURCES_DELETING.get(fire_numbe)
                            or set()) - set(_all_keys)
                    if left:
                        _SOURCES_DELETING[fire_numbe] = left
                    else:
                        _SOURCES_DELETING.pop(fire_numbe, None)

        # Deleted for good, and nothing still points at them. The
        # on-demand preview path switches the fire BACK to
        # fire.user_product after rendering another product; left naming
        # a deleted product, that switch rebuilt it -- the row came back
        # and the layer was resurrected.
        try:
            from ..prepare import (tombstone_products,
                                   product_parts as _ppd)
            tombstone_products(fire, keys)
            if (getattr(fire, 'user_product', '') or '') in keys:
                _new = target or (cur if cur not in keys else '')
                fire.user_product = _new
                if _new:
                    _ns, _nstart, _npost = _ppd(_new)
                    fire.user_post_source = _ns
                    if _ns == 'l2':
                        fire.user_l2_date = _nstart or ''
                sys.stderr.write(
                    f'[sources] {fire_numbe}: remembered product is now '
                    f'{_new or "(none)"}\n')
        except Exception as exc:
            sys.stderr.write(f'[sources] {fire_numbe}: could not record '
                             f'the deletion: {exc}\n')

        # Gone from every listing from this moment; the files follow.
        _all_keys = list(keys)
        with _SOURCES_DELETING_LOCK:
            _SOURCES_DELETING.setdefault(fire_numbe, set()).update(_all_keys)
        threading.Thread(target=_work, daemon=True,
                         name=f'sources-delete-{fire_numbe}').start()
        self._send_json({'deleting': _all_keys, 'switch_to': target,
                         'refused': unbuilt_refused}, 202)

    def handle_api_sources(self, fire_numbe):
        """Every product this fire can display, with size and readiness.

        Feeds the Sources panel: the same list the source selectors
        show, plus what each product costs on disk, whether switching
        to it would be instant, and -- for L2 -- the cloud cover of the
        day it came from. The cloud figures come from the SAME store
        the Date select menu uses (.cloud_cover/cloud_cover.json under
        the output root), so the two can never disagree, and a missing
        figure starts the same background fill.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            from ..prepare import product_parts, stack_path_for_product
            from ..durable import store_dir

            def _mb(path):
                try:
                    return round(os.path.getsize(path) / 1048576.0, 1)
                except OSError:
                    return None

            # Which preview file answers for the view the operator is
            # looking at. The client sends it; without it the answer
            # defaults to the post-fire view, which is what it always
            # measured before.
            _q = parse_qs(urlparse(self.path).query)
            _view = (_q.get('view') or ['post'])[0].strip()
            _hint = (_q.get('hint') or [''])[0].strip()
            # A hint view is satisfied two ways now: the composited
            # image, OR the post-fire image plus the mask layer the
            # client draws over it. Measuring only the composite would
            # report "not ready" for a product the pane can in fact
            # draw at once.
            _view_alt = ''
            if _view == 'hint' and re.fullmatch(r'[A-Za-z0-9_-]+',
                                                _hint or ''):
                _view_file = f'hint_{_hint}.png'
                _view_alt = f'hintmask_{_hint}.png'
            elif _view in ('post', 'pre', 'diff1'):
                _view_file = f'{_view}.png'
            elif _view in ('result', 'result_prebrush'):
                _view_file = f'{_view}.png'
            else:
                _view_file = 'post.png'

            prods = self._built_products(fire_numbe, fire,
                                         keep_paths=True)
            store = store_dir()
            ram_dir = os.path.dirname(
                getattr(fire, 'crop_bin', '') or '') or '/ram'
            cur_key = ''
            try:
                from ..prepare import product_key_for_path
                cur_key = product_key_for_path(
                    getattr(fire, 'crop_bin', '') or '') or ''
            except Exception:
                cur_key = ''

            _view_label = {
                'post.png': 'post-fire', 'pre.png': 'pre-fire',
                'diff1.png': 'the difference image',
            }.get(_view_file, 'this view')
            if _view_file.startswith('hint_'):
                _view_label = 'the hint mask'

            out = []
            l2_days = []
            _l2_paths = {}
            for p in prods:
                key = p.get('key') or ''
                if not key:
                    continue
                # An unbuilt product is still a row. While a fire is
                # being created NEITHER base product is built yet, so
                # skipping them here returned an empty list and the
                # panel said "No products yet" for the whole build --
                # though _built_products had offered both. They go
                # through the same status logic below and read as
                # "not built yet", or as their live note while a build
                # is running.
                unbuilt = p.get('built') is False
                _preparing = (getattr(fire, 'status', None)
                              == FireStatus.PREPARING)
                src, start, post = product_parts(key)
                day = start or post or ''
                if src == 'l2' and re.fullmatch(r'\d{8}', day or ''):
                    l2_days.append(day)

                # Where the scan actually found it. Falling back to
                # the by-key lookup only when the scan had nothing.
                path = p.get('_path') or ''
                # No by-key lookup for an unbuilt product. The lookup
                # can copy a stack back from the durable store, which a
                # polled GET should not set off for a product the scan
                # already found absent; and a half-written .bin on the
                # ramdisk mid-build must not be measured or queued for
                # preview rendering as if it were finished.
                if not path and not unbuilt:
                    path = stack_path_for_product(fire, key)
                if src == 'l2' and path:
                    _l2_paths[key] = path
                ram_mb = _mb(path) if path else None
                ssd_mb = None
                if store and path:
                    ssd_mb = _mb(os.path.join(store,
                                              os.path.basename(path)))
                # A product that lives only in the store reports its
                # size from there rather than reading as sizeless.
                if ram_mb is None and ssd_mb is not None:
                    ram_mb = ssd_mb

                # "Instant" means the preview THIS PANE WOULD REQUEST
                # is already rendered -- so the answer depends on the
                # view the operator has selected, not always on the
                # post-fire one. A product whose post-fire preview is
                # cached can still need a render for "Hint perimeter",
                # and reporting it as ready was why a blue box could
                # sit beside a blank pane.
                pdir = os.path.join(fire.cache_dir, f'previews_{key}')
                _want = _view_file or 'post.png'

                def _has(name):
                    if os.path.isfile(os.path.join(pdir, name)):
                        return True
                    if key == cur_key:
                        return os.path.isfile(os.path.join(
                            fire.cache_dir, 'previews', name))
                    return False

                have_prev = _has(_want)
                if not have_prev and _view_alt:
                    # The layered route: post-fire image AND the mask.
                    have_prev = _has(_view_alt) and _has('post.png')
                if not have_prev and _view_alt and _has('post.png'):
                    # A hint mask recorded as impossible for this source
                    # (no pixel matched, no VIIRS data) is settled, not
                    # pending: without this the row said "queued" for
                    # ever in the Hint mask view and was re-queued on
                    # every poll.
                    try:
                        from ..prepare import hint_mask_problem
                        _mode = _view_alt[len('hintmask_'):-len('.png')]
                        _pr = hint_mask_problem(pdir, _mode)
                        if _pr and _pr[1]:
                            have_prev = True
                    except Exception:
                        pass
                ready = bool(path and os.path.isfile(path)
                             and have_prev)
                # Say what is actually true of THIS product, and put
                # it in the warming queue if it is not ready.
                #
                # The panel polls while anything is outstanding, so
                # this is also what keeps newly created products moving
                # without a separate trigger: enqueueing is idempotent
                # and costs nothing for a product already queued,
                # already rendering, or already done.
                # This product's OWN note, if one is live. Keyed by
                # product, so it can never be another row's.
                _note = None
                try:
                    from ..prepare import product_state_note
                    _note = product_state_note(fire_numbe, key)
                    # A LISTED product is on this AOI's grid, so a
                    # withheld/retired note under its key is about some
                    # other file of that key (an old copy under another
                    # date) -- it must not relabel this good product.
                    if _note and _note.get('state') in ('withheld',
                                                        'retired'):
                        _note = None
                except Exception:
                    _note = None

                if ready:
                    why = ''
                    # Settled: drop any note so it cannot reappear.
                    try:
                        from ..prepare import clear_product_state
                        clear_product_state(fire_numbe, key)
                    except Exception:
                        pass
                elif path and os.path.isfile(path):
                    try:
                        from ..prepare import (enqueue_preview_warm,
                                               preview_queue_status)
                        enqueue_preview_warm(fire, key, path)
                        _qs = preview_queue_status()
                        _ident = f'{fire_numbe}:{key}'
                        if _ident in _qs.get('idents', []):
                            why = ('rendering previews'
                                   if _qs['queued'] == 0 else
                                   f'queued for rendering '
                                   f'({_qs["queued"]} ahead)')
                        else:
                            why = 'rendering previews'
                    except Exception:
                        why = 'rendering previews'
                    if _view_file != 'post.png':
                        why = f'rendering {_view_label}'
                elif ssd_mb is not None:
                    why = 'in the durable store; restores on first use'
                elif path:
                    why = 'imagery missing; will rebuild on first use'
                else:
                    why = 'not built yet'

                # A live note describes what is happening NOW, so it
                # outranks the state inferred from the files on disk.
                # Only for this row: _note was fetched with this key.
                # Hint masks are made in the background too: a product
                # whose previews are ready but which lacks a mask for any
                # hint mode the fire offers goes on the warm queue, so
                # "Hint mask" finds it made. The row's status is not
                # changed -- its imagery is ready.
                if ready and path and not unbuilt:
                    try:
                        from ..prepare import (hint_masks_complete,
                                               enqueue_preview_warm as _epw)
                        if (os.path.isfile(path)
                                and not hint_masks_complete(fire, key)):
                            _epw(fire, key, path)
                    except Exception:
                        pass
                #
                # 'active' = something is working on this row right now.
                # The panel polls only while some row is active (or the
                # fire is being prepared), so an unbuilt product that
                # nobody is building no longer keeps it polling forever.
                _active = False
                if _note and not ready:
                    try:
                        from ..prepare import (product_state_text,
                                               ACTIVE_PRODUCT_STATES)
                        _nt = product_state_text(_note)
                        if _nt:
                            why = _nt
                        _active = (_note.get('state')
                                   in ACTIVE_PRODUCT_STATES)
                    except Exception:
                        pass
                elif not ready and path and os.path.isfile(path):
                    _active = True          # previews queued / rendering
                # Cross-referenced with the fire list: while the fire is
                # being prepared, a row with nothing of its own to report
                # shows the fire's own progress line -- the stage, detail,
                # ETA and stall flag the fire list shows for it.
                if (not ready and not _note and _preparing
                        and why == 'not built yet'):
                    try:
                        from ..prepare import progress_line
                        _fl = progress_line(
                            getattr(fire, 'progress', None) or {})
                        why = ('waiting \u2014 this fire is being prepared'
                               + (f': {_fl}' if _fl else ''))
                    except Exception:
                        pass

                out.append({
                    'key': key,
                    'label': p.get('label') or key,
                    'source': src,
                    'date': day,
                    'ram_mb': ram_mb,
                    'ssd_mb': ssd_mb,
                    'ready': ready,
                    'status': why,
                    'current': key == cur_key,
                    'built': not unbuilt,
                    'active': _active,
                    'progress': (_note.get('fraction')
                                 if (_note and not ready) else None),
                })

            # Products withheld above are still products: show them
            # with the reason, rather than letting them disappear.
            #
            # ready=False and no size, so nothing treats them as
            # switchable; they exist in the list only to explain
            # themselves. Keys already in `out` are never duplicated.
            try:
                from ..prepare import (product_states_for_fire,
                                       product_state_text,
                                       product_parts)
                _seen_keys = {e['key'] for e in out}
                for _k, _n in (product_states_for_fire(fire_numbe)
                               or {}).items():
                    if _k in _seen_keys:
                        continue
                    if _n.get('state') not in ('withheld', 'retired'):
                        continue
                    # A product the operator deleted is gone: no row.
                    try:
                        from ..prepare import product_tombstone as _pt
                        if _pt(fire, _k):
                            continue
                    except Exception:
                        pass
                    _s2, _st2, _p2 = product_parts(_k)
                    try:
                        from ..prepare import product_label as _plb
                        _lbl = _plb(_k) or _k
                    except Exception:
                        _lbl = _k
                    out.append({
                        'key': _k,
                        # Named like every other row, not by its raw key.
                        'label': _lbl,
                        'source': _s2,
                        'date': _st2 or _p2 or '',
                        'ram_mb': None,
                        'ssd_mb': None,
                        'ready': False,
                        'status': product_state_text(_n),
                        'current': False,
                    })
            except Exception:
                pass

            # Cloud cover for the L2 days, from the shared store.
            cover, cc_pending = {}, False
            # An L2 source's cloud figure is its own day's when that day is
            # one of its acquisitions (or it has no acquisition record) --
            # unchanged. When its day is NOT an acquisition day -- the
            # nightly "latest" composite is named for the night it was
            # built -- that day never gets a figure in the store, so the
            # row stayed blank and the panel polled for it indefinitely.
            # Such a source now gets the pixel-weighted mean over the
            # acquisitions it is actually made of (its _dates.json).
            _acq = {k: self._l2_acquisitions(fire, pth)
                    for k, pth in _l2_paths.items()}
            _acq_tiles = {k: self._l2_acquisition_tiles(fire, pth)
                          for k, pth in _l2_paths.items()}
            # The product's own figure, stored by its build: the
            # pixel-weighted mean of the cloud cover of the scenes it is
            # made of. Products built before that was recorded have
            # none and fall back to the per-day figures below.
            _stored_cloud = {}
            for k, pth in _l2_paths.items():
                _v = self._l2_stored_cloud(fire, pth)
                if _v is not None:
                    _stored_cloud[k] = _v
            # An L2 source's cloud cover is that of the acquisitions it is
            # made of: every date with its pixel count (its _dates.json)
            # and, for sources built from now on, the exact tiles each date
            # came from. The figure per (tile, date) comes from the cloud
            # store; any not yet stored is fetched from the AWS archive --
            # the product's metadata only, per tile and date. The source's
            # own date (a "latest" composite is named for the night it was
            # built) is never used in place of its acquisitions.
            #
            # "Pending" is the store's own notion (pending_days): a pair
            # the archive answered "no product" for is settled, so it is
            # not fetched again on every poll -- that loop kept rows
            # waiting, and the panel polling, for ever.
            _cov = {}                 # (tiles, date) -> percent
            _pend = {}                # tiles -> dates being looked up
            _aoi = ()
            if l2_days:
                try:
                    from .. import cloud_cover as _cc
                    from ..l2_recent import tiles_intersecting_bbox
                    crs = ''
                    ref = (state.rasters_by_year.get(fire.fire_year)
                           or state.raster_path)
                    try:
                        from osgeo import gdal
                        ds = gdal.Open(ref, gdal.GA_ReadOnly) if ref \
                            else None
                        if ds is not None:
                            crs = ds.GetProjection()
                            ds = None
                    except Exception:
                        crs = ''
                    _aoi = tuple(sorted({_cc.canon_tile(t) for t in
                                         tiles_intersecting_bbox(
                                             fire.bbox_native, crs) if t}))
                    root = os.path.join(state.output_root, '.cloud_cover')
                    groups = {}
                    for e in out:
                        if (e['source'] != 'l2'
                                or e['key'] in _stored_cloud):
                            continue
                        acqs = _acq.get(e['key']) or []
                        tby = _acq_tiles.get(e['key']) or {}
                        if acqs:
                            for d, _n in acqs:
                                ts = tuple(sorted(tby.get(d) or _aoi))
                                groups.setdefault(ts, set()).add(d)
                        elif re.fullmatch(r'\d{8}', e.get('date') or ''):
                            # No acquisition record (not expected for an
                            # L2 source): its own day, as before.
                            groups.setdefault(_aoi, set()).add(e['date'])
                    for ts, ds in groups.items():
                        if not ts:
                            continue
                        dl = sorted(ds, reverse=True)
                        for d, v in _cc.cached_coverage(
                                root, list(ts), dl).items():
                            _cov[(ts, d)] = v[0]
                        todo = _cc.pending_days(root, list(ts), dl)
                        if todo:
                            _k = _cc.key_for(list(ts))
                            if not _cc.is_fetching(_k):
                                _cc.fetch_in_background(root, list(ts),
                                                        todo, _k)
                            _pend[ts] = set(todo)
                except Exception as exc:
                    sys.stderr.write(
                        f'[sources] cloud cover unavailable: {exc}\n')
            for e in out:
                val, basis = None, ''
                if e['source'] == 'l2' and e['key'] in _stored_cloud:
                    val, basis = _stored_cloud[e['key']], 'scenes'
                elif e['source'] == 'l2':
                    acqs = _acq.get(e['key']) or []
                    tby = _acq_tiles.get(e['key']) or {}
                    if acqs:
                        num = den = 0.0
                        waiting = False
                        for d, n in acqs:
                            ts = tuple(sorted(tby.get(d) or _aoi))
                            if (ts, d) in _cov:
                                num += _cov[(ts, d)] * n
                                den += n
                            elif d in _pend.get(ts, ()):
                                waiting = True
                        if waiting:
                            cc_pending = True       # whole figure, not part
                        elif den > 0:
                            val, basis = num / den, 'acquisitions'
                    else:
                        _d = e.get('date') or ''
                        if (_aoi, _d) in _cov:
                            val, basis = _cov[(_aoi, _d)], 'day'
                        elif _d in _pend.get(_aoi, ()):
                            cc_pending = True
                # MRAP composites are cloud-free by construction: None.
                e['cloud'] = val
                if basis:
                    e['cloud_basis'] = basis
            self._send_json({'sources': out,
                             'preparing': (getattr(fire, 'status', None)
                                           == FireStatus.PREPARING),
                             'cloud_pending': cc_pending,
                             'cloud_store': os.path.join(
                                 state.output_root, '.cloud_cover',
                                 'cloud_cover.json')})
        except Exception as exc:
            sys.stderr.write(f'[sources] {fire_numbe}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_cloud_cover(self, fire_numbe):
        """Cloud cover for the dates in the Date select menu.

        Returns whatever is known NOW and starts a background fill for
        the rest, so the dialog can render immediately and fill in as
        answers arrive. The figures come from the Sentinel-2 L2A
        metadata for the tiles covering this AOI, and apply equally to
        an L2-recent start date and a MRAP composite: both are asking
        whether that day was clear.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        _q = parse_qs(urlparse(self.path).query)
        days = [d for d in (_q.get('days') or [''])[0].split(',')
                if re.fullmatch(r'\d{8}', d or '')]
        if not days:
            self._send_json({'cover': {}, 'pending': False})
            return
        # Cap the request. The menu lists every date back to the mirror
        # floor (2023-01-01), about 365 a year; the cap only guards
        # against a malformed request.
        days = sorted(set(days), reverse=True)[:4000]
        try:
            from .. import cloud_cover as _cc
            from ..l2_recent import tiles_intersecting_bbox
            ref = (state.rasters_by_year.get(fire.fire_year)
                   or state.raster_path)
            crs = ''
            try:
                from osgeo import gdal
                ds = gdal.Open(ref, gdal.GA_ReadOnly) if ref else None
                if ds is not None:
                    crs = ds.GetProjection()
                    ds = None
            except Exception:
                crs = ''
            tiles = sorted(set(
                tiles_intersecting_bbox(fire.bbox_native, crs)))
            if not tiles:
                self._send_json({'cover': {}, 'pending': False,
                                 'reason': 'no tiles for this AOI'})
                return
            root = os.path.join(state.output_root, '.cloud_cover')
            cov = _cc.cached_coverage(root, tiles, days)
            have = {d: v[0] for d, v in cov.items()}
            missing = [d for d in days if d not in have]
            # Ask the module for the key: it canonicalises tile IDs,
            # and joining our own spelling here looked up a key that
            # never existed.
            key = _cc.key_for(tiles)
            running = _cc.is_fetching(key)
            last = _cc.last_run(key)
            # Start a fill only if one is not already running AND the
            # last attempt is not a fresh failure. Retrying instantly
            # against a mirror that just refused every request produces
            # nothing except a poll loop -- which is exactly what the
            # dialog was doing.
            recent_fail = bool(
                last and last.get('failed')
                and not last.get('with_data')
                and (time.time() - float(last.get('finished_at', 0))
                     < 120))
            # Ask what would actually be looked up. A day whose tiles
            # are all recorded as "no product" is answered even though
            # it has no number, so treating every number-less day as
            # outstanding made the dialog poll for ever.
            todo = _cc.pending_days(root, tiles, days)
            if missing and todo and not running and not recent_fail:
                started = _cc.fetch_in_background(
                    root, tiles, todo, key,
                    log=lambda m: sys.stderr.write(m + '\n'))
                running = started or _cc.is_fetching(key)
            self._send_json({
                'cover': {d: round(v, 1) for d, v in have.items()},
                # How many tiles each average is over. A day with two
                # of four tiles imaged is a real answer, but the
                # operator should be able to see that it is a partial
                # one rather than assume the whole AOI.
                'coverage': {d: [v[1], v[2]] for d, v in cov.items()},
                # Keep polling only while work is actually running.
                'pending': bool(running),
                'missing': len(missing),
                'outstanding': len(todo),
                'tiles': tiles,
                # What the retrieval is doing right now, and how the
                # last attempt ended -- a fast failure clears progress
                # within a second, so without the second the dialog has
                # nothing to report.
                'progress': _cc.progress(key),
                'last_run': _cc.last_run(key) or last,
            })
        except Exception as exc:
            sys.stderr.write(f'[cloud] {fire_numbe}: {exc}\n')
            self._send_json({'cover': {}, 'pending': False,
                             'error': str(exc)})

    def handle_api_mrap_dates(self, fire_numbe):
        """Province-wide MRAP mosaics available to clip, newest first.

        The MRAP counterpart of the L2 date list. Selecting one builds
        a dated MRAP composite for this AOI, which is the only way to
        reach back to an earlier day's imagery -- the builder otherwise
        always takes the newest mosaic.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            from ..aoi_stack import list_mrap_dates
            from ..prepare import product_key_for_path
            built = set()
            for p in self._built_products(fire_numbe, fire):
                if p.get('source') == 'mrap' and p.get('built'):
                    built.add(p.get('date') or '')
            rows = []
            for m in list_mrap_dates():
                rows.append({
                    'date': m['date'],
                    'ready': m['date'] in built,
                    'bytes': m['bytes'],
                    'product': f'mrap_p{m["date"]}',
                })
            self._send_json({'dates': rows,
                             'current': self._loaded_product_key(fire)})
        except Exception as exc:
            sys.stderr.write(f'[mrap_dates] {fire_numbe}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_fire_date_plot(self, fire_numbe):
        """Per-acquisition coverage polygons for the L2-recent buffer.

        Read straight back from the ramdisk sidecar written alongside
        the stack, so closing and reopening a fire (or flipping post
        source) recalls exactly the polygons matching the L2 buffer
        currently on disk. Returns an empty set for MRAP, which is a
        single composite and has no per-date structure.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        # Answer for the product the CALLER is displaying.
        #
        # The client switches products immediately and tells the server
        # afterwards, so fire.post_source can still describe the
        # previous one for a moment. Deciding from it returned "not
        # applicable to MRAP" while an L2 composite was plainly on
        # screen -- and the panel then had nothing to show, not even a
        # legend. ?prod= names what is actually being viewed.
        from ..prepare import (product_key_for_path, product_parts,
                               stack_path_for_product)
        _q = parse_qs(urlparse(self.path).query)
        _prod = (_q.get('prod') or [''])[0].strip()
        if not re.fullmatch(r'(mrap|l2)(_p\d{8}|_d\d{8})?', _prod or ''):
            _prod = (getattr(fire, 'user_product', '')
                     or self._loaded_product_key(fire))
        _psrc = product_parts(_prod)[0] if _prod else (
            getattr(fire, 'post_source', 'l2') or 'l2')
        if _psrc != 'l2':
            self._send_json({'dates': [], 'width': 0, 'height': 0,
                             'reason': 'not applicable to MRAP',
                             'product': _prod})
            return
        try:
            from ..l2_recent import date_polygons_path
            # The sidecar belongs to the requested product's stack, not
            # to whichever stack happens to be loaded.
            _stack = ''
            if _prod and _prod != self._loaded_product_key(fire):
                _stack = stack_path_for_product(fire, _prod)
            if not _stack:
                _stack = fire.crop_bin
            path = date_polygons_path(_stack)

            # Fall back to the durable copy.
            #
            # The sidecar is written beside the stack on /ram, so it
            # dies with the ramdisk even though the coverage it
            # describes never changes -- it is a property of the
            # acquisitions that went into that dated composite. A copy
            # under the fire's cache directory (SSD) survives, and is
            # written below whenever the ram copy is read.
            _durable = self._coverage_cache_path(fire, _prod)
            if (not path or not os.path.isfile(path)) and _durable \
                    and os.path.isfile(_durable):
                path = _durable
                sys.stderr.write(
                    f'[date_plot] {fire_numbe}: served {_prod} coverage '
                    f'from the durable copy\n')
            if not path or not os.path.isfile(path):
                self._send_json({'dates': [], 'width': 0, 'height': 0,
                                 'reason': 'not generated yet',
                                 'product': _prod})
                return
            with open(path, encoding='utf-8') as f:
                payload = json.loads(f.read())
            # Sidecars written by older builds may carry the polygons
            # without the grid they are drawn on. The client cannot
            # scale them without it and silently draws nothing, so fill
            # it in from the crop the sidecar sits beside.
            if not payload.get('width') or not payload.get('height'):
                try:
                    from osgeo import gdal
                    ds = gdal.Open(_stack, gdal.GA_ReadOnly)
                    if ds is not None:
                        payload['width'] = ds.RasterXSize
                        payload['height'] = ds.RasterYSize
                        ds = None
                        sys.stderr.write(
                            f'[date_plot] {fire_numbe}: sidecar had no '
                            f'dimensions; filled from the crop '
                            f'({payload["width"]}x'
                            f'{payload["height"]})\n')
                except Exception as exc:
                    sys.stderr.write(
                        f'[date_plot] {fire_numbe}: could not recover '
                        f'dimensions: {exc}\n')
            # Recover the platform for sidecars written before it was
            # recorded, and persist so the work is done once.
            payload, changed = self._backfill_date_sats(fire, payload)
            if changed:
                try:
                    tmp = path + '.tmp'
                    with open(tmp, 'w', encoding='utf-8') as f:
                        json.dump(payload, f)
                    os.replace(tmp, path)
                    sys.stderr.write(
                        f'[date_plot] backfilled satellites for '
                        f'{fire_numbe}\n')
                except OSError:
                    pass
            payload['product'] = _prod or product_key_for_path(_stack)
            # Keep a copy that outlives the ramdisk.
            try:
                if _durable and not os.path.isfile(_durable):
                    os.makedirs(os.path.dirname(_durable), exist_ok=True)
                    tmp = _durable + '.tmp'
                    with open(tmp, 'w', encoding='utf-8') as f:
                        json.dump(payload, f)
                    os.replace(tmp, _durable)
                    sys.stderr.write(
                        f'[date_plot] {fire_numbe}: saved {_prod} '
                        f'coverage to {os.path.basename(_durable)}\n')
            except OSError as exc:
                sys.stderr.write(
                    f'[date_plot] could not save coverage: {exc}\n')
            self._send_json(payload)
        except Exception as exc:
            self._send_json({'error': str(exc)}, 500)

    def handle_api_date_plot_rebuild(self, fire_numbe):
        """Regenerate the per-acquisition coverage sidecar.

        The sidecar is a by-product of BUILDING the L2 buffer, so a
        fire whose stack was already cached (created before the feature
        existed, or reused across a restart) has none. Recomputing the
        coverage means re-extracting the same zips, so this simply
        forces a stack rebuild -- run in the background because that is
        tens of seconds of work, with progress visible in the fire
        console like any other build.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        # Judged by the product the operator has chosen, for the same
        # reason as the plot itself: the server can be a moment behind
        # the client's switch.
        _chosen = (getattr(fire, 'user_product', '')
                   or self._loaded_product_key(fire))
        from ..prepare import product_parts as _pp
        _csrc = _pp(_chosen)[0] if _chosen else (
            getattr(fire, 'post_source', 'l2') or 'l2')
        if _csrc != 'l2':
            self._send_json(
                {'error': 'Coverage applies to the L2 source only.'}, 400)
            return
        # Coverage is written by the product's own build. While the fire
        # is being prepared, or for a product not built yet, there is
        # nothing to regenerate -- and forcing a build here used to start
        # a second, undated L2 stack beside the one being created.
        if getattr(fire, 'status', None) == FireStatus.PREPARING:
            self._send_json(
                {'error': 'building',
                 'reason': 'this fire is still being prepared; coverage '
                           'appears when its L2 product is built'}, 409)
            return
        from ..prepare import stack_path_for_product as _spfp
        _stk = _spfp(fire, _chosen) if _chosen else ''
        if not _stk or not os.path.isfile(_stk):
            self._send_json(
                {'error': 'not built',
                 'reason': f'{_chosen or "this product"} is not built yet; '
                           f'its build writes the coverage'}, 409)
            return
        # Rebuild THIS product: a dated L2 keeps its start date, instead
        # of the undated most-recent composite being built in its place.
        _chosen_date = _pp(_chosen)[1] if _chosen else ''
        if not re.fullmatch(r'\d{8}', _chosen_date or ''):
            _chosen_date = ''

        def _work():
            try:
                from ..aoi_stack import ensure_aoi_stack
                from ..prepare import l2_mirror_allowed
                fire.console_log.append(
                    '  Rebuilding L2 buffer to generate per-acquisition '
                    'coverage (this re-reads the source zips) ...')
                ensure_aoi_stack(
                    fire.fire_numbe, fire.bbox_native, force=True,
                    l2_start_date=_chosen_date,
                    l2_allow_mirror=l2_mirror_allowed(fire, _chosen_date),
                    instance_key=getattr(state, 'shared_root', '') or '',
                    post_source='l2',
                    ref_raster=(state.rasters_by_year.get(fire.fire_year)
                                or state.raster_path),
                    log_cb=lambda m: fire.console_log.append(m.rstrip()))
                fire.console_log.append(
                    '  Coverage generated -- the date plot will appear '
                    'shortly.')
            except Exception as exc:
                fire.console_log.append(
                    f'  Coverage generation failed: {exc}')

        threading.Thread(target=_work, daemon=True).start()
        self._send_json({'ok': True, 'started': True})

    def _geo_headers(self, fire, png_path, view_key=None):
        """Georeferencing headers describing the PNG being served.

        The client pairs these with the exact bytes it displays, so a
        preview can never be matched against another raster's
        geotransform. Name-based lookup kept getting this wrong
        because 'result' and 'serial_N' are copies whose provenance is
        not recoverable from the filename.

        Order of authority:
          1. the geo.json entry recorded when the PNG was rendered,
          2. the run's own classified raster (same grid as the crop it
             was mapped against),
          3. the current crop.
        """
        try:
            import json as _json
            from osgeo import gdal

            entry = None
            # Read the geo.json that sits BESIDE the PNG being served.
            #
            # This was fixed at cache_dir/previews/, so a preview served
            # from another source's stash (previews_mrap/, previews_l2/)
            # was described by the CURRENT source's geo.json. Whenever
            # the two stacks differ at all, every vector overlay on that
            # pane shifted -- which is the BCWS perimeter moving as the
            # source is switched.
            png_dir = os.path.dirname(os.path.abspath(png_path))
            gj = os.path.join(png_dir, 'geo.json')
            if not os.path.isfile(gj):
                gj = os.path.join(fire.cache_dir, 'previews', 'geo.json')
            base = os.path.splitext(os.path.basename(png_path))[0]
            if os.path.isfile(gj):
                try:
                    with open(gj, encoding='utf-8') as f:
                        entry = (_json.load(f) or {}).get(base)
                except (OSError, ValueError):
                    entry = None

            if entry is None:
                # Fall back to a raster with the same grid.
                cand = None
                m = re.match(r'^serial_(\d+)$', base)
                if m:
                    cand = os.path.join(
                        fire.cache_dir,
                        f'{fire.fire_numbe}_serial_{m.group(1)}'
                        f'_classified.bin')
                if not cand or not os.path.isfile(cand):
                    cand = fire.crop_bin
                if cand and os.path.isfile(cand):
                    ds = gdal.Open(cand, gdal.GA_ReadOnly)
                    if ds is not None:
                        entry = {'gt': [float(v) for v in
                                        ds.GetGeoTransform()],
                                 'rw': ds.RasterXSize,
                                 'rh': ds.RasterYSize}
                        ds = None

            if not entry:
                # Last resort: the AOI crop. Every product over this
                # AOI is held to one grid, so the crop's geotransform
                # describes any of them.
                #
                # Returning nothing here dropped the client to
                # fraction-matching sync, which lines panes up by pixel
                # instead of by ground -- and that is invisible until
                # two views of different pixel sizes are compared.
                # Better to answer from the shared grid and say so.
                try:
                    cb = getattr(fire, 'crop_bin', '')
                    if cb and os.path.isfile(cb):
                        ds = gdal.Open(cb, gdal.GA_ReadOnly)
                        if ds is not None:
                            entry = {'gt': [float(v) for v in
                                            ds.GetGeoTransform()],
                                     'rw': ds.RasterXSize,
                                     'rh': ds.RasterYSize}
                            ds = None
                            base = f'{base}~cropfallback'
                            sys.stderr.write(
                                f'[geo] {os.path.basename(png_path)}: no '
                                f'recorded geo; using the AOI crop '
                                f'grid\n')
                except Exception as exc:
                    sys.stderr.write(f'[geo] crop fallback failed: '
                                     f'{exc}\n')
            if not entry:
                sys.stderr.write(
                    f'[geo] {os.path.basename(png_path)}: NO geo '
                    f'available; the client will fall back to '
                    f'fraction sync\n')
                return {}

            # The PNG's own dimensions must come from the PNG being
            # served, not from whatever was recorded earlier -- a
            # re-render at a different size would otherwise desync.
            pw = ph = 0
            try:
                from matplotlib.image import imread
                a = imread(png_path)
                ph, pw = int(a.shape[0]), int(a.shape[1])
            except Exception:
                pw, ph = entry.get('w', 0), entry.get('h', 0)

            # Self-check. A preview that is a COPY (result.png) can
            # carry an entry left over from an earlier render at a
            # different padding. The PNG's real dimensions are the
            # honest witness: if they disagree with the entry, find the
            # entry whose dimensions DO match and use that instead.
            # This resolves provenance from the bytes rather than
            # trusting a name, and repairs fires whose geo.json
            # predates the copy fix.
            if pw and ph and entry.get('w') and entry.get('h') and (
                    int(entry['w']) != pw or int(entry['h']) != ph):
                replacement = None
                try:
                    with open(gj, encoding='utf-8') as f:
                        allents = _json.load(f) or {}
                    for k, v in allents.items():
                        if (int(v.get('w', -1)) == pw
                                and int(v.get('h', -1)) == ph):
                            replacement = (k, v)
                            break
                except Exception:
                    replacement = None
                if replacement:
                    sys.stderr.write(
                        f'[geo] {base}: recorded size '
                        f'{entry.get("w")}x{entry.get("h")} != actual '
                        f'{pw}x{ph}; using entry '
                        f'"{replacement[0]}" instead\n')
                    entry = replacement[1]
                    base = f'{base}~{replacement[0]}'
                else:
                    sys.stderr.write(
                        f'[geo] {base}: recorded size '
                        f'{entry.get("w")}x{entry.get("h")} != actual '
                        f'{pw}x{ph} and no matching entry found -- '
                        f'split sync may be misaligned for this view\n')

            return {
                'X-Geo-GT': ','.join(f'{v:.10g}' for v in entry['gt']),
                'X-Geo-Raster': f"{entry.get('rw', 0)},"
                                f"{entry.get('rh', 0)}",
                'X-Geo-Png': f'{pw},{ph}',
                'X-Geo-Source': base,
                'Access-Control-Expose-Headers':
                    'X-Geo-GT,X-Geo-Raster,X-Geo-Png,X-Geo-Source',
            }
        except Exception as exc:
            sys.stderr.write(f'[geo] header build failed: {exc}\n')
            return {}

    def _backfill_date_sats(self, fire, payload):
        """Fill in per-date satellites for sidecars built before they
        were recorded.

        The platform is in every SAFE filename, so it can be recovered
        by listing the zips for this AOI's tiles -- no re-extraction,
        no rebuild of the fire. Without this the prefix would only
        appear on AOIs created after the change, which is a poor reason
        to make someone recreate work.
        """
        try:
            dates = payload.get('dates') or []
            if not dates or all(d.get('sats') for d in dates):
                return payload, False
            from ..l2_recent import (tiles_intersecting_bbox,
                                     zips_for_tile)
            from osgeo import gdal
            ds = gdal.Open(fire.crop_bin, gdal.GA_ReadOnly)
            if ds is None:
                return payload, False
            gt, w, h = ds.GetGeoTransform(), ds.RasterXSize, \
                ds.RasterYSize
            wkt = ds.GetProjection()
            ds = None
            bbox = (gt[0], gt[3] + h * gt[5],
                    gt[0] + w * gt[1], gt[3])
            tiles = tiles_intersecting_bbox(bbox, wkt)

            by_date = {}
            for t in tiles:
                for entry in zips_for_tile(t):
                    # (sortkey, acq_yyyymmdd, tile, path)
                    acq8 = entry[1]
                    path = entry[-1]
                    base = os.path.basename(str(path))
                    sat = base[:3].upper()
                    if sat.startswith('S2'):
                        by_date.setdefault(acq8, set()).add(sat)

            changed = False
            for d in dates:
                if d.get('sats'):
                    continue
                sats = sorted(by_date.get(str(d.get('date')), []))
                if sats:
                    d['sats'] = sats
                    changed = True
            return payload, changed
        except Exception as exc:
            sys.stderr.write(
                f'[date_plot] satellite backfill skipped: {exc}\n')
            return payload, False

    def handle_api_fire_geo(self, fire_numbe):
        """Georeferencing for every raster a pane can display.

        Split-view sync needs to put the SAME GROUND under both panes.
        Matching by fraction-of-image only works when the two rasters
        cover the same extent -- mapping results are padded relative to
        the crop, so they cover MORE ground and fraction matching is
        systematically wrong (visibly so once zoomed in).

        Returning each raster's geotransform lets the client convert
        pane pixels -> native CRS -> the other pane's pixels, which is
        correct regardless of differing extents, resolutions or
        padding.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]

        def _geo(path):
            try:
                from osgeo import gdal
                ds = gdal.Open(path, gdal.GA_ReadOnly)
                if ds is None:
                    return None
                gt = ds.GetGeoTransform()
                out = {'gt': [float(v) for v in gt],
                       'w': ds.RasterXSize, 'h': ds.RasterYSize}
                ds = None
                return out
            except Exception:
                return None

        # Authoritative source: the sidecar written when each preview
        # was rendered. It knows the extent each PNG actually came
        # from, which the finished PNG itself cannot express.
        def _png_dims(path):
            try:
                from matplotlib.image import imread
                a = imread(path)
                return int(a.shape[1]), int(a.shape[0])
            except Exception:
                return 0, 0

        out = {'crop': None, 'runs': {}, 'views': {}}
        gj = os.path.join(fire.cache_dir, 'previews', 'geo.json')
        if os.path.isfile(gj):
            try:
                with open(gj, encoding='utf-8') as f:
                    out['views'] = json.load(f)
            except (OSError, ValueError):
                pass
        if fire.crop_bin and os.path.isfile(fire.crop_bin):
            out['crop'] = _geo(fire.crop_bin)

        # Backfill: a run mapped before geo.json existed has no entry,
        # so its result would fall back to the CURRENT crop's extent --
        # wrong whenever the sweep changed padding, which is the whole
        # problem. The run's own classified raster shares the grid of
        # the crop it was mapped against, so it reconstructs the
        # correct extent exactly.
        try:
            prev_dir = os.path.join(fire.cache_dir, 'previews')
            newest_run, newest_geo = None, None
            for f in sorted(os.listdir(fire.cache_dir)):
                m = re.match(
                    rf'^{re.escape(fire_numbe)}_serial_(\d+)'
                    rf'_classified\.bin$', f)
                if not m:
                    continue
                rid = m.group(1)
                key = f'serial_{rid}'
                if key in out['views']:
                    continue
                g = _geo(os.path.join(fire.cache_dir, f))
                if not g:
                    continue
                pw, ph = _png_dims(os.path.join(prev_dir, f'{key}.png'))
                entry = {'gt': g['gt'], 'rw': g['w'], 'rh': g['h'],
                         'w': pw or g['w'], 'h': ph or g['h']}
                out['views'][key] = entry
                if newest_run is None or int(rid) >= int(newest_run):
                    newest_run, newest_geo = rid, entry
            # previews/result.png is a copy of the most recent run's
            # overlay, so it shares that run's extent.
            if 'result' not in out['views'] and newest_geo:
                out['views']['result'] = dict(newest_geo)
        except OSError:
            pass

        # Serial runs keep their own classified raster, which may have
        # been produced at a different padding than the current crop.
        try:
            for f in sorted(os.listdir(fire.cache_dir)):
                m = re.match(
                    rf'^{re.escape(fire_numbe)}_serial_(\d+)'
                    rf'_classified\.bin$', f)
                if not m:
                    continue
                g = _geo(os.path.join(fire.cache_dir, f))
                if g:
                    out['runs'][m.group(1)] = g
        except OSError:
            pass
        self._send_json(out)

    def handle_api_fire_diagnose(self, fire_numbe):
        """Everything needed to explain a 0% / 0 ha outcome.

        Zero agreement with zero mapped area has several distinct
        causes that look identical from the UI: an empty hint, an empty
        classification, a hint and mask that do not overlap because
        they were produced at different paddings, an all-nodata stack,
        or a mask written with unexpected values. Guessing between them
        from the console log alone is slow, so this reports the raw
        facts for each raster involved.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        out = {'fire': fire_numbe,
               'post_source': getattr(fire, 'post_source', ''),
               # Never report an empty mode: the client assigns this
               # straight to currentHintMode in one place, and '' left
               # no button lit, which read as "VIIRS" because it is
               # first in the row.
               'hint_mode': (getattr(fire, 'hint_mode', '')
                             or 'redwins_post'),
            'exclude_b8': bool(getattr(fire, 'exclude_b8', True)),
            'exclude_pre_fire': bool(
                getattr(fire, 'exclude_pre_fire', True)),
            'exclude_diff': bool(getattr(fire, 'exclude_diff', True)),
            'diff_only': bool(getattr(fire, 'diff_only', False)),
            'clip_to_bcws': bool(getattr(fire, 'clip_to_bcws', False)),
            # Everything the UI must restore when a fire is re-opened,
            # so the page comes back configured as it was left rather
            # than at defaults that do not match the stored result.
            'restrict_hint_bcws': bool(
                getattr(fire, 'restrict_hint_bcws', False)),
            'scaling': dict(getattr(fire, 'scaling', None) or {}),
            'band_override': list(
                getattr(fire, 'band_override', None) or []),
            'kgc_params': dict(getattr(fire, 'kgc_params', None) or {}),
            'ui_state': dict(getattr(fire, 'ui_state', None) or {}),
               'status': str(getattr(fire.status, 'value', fire.status)),
               'padding_used': getattr(fire, 'padding_used', None),
               'sample_size': getattr(fire, 'sample_size', None),
               'agreement_pct': getattr(fire, 'agreement_pct', None),
               'ml_area_ha': getattr(fire, 'ml_area_ha', None),
               'rasters': {}, 'notes': []}

        def _stats(label, path):
            """Shape, geotransform and value distribution of a mask."""
            info = {'path': path, 'exists': bool(
                path and os.path.isfile(path))}
            if not info['exists']:
                out['notes'].append(f'{label}: MISSING at {path!r}')
                out['rasters'][label] = info
                return info
            try:
                from osgeo import gdal
                import numpy as np
                ds = gdal.Open(path, gdal.GA_ReadOnly)
                if ds is None:
                    info['error'] = 'gdal.Open returned None'
                    out['rasters'][label] = info
                    return info
                info['w'] = ds.RasterXSize
                info['h'] = ds.RasterYSize
                info['bands'] = ds.RasterCount
                info['gt'] = [float(v) for v in ds.GetGeoTransform()]
                a = ds.GetRasterBand(1).ReadAsArray()
                ds = None
                info['dtype'] = str(a.dtype)
                finite = np.isfinite(a)
                info['nan_px'] = int((~finite).sum())
                vals, counts = np.unique(a[finite], return_counts=True)
                # Cap: an unexpectedly continuous mask would otherwise
                # dump thousands of entries.
                if vals.size <= 12:
                    info['values'] = {str(v): int(c)
                                      for v, c in zip(vals, counts)}
                else:
                    info['values'] = f'{vals.size} distinct values'
                    info['min'] = float(vals.min())
                    info['max'] = float(vals.max())
                info['nonzero_px'] = int((a[finite] != 0).sum())
                info['total_px'] = int(a.size)
                if info['nonzero_px'] == 0:
                    out['notes'].append(
                        f'{label}: EMPTY -- no non-zero pixels')
            except Exception as exc:
                info['error'] = str(exc)
            out['rasters'][label] = info
            return info

        crop = _stats('crop_stack', fire.crop_bin)
        hint = _stats('hint', fire.hint_bin)

        from ..state import find_classified
        clf_path = find_classified(
            fire, [fire.cache_dir, os.path.dirname(fire.crop_bin or '')])
        clf = _stats('classified', clf_path or '(not found)')

        # Overlap is the usual culprit: a hint and a mask can each be
        # non-empty yet share no pixels if their extents differ.
        try:
            if (hint.get('exists') and clf.get('exists')
                    and 'gt' in hint and 'gt' in clf):
                same_grid = (
                    abs(hint['gt'][0] - clf['gt'][0]) < 1e-6
                    and abs(hint['gt'][3] - clf['gt'][3]) < 1e-6
                    and hint['w'] == clf['w'] and hint['h'] == clf['h'])
                out['hint_clf_same_grid'] = same_grid
                if not same_grid:
                    out['notes'].append(
                        'hint and classified are on DIFFERENT grids -- '
                        'agreement is computed over their overlap, and '
                        'a padding change between them is the usual '
                        'reason for 0%')
                else:
                    from osgeo import gdal
                    import numpy as np
                    a = gdal.Open(fire.hint_bin).ReadAsArray()
                    b = gdal.Open(clf_path).ReadAsArray()
                    am, bm = (a != 0), (b != 0)
                    inter = int((am & bm).sum())
                    union = int((am | bm).sum())
                    out['overlap'] = {
                        'hint_px': int(am.sum()),
                        'clf_px': int(bm.sum()),
                        'intersection_px': inter,
                        'union_px': union,
                        'iou_pct': (100.0 * inter / union) if union else 0.0,
                    }
                    if inter == 0 and am.sum() and bm.sum():
                        out['notes'].append(
                            'hint and classified are both non-empty but '
                            'do not intersect at all')
        except Exception as exc:
            out['overlap_error'] = str(exc)

        # Per-run summary: distinguishes "every run failed" from "one
        # run failed".
        try:
            runs = []
            for r in (getattr(fire, 'serial_results', None) or []):
                runs.append({k: r.get(k) for k in
                             ('run_id', 'agreement_pct', 'ml_area_ha',
                              'setting_name', 'padding',
                              'finished_at', 'setting_label')
                             if isinstance(r, dict)})
            out['serial_results'] = runs
        except Exception:
            pass

        self._send_json(out)

    def handle_api_acq_plans_status(self):
        """Progress of the acquisition-plan download."""
        try:
            from ..acq_plans import status
            self._send_json(status())
        except Exception as exc:
            self._send_json({'state': 'error', 'message': str(exc)})

    def handle_api_acq_plans_diag(self):
        """Full acquisition-plan diagnostics (why is a satellite
        missing?)."""
        try:
            from ..acq_plans import diagnostics
            self._send_json(diagnostics())
        except Exception as exc:
            self._send_json({'error': str(exc)})

    def handle_api_acq_plans_refresh(self):
        """Kick a refresh now (used by the Retry button)."""
        try:
            from ..acq_plans import refresh, status
            threading.Thread(
                target=lambda: refresh(force=True), daemon=True).start()
            self._send_json({'ok': True, 'status': status()})
        except Exception as exc:
            self._send_json({'ok': False, 'error': str(exc)})

    def handle_api_next_coverage(self, fire_numbe):
        """Expected soonest Sentinel-2 coverage of this AOI, by pass.

        An AOI is often not re-imaged all at once, so a single "next
        pass" date would be misleading. This returns the same shape as
        the L2 coverage plot -- geometry per acquisition in crop pixel
        coordinates -- so the two can be read the same way: one shows
        which part of the AOI arrived when, the other which part
        arrives next.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        if not fire.crop_bin or not os.path.isfile(fire.crop_bin):
            self._send_json({'error': 'AOI stack not built yet',
                             'passes': []})
            return
        try:
            from osgeo import gdal
            from ..acq_plans import next_coverage, load_cache

            if not load_cache():
                from ..acq_plans import status as _acq_status
                self._send_json({
                    'error': 'Acquisition plans have not been '
                             'downloaded yet.',
                    'status': _acq_status(),
                    'passes': []})
                return

            ds = gdal.Open(fire.crop_bin, gdal.GA_ReadOnly)
            if ds is None:
                self._send_json({'error': 'cannot open AOI stack',
                                 'passes': []})
                return
            gt = ds.GetGeoTransform()
            w, h = ds.RasterXSize, ds.RasterYSize
            wkt = ds.GetProjection()
            ds = None

            # AOI corners in native CRS, from the stack's own
            # geotransform so it matches the previews exactly.
            x0, y0 = gt[0], gt[3]
            x1 = gt[0] + w * gt[1] + h * gt[2]
            y1 = gt[3] + w * gt[4] + h * gt[5]
            ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

            out = next_coverage(ring, wkt, gt, w, h)
            self._send_json(out)
        except Exception as exc:
            sys.stderr.write(f'[acq] next_coverage failed: {exc}\n')
            self._send_json({'error': str(exc), 'passes': []})

    def handle_api_preview(self, fire_numbe, view):
        # Bound HERE, before any use.
        #
        # This name was imported only inside two branches far below,
        # which made Python treat it as a local for the WHOLE function:
        # the use ~150 lines earlier then raised UnboundLocalError,
        # every direct preview render failed with "cannot access local
        # variable 'stack_path_for_product'", and each one fell back to
        # a full fire switch. Those switches render into the shared
        # previews/ directory, so a switch racing the warm queue wrote
        # two products' images into one place -- which is how a product
        # ended up displayed at the wrong footprint.
        from ..prepare import stack_path_for_product
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        # Validate view name — alphanumeric/underscore/hyphen only
        if not re.fullmatch(r'[A-Za-z0-9_-]+', view):
            self.send_error(400, 'Invalid view name')
            return
        fire = state.fires[fire_numbe]
        png = os.path.join(fire.cache_dir, 'previews', f'{view}.png')

        # Honour ?src=<post source>. previews/ only ever holds the
        # CURRENTLY selected source, but each source's images are also
        # stashed in previews_<src>/. Without this the parameter would
        # be a mere cache-buster and a request for the other source
        # would be answered with the current source's image -- which
        # the client would then cache under the wrong key, showing the
        # wrong imagery after a switch.
        from urllib.parse import urlparse, parse_qs
        _q = parse_qs(urlparse(self.path).query)
        _src = (_q.get('src') or [''])[0]
        # Produce the pre-brush layer the first time it is asked for.
        # Cheaper than rendering it eagerly for every fire, and it means
        # the layer works for results produced before it existed.
        if view == 'result_prebrush':
            _pb = os.path.join(fire.cache_dir, 'previews',
                               'result_prebrush.png')
            if not os.path.isfile(_pb):
                # Produce it from whatever pre-brush mask exists, and
                # failing that from the classification itself.
                #
                # Brushing is performed by class_brush.exe, invoked from
                # brush.py -- NOT inside kgc.cpp. So when that binary
                # fails (a stale build rejects its arguments), no
                # pre-brush sibling is ever written and this layer had
                # nothing to render. Falling back to the classification
                # means the layer always exists; identical before/after
                # is a true statement about a run where brushing did
                # nothing, and far better than a missing view.
                try:
                    from ..erase import (render_prebrush_overlay,
                                         active_classified,
                                         prebrush_path)
                    ok = render_prebrush_overlay(fire)
                    if not ok:
                        clf = active_classified(fire)
                        if clf and os.path.isfile(clf):
                            from ..mapping import _overlay_mask_on_post
                            _overlay_mask_on_post(
                                fire, clf, 'result_prebrush',
                                (0.9, 0.1, 0.0))
                            sys.stderr.write(
                                f'[prebrush] {fire_numbe}: no pre-brush '
                                f'mask on disk (brushing did not modify '
                                f'this result); rendered from '
                                f'{os.path.basename(clf)}\n')
                            if os.path.isfile(_pb):
                                with state.lock:
                                    if ('result_prebrush' not in
                                            fire.available_views):
                                        fire.available_views.append(
                                            'result_prebrush')
                except Exception as _pexc:
                    sys.stderr.write(
                        f'[prebrush] on-demand render failed: '
                        f'{_pexc}\n')

        _stash_dir = None
        _cur_src = getattr(fire, 'post_source', 'l2') or 'l2'
        # Which PRODUCT was asked for: source plus, for L2, a date.
        #
        # ?l2= used to be a cache-identity key the server ignored, so
        # every L2 request returned whatever composite happened to be
        # loaded. With several dated composites selectable it has to
        # name one.
        from ..prepare import product_key, product_key_for_path
        _req_date = (_q.get('l2') or [''])[0].strip()
        if _req_date in ('latest', 'most_recent'):
            _req_date = ''
        if not re.fullmatch(r'\d{8}', _req_date or ''):
            _req_date = ''
        _cur_date = getattr(fire, 'l2_start_date', '') or ''
        # ?prod= names the product exactly, including which night's
        # mosaic it came from. It supersedes src+l2, which cannot
        # distinguish two MRAP composites from different nights.
        # Warming requests are best-effort and must never BUILD.
        #
        # The on-demand path below renders a missing product by
        # switching the fire to it and back. That is right when someone
        # is waiting for that product, and wrong for a background warm:
        # it makes the fire hop between products, which is how panes
        # ended up showing imagery their selector had not asked for.
        # A warm asks "is it ready?" and takes no for an answer.
        _warm = (_q.get('warm') or [''])[0] in ('1', 'true', 'yes')
        _req_prod = (_q.get('prod') or [''])[0].strip()
        if not re.fullmatch(r'(mrap|l2)(_p\d{8}|_d\d{8})?',
                            _req_prod or ''):
            _req_prod = ''
        _cur_key = (product_key_for_path(
            getattr(fire, 'crop_bin', '') or '')
            or product_key(_cur_src, _cur_date))
        _req_key = _req_prod or product_key(_src, _req_date)
        # A bare 'mrap'/'l2' means "whatever is loaded for that
        # source", which is how older clients and warm-cache prefetches
        # still address it.
        if _req_key in ('mrap', 'l2'):
            _csrc, _, _ = (
                (_cur_key.split('_')[0], '', '') if _cur_key else ('', '', ''))
            if _csrc == _req_key:
                _req_key = _cur_key
        # What the live previews ACTUALLY hold.
        #
        # _cur_key describes the stack crop_bin points at. The pictures
        # in previews/ are a separate thing: a switch repoints the
        # stack first and re-renders after, so between those two the
        # directory still holds the previous product's images. Serving
        # them because the stack agrees is how both panes ended up
        # showing L2 while both selectors said MRAP -- and nothing
        # downstream could tell, because every check compared the
        # request to the stack rather than to the pixels.
        from ..prepare import previews_product
        _live_dir = os.path.join(fire.cache_dir, 'previews')
        _live_key = previews_product(_live_dir)
        if _live_key and _live_key != _cur_key:
            sys.stderr.write(
                f'[preview] {fire_numbe}: previews/ holds {_live_key} '
                f'but the stack is {_cur_key}; treating the live '
                f'directory as belonging to {_live_key}\n')

        # nobuild=1: serve only what is already rendered.
        #
        # Warming every product on entry is the point -- a prepared fire
        # should never make the operator wait -- but a warm request must
        # never trigger the on-demand build path, which switches the
        # fire to that product, renders, and switches back. Dozens of
        # those at once would be far worse than the wait they are meant
        # to remove.
        _nobuild = (_q.get('nobuild') or [''])[0] in ('1', 'true', 'yes')

        if re.fullmatch(r'[A-Za-z0-9_-]+', _src or ''):
            cand = os.path.join(fire.cache_dir, f'previews_{_req_key}')
            # "Live is authoritative" only when the live pictures are
            # the requested product's. When they are not, fall through
            # to the stash or the on-demand build.
            if (_req_key == _cur_key
                    and (not _live_key or _live_key == _req_key)
                    and self._live_previews_on_grid(fire, fire_numbe)):
                # The requested source IS the one loaded, so previews/
                # is authoritative. A stash for the same source is a
                # SNAPSHOT from before it was last made current, and
                # preferring it served pre-run imagery while the run was
                # writing fresh previews next door -- which looked like
                # the pane was stuck on the wrong source.
                if os.path.isdir(cand):
                    _stash_dir = cand
                    if not os.path.isfile(png):
                        cand_png = os.path.join(cand, f'{view}.png')
                        if os.path.isfile(cand_png):
                            png = cand_png
            elif os.path.isdir(cand) and self._stash_view_current(
                    fire, cand,
                    'post' if view in ('hint', 'hintmask') else view):
                _stash_dir = cand
                png = os.path.join(cand, f'{view}.png')
            elif _nobuild:
                # Not rendered yet, and the caller asked not to build.
                self._send_json(
                    {'error': 'not warmed', 'product': _req_key}, 409)
                return
            elif _warm:
                # Not ready, and we are only warming. Say so cheaply;
                # the client moves on to the next product.
                self._send_json(
                    {'warm': True, 'ready': False, 'product': _req_key},
                    202)
                return
            elif _req_key != _cur_key:
                # Reached when the other source has NO stash, or has one
                # that lacks THIS view.
                #
                # The second case used to fall through with png still
                # pointing at the CURRENT source's file, so the right
                # pane showed the left pane's imagery under the other
                # source's label -- indistinguishable from a switch that
                # did nothing. Both cases now take the on-demand build
                # below, which is the only branch that can produce the
                # requested source's pixels.
                if os.path.isdir(cand):
                    _stash_dir = cand
                    sys.stderr.write(
                        f'[preview] {fire_numbe}: {_src} stash has no '
                        f'{view}.png; building it on demand\n')
                # A source was explicitly requested, it is NOT the one
                # currently loaded, and no stash exists for it.
                #
                # Falling through here served the CURRENT source's
                # previews instead -- identical pixels under the other
                # source's label, which looks like two sources that
                # happen to agree rather than a missing stash. That is
                # the worst possible failure for a comparison view.
                #
                # Build it on demand: switch the fire to that source
                # (which stashes the current previews and renders the
                # other set), then switch back so nothing else is
                # disturbed. Costs one stack build the first time and
                # nothing afterwards.
                sys.stderr.write(
                    f'[preview] {fire_numbe}: no previews_{_req_key} '
                    f'stash; generating it on demand\n')

                # Render straight from the requested product's stack.
                #
                # Switching the fire to render and back holds the
                # per-fire lock for the whole job, so every other
                # request for this fire answers 409 busy -- including
                # the pane the operator is watching. With the client
                # warming several products at once that is constant.
                # generate_all_previews() takes any stack path and any
                # output directory, so the previews can be produced
                # beside the others without the fire moving at all.
                _direct = ''
                try:
                    _stk = stack_path_for_product(fire, _req_key)
                    if _stk and os.path.isfile(_stk):
                        _outdir = os.path.join(
                            fire.cache_dir, f'previews_{_req_key}')
                        os.makedirs(_outdir, exist_ok=True)
                        _lk = self._preview_render_lock(fire_numbe, _req_key)
                        with _lk:
                            # Re-check under the lock: a concurrent warm
                            # may have rendered it while we waited.
                            if not self._stash_view_current(
                                    fire, _outdir,
                                    'post' if view in ('hint', 'hintmask')
                                    else view):
                                # One implementation of "make this
                                # product usable", shared with the
                                # build paths -- so a product reached
                                # this way ends up with its hint too,
                                # and cannot differ from one warmed at
                                # build time.
                                from ..prepare import (
                                    warm_product_artifacts)
                                warm_product_artifacts(fire, _stk)
                        _direct = _outdir
                        sys.stderr.write(
                            f'[preview] {fire_numbe}: rendered '
                            f'{_req_key} without switching the fire\n')
                except Exception as _rexc:
                    sys.stderr.write(
                        f'[preview] {fire_numbe}: direct render of '
                        f'{_req_key} failed ({_rexc}); falling back to '
                        f'a switch\n')

                if _direct and os.path.isdir(_direct):
                    cand = _direct
                    _stash_dir = _direct
                    png = os.path.join(_direct, f'{view}.png')
                    if os.path.isfile(png):
                        serve_path = png
                        serve_type = 'image/png'
                try:
                    from ..prepare import switch_post_source
                    # switch_post_source() repoints fire.post_source
                    # and fire.crop_bin. Mark the fire as prebuilding
                    # and pin user_post_source so a concurrent
                    # /prepare reports the source the USER is on rather
                    # than the transient one -- the same race that made
                    # new fires open on MRAP.
                    fire.prebuilding = True
                    # Only pin the intent if nothing has recorded one:
                    # overwriting it here would erase a choice the user
                    # made while this build was queued.
                    if not getattr(fire, 'user_post_source', ''):
                        fire.user_post_source = _cur_src
                    # By PRODUCT, so a dated request builds that date
                    # rather than whichever composite the source would
                    # default to.
                    # A deleted product is never built again to answer a
                    # preview request -- that is a stale pane (another
                    # tab, a late retry), not the operator asking for it.
                    from ..prepare import product_tombstone as _ptomb
                    if _ptomb(fire, _req_key):
                        raise RuntimeError(
                            f'{_req_key} was deleted; not rebuilding it '
                            f'for a preview request')
                    r1 = switch_post_source(fire, _src,
                                            product=_req_key)
                    if not r1.get('ok'):
                        raise RuntimeError(
                            r1.get('error', 'switch failed'))
                    # Where should the fire END UP? Re-read the
                    # user's intent NOW rather than trusting what was
                    # current when this request began: the user may
                    # have switched sources while the build ran, and
                    # switching "back" would undo their click.
                    _want = (getattr(fire, 'user_post_source', '')
                             or _cur_src)
                    _want_date = getattr(fire, 'user_l2_date', None)
                    if _want_date is None:
                        _want_date = _cur_date
                    _want_key = (getattr(fire, 'user_product', '')
                                 or product_key(_want, _want_date))
                    # Never switch back ONTO a deleted product: the switch
                    # would build it again. Return to what was loaded.
                    try:
                        from ..prepare import (product_tombstone as _pt2,
                                               product_parts as _pp3)
                        # Nor onto one that is not built: the operator's
                        # choice is kept while its product is missing
                        # (see _chosen_product_key), and switching to it
                        # here would rebuild it as a side effect of a
                        # preview request.
                        if _want_key and (
                                _pt2(fire, _want_key)
                                or (_want_key not in ('mrap', 'l2')
                                    and not stack_path_for_product(
                                        fire, _want_key))):
                            _want_key = (_cur_key if (_cur_key and not
                                                      _pt2(fire, _cur_key))
                                         else _req_key)
                            _want = _pp3(_want_key)[0] or _want
                    except Exception:
                        pass
                    if _want_key == _req_key:
                        fire.prebuilding = False
                        sys.stderr.write(
                            f'[preview] {fire_numbe}: user switched to '
                            f'{_src} while its previews were building; '
                            f'staying on it\n')
                    else:
                        r2 = (switch_post_source(fire, _want,
                                                 product=_want_key)
                              if _want_key not in ('mrap', 'l2')
                              else switch_post_source(
                                  fire, _want, l2_date=_want_date))
                        fire.prebuilding = False
                        if not r2.get('ok'):
                            sys.stderr.write(
                                f'[preview] {fire_numbe}: could not '
                                f'switch back to {_want}: '
                                f'{r2.get("error")}\n')
                    cand = os.path.join(fire.cache_dir,
                                        f'previews_{_req_key}')
                    if os.path.isdir(cand):
                        _stash_dir = cand
                        cand_png = os.path.join(cand, f'{view}.png')
                        if os.path.isfile(cand_png):
                            png = cand_png
                            sys.stderr.write(
                                f'[preview] {fire_numbe}: '
                                f'previews_{_src} built\n')
                except Exception as exc:
                    # Always clear the flag, or the fire would look
                    # permanently mid-prebuild after one failure.
                    try:
                        fire.prebuilding = False
                        if getattr(fire, 'post_source', '') != _cur_src:
                            switch_post_source(fire, _cur_src)
                    except Exception:
                        pass
                    # Report rather than serve the wrong source: a
                    # visibly missing image is recoverable, a silently
                    # wrong one is not.
                    sys.stderr.write(
                        f'[preview] {fire_numbe}: could not build '
                        f'previews_{_src}: {type(exc).__name__}: '
                        f'{exc}\n')
                    self._send_json(
                        {'error': f'The {_src.upper()} imagery for '
                                  f'this AOI is still being prepared '
                                  f'({exc}). It will appear when the '
                                  f'build finishes.'},
                        409)
                    return

        # The hint overlay depends on BOTH the post source and the hint
        # mode, so it is stored per mode as hint_<mode>.png. Previously
        # the ?hint= parameter was only a cache-buster and this handler
        # always returned previews/hint.png -- whichever mode happened
        # to have been rendered last -- which is why the two red-wins
        # masks kept looking identical.
        if view == 'hintmask':
            # The mask alone, for a client that composites it over the
            # post-fire image it already has. Served only from the
            # requested product's own stash -- like every other
            # per-product artifact -- and rendered there on demand.
            # A client that gets 404/409 falls back to the composited
            # 'hint' view, so this is additive: nothing depends on it.
            mode = (_q.get('hint') or [''])[0]
            if not re.fullmatch(r'[A-Za-z0-9_-]+', mode or ''):
                self._send_json({'error': 'bad hint mode'}, 400)
                return
            _mdir = _stash_dir or (
                os.path.join(fire.cache_dir, 'previews')
                if (not _req_prod or _req_key == _cur_key) else '')
            if not _mdir:
                self._send_json(
                    {'error': 'not ready', 'product': _req_key}, 409)
                return
            _mp = os.path.join(_mdir, f'hintmask_{mode}.png')
            from ..prepare import hint_mask_problem
            _pr = hint_mask_problem(_mdir, mode)
            # Made synchronously if missing -- unless it is recorded as
            # impossible for this product (the red-wins rule matching no
            # pixel, no VIIRS or BCWS data), which is answered at once.
            if not os.path.isfile(_mp) and not (_pr and _pr[1]):
                try:
                    from ..prepare import render_hint_mask_for_product
                    _stk = stack_path_for_product(fire, _req_key)
                    if _stk:
                        render_hint_mask_for_product(
                            fire, mode, _stk, _mdir)
                except Exception as exc:
                    sys.stderr.write(
                        f'[fire] hint mask {mode} for {_req_key}: '
                        f'{exc}\n')
            if not os.path.isfile(_mp):
                _pr = hint_mask_problem(_mdir, mode)
                if _pr and _pr[1]:
                    # Definitive: 404 "empty" with the reason, so the pane
                    # says why instead of waiting for ever.
                    self._send_json(
                        {'error': 'empty', 'product': _req_key,
                         'mode': mode, 'detail': _pr[0]}, 404)
                    return
                self._send_json(
                    {'error': 'not ready', 'product': _req_key,
                     'detail': (_pr[0] if _pr
                                else 'the hint mask is still being made')},
                    409)
                return
            self._send_file(_mp, 'image/png', cache_seconds=86400, revalidate=True,
                            extra_headers={'X-Product': _req_key or ''})
            return

        if view == 'hint':
            mode = (_q.get('hint') or [''])[0]
            if re.fullmatch(r'[A-Za-z0-9_-]+', mode or ''):
                # Prefer the requested source's stash; fall back to the
                # live previews dir for the current source.
                # Resolve within ONE source's directory only.
                #
                # Falling back from a source's stash to the live
                # previews dir crossed sources: with MRAP selected but
                # only an L2 hint rendered, the pane showed the L2 hint
                # ON L2 imagery while claiming to be MRAP. A hint image
                # is a mask drawn over that source's post-fire preview,
                # so it is only ever valid for its own source.
                per_mode = None
                _live = os.path.join(fire.cache_dir, 'previews')
                # NO cross-product fallback.
                #
                # A hint image is the mask composited onto THAT
                # product's post-fire preview, so another product's
                # hint is another product's imagery. Falling back to
                # the live directory is what put L2 pixels behind a
                # hint the operator had asked for on MRAP, with the
                # selector still naming MRAP. When the requested
                # product has no hint yet, it is rendered for that
                # product (below) or the request is answered 409 and
                # retried -- never substituted.
                _dir = _stash_dir if _stash_dir else (
                    _live if not _req_prod or _req_key == _cur_key
                    else '')
                c = os.path.join(_dir, f'hint_{mode}.png') if _dir else ''
                if c and os.path.isfile(c):
                    per_mode = c
                elif _stash_dir:
                    # The requested source has a stash but no hint for
                    # this mode. Build it for THAT source rather than
                    # borrowing another one's picture.
                    # Render it for THIS product, in place.
                    #
                    # This used to switch the fire onto the product,
                    # render into the live directory and switch back --
                    # two server-side switches caused by a display
                    # request. When the second one lost the fire lock
                    # the fire stayed on the other product, and every
                    # later render used its imagery. Nothing below
                    # touches the loaded product.
                    try:
                        from ..prepare import render_hint_for_product
                        _stk = stack_path_for_product(fire, _req_key)
                        if _stk and render_hint_for_product(
                                fire, mode, _stk, _stash_dir):
                            c = os.path.join(_stash_dir,
                                             f'hint_{mode}.png')
                            if os.path.isfile(c):
                                per_mode = c
                                sys.stderr.write(
                                    f'[fire] rendered hint {mode} for '
                                    f'{_req_key} in place\n')
                    except Exception as exc:
                        sys.stderr.write(
                            f'[fire] could not render hint {mode} for '
                            f'{_req_key}: {exc}\n')
                if per_mode:
                    png = per_mode
                elif not _src or _src == getattr(
                        fire, 'post_source', 'l2'):
                    # Not rendered yet: build it now so the client gets
                    # the mode it actually asked for rather than a
                    # silently wrong image.
                    try:
                        from ..prepare import render_hint_for_mode
                        if render_hint_for_mode(fire, mode):
                            # render_hint_for_mode writes into the live
                            # previews dir for the current source.
                            png = os.path.join(
                                fire.cache_dir, 'previews',
                                f'hint_{mode}.png')
                    except Exception as exc:
                        sys.stderr.write(
                            f'[fire] hint render for {mode} failed: '
                            f'{exc}\n')

        # Timed from here: everything above is path resolution.
        # Before serving the ML result, make sure it is rendered in the
        # CURRENT AOI grid. A sweep re-preps at different paddings, so
        # an overlay written during an earlier run can describe a
        # different extent than post.png -- the misalignment. Rendering
        # it into today's grid makes the two identical by construction.
        if view == 'result':
            try:
                from ..mapping import ensure_overlay_current
                from ..state import find_classified
                _clf = find_classified(
                    fire, [fire.cache_dir,
                           os.path.dirname(fire.crop_bin or '')])
                if _clf:
                    ensure_overlay_current(fire, 'result', _clf)
            except Exception as _exc:
                sys.stderr.write(
                    f'[geo] result re-render skipped: {_exc}\n')

        _t_prev = time.time()

        # Last line of defence. Every view in a fire should sit on the
        # current AOI grid (prepare/switch/sweep-end all re-render to
        # it). If a run overlay is somehow still on an older grid --
        # a crash mid-sweep, a file restored from elsewhere -- repair
        # it here rather than serving an image that will misalign.
        if view in ('result',) or re.match(r'^serial_\d+$', view or ''):
            try:
                from osgeo import gdal
                from ..mapping import rerender_run_overlays
                ds = gdal.Open(fire.crop_bin, gdal.GA_ReadOnly) \
                    if fire.crop_bin else None
                if ds is not None and os.path.isfile(png):
                    cw, ch = ds.RasterXSize, ds.RasterYSize
                    ds = None
                    from matplotlib.image import imread
                    a = imread(png)
                    # Previews are downsampled, so compare aspect
                    # rather than absolute size.
                    # Compare SIZE, not just aspect. A padded render
                    # keeps the aspect but changes the dimensions, so
                    # an aspect-only test misses exactly the case that
                    # causes the phantom zoom. Expected preview size is
                    # the crop scaled down to MAX_PREVIEW_DIM.
                    from ..preview import MAX_PREVIEW_DIM as _MPD
                    _m = min(_MPD / max(cw, ch), 1.0)
                    exp_w, exp_h = round(cw * _m), round(ch * _m)
                    got_w, got_h = int(a.shape[1]), int(a.shape[0])
                    ar_png = got_w / max(1, got_h)
                    ar_crop = cw / max(1, ch)
                    if (abs(got_w - exp_w) > 1 or abs(got_h - exp_h) > 1
                            or abs(ar_png - ar_crop) > 0.01 * max(
                                ar_png, ar_crop)):
                        sys.stderr.write(
                            f'[geo] {view}: preview is {got_w}x{got_h} '
                            f'but the current AOI implies '
                            f'{exp_w}x{exp_h} -- re-rendering\n')
                        rerender_run_overlays(fire)
            except Exception as _hexc:
                sys.stderr.write(
                    f'[geo] {view}: grid check skipped: {_hexc}\n')

        # On-the-fly generation for serial overlays
        if not os.path.exists(png):
            m = re.match(r'^serial_(\d+)$', view)
            if m:
                rid = m.group(1)
                # Try multiple naming patterns for the classified raster
                for _pat in (f'{fire_numbe}_serial_{rid}_classified.bin',
                             f'{fire_numbe}_crop.bin_classified.bin'):
                    _cand = os.path.join(fire.cache_dir, _pat)
                    if os.path.isfile(_cand):
                        _overlay_mask_on_post(
                            fire, _cand, view, (0.9, 0.1, 0.0))
                        if os.path.exists(png):
                            break

        # Cache may have been evicted after accept. Fall back to the
        # canonical accepted dir, which now mirrors previews/ from
        # cache_dir at accept time (see prepare._accept_fire_sync).
        if not os.path.exists(png):
            canon_png = os.path.join(
                state.output_root, fire_numbe, 'previews', f'{view}.png')
            if os.path.isfile(canon_png):
                png = canon_png

        if not os.path.exists(png):
            self._send_json(
                {'error': f"Preview '{view}' not available"}, 404)
            return
        # Instrumentation must never be able to break the response.
        # A NameError in this block previously aborted the handler
        # before _send_file ran, which the browser saw as
        # ERR_EMPTY_RESPONSE and the UI reported as
        # 'View "Post-fire" not available'. Diagnostics are not worth
        # a broken endpoint.
        # Prefer the JPEG twin for continuous-tone views: same picture,
        # roughly an order of magnitude fewer bytes. Falls back to the
        # PNG whenever the twin is missing (older fires, mask views, or
        # a failed JPEG encode), so this can never break a view.
        serve_path, serve_type, fmt = png, 'image/png', 'png'

        # ?lowres=1 asks for the small proxy: same scene, tens of kB,
        # used for the first paint while the full image downloads.
        if (_q.get('lowres', [''])[0] or '') in ('1', 'true', 'yes'):
            _low = os.path.splitext(png)[0] + '.low.jpg'
            if os.path.isfile(_low):
                try:
                    _lhdrs = self._geo_headers(fire, png, view)
                except Exception:
                    _lhdrs = {}
                _lhdrs['X-Preview-Format'] = 'low'
                self._send_file(_low, 'image/jpeg', cache_seconds=86400,
                                revalidate=True,
                                extra_headers=_lhdrs)
                return
            # No proxy (older fire, or generation failed): fall through
            # and serve the full image rather than nothing.
            sys.stderr.write(
                f'[preview] no low proxy for {view}; serving full\n')
        try:
            from ..preview import JPEG_VIEWS
            _b = os.path.splitext(os.path.basename(png))[0]
            if _b in JPEG_VIEWS:
                _jpg = os.path.splitext(png)[0] + '.jpg'
                if os.path.isfile(_jpg):
                    # Only if it is actually smaller -- a pathological
                    # JPEG bigger than its PNG would be a silent
                    # pessimisation.
                    if os.path.getsize(_jpg) < os.path.getsize(png):
                        serve_path, serve_type, fmt = (
                            _jpg, 'image/jpeg', 'jpeg')
        except Exception as _jexc:
            sys.stderr.write(f'[preview] JPEG selection skipped: '
                             f'{_jexc}\n')

        try:
            _sz = os.path.getsize(serve_path)
            _png_sz = os.path.getsize(png)
            sys.stderr.write(
                f'[perf] /preview/{view} {fire_numbe}: '
                f'{(time.time() - _t_prev) * 1000:.0f} ms server-side, '
                f'{_sz / 1e6:.2f} MB as {fmt}'
                + (f' (PNG would be {_png_sz / 1e6:.2f} MB, '
                   f'{_png_sz / max(1, _sz):.1f}x)' if fmt == 'jpeg'
                   else '')
                + f', src={_src or "current"}, '
                f'file={os.path.basename(serve_path)}\n')
            sys.stderr.flush()
        except Exception as exc:
            sys.stderr.write(f'[perf] preview log failed: {exc}\n')
        # Cache aggressively. Every preview URL carries ?t=<stamp>,
        # and the stamp changes whenever the server regenerates these
        # images, so the URL is content-keyed: the browser can reuse a
        # cached copy forever and will still pick up new renders,
        # because those arrive under a new URL.
        #
        # Without this a 4+ MB PNG was re-fetched on every fire open
        # and every pane change -- at the ~600 kB/s this link sustains,
        # that is ~7 s of pure re-transfer for bytes already held.
        # Explicit check before serving. Without it a missing layer
        # produced an ambiguous failure, and the pane kept whatever it
        # was already showing under the NEW label -- a pane lying about
        # its contents, which is worse than a visible gap.
        if not os.path.isfile(serve_path):
            sys.stderr.write(
                f'[preview] {fire_numbe}: {view} requested but '
                f'{os.path.basename(serve_path)} does not exist\n')
            self._send_json(
                {'error': f'The "{view}" layer has not been generated '
                          f'for this fire.'}, 404)
            return

        _hdrs = self._geo_headers(fire, png, view)
        # Report the chosen format so the browser console can show it;
        # a silent fallback to PNG would look like the optimisation
        # simply not working.
        _hdrs['X-Preview-Format'] = fmt
        # Which source's pixels these actually are. If it disagrees
        # with what was asked for, the client says so loudly instead of
        # the panes silently showing the same picture twice.
        _hdrs['X-Preview-Source'] = (
            _src if _stash_dir else _cur_src)
        _hdrs['X-Preview-Requested-Source'] = _src or _cur_src
        # Which PRODUCT these pixels belong to, at full granularity
        # (source and night). The source alone cannot distinguish two
        # MRAP composites, so a pane could show last night's imagery
        # under tonight's label and nothing would notice. The client
        # compares this to what it asked for and refuses to accept a
        # mismatch.
        # Report the product the SERVED pixels belong to.
        #
        # From the stash's name when one was used, otherwise from the
        # live directory's own marker -- never from the stack alone,
        # which can describe a product the pictures are not yet.
        if _stash_dir:
            _served_key = os.path.basename(_stash_dir).replace(
                'previews_', '', 1)
        else:
            _served_key = _live_key or _cur_key
        _hdrs['X-Product'] = _served_key or ''
        # Where did these bytes come from? Answered on every request,
        # because "why is this slow / stale / wrong" is otherwise a
        # guess. Cheap: one header and one line.
        _hdrs['X-Preview-Origin'] = (
            'stash' if _stash_dir else 'live')
        _origin = ('stash:' + os.path.basename(_stash_dir)
                   if _stash_dir else 'live previews/')
        sys.stderr.write(
            '[persist] preview %s %s req=%s served=%s from=%s\n'
            % (fire_numbe, view, _req_key or '-', _served_key or '-',
               _origin))
        _hdrs['X-Product-Requested'] = _req_key or ''
        try:
            _hdrs['X-Preview-Png-Bytes'] = str(os.path.getsize(png))
        except OSError:
            pass
        _hdrs['Access-Control-Expose-Headers'] = (
            _hdrs.get('Access-Control-Expose-Headers', '')
            + ',X-Preview-Format,X-Preview-Png-Bytes'
            + ',X-Preview-Source,X-Preview-Requested-Source'
            + ',X-Product,X-Product-Requested').strip(',')
        # LAST GUARD: never answer a product request with a different
        # product's picture.
        #
        # `png` starts as the LIVE previews path -- the product the
        # fire is currently loaded on. Every branch below is supposed
        # to repoint it, but if the requested product's stash exists
        # yet is not current, and the on-demand render then fails, the
        # default survives and the live image is sent. The response
        # looks perfectly normal, so the pane shows the other product's
        # imagery under the right label. That is what made the RIGHT
        # pane display MRAP while its selector said L2: the right pane
        # is the one that routinely asks for a product the fire is not
        # loaded on.
        #
        # A 409 is the honest answer -- the client already retries it
        # and says the layer is still being generated.
        # Hint views are included now.
        #
        # They were excluded because they resolve by their own rules,
        # and that exclusion is exactly why a hint could still be
        # served from another product's directory. A hint image has
        # that product's imagery composited into it, so the same test
        # applies: it must come from the requested product's stash, or
        # from the live directory only when the live directory holds
        # the requested product.
        if _req_prod and view in ('post', 'pre', 'diff1', 'hint'):
            _served_from = os.path.basename(os.path.dirname(serve_path))
            _ok = (_served_from == f'previews_{_req_key}')
            if not _ok and _served_from == 'previews':
                # The live directory is acceptable only when it really
                # holds the requested product.
                _ok = (_live_key == _req_key) or (
                    not _live_key and _req_key == _cur_key)
            if not _ok:
                sys.stderr.write(
                    '[preview] %s: REFUSING to serve %s for a request '
                    'for %s (would have shown the wrong product)\n'
                    % (fire_numbe, _served_from or serve_path,
                       _req_key))
                self._send_json(
                    {'error': 'not ready', 'product': _req_key,
                     'detail': 'this product is still being rendered'},
                    409)
                return

        self._send_file(serve_path, serve_type, cache_seconds=86400,
                        extra_headers=_hdrs, revalidate=True)

    def handle_api_comparison(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        path = None
        if fire.last_comparison and os.path.isfile(fire.last_comparison):
            path = fire.last_comparison
        else:
            for d in (fire.cache_dir,
                      os.path.join(state.output_root, fire_numbe)):
                if not d:
                    continue
                candidate = os.path.join(
                    d, f'{fire_numbe}_comparison.png')
                if os.path.isfile(candidate):
                    path = candidate
                    break
        if not path:
            self._send_json({'error': 'No comparison available'}, 404)
            return
        self._send_file(path, 'image/png')

    def handle_api_brush_comparison(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        path = None
        for d in (fire.cache_dir,
                  os.path.join(state.output_root, fire_numbe)):
            if not d:
                continue
            candidate = os.path.join(
                d, f'{fire_numbe}_brush_comparison.png')
            if os.path.isfile(candidate):
                path = candidate
                break
        if not path:
            self._send_json(
                {'error': 'No brush comparison available'}, 404)
            return
        self._send_file(path, 'image/png')

    def handle_api_status(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        f = state.fires[fire_numbe]
        with state.lock:
            payload = {'status': f.status.value, 'error': f.error_msg}
        self._send_json(payload)

    def _apply_band_flag_changes(self, fire, changes) -> None:
        """Fold checkbox changes into the current band selection."""
        from osgeo import gdal
        from ..band_select import (apply_flag_change, select_bands)

        if not fire.crop_bin or not os.path.isfile(fire.crop_bin):
            return
        ds = gdal.Open(fire.crop_bin, gdal.GA_ReadOnly)
        if ds is None:
            return
        names = [ds.GetRasterBand(i + 1).GetDescription() or ''
                 for i in range(ds.RasterCount)]
        ds = None

        cur = list(getattr(fire, 'band_override', None) or [])
        if not cur:
            # No explicit selection yet: start from what the flags
            # produced BEFORE this change, so the change is a delta on
            # what the user was actually looking at.
            prev = {k: bool(getattr(fire, k, None))
                    for k, _ in changes}
            for k, v in changes:
                setattr(fire, k, not v)          # undo, momentarily
            base = select_bands(
                names,
                bool(getattr(fire, 'exclude_b8', True)),
                bool(getattr(fire, 'exclude_pre_fire', True)),
                bool(getattr(fire, 'exclude_diff', True)),
                bool(getattr(fire, 'diff_only', False)))
            for k in prev:
                setattr(fire, k, prev[k])        # restore
            cur = list(base['keep'])

        for key, turned_on in changes:
            cur = apply_flag_change(
                names, cur, key, turned_on,
                log=lambda m: fire.console_log.append(m))

        with state.lock:
            fire.band_override = sorted(set(int(i) for i in cur))

    def handle_api_bands(self, fire_numbe):
        """List the AOI stack's bands and which are currently selected.

        GET returns every band with its current state, so the picker
        opens showing exactly what the classifier would receive right
        now -- whether that comes from the checkboxes or from an
        earlier custom selection.

        POST sets a custom selection (or clears it when 'indices' is
        absent), which then overrides the checkboxes until one of them
        is toggled.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]

        if self.command == 'POST':
            try:
                body = self._read_body() or {}
            except Exception:
                body = {}
            if 'indices' in body:
                try:
                    idx = sorted({int(i) for i in (body['indices'] or [])})
                except (TypeError, ValueError):
                    self._send_json({'error': 'bad indices'}, 400)
                    return
                with state.lock:
                    fire.band_override = idx
                sys.stderr.write(
                    f'[bands] {fire_numbe}: custom selection of '
                    f'{len(idx)} band(s)\n')
            else:
                with state.lock:
                    fire.band_override = []
                sys.stderr.write(
                    f'[bands] {fire_numbe}: custom selection cleared\n')
            try:
                from ..persistence import _save_fire_state
                _save_fire_state()
            except Exception:
                pass
            self._send_json({'ok': True,
                             'override': list(fire.band_override)})
            return

        try:
            from osgeo import gdal
            from ..band_select import select_bands
            if not fire.crop_bin or not os.path.isfile(fire.crop_bin):
                self._send_json(
                    {'error': 'The AOI stack is not built yet.'}, 409)
                return
            ds = gdal.Open(fire.crop_bin, gdal.GA_ReadOnly)
            if ds is None:
                self._send_json(
                    {'error': 'cannot open the AOI stack'}, 500)
                return
            names = [ds.GetRasterBand(i + 1).GetDescription() or
                     f'band {i + 1}' for i in range(ds.RasterCount)]
            ds = None
            override = list(getattr(fire, 'band_override', None) or [])
            sel = select_bands(
                names,
                bool(getattr(fire, 'exclude_b8', True)),
                bool(getattr(fire, 'exclude_pre_fire', True)),
                bool(getattr(fire, 'exclude_diff', True)),
                bool(getattr(fire, 'diff_only', False)),
                override=override)
            keep = set(sel['keep'])
            self._send_json({
                'bands': [{'index': i, 'name': nm,
                           'selected': i in keep}
                          for i, nm in enumerate(names)],
                'custom': bool(override),
                'summary': sel.get('summary', ''),
            })
        except Exception as exc:
            sys.stderr.write(
                f'[bands] {fire_numbe}: {type(exc).__name__}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_erase(self, fire_numbe):
        """Apply manual eraser strokes to the classification."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            body = self._read_body() or {}
        except Exception:
            body = {}
        boxes = body.get('boxes') or []
        try:
            size = int(body.get('size', 11) or 11)
        except (TypeError, ValueError):
            size = 11
        if not isinstance(boxes, list) or not boxes:
            self._send_json({'error': 'No stroke points supplied'}, 400)
            return
        # Bound the payload: a long drag can generate thousands of
        # points, and every one is a slice assignment.
        boxes = boxes[:20000]

        try:
            from ..erase import (active_classified, apply_erase,
                                 refresh_after_edit)
            # The client says which run it is displaying, so the edit
            # lands on the raster the operator can actually see.
            _rid = body.get('run_id')
            clf = active_classified(
                fire, _rid if isinstance(_rid, int) else None)
            if not clf:
                self._send_json(
                    {'error': 'No ML classification to edit. Run a '
                              'mapping first.'}, 409)
                return
            res = apply_erase(
                fire, clf, boxes, size,
                log=lambda m: fire.console_log.append(m),
                outside_bcws_only=bool(
                    body.get('outside_bcws_only', False)))
            if not res.get('ok'):
                self._send_json(
                    {'error': res.get('error', 'erase failed')}, 500)
                return
            res.update(refresh_after_edit(
                fire, clf, log=lambda m: fire.console_log.append(m)))
            self._send_json(res)
        except Exception as exc:
            sys.stderr.write(
                f'[erase] {fire_numbe}: {type(exc).__name__}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_bcws_mask(self, fire_numbe):
        """Binary BCWS perimeter as a PNG, for the eraser's preview.

        Optional ?w=&h= renders it at the preview's dimensions so the
        client can index it directly against the displayed image.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        q = parse_qs(urlparse(self.path).query)

        def _int(name):
            try:
                return int((q.get(name, ['0']) or ['0'])[0])
            except (TypeError, ValueError):
                return 0

        w, h = _int('w'), _int('h')
        try:
            from ..erase import perimeter_mask_png
            out = os.path.join(fire.cache_dir, 'previews',
                               f'_bcws_mask_{w}x{h}.png')
            perimeter_mask_png(fire, out, w or None, h or None)
            self._send_file(out, 'image/png', cache_seconds=0)
        except Exception as exc:
            self._send_json({'error': str(exc)}, 409)

    def handle_api_erase_revert(self, fire_numbe):
        """Undo every eraser stroke since the mask was last produced."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            from ..erase import (active_classified, revert,
                                 refresh_after_edit)
            clf = active_classified(fire)
            if not clf:
                self._send_json(
                    {'error': 'No ML classification to revert.'}, 409)
                return
            res = revert(fire, clf,
                         log=lambda m: fire.console_log.append(m))
            if not res.get('ok'):
                self._send_json(
                    {'error': res.get('error', 'revert failed')}, 409)
                return
            res.update(refresh_after_edit(
                fire, clf, log=lambda m: fire.console_log.append(m)))
            self._send_json(res)
        except Exception as exc:
            sys.stderr.write(
                f'[erase] {fire_numbe}: revert: '
                f'{type(exc).__name__}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_fire_rename(self, fire_numbe):
        """Rename a fire, moving its directories with it."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        try:
            body = self._read_body() or {}
        except Exception:
            body = {}
        new_name = (body.get('name') or '').strip()
        try:
            from ..prepare import rename_fire
            res = rename_fire(fire_numbe, new_name)
        except Exception as exc:
            sys.stderr.write(
                f'[rename] {fire_numbe}: {type(exc).__name__}: {exc}\n')
            self._send_json({'error': str(exc)}, 500)
            return
        if not res.get('ok'):
            # 409: the usual failure is a name already in use, which is
            # a conflict rather than a malformed request.
            self._send_json({'error': res.get('error', 'Rename failed')},
                            409)
            return
        self._send_json(res)

    def handle_api_exclude_b8(self, fire_numbe):
        """Set whether B8/B8A are withheld from ML and from export."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        try:
            body = self._read_body() or {}
        except Exception:
            body = {}
        # One endpoint for all three exclusions: they are the same
        # kind of setting and always applied together, so a single
        # round trip keeps them consistent.
        with state.lock:
            changed = []
            # Non-boolean settings that share this endpoint. Each is
            # merged or replaced independently, so a client posting one
            # of them never disturbs the others.
            if isinstance(body.get('scaling'), dict):
                fire.scaling = dict(body['scaling'])
            if isinstance(body.get('kgc_params'), dict):
                fire.kgc_params = dict(body['kgc_params'])
            if isinstance(body.get('ui_state'), dict):
                # Merged, not replaced: the client posts only what
                # changed, and a replace would drop settings saved a
                # moment earlier by another control.
                _ui = dict(getattr(fire, 'ui_state', None) or {})
                _ui.update(body['ui_state'])
                fire.ui_state = _ui
            if 'restrict_hint_bcws' in body:
                fire.restrict_hint_bcws = bool(body['restrict_hint_bcws'])
            for key in ('exclude_b8', 'exclude_pre_fire',
                        'exclude_diff', 'diff_only', 'clip_to_bcws'):
                if key in body:
                    if bool(getattr(fire, key, None)) != bool(body[key]):
                        changed.append((key, bool(body[key])))
                    setattr(fire, key, bool(body[key]))

        # Apply each rule change INCREMENTALLY to the selection in
        # force, rather than recomputing it from all the flags.
        #
        # Recomputing would discard a hand-picked selection every time
        # any box was clicked -- and would also "fix" combinations the
        # user deliberately created. Adding or removing only the bands
        # the clicked box governs leaves every other choice alone,
        # which is the behaviour asked for.
        band_flags = [c for c in changed
                      if c[0] != 'clip_to_bcws']
        if band_flags:
            try:
                self._apply_band_flag_changes(fire, band_flags)
            except Exception as exc:
                sys.stderr.write(
                    f'[bands] {fire_numbe}: incremental update failed '
                    f'({exc}); the checkbox rules still apply\n')
        val = bool(getattr(fire, 'exclude_b8', True))
        try:
            from ..persistence import _save_fire_state
            _save_fire_state()
        except Exception:
            pass
        flags = {k: bool(getattr(fire, k, dflt))
                 for k, dflt in (('exclude_b8', True),
                                 ('exclude_pre_fire', True),
                                 ('exclude_diff', True),
                                 ('diff_only', False),
                                 ('clip_to_bcws', False),
                                 ('restrict_hint_bcws', False))}
        flags['scaling'] = dict(getattr(fire, 'scaling', None) or {})
        flags['band_override'] = list(
            getattr(fire, 'band_override', None) or [])
        sys.stderr.write(f'[bands] {fire_numbe}: {flags}\n')
        self._send_json({'ok': True, **flags})

    # Frames arrive as raw PNG bytes and are megabytes each, so this
    # endpoint reads the body itself rather than through _read_body(),
    # whose 1 MB JSON limit exists to protect the small API surface.
    _GIF_MAX_BODY = 80 * 1024 * 1024

    def handle_api_interlaced_gif(self, fire_numbe):
        """Blink GIF built from the frames the panes are DISPLAYING.

        The client posts the two rendered images rather than naming
        views for the server to look up. That is the only way to get
        what was actually asked for:

          * The overlays -- tile grid, BCWS perimeter, labels -- are
            composited in the browser, so a server-side preview PNG
            does not contain them.
          * A pane can show a view that has no per-source preview file
            (the ML classification exists only for the source that
            produced it), which is what made the lookup fail with
            "no preview available" for panes that were plainly on
            screen.

        Frames are sent at natural resolution, so the GIF is the whole
        image rather than the zoomed and cropped viewport.

        Body: multipart-free, two PNGs separated by a boundary we
        control -- see the length-prefixed framing below.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return

        try:
            length = int(self.headers.get('Content-Length', 0) or 0)
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            self._send_json({'error': 'No frames were posted'}, 400)
            return
        if length > self._GIF_MAX_BODY:
            self._send_json(
                {'error': f'Frames are {length / 1e6:.0f} MB, over the '
                          f'{self._GIF_MAX_BODY / 1e6:.0f} MB limit.'},
                413)
            return

        raw = self.rfile.read(length)

        # Framing: 4-byte big-endian length, then that many bytes, per
        # frame. Simple, exact, and free of multipart parsing.
        frames = []
        off = 0
        try:
            while off + 4 <= len(raw) and len(frames) < 8:
                n = int.from_bytes(raw[off:off + 4], 'big')
                off += 4
                if n <= 0 or off + n > len(raw):
                    break
                frames.append(raw[off:off + n])
                off += n
        except Exception:
            frames = []
        if len(frames) < 2:
            self._send_json(
                {'error': f'Expected 2 frames, decoded {len(frames)}.'},
                400)
            return

        q = parse_qs(urlparse(self.path).query)

        def _arg(name, default=''):
            return (q.get(name, [default]) or [default])[0]

        try:
            ms = max(120, min(5000, int(_arg('ms', '700'))))
        except (TypeError, ValueError):
            ms = 700
        left_cap = _arg('left_label', 'left')
        right_cap = _arg('right_label', 'right')

        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self._send_json(
                {'error': 'Pillow is not installed on the server, so '
                          'GIFs cannot be written.'}, 500)
            return

        import io
        tmp_dir = None
        try:
            f1 = Image.open(io.BytesIO(frames[0])).convert('RGB')
            f2 = Image.open(io.BytesIO(frames[1])).convert('RGB')

            # Frames must match exactly or the animation jitters. Both
            # panes show the same AOI, so any difference is preview
            # downsampling; match the larger to the smaller.
            w = min(f1.width, f2.width)
            h = min(f1.height, f2.height)
            if (f1.width, f1.height) != (w, h):
                f1 = f1.resize((w, h), Image.LANCZOS)
            if (f2.width, f2.height) != (w, h):
                f2 = f2.resize((w, h), Image.LANCZOS)

            def _label(im, text):
                d = ImageDraw.Draw(im)
                d.rectangle([0, im.height - 22, im.width, im.height],
                            fill=(10, 12, 16))
                d.text((8, im.height - 16), text, fill=(200, 215, 235))
                return im

            f1 = _label(f1, f'{fire_numbe}  -  {left_cap}')
            f2 = _label(f2, f'{fire_numbe}  -  {right_cap}')

            tmp_dir = tempfile.mkdtemp(prefix=f'{fire_numbe}_gif_')
            safe = re.sub(r'[^A-Za-z0-9_.-]+', '_',
                          f'{left_cap}__{right_cap}')[:80]
            out = os.path.join(tmp_dir, f'{fire_numbe}_{safe}_blink.gif')
            f1.save(out, save_all=True, append_images=[f2],
                    duration=ms, loop=0, optimize=True)

            size = os.path.getsize(out)
            self.send_response(200)
            # octet-stream so nothing renders it inline; this response
            # only ever exists to be saved.
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(size))
            self.send_header(
                'Content-Disposition',
                f'attachment; filename="{os.path.basename(out)}"')
            self.send_header('Access-Control-Expose-Headers',
                             'Content-Disposition')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with open(out, 'rb') as fh:
                shutil.copyfileobj(fh, self.wfile)
            sys.stderr.write(
                f'[gif] {fire_numbe}: {w}x{h}, {ms} ms/frame, '
                f'{size / 1e6:.2f} MB  [{left_cap} | {right_cap}]\n')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            sys.stderr.write(
                f'[gif] {fire_numbe}: failed: '
                f'{type(exc).__name__}: {exc}\n')
            try:
                self._send_json({'error': str(exc)}, 500)
            except Exception:
                pass
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def handle_api_download_imagery(self, fire_numbe):
        """Export the pre/post reflectance bands as an ENVI stack.

        Eight bands -- B12, B11, B9, B8 for pre and for post -- taken
        from whichever AOI stack corresponds to the requested source,
        written as ENVI BSQ float32 with band names and the map info /
        CRS the source carries. Zipped with its .hdr, since the pair is
        useless apart.

        The anomaly bands are deliberately excluded: they are derived,
        and anyone wanting them can compute them from what is here.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]

        q = parse_qs(urlparse(self.path).query)
        want_src = (q.get('src', [''])[0] or '').strip().lower()
        if want_src not in ('l2', 'mrap'):
            want_src = getattr(fire, 'post_source', 'l2') or 'l2'

        try:
            from ..aoi_stack import ensure_aoi_stack
            from ..prepare import l2_mirror_allowed
            from osgeo import gdal
            import numpy as np

            # Stacks are per-source; ask for the one the caller wants
            # rather than assuming the fire's current selection, which
            # is what the right-hand pane may be overriding.
            _exp_date = (getattr(fire, 'l2_start_date', '')
                         if want_src == 'l2' else '')
            info = ensure_aoi_stack(
                fire.fire_numbe, fire.bbox_native,
                post_source=want_src,
                l2_start_date=_exp_date,
                l2_allow_mirror=(want_src == 'l2' and l2_mirror_allowed(
                    fire, _exp_date)),
                # Without this the stack lands under a second identity
                # hash and is orphaned from the fire -- see kgc.py.
                instance_key=(getattr(state, 'shared_root', '') or ''))
            stack_path = info['path'] if isinstance(info, dict) else info

            # Every L2 composite already built for this AOI joins the
            # bundle, not only the one selected.
            #
            # Each start date is a distinct product on the ramdisk, and
            # the reason for building an earlier one is usually that a
            # recent acquisition was poor -- so the comparison between
            # dates is exactly what the export is wanted for. Only
            # products that ALREADY exist are added: the export must not
            # trigger builds that take minutes.
            extra_stacks = []
            if want_src == 'l2':
                try:
                    import glob as _g
                    from ..aoi_stack import (aoi_stack_path, RAM_DIR,
                                             aoi_identity_hash,
                                             sanitize_identifier)
                    inst = getattr(state, 'shared_root', '') or ''
                    safe = sanitize_identifier(fire.fire_numbe)
                    h = aoi_identity_hash(fire.fire_numbe, inst)
                    pat = os.path.join(
                        RAM_DIR, f'*_stack_{safe}_{h}_l2*.bin')
                    for cand in sorted(_g.glob(pat)):
                        if os.path.abspath(cand) == os.path.abspath(
                                stack_path):
                            continue
                        if os.path.isfile(cand):
                            extra_stacks.append(cand)
                    if extra_stacks:
                        sys.stderr.write(
                            f'[download] bundling {len(extra_stacks)} '
                            f'additional L2 composite(s)\n')
                except Exception as exc:
                    sys.stderr.write(
                        f'[download] could not list other L2 '
                        f'composites: {exc}\n')
        except Exception as exc:
            self._send_json(
                {'error': f'Could not obtain the {want_src.upper()} '
                          f'AOI stack: {type(exc).__name__}: {exc}'}, 500)
            return

        # Bound before the try, so the finally block cannot raise
        # NameError when an early failure happens before mkdtemp.
        tmp_dir = None
        try:
            ds = gdal.Open(stack_path, gdal.GA_ReadOnly)
            if ds is None:
                self._send_json(
                    {'error': f'Could not open {stack_path}'}, 500)
                return
            names = []
            for i in range(1, ds.RasterCount + 1):
                names.append(ds.GetRasterBand(i).GetDescription() or '')

            # Export EXACTLY the bands the classifier receives, by
            # calling the SAME selector. Sharing the implementation is
            # the only reliable way to keep the archive and the model
            # input identical; two parallel band lists drifted before.
            from ..band_select import select_bands
            excl = (bool(getattr(fire, 'exclude_b8', True)),
                    bool(getattr(fire, 'exclude_pre_fire', True)),
                    bool(getattr(fire, 'exclude_diff', True)),
                    bool(getattr(fire, 'diff_only', False)))
            sel = select_bands(
                names, *excl,
                override=list(getattr(fire, 'band_override', None)
                              or []))
            picks = [(i_b, names[i_b]) for i_b in sel['keep']]
            if not picks:
                self._send_json(
                    {'error': f'No bands to export from '
                              f'{os.path.basename(stack_path)}. Bands '
                              f'present: {"; ".join(names)}'}, 500)
                ds = None
                return
            sys.stderr.write(
                f'[imagery] {fire_numbe}: {sel["summary"]}\n')

            w, h = ds.RasterXSize, ds.RasterYSize
            drv = gdal.GetDriverByName('ENVI')
            tmp_dir = tempfile.mkdtemp(prefix=f'{fire_numbe}_img_')
            base = f'{fire_numbe}_{want_src}_prepost'
            out_bin = os.path.join(tmp_dir, base + '.bin')
            # INTERLEAVE=BSQ and Float32 as specified.
            # No SUFFIX=ADD: that writes <name>.bin.hdr, whereas ENVI
            # convention (and every tool that reads these) expects
            # <name>.hdr beside <name>.bin.
            out_ds = drv.Create(out_bin, w, h, len(picks),
                                gdal.GDT_Float32,
                                options=['INTERLEAVE=BSQ'])
            out_ds.SetGeoTransform(ds.GetGeoTransform())
            out_ds.SetProjection(ds.GetProjection())
            for out_i, (src_i, nm) in enumerate(picks, start=1):
                arr = ds.GetRasterBand(src_i + 1).ReadAsArray()
                ob = out_ds.GetRasterBand(out_i)
                ob.WriteArray(arr.astype('float32'))
                ob.SetDescription(nm)
                ob = None
            out_ds = None
            ds = None

            # Same scaling the classifier receives, applied after band
            # selection, so the archive and the model input are the
            # same product. Written in place so the filenames and the
            # header handling below are unchanged.
            try:
                from ..scaling import scale_raster, scaling_tag
                _sp = dict(getattr(fire, 'scaling', None) or {})
                if _sp and str(_sp.get('method') or '') not in (
                        '', 'none'):
                    _tmp = os.path.join(tmp_dir, base + '_scaled.bin')
                    if scale_raster(out_bin, _tmp, _sp) == _tmp:
                        for _e in ('.bin', '.hdr'):
                            _a = os.path.splitext(_tmp)[0] + _e
                            _b = os.path.splitext(out_bin)[0] + _e
                            if os.path.isfile(_a):
                                os.replace(_a, _b)
                        sys.stderr.write(
                            f'[imagery] {fire_numbe}: applied '
                            f'{scaling_tag(_sp)} scaling\n')
            except Exception as _sexc:
                sys.stderr.write(
                    f'[imagery] {fire_numbe}: scaling skipped '
                    f'({_sexc})\n')

            # GDAL writes <base>.hdr with SUFFIX=ADD; make sure band
            # names really landed, since some GDAL builds drop them.
            hdr = os.path.splitext(out_bin)[0] + '.hdr'
            if not os.path.isfile(hdr) and os.path.isfile(out_bin
                                                          + '.hdr'):
                # Some GDAL builds still append; normalise the name so
                # the archive is consistent whatever the build does.
                os.replace(out_bin + '.hdr', hdr)
            try:
                with open(hdr, encoding='utf-8') as f:
                    hdr_txt = f.read()
                if 'band names' not in hdr_txt.lower():
                    with open(hdr, 'a', encoding='utf-8') as f:
                        f.write('band names = {\n'
                                + ',\n'.join(nm for _, nm in picks)
                                + '}\n')
            except OSError:
                pass

            # Hint masks as ENVI rasters, one pair per mode.
            #
            # The hints are what the classifier is scored against, so
            # an export without them cannot be independently checked or
            # reproduced. Written in the stack's grid and CRS so they
            # overlay the imagery directly.
            try:
                from ..prepare import (build_derived_hint_for_fire,
                                       ALL_HINT_MODES)
                for mode in ALL_HINT_MODES:
                    mask_path = None
                    if mode == 'viirs':
                        mp = getattr(fire, 'viirs_bin', '') or ''
                        if mp and os.path.isfile(mp):
                            mask_path = mp
                    else:
                        mp, merr = build_derived_hint_for_fire(fire, mode)
                        if mp and os.path.isfile(mp):
                            mask_path = mp
                        elif merr:
                            sys.stderr.write(
                                f'[imagery] {fire_numbe}: hint {mode} '
                                f'unavailable: {merr}\n')
                    if not mask_path:
                        continue
                    mds = gdal.Open(mask_path, gdal.GA_ReadOnly)
                    if mds is None:
                        continue
                    hp = os.path.join(tmp_dir,
                                      f'{fire_numbe}_hint_{mode}.bin')
                    hout = drv.Create(hp, mds.RasterXSize,
                                      mds.RasterYSize, 1,
                                      gdal.GDT_Float32,
                                      options=['INTERLEAVE=BSQ'])
                    hout.SetGeoTransform(mds.GetGeoTransform())
                    hout.SetProjection(mds.GetProjection())
                    hb = hout.GetRasterBand(1)
                    hb.WriteArray(
                        mds.GetRasterBand(1).ReadAsArray().astype(
                            'float32'))
                    hb.SetDescription(f'hint {mode}')
                    hb = None
                    hout = None
                    mds = None
                    hhdr = os.path.splitext(hp)[0] + '.hdr'
                    if (not os.path.isfile(hhdr)
                            and os.path.isfile(hp + '.hdr')):
                        os.replace(hp + '.hdr', hhdr)
                    try:
                        with open(hhdr, encoding='utf-8') as f:
                            t = f.read()
                        if 'band names' not in t.lower():
                            with open(hhdr, 'a', encoding='utf-8') as f:
                                f.write('band names = {\n'
                                        f'hint {mode}' + '}\n')
                    except OSError:
                        pass
            except Exception as hexc:
                sys.stderr.write(
                    f'[imagery] {fire_numbe}: hint export skipped: '
                    f'{type(hexc).__name__}: {hexc}\n')

            import zipfile
            zip_path = os.path.join(tmp_dir, base + '.zip')
            with zipfile.ZipFile(zip_path, 'w',
                                 zipfile.ZIP_DEFLATED) as zf:
                for f_ in sorted(os.listdir(tmp_dir)):
                    # .aux.xml is GDAL bookkeeping (statistics etc.),
                    # not part of the ENVI product, and only confuses
                    # whoever opens the archive.
                    if f_.endswith('.zip') or f_.endswith('.aux.xml'):
                        continue
                    zf.write(os.path.join(tmp_dir, f_), f_)

                # The other L2 composites, each under its own folder so
                # the dates are obvious and the ENVI pairs stay
                # together. Raw stacks: they are the products as built,
                # which is what a comparison between dates needs.
                for extra in extra_stacks:
                    try:
                        stem = os.path.splitext(
                            os.path.basename(extra))[0]
                        m = re.search(r'_l2_d(\d{8})$', stem)
                        label = (f'l2_{m.group(1)}' if m
                                 else 'l2_most_recent')
                        for side in (extra,
                                     os.path.splitext(extra)[0] + '.hdr'):
                            if os.path.isfile(side):
                                zf.write(
                                    side,
                                    f'{label}/{os.path.basename(side)}')
                    except Exception as exc:
                        sys.stderr.write(
                            f'[download] skipped {extra}: {exc}\n')

            size = os.path.getsize(zip_path)
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Length', str(size))
            self.send_header(
                'Content-Disposition',
                f'attachment; filename="{base}.zip"')
            self.end_headers()
            with open(zip_path, 'rb') as f:
                shutil.copyfileobj(f, self.wfile)
            sys.stderr.write(
                f'[imagery] {fire_numbe}: exported {len(picks)} band(s) '
                f'from the {want_src.upper()} stack '
                f'({size / 1e6:.1f} MB zipped)\n')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            sys.stderr.write(
                f'[imagery] {fire_numbe}: export failed: '
                f'{type(exc).__name__}: {exc}\n')
            try:
                self._send_json({'error': str(exc)}, 500)
            except Exception:
                pass
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def _stash_view_current(self, fire, stash_dir, view):
        """Is this stashed preview on the CURRENT AOI grid?

        Stashes survive everything -- sessions, restarts, and every
        rebuild of the AOI, because a source switch RESTORES a stash
        rather than re-rendering. One made before the grids were
        unified keeps resurfacing for ever: its imagery covers a
        different extent, so the pane shows a shorter, shifted image
        beside the current one while the vector overlays (placed from
        real geotransforms) stay correct. Exactly the reported symptom.

        A stale stash is deleted here, which forces the on-demand
        rebuild branch below -- so it is regenerated once on the
        current grid and the problem cannot recur.
        """
        import json as _json
        png = os.path.join(stash_dir, f'{view}.png')
        if not os.path.isfile(png):
            return False
        try:
            from osgeo import gdal
            cb = getattr(fire, 'crop_bin', '')
            ds = gdal.Open(cb, gdal.GA_ReadOnly) if cb else None
            if ds is None:
                return True          # no reference grid: cannot judge
            rw, rh = ds.RasterXSize, ds.RasterYSize
            gt = ds.GetGeoTransform()
            ds = None
            gj = os.path.join(stash_dir, 'geo.json')
            entry = None
            if os.path.isfile(gj):
                with open(gj, encoding='utf-8') as fh:
                    entry = (_json.load(fh) or {}).get(view)
            if not entry:
                # No recorded geo at all: predates the geo sidecars,
                # therefore certainly predates grid unification.
                self._drop_stale_stash(fire, stash_dir,
                                       f'{view}: no recorded geo')
                return False
            same = (int(entry.get('rw', -1)) == rw
                    and int(entry.get('rh', -1)) == rh
                    and all(abs(float(a) - float(b)) < 1e-6
                            for a, b in zip(entry.get('gt', []), gt)))
            if not same:
                self._drop_stale_stash(
                    fire, stash_dir,
                    f'{view}: stash grid '
                    f'{entry.get("rw")}x{entry.get("rh")} '
                    f'gt={entry.get("gt")} != current {rw}x{rh} '
                    f'gt={list(gt)}')
                return False
            return True
        except Exception as exc:
            sys.stderr.write(f'[preview] stash check failed '
                             f'({exc}); treating as current\n')
            return True

    def _live_previews_on_grid(self, fire, fire_numbe):
        """Were the live previews rendered on the loaded stack's grid?

        previews/ records its grid in geo.json. When that record exists
        and disagrees with the stack being shown, the pictures are from
        another grid -- a predecessor fire's, or a footprint this fire
        no longer has -- and are not served: the request falls through
        to the product's stash or its on-demand render instead. No
        record, or no stack to compare with, cannot be judged and is
        served as before.
        """
        try:
            from ..preview_fs import read_geo, geo_entry_matches
            entry = read_geo(os.path.join(fire.cache_dir,
                                          'previews')).get('post')
            cb = getattr(fire, 'crop_bin', '') or ''
            if not entry or not cb or not os.path.isfile(cb):
                return True
            from osgeo import gdal
            ds = gdal.Open(cb, gdal.GA_ReadOnly)
            if ds is None:
                return True
            rw, rh, gt = ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()
            ds = None
            if geo_entry_matches(entry, rw, rh, gt, tol_px=0.01):
                return True
            sys.stderr.write(
                f'[preview] {fire_numbe}: live previews are on '
                f'{entry.get("rw")}x{entry.get("rh")} but the loaded stack '
                f'is {rw}x{rh}; not serving them\n')
            return False
        except Exception:
            return True

    def _drop_stale_stash(self, fire, stash_dir, why):
        sys.stderr.write(
            f'[preview] {fire.fire_numbe}: STALE stash '
            f'{os.path.basename(stash_dir)} ({why}) -- deleting so it '
            f'is rebuilt on the current grid\n')
        try:
            # Under the fire's preview lock, so a warm render still
            # writing into this stash cannot lose its file mid-rename.
            from ..preview_fs import rmtree as _pf_rmtree
            _pf_rmtree(stash_dir)
        except Exception:
            pass
        try:
            fire.console_log.append(
                f'  Rebuilding outdated {os.path.basename(stash_dir)} '
                f'previews on the current AOI grid.')
        except Exception:
            pass

    def _chosen_product_key(self, fire, products=None) -> str:
        """The operator's product, validated against what exists.

        fire.user_product is written when they choose one, but a key
        can go out of date: the product may have been purged, or -- as
        happened when the two L2 forms were merged -- keyed differently
        by a later version. Handing back a key nothing offers made the
        selector resolve it by SOURCE, which lands on whichever product
        is newest. That is why a reload appeared to move the selection.
        """
        loaded = self._loaded_product_key(fire)
        want = getattr(fire, 'user_product', '') or ''
        if not want:
            return loaded
        if products is None:
            products = self._built_products(fire.fire_numbe, fire)
        keys = {p.get('key') for p in (products or [])}
        if want in keys:
            return want
        # Not built at the moment is not the same as gone.
        #
        # This replaced the operator's choice whenever the product was
        # missing from the list. After a cleared /ram only the product
        # being rebuilt exists at first, so the remembered key was
        # overwritten by whatever got built -- after a restart, often a
        # NEWER composite -- and the selection had moved for good. A
        # choice is now forgotten only when that product was deleted;
        # otherwise the loaded product is shown for now and the choice
        # is kept for when it exists again.
        try:
            from ..prepare import product_tombstone
            _deleted = bool(product_tombstone(fire, want))
        except Exception:
            _deleted = True
        if _deleted:
            sys.stderr.write(
                f'[products] {fire.fire_numbe}: remembered product '
                f'{want!r} was deleted; using {loaded!r}\n')
            # Keep the fire's record honest so the next read agrees.
            try:
                fire.user_product = loaded
            except Exception:
                pass
        elif getattr(fire, '_noted_unbuilt', '') != want:
            # Once per product, not on every poll of the product list.
            fire._noted_unbuilt = want
            sys.stderr.write(
                f'[products] {fire.fire_numbe}: remembered product '
                f'{want!r} is not built at the moment; showing '
                f'{loaded!r} and keeping {want!r} as the choice\n')
        return loaded

    def _loaded_product_key(self, fire) -> str:
        try:
            from ..prepare import product_key_for_path
            return product_key_for_path(
                getattr(fire, 'crop_bin', '') or '')
        except Exception:
            return ''

    @staticmethod
    def _stack_stamp(path: str) -> int:
        """Modification time of a stack, as a cache generation.

        A page-load timestamp made every preview URL unique, so the
        browser cache -- which the server already marks immutable for
        a day -- could never hit. Keying on the file instead means the
        same product returns the same URL tomorrow, and after a server
        restart, and is served from the browser.
        """
        try:
            return int(os.path.getmtime(path))
        except OSError:
            return 0

    @staticmethod
    def _hdr_exists(bin_path):
        """Either ENVI header convention counts."""
        try:
            from ..aoi_stack import existing_hdr
            return bool(existing_hdr(bin_path))
        except Exception:
            return os.path.isfile(
                os.path.splitext(bin_path or '')[0] + '.hdr')

    def _l2_acquisition_tiles(self, fire, stack_path):
        """{date: [tiles]} an L2 composite took pixels from, as recorded
        at build time ('acquisitions' in its _dates.json). {} for a source
        built before that was recorded."""
        name = os.path.basename(os.path.splitext(stack_path)[0]) + '_dates.json'
        dirs = [os.path.dirname(stack_path),
                os.path.dirname(getattr(fire, 'crop_bin', '') or '')]
        try:
            from ..durable import store_dir
            dirs.append(store_dir() or '')
        except Exception:
            pass
        for d in dirs:
            p = os.path.join(d, name) if d else ''
            if not p or not os.path.isfile(p):
                continue
            try:
                from ..cloud_cover import canon_tile
                with open(p, encoding='utf-8') as fh:
                    ents = (json.load(fh) or {}).get('acquisitions') or []
                out = {}
                for en in ents:
                    day, tile = str(en.get('date') or ''), str(en.get('tile') or '')
                    if re.fullmatch(r'\d{8}', day) and tile:
                        out.setdefault(day, set()).add(canon_tile(tile))
                return {k: sorted(v) for k, v in out.items()}
            except (OSError, ValueError, TypeError, AttributeError):
                return {}
        return {}

    def _l2_stored_cloud(self, fire, stack_path):
        """The cloud percentage an L2 composite's build stored in its
        _dates.json ('cloud': pixel-weighted over its scenes), or None."""
        name = os.path.basename(os.path.splitext(stack_path)[0]) + '_dates.json'
        dirs = [os.path.dirname(stack_path),
                os.path.dirname(getattr(fire, 'crop_bin', '') or '')]
        try:
            from ..durable import store_dir
            dirs.append(store_dir() or '')
        except Exception:
            pass
        for d in dirs:
            p = os.path.join(d, name) if d else ''
            if not p or not os.path.isfile(p):
                continue
            try:
                with open(p, encoding='utf-8') as fh:
                    c = (json.load(fh) or {}).get('cloud') or {}
                v = c.get('pct') if isinstance(c, dict) else None
                return float(v) if isinstance(v, (int, float)) else None
            except (OSError, ValueError, TypeError, AttributeError):
                return None
        return None

    def _l2_acquisitions(self, fire, stack_path):
        """[(day, pixels)] an L2 composite is made of, from its _dates.json.

        Next to the stack, else on the ramdisk or in the durable store
        (a source's sidecar can stay behind when its stack moves). []
        when it has no record.
        """
        name = os.path.basename(os.path.splitext(stack_path)[0]) + '_dates.json'
        dirs = [os.path.dirname(stack_path),
                os.path.dirname(getattr(fire, 'crop_bin', '') or '')]
        try:
            from ..durable import store_dir
            dirs.append(store_dir() or '')
        except Exception:
            pass
        for d in dirs:
            p = os.path.join(d, name) if d else ''
            if not p or not os.path.isfile(p):
                continue
            try:
                with open(p, encoding='utf-8') as fh:
                    ents = (json.load(fh) or {}).get('dates') or []
                out = []
                for en in ents:
                    day = str(en.get('date') or '')
                    n = int(en.get('pixels') or 0)
                    if re.fullmatch(r'\d{8}', day) and n > 0:
                        out.append((day, n))
                return out
            except (OSError, ValueError, TypeError, AttributeError):
                return []
        return []

    def _product_artifacts(self, fire_numbe, fire):
        """Every file on disk belonging to each product of this AOI.

        ``{product key: [paths]}`` over the ramdisk and the durable store.
        A file belongs to a product when its name, with any suffix
        removed, is that product's stack name
        ``<date>_stack_<name>_<hash>[_l2[_d<start>]]`` -- which catches
        the stack under EVERY leading date it was ever built with, its
        headers and sidecars, the L2 buffer of a build that never
        finished, temp and partial files, and the clustering scratch cut
        from it. The name is matched to the end of the stack part, so a
        product never claims a neighbour's files: MRAP
        ``20260923_stack_F_h`` does not own
        ``20260923_stack_F_h_l2_d20260908...``.
        """
        import glob as _g
        from ..prepare import product_key_for_path
        from ..aoi_stack import (RAM_DIR, aoi_identity_hash,
                                 sanitize_identifier)
        cb = getattr(fire, 'crop_bin', '') or ''
        ram = os.path.dirname(cb) or RAM_DIR
        m = re.match(r'^\d{8}_stack_(?P<safe>.+?)_(?P<h>[0-9a-fA-F]{6,})'
                     r'(_l2(_d\d{8})?)?\.bin$', os.path.basename(cb))
        if m:
            safe, h = m.group('safe'), m.group('h')
        else:
            safe = sanitize_identifier(fire_numbe)
            h = aoi_identity_hash(fire_numbe,
                                  getattr(state, 'shared_root', '') or '')
        stem_re = re.compile(
            r'^(?P<stem>\d{8}_stack_' + re.escape(safe) + '_' + re.escape(h)
            + r'(?:_l2(?:_d\d{8})?)?)(?P<rest>[._].*)$')
        try:
            from ..durable import store_dir
            store = store_dir() or ''
        except Exception:
            store = ''
        out = {}
        for d in (ram, store):
            if not d or not os.path.isdir(d):
                continue
            for f in _g.glob(os.path.join(d, f'*_stack_{safe}_{h}*')):
                mm = stem_re.match(os.path.basename(f))
                if not mm or not os.path.isfile(f):
                    continue
                k = product_key_for_path(mm.group('stem') + '.bin')
                if k:
                    out.setdefault(k, []).append(f)
        return out

    def _built_products(self, fire_numbe, fire, keep_paths=False):
        """Every product of this fire, minus any being deleted.

        A deletion finishes in the background; until it has, the product
        is already gone as far as every listing is concerned -- the
        Sources panel, the selectors, the products endpoint -- so nothing
        can display it or offer it while its files are being removed.
        """
        out = self._built_products_all(fire_numbe, fire, keep_paths=True)
        with _SOURCES_DELETING_LOCK:
            gone = set(_SOURCES_DELETING.get(fire_numbe) or ())
        # A deleted product stays gone from every listing -- including
        # the "not built yet" placeholder that reuses the same key, which
        # otherwise put the row straight back -- unless it has genuinely
        # been rebuilt since (its file is newer than the deletion).
        try:
            from ..prepare import product_state_deleted_since as _dead
        except Exception:
            _dead = None
        keep = []
        for p in out:
            k = p.get('key') or ''
            if k in gone:
                continue
            if _dead is not None and k and _dead(fire, k,
                                                 p.get('_path') or ''):
                continue
            keep.append(p)
        if not keep_paths:
            for p in keep:
                p.pop('_path', None)
        return keep

    def _built_products_all(self, fire_numbe, fire, keep_paths=False):
        """Every product on disk for this AOI, newest first.

        One entry per STACK FILE, so last night's MRAP composite and
        tonight's are separate selectable products rather than one
        entry that silently changes meaning at the nightly turnover.

        Derived from the fire's own loaded stack path: the identity
        hash depends on an instance key this handler would have to
        guess, and guessing wrong yields an empty list.
        """
        from ..prepare import (product_key_for_path, product_label,
                               product_parts)
        out = []
        try:
            import glob as _g
            from ..l2_recent import date_polygons_path
            cb = getattr(fire, 'crop_bin', '') or ''
            base = os.path.basename(cb)
            # Identity comes from the FRONT of the name; the tail can
            # be anything.
            #
            # The old pattern demanded the whole name be a product
            # stack, so when crop_bin pointed at a clustering scratch
            # file -- '..._l2_nob8_nopre_nodiff.bin' -- the parse
            # failed and the fire fell back to "base sources only".
            # Both base sources then reported "not built yet" and the
            # Sources panel and the selector came back EMPTY, for a
            # fire with seven rendered preview sets on disk. The fire's
            # identity is the name and hash at the start; whatever
            # follows is a variant of it and must not cost us the list.
            m = re.match(
                r'^(\d{8})_stack_(?P<safe>.+?)_(?P<h>[0-9a-fA-F]{6,})'
                r'(?:_|\.)', base)
            if not m:
                sys.stderr.write(
                    f'[products] {fire_numbe}: cannot parse stack name '
                    f'{base!r}; offering base sources only\n')
            else:
                ram = os.path.dirname(cb)
                safe, h = m.group('safe'), m.group('h')
                seen = set()
                for cand in sorted(_g.glob(os.path.join(
                        ram, f'*_stack_{safe}_{h}*.bin'))):
                    # Clustering scratch is not a product: the band
                    # subset and the KGC graph files share the prefix
                    # but are inputs, not things to display.
                    _bn = os.path.basename(cand)
                    if ('_nob8' in _bn or '_nopre' in _bn
                            or '_nodiff' in _bn or '.kgc' in _bn
                            or '_selected' in _bn):
                        continue
                    # Nor is a stack that is not on this AOI's grid.
                    #
                    # Offering one puts a layer of a different size in
                    # the selector beside its siblings -- a column
                    # narrower, misaligned with every overlay, and
                    # shifting the view when stepped onto. It stays out
                    # until it has been rebuilt to the fire's pinned
                    # footprint, which happens on first use.
                    try:
                        from ..aoi_stack import stack_grid_is_canonical
                        if stack_grid_is_canonical(
                                cand, fire.bbox_native) is False:
                            sys.stderr.write(
                                '[products] %s: withholding %s -- not on '
                                'this AOI\'s grid; it will be rebuilt '
                                'when next requested\n'
                                % (fire_numbe, _bn))
                            # Record WHY against this product, so the
                            # row can say it rather than the product
                            # simply not appearing. Still withheld from
                            # the selector -- this only explains it.
                            try:
                                from ..prepare import (
                                    note_product_state,
                                    product_key_for_path)
                                _wk = product_key_for_path(cand)
                                if _wk:
                                    note_product_state(
                                        fire_numbe, _wk, 'withheld', _bn)
                            except Exception:
                                pass
                            continue
                    except Exception:
                        pass
                    key = product_key_for_path(cand)
                    if not key or key in seen:
                        continue          # KGC scratch, or a duplicate
                    stem = os.path.splitext(cand)[0]
                    # Complete means usable: a bare .bin from an
                    # interrupted build would offer an entry that
                    # cannot be displayed.
                    # Either header convention: a raster written with
                    # <name>.bin.hdr is just as readable as one with
                    # <stem>.hdr, and both exist in this data.
                    from ..aoi_stack import existing_hdr as _ehdr
                    if not _ehdr(cand):
                        continue
                    src, start, post = product_parts(key)
                    if src == 'l2' and not os.path.isfile(
                            date_polygons_path(cand)):
                        continue
                    # Does this stack actually cover this AOI?
                    #
                    # The filename proves only which fire NAME built
                    # it. A stack produced while the bounding box was
                    # wrong -- which happened -- carries the right name
                    # and another incident's ground. Offering it puts
                    # someone else's imagery in this fire's selector,
                    # which is exactly what was seen.
                    try:
                        from ..durable import _grid_of, grid_matches_bbox
                        _g = _grid_of(cand)
                        if _g and not grid_matches_bbox(fire, _g):
                            sys.stderr.write(
                                '[persist] %s: WITHHOLDING %s -- its '
                                'grid does not cover this AOI (built '
                                'when the bbox was wrong)\n'
                                % (fire_numbe, os.path.basename(cand)))
                            continue
                    except Exception:
                        pass
                    seen.add(key)
                    out.append({'key': key, 'source': src,
                                'date': start or post,
                                'label': product_label(key),
                                # When this product's stack was last
                                # written. The client puts it in the
                                # preview URL, so the URL changes only
                                # when the imagery does -- which is
                                # what makes the browser cache usable
                                # across reloads and restarts.
                                'stamp': self._stack_stamp(cand),
                                '_path': cand,
                                'built': True})
                # Also offer products that survive only in the
                # DURABLE STORE.
                #
                # The ramdisk is cleared by a reboot, but the store
                # keeps every stack that was ever mirrored. Listing
                # only /ram meant a restart quietly dropped every dated
                # product an operator had built -- the files were still
                # there, nothing enumerated them. Selecting one
                # restores it from the store on demand, which
                # ensure_aoi_stack already does.
                #
                # Grid-checked inside durable_products(): the identity
                # hash does not cover the bounding box, so a same-named
                # predecessor's stacks must never be adopted.
                try:
                    from ..durable import durable_products
                    for cand in durable_products(fire):
                        key = product_key_for_path(cand)
                        if not key or key in seen:
                            continue
                        src, start, post = product_parts(key)
                        if src == 'l2' and not os.path.isfile(
                                date_polygons_path(cand)):
                            continue
                        seen.add(key)
                        out.append({'key': key, 'source': src,
                                    'date': start or post,
                                    'label': product_label(key),
                                    'stamp': self._stack_stamp(cand),
                                    'durable': True,
                                    '_path': cand,
                                    'built': True})
                        sys.stderr.write(
                            '[persist] %s: offering %s from the '
                            'durable store\n' % (fire_numbe, key))
                except Exception as dexc:
                    sys.stderr.write(
                        f'[products] durable scan failed: {dexc}\n')

                # Finally the MANIFEST: the authoritative record of
                # what this fire has built.
                #
                # A directory scan can miss a product -- a ramdisk
                # cleared by a reboot before the mirror ran, a file an
                # operator moved -- and the operator then has no way to
                # tell a missing product from one that never existed.
                # The manifest knows, and the same grid checks still
                # apply: being recorded proves the product was this
                # fire's, not that today's file is usable.
                try:
                    from ..manifest import stack_entries
                    from ..durable import _grid_of, grid_matches_bbox
                    for cand in stack_entries(fire):
                        key = product_key_for_path(cand)
                        if not key or key in seen:
                            continue
                        if not os.path.isfile(cand):
                            sys.stderr.write(
                                '[persist] %s: %s is recorded but its '
                                'file is gone (%s)\n'
                                % (fire_numbe, key, cand))
                            continue
                        _g = _grid_of(cand)
                        if _g and not grid_matches_bbox(fire, _g):
                            sys.stderr.write(
                                '[persist] %s: recorded %s does not '
                                'cover this AOI; not offering it\n'
                                % (fire_numbe, key))
                            continue
                        src2, start2, post2 = product_parts(key)
                        if src2 == 'l2' and not os.path.isfile(
                                date_polygons_path(cand)):
                            continue
                        seen.add(key)
                        out.append({'key': key, 'source': src2,
                                    'date': start2 or post2,
                                    'label': product_label(key),
                                    'stamp': self._stack_stamp(cand),
                                    'from_manifest': True,
                                    '_path': cand,
                                    'built': True})
                        sys.stderr.write(
                            '[persist] %s: offering %s from the '
                            'manifest\n' % (fire_numbe, key))
                except Exception as mexc:
                    sys.stderr.write(
                        f'[products] manifest scan failed: {mexc}\n')
        except Exception as exc:
            sys.stderr.write(f'[products] scan failed: {exc}\n')

        # Record everything we just offered.
        #
        # This is the one place every product passes through, whichever
        # path built it, so recording here keeps the manifest complete
        # without a hook in each builder -- and back-fills products
        # made before the manifest existed. Only paths that passed the
        # grid checks above reach this point.
        try:
            from ..manifest import record_many, KIND_STACK
            _rec = []
            for _e in out:
                _p = _e.get('_path') or ''
                if _p and os.path.isfile(_p):
                    _rec.append((KIND_STACK, _p, _e.get('key', '')))
            if _rec:
                record_many(fire, _rec)
        except Exception as _rexc:
            sys.stderr.write(
                f'[manifest] recording offered products failed: '
                f'{_rexc}\n')
        finally:
            # _path is internal bookkeeping; the browser gets keys and
            # labels, never server paths. An in-process caller can ask
            # to keep it -- the Sources panel does, because it is the
            # only record of WHERE a product was found, and rederiving
            # it from the ramdisk alone reports a product held in the
            # durable store or named only in the manifest as "not
            # built yet".
            if not keep_paths:
                for _e in out:
                    _e.pop('_path', None)

        # The two base sources are always offered, even before their
        # first build: MRAP's stack is created by a background
        # prebuild that finishes AFTER the page first opens, and
        # hiding it until then looks like the source disappeared.
        have_src = {p['source'] for p in out}
        have_keys = {p['key'] for p in out}

        # The base MRAP entry carries the date it WOULD build.
        #
        # An undated 'mrap' entry can never equal the key of the
        # product it produces ('mrap_p<date>'), so after building it the
        # selector held a value that was no longer in the list and went
        # blank -- and the operator had to choose it a second time.
        # Naming the mosaic up front makes the entry match its own
        # result, and shows the date immediately rather than only after
        # the first build.
        if 'mrap' not in have_src:
            mrap_key, mrap_date = 'mrap', ''
            try:
                from ..aoi_stack import find_latest_mrap
                mrap_date, _mp = find_latest_mrap()
                if re.fullmatch(r'\d{8}', mrap_date or ''):
                    mrap_key = f'mrap_p{mrap_date}'
                else:
                    mrap_date = ''
            except Exception as exc:
                sys.stderr.write(
                    f'[products] latest MRAP date unavailable '
                    f'({exc}); offering an undated entry\n')
            if mrap_key not in have_keys:
                out.append({'key': mrap_key, 'source': 'mrap',
                            'date': mrap_date,
                            'label': product_label(mrap_key),
                            'built': False})
                have_keys.add(mrap_key)
        if 'l2' not in have_src and 'l2' not in have_keys:
            out.append({'key': 'l2', 'source': 'l2', 'date': '',
                        'label': product_label('l2'), 'built': False})
            have_keys.add('l2')

        # The product the fire is ON must always be offered.
        #
        # If the scan misses it for any reason -- an unwritable
        # sidecar, a file appearing mid-scan -- the selector would be
        # asked to display a value it has no option for, and a <select>
        # given an unknown value renders BLANK. Better to list the
        # product being shown than to show nothing.
        loaded = self._loaded_product_key(fire)
        if loaded and loaded not in have_keys:
            lsrc, lstart, lpost = product_parts(loaded)
            out.append({'key': loaded, 'source': lsrc,
                        'date': lstart or lpost,
                        'label': product_label(loaded), 'built': True})
            sys.stderr.write(
                f'[products] {fire_numbe}: added the loaded product '
                f'{loaded}, which the scan did not return\n')

        # MRAP first, then L2, each newest date first -- the order the
        # selector shows them in.
        def _rank(p):
            return (0 if p['source'] == 'mrap' else 1,
                    '' if not p['date'] else p['date'])
        out.sort(key=lambda p: (_rank(p)[0], _rank(p)[1]), reverse=False)
        # Sorted by DATE, newest first, across BOTH sources.
        #
        # Grouping by source first put an older MRAP composite above a
        # newer L2 one, which reads as unsorted to anyone scanning for
        # the most recent imagery -- the question these lists are
        # actually asked. Date is the ordering the operator cares
        # about; the label already says which source each row is.
        #
        # Undated base entries ('l2', 'mrap') sort last: they are
        # fallbacks that build on selection, not products with a date.
        # Source breaks ties so a same-day pair keeps a stable order.
        def _by_date(p):
            return (1 if p.get('date') else 0,
                    p.get('date') or '',
                    p.get('source') or '')
        out = sorted(out, key=_by_date, reverse=True)
        sys.stderr.write(
            f'[products] {fire_numbe}: '
            + (', '.join(p['key'] + ('' if p['built']
                                     else ' (not built yet)')
                         for p in out) or 'none') + '\n')
        return out

    def _download_imagery_list(self, fire_numbe):
        """Imagery stacks already on the ramdisk for this AOI."""
        out = []
        try:
            import glob as _g
            from ..aoi_stack import (RAM_DIR, aoi_identity_hash,
                                     sanitize_identifier)
            safe = sanitize_identifier(fire_numbe)
            h = aoi_identity_hash(
                fire_numbe, getattr(state, 'shared_root', '') or '')
            for cand in sorted(_g.glob(os.path.join(
                    RAM_DIR, f'*_stack_{safe}_{h}*'))):
                if not os.path.isfile(cand):
                    continue
                # ONLY the imagery itself.
                #
                # The clustering keeps its working files beside the
                # stack -- .kgc_dedup, .kgc_knn_*, .kgc_backend -- and
                # the neighbour tables run to gigabytes. This glob swept
                # them in, so the archive was compressing multi-GB
                # scratch data nobody asked for and the Download button
                # sat on "preparing" for minutes.
                # Positive match on the stack naming, rather than a
                # list of things to exclude: scratch files are added
                # over time and an exclusion list silently goes stale,
                # whereas a stack name is a fixed shape.
                base = os.path.basename(cand)
                if not re.match(
                        r'^\d{8}_stack_' + re.escape(safe) + '_'
                        + re.escape(h)
                        + r'(_l2(_d\d{8})?)?\.(bin|hdr)$', base):
                    continue
                out.append(cand)
            try:
                tot = sum(os.path.getsize(f) for f in out)
                sys.stderr.write(
                    f'[download] {fire_numbe}: {len(out)} imagery file(s), '
                    f'{tot / 1048576:.1f} MB before compression\n')
            except OSError:
                pass
        except Exception as exc:
            sys.stderr.write(f'[download] imagery scan skipped: '
                             f'{exc}\n')
        return out

    def _build_download_zip(self, fire, fire_numbe, result_dir, sig,
                            plan):
        """Build the archive for *plan* into the cache. Its path, or ''."""
        from ..delivery import (acquisition_datetime, build_archive,
                                cached_zip_path, prune_cache)
        from ..prepare import product_parts
        target = cached_zip_path(state.output_root, fire_numbe, sig)
        with _dl_sig_lock(fire_numbe, sig):
            if os.path.isfile(target):
                return target            # built meanwhile by the other path
            tmp = target + f'.{os.getpid()}.{threading.get_ident()}.part'
            try:
                ref = (state.rasters_by_year.get(fire.fire_year)
                       or state.raster_path or '')
                # Hint rasters not made yet are made now, here in the
                # background -- the status answer never waits for them.
                hint_note = {}
                for key, mode, stk in plan.get('derive') or []:
                    try:
                        from ..prepare import build_redwins_hint_for_fire
                        _hp, _err = build_redwins_hint_for_fire(
                            fire, mode, stack_path=stk)
                        if _err:
                            hint_note.setdefault(key, {})[mode] = (
                                f'not available ({_err})')
                    except Exception as exc:
                        hint_note.setdefault(key, {})[mode] = (
                            f'not available ({exc})')
                entries = list(plan.get('entries') or [])
                if plan.get('bcws_derive'):
                    try:
                        from ..prepare import build_bcws_hint_for_fire
                        _bp, _berr = build_bcws_hint_for_fire(fire)
                        if _bp and os.path.isfile(_bp):
                            for ext in ('.bin', '.hdr'):
                                entries.append((
                                    os.path.splitext(_bp)[0] + ext,
                                    f'hints/bcws_perimeter_hint{ext}'))
                    except Exception as exc:
                        sys.stderr.write(f'[download] {fire_numbe}: BCWS '
                                         f'hint: {exc}\n')

                def _src_cap(key):
                    try:
                        _s, _st, _po = product_parts(key)
                    except Exception:
                        _s, _st, _po = '', '', ''
                    return (_s or ''), (_st or _po or '')

                # The deliverables are named from the product the accepted
                # result was made FROM -- not from whatever is loaded now.
                a_src, a_cap = _src_cap(plan.get('acc_key') or '')
                acq = acquisition_datetime(
                    fire, stack_path=plan.get('acc_stack') or '',
                    ref_raster=ref, source=a_src, cap=a_cap or None)
                if not (acq or {}).get('local'):
                    # No acquisition time on record: the accepted
                    # product's own date (not the loaded product's).
                    from ..delivery import fallback_datetime
                    acq = fallback_datetime(
                        fire, stack_path=plan.get('acc_stack') or '',
                        date=a_cap, source=a_src)
                meta = []
                for p in plan.get('products') or []:
                    k = p['key']
                    p_src, p_cap = _src_cap(k)
                    m = {'key': k, 'label': p.get('label') or k,
                         'role': p.get('role') or '', 'acquisitions': [],
                         'newest': '', 'exact': False, 'hints': {}}
                    side = os.path.splitext(p.get('stack') or '')[0] + \
                        '_dates.json'
                    try:
                        with open(side, encoding='utf-8') as fh:
                            dj = json.load(fh) or {}
                        m['acquisitions'] = sorted({
                            str(v).split('_')[-1]
                            for v in (dj.get('sources') or [])})
                        m['newest'] = dj.get('acq_newest_utc') or ''
                        m['exact'] = bool(m['newest'])
                    except (OSError, ValueError):
                        pass
                    if not m['newest']:
                        try:
                            _a = acquisition_datetime(
                                fire, stack_path=p.get('stack') or '',
                                ref_raster=ref, source=p_src,
                                cap=p_cap or None)
                            m['newest'] = (_a or {}).get('utc') or ''
                            m['exact'] = bool((_a or {}).get('exact'))
                        except Exception:
                            pass
                    if not m['acquisitions'] and p_cap:
                        m['acquisitions'] = [p_cap]
                    for mode in ('redwins_post', 'redwins_diff'):
                        f_ = os.path.join(fire.cache_dir, '_redwins',
                                          f'{mode}_{k}_hint.bin')
                        m['hints'][mode] = (
                            'included' if os.path.isfile(f_) else
                            (hint_note.get(k, {}).get(mode)
                             or 'not available'))
                    meta.append(m)
                if plan.get('acc_note'):
                    sys.stderr.write(f'[download] {fire_numbe}: '
                                     f'{plan["acc_note"]}\n')
                build_archive(result_dir, fire_numbe, acq, tmp,
                              log=lambda m: fire.console_log.append(m),
                              fire=fire, imagery=None, products=meta,
                              extra_entries=entries)
                os.replace(tmp, target)
                prune_cache(state.output_root, fire_numbe, keep=target,
                            keep_recent=2)
                return target
            except Exception as exc:
                sys.stderr.write(
                    f'[download] {fire_numbe}: build failed: '
                    f'{type(exc).__name__}: {exc}\n')
                traceback.print_exc(file=sys.stderr)
                try:
                    fire.console_log.append(
                        f'  Download preparation failed: '
                        f'{type(exc).__name__}: {exc}')
                except Exception:
                    pass
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return ''


    def handle_api_download_status(self, fire_numbe):
        """Is the archive for the current selection ready, and how big?

        The archive always holds the product the accepted result was made
        from; products ticked in the Sources panel (?extra=) are added.
        Answers at once -- the plan is file listings and sizes only -- and
        leaves any building to one background builder per fire, which
        always works on the newest selection. So ticking boxes never waits
        on an archive, and a stale selection is never built twice.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        result_dir = os.path.join(state.output_root, fire_numbe)
        if not os.path.isdir(result_dir):
            self._send_json({'state': 'none',
                             'reason': 'no accepted result yet'})
            return
        from ..delivery import download_signature, cached_zip_path
        plan = self._download_plan(fire, fire_numbe, result_dir,
                                   _dl_extra_keys(self.path))
        sig = download_signature(result_dir, plan['sig_files'],
                                 extra=plan['sig_extra'])
        path = cached_zip_path(state.output_root, fire_numbe, sig)
        info = {'sig': sig, 'estimate_bytes': plan['estimate'],
                'products': [p['key'] for p in plan['products']],
                'accepted_product': plan['acc_key'],
                'ignored': plan['ignored']}
        if os.path.isfile(path):
            info.update({'state': 'ready', 'bytes': os.path.getsize(path)})
            self._send_json(info)
            return
        with _DL_STATE_LOCK:
            _DL_WANT[fire_numbe] = (sig, plan, result_dir)
            start = fire_numbe not in _DL_RUNNING
            if start:
                _DL_RUNNING.add(fire_numbe)
        if start:
            threading.Thread(target=self._download_builder_loop,
                             args=(fire, fire_numbe), daemon=True,
                             name=f'dlzip-{fire_numbe}').start()
        info['state'] = 'building'
        self._send_json(info)

    def _download_builder_loop(self, fire, fire_numbe):
        """Build the newest wanted archive; again if a newer one arrives."""
        while True:
            with _DL_STATE_LOCK:
                want = _DL_WANT.get(fire_numbe)
                if not want:
                    _DL_RUNNING.discard(fire_numbe)
                    return
            sig, plan, result_dir = want
            try:
                self._build_download_zip(fire, fire_numbe, result_dir,
                                         sig, plan)
            except Exception as exc:
                sys.stderr.write(f'[download] {fire_numbe}: builder: '
                                 f'{type(exc).__name__}: {exc}\n')
            with _DL_STATE_LOCK:
                cur = _DL_WANT.get(fire_numbe)
                if cur is None or cur[0] == sig:
                    _DL_WANT.pop(fire_numbe, None)
                    _DL_RUNNING.discard(fire_numbe)
                    return
                # A newer selection arrived while building: go again.

    def _download_plan(self, fire, fire_numbe, result_dir, extra_keys):
        """What the archive holds -- decided without building anything.

        The accepted result's own product always (from its params record;
        the loaded product only when the record predates it), plus any
        product ticked in the Sources panel. For each: its stack from the
        ramdisk or, failing that, the durable store; its acquisition
        record (L2); and its red-wins hint rasters. The fire-level hints
        (VIIRS, BCWS perimeters) once. Nothing else of other products.
        """
        import glob as _g
        from ..aoi_stack import (RAM_DIR, aoi_identity_hash,
                                 sanitize_identifier)
        from ..delivery import accepted_source
        from ..prepare import product_key_for_path, product_label
        try:
            from ..durable import store_dir
            _store = store_dir() or ''
        except Exception:
            _store = ''
        safe = sanitize_identifier(fire_numbe)
        h = aoi_identity_hash(fire_numbe,
                              getattr(state, 'shared_root', '') or '')
        pat = re.compile(r'^\d{8}_stack_' + re.escape(safe) + '_'
                         + re.escape(h) + r'(_l2(_d\d{8})?)?\.bin$')
        # Every stack of this AOI: ramdisk first, then the durable store
        # (a product evicted from the ramdisk is still this fire's).
        found = {}
        for d in (RAM_DIR, _store):
            if not d or not os.path.isdir(d):
                continue
            for cand in _g.glob(os.path.join(d, f'*_stack_{safe}_{h}*.bin')):
                if not pat.match(os.path.basename(cand)):
                    continue
                if not os.path.isfile(os.path.splitext(cand)[0] + '.hdr'):
                    continue
                try:
                    k = product_key_for_path(cand) or ''
                    mt = os.path.getmtime(cand)
                except Exception:
                    continue
                if not k:
                    continue
                rank = (1 if d == RAM_DIR else 0, mt)
                if k not in found or rank > found[k][0]:
                    found[k] = (rank, cand)
        stacks = {k: v[1] for k, v in found.items()}

        acc = accepted_source(result_dir, fire_numbe)
        acc_key = acc.get('product') or ''
        acc_note = ''
        if not acc_key and acc.get('stack'):
            acc_key = product_key_for_path(acc['stack']) or ''
        if not acc_key:
            acc_key = product_key_for_path(
                getattr(fire, 'crop_bin', '') or '') or ''
            acc_note = ('the accepted result does not record its source '
                        'product; the loaded product was used')
        acc_stack = stacks.get(acc_key) or ''
        if not acc_stack and acc.get('stack') and os.path.isfile(acc['stack']):
            acc_stack = acc['stack']

        # Ticked products: only real, listed, built ones -- never a
        # deleted product, and never the accepted one twice.
        try:
            listed = {p.get('key') for p in
                      self._built_products(fire_numbe, fire)
                      if p.get('built') is not False}
        except Exception:
            listed = set()
        chosen, ignored = [], []
        for k in extra_keys:
            if k == acc_key:
                continue
            if k in listed and k in stacks:
                chosen.append(k)
            else:
                ignored.append(k)

        products = []
        if acc_key:
            products.append({'key': acc_key, 'stack': acc_stack,
                             'role': 'source of the accepted result'})
        for k in chosen:
            products.append({'key': k, 'stack': stacks[k],
                             'role': 'selected in the Sources panel'})
        for p in products:
            try:
                p['label'] = product_label(p['key'])
            except Exception:
                p['label'] = p['key']

        entries, sig_files, derive = [], [], []
        _hdir = os.path.join(fire.cache_dir, '_redwins')
        for p in products:
            key, stk = p['key'], p['stack']
            if not stk:
                continue
            base = os.path.splitext(stk)[0]
            folder = f'imagery/{key}'
            for ext in ('.bin', '.hdr'):
                entries.append((base + ext,
                                f'{folder}/{os.path.basename(base)}{ext}'))
                sig_files.append(base + ext)
            side = base + '_dates.json'
            if not os.path.isfile(side):
                for d in (RAM_DIR, _store):
                    alt = os.path.join(d or '', os.path.basename(side))
                    if d and os.path.isfile(alt):
                        side = alt
                        break
            if os.path.isfile(side):
                entries.append((side,
                                f'{folder}/{os.path.basename(side)}'))
                sig_files.append(side)
            for mode in ('redwins_post', 'redwins_diff'):
                hb = os.path.join(_hdir, f'{mode}_{key}_hint')
                for ext in ('.bin', '.hdr'):
                    entries.append((hb + ext, f'{folder}/hints/'
                                              f'{mode}_{key}_hint{ext}'))
                if not os.path.isfile(hb + '.bin'):
                    derive.append((key, mode, stk))
        vb = getattr(fire, 'viirs_bin', '') or ''
        if vb and os.path.isfile(vb):
            for ext in ('.bin', '.hdr'):
                vp = os.path.splitext(vb)[0] + ext
                entries.append((vp, f'hints/viirs_hint{ext}'))
                if os.path.isfile(vp):
                    sig_files.append(vp)
        bcws = sorted(_g.glob(os.path.join(_hdir,
                                           'bcws_perimeter_*_hint.bin')),
                      key=lambda q: os.path.getmtime(q)
                      if os.path.exists(q) else 0)
        bcws_derive = False
        if bcws:
            for ext in ('.bin', '.hdr'):
                entries.append((os.path.splitext(bcws[-1])[0] + ext,
                                f'hints/bcws_perimeter_hint{ext}'))
        else:
            try:
                from ..prepare import available_hint_modes
                bcws_derive = 'bcws_perimeter' in available_hint_modes(fire)
            except Exception:
                bcws_derive = False

        est = 0
        for root, _d, fns in os.walk(result_dir):
            for fn in fns:
                if fn.startswith('.') or '.low.' in fn:
                    continue
                try:
                    est += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        for pth, _arc in entries:
            try:
                est += os.path.getsize(pth)
            except OSError:
                pass
        # The signature: the accepted product (it dates the deliverables),
        # where every file goes, and the state of the source rasters --
        # not of the derived hints, so making a missing hint during a
        # build does not turn into yet another build.
        sig_extra = ('acc=' + acc_key + '|'
                     + '|'.join(sorted(arc for _p, arc in entries))
                     + ('|bcws' if bcws_derive else ''))
        return {'acc_key': acc_key, 'acc_stack': acc_stack,
                'acc_note': acc_note, 'products': products,
                'entries': entries, 'derive': derive,
                'bcws_derive': bcws_derive, 'sig_files': sig_files,
                'sig_extra': sig_extra, 'estimate': est,
                'ignored': ignored}


    def handle_api_download(self, fire_numbe):
        """Zip the fire's canonical accepted-result directory and stream
        it back as a download. The fire must have been accepted at
        least once — this serves ``<output_root>/<fire_numbe>/``, not
        the ephemeral .web_cache working dir.

        The zip is (re)built fresh on every request rather than cached
        on disk, so it's always in sync with whatever is currently in
        the canonical dir (e.g. after a re-brush + re-accept). Built in
        a tmp file next to the canonical dir, streamed, then removed —
        nothing is left behind in <output_root> after the response.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        if not state.output_root:
            self._send_json({'error': 'output_root not configured'}, 500)
            return

        result_dir = os.path.join(state.output_root, fire_numbe)
        if not os.path.isdir(result_dir):
            self._send_json(
                {'error': 'No accepted result on disk for this fire yet. '
                          'Accept the fire first.'}, 404)
            return

        # Backfill vectors for fires accepted before vectorization
        # existed (K41351 and friends): the raster is in the canonical
        # dir but the perimeter is not, and re-accepting just to get a
        # shapefile would be an absurd requirement.
        try:
            fire = state.fires[fire_numbe]
            # Regenerate when the vectors are MISSING or STALE.
            #
            # Only checking for absence meant that a rebrush (or an
            # eraser edit) after acceptance shipped the perimeter from
            # before the edit, while the raster in the same archive
            # reflected it -- an internally inconsistent download, and
            # the vector is the part most likely to be used downstream.
            vec_files = [f for f in os.listdir(result_dir)
                         if f.endswith(('.shp', '.kml'))]
            stale_vec = False
            try:
                from ..erase import active_classified
                _live = active_classified(fire)
                if vec_files and _live and os.path.isfile(_live):
                    newest_vec = max(
                        os.path.getmtime(os.path.join(result_dir, f))
                        for f in vec_files)
                    if os.path.getmtime(_live) > newest_vec + 1.0:
                        stale_vec = True
                        sys.stderr.write(
                            f'[download] {fire_numbe}: classification '
                            f'is newer than the vector products; '
                            f'regenerating\n')
            except Exception as exc:
                sys.stderr.write(
                    f'[download] {fire_numbe}: staleness check failed '
                    f'({exc}); keeping the existing vectors\n')
            has_vec = bool(vec_files) and not stale_vec
            if not has_vec:
                from ..prepare import vectorize_classified
                clf = None
                for f in sorted(os.listdir(result_dir)):
                    if 'classified' in f and f.endswith('.bin'):
                        clf = os.path.join(result_dir, f)
                        break
                if clf:
                    sys.stderr.write(
                        f'[download] {fire_numbe}: no vector product '
                        f'in the accepted dir; generating from '
                        f'{os.path.basename(clf)}\n')
                    vres = vectorize_classified(fire, clf_path=clf)
                    # Written into cache_dir by the helper; copy the
                    # parts into the accepted dir so they ship.
                    for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg',
                                '.kml'):
                        src = os.path.join(
                            fire.cache_dir,
                            f'{fire_numbe}_perimeter{ext}')
                        if os.path.isfile(src):
                            shutil.copy2(src, result_dir)
                    if vres.get('error'):
                        sys.stderr.write(
                            f'[download] {fire_numbe}: vectorization '
                            f'failed: {vres["error"]}\n')
        except Exception as exc:
            sys.stderr.write(
                f'[download] {fire_numbe}: vector backfill skipped: '
                f'{type(exc).__name__}: {exc}\n')

        # Refresh the accepted RASTER when the working copy is newer.
        # The vector regeneration above derives from the live mask, so
        # without this the archive could hold a perimeter and a raster
        # from different states of the same fire.
        try:
            from ..erase import active_classified
            _live = active_classified(fire)
            if _live and os.path.isfile(_live):
                _dst = os.path.join(result_dir, os.path.basename(_live))
                if (not os.path.isfile(_dst)
                        or os.path.getmtime(_live)
                        > os.path.getmtime(_dst) + 1.0):
                    for _e in ('.bin', '.hdr'):
                        _a = os.path.splitext(_live)[0] + _e
                        _b = os.path.splitext(_dst)[0] + _e
                        if os.path.isfile(_a):
                            shutil.copy2(_a, _b)
                    sys.stderr.write(
                        f'[download] {fire_numbe}: refreshed the '
                        f'accepted raster from the working copy\n')
        except Exception as exc:
            sys.stderr.write(
                f'[download] {fire_numbe}: raster refresh skipped '
                f'({exc})\n')

        # Build the zip into a tmp path beside the canonical dir (same
        # filesystem -> the rename inside make_archive's caller-visible
        # contract is irrelevant here; we just clean up after streaming).
        # shutil.make_archive wants the destination *without* the
        # extension it appends, and writes under <output_root>/, so the
        # tmp name is collision-safe via the pid/thread suffix.
        # Serve the prepared archive.
        #
        # The status endpoint has usually built it already, keyed to the
        # current contents; if not (a direct link, or a change since the
        # last poll), build it now so the click still works.
        from ..delivery import download_signature, cached_zip_path
        plan = self._download_plan(fire, fire_numbe, result_dir,
                                   _dl_extra_keys(self.path))
        sig = download_signature(result_dir, plan['sig_files'],
                                 extra=plan['sig_extra'])
        tmp_zip = cached_zip_path(state.output_root, fire_numbe, sig)
        if not os.path.isfile(tmp_zip):
            tmp_zip = self._build_download_zip(
                fire, fire_numbe, result_dir, sig, plan)
        if not tmp_zip or not os.path.isfile(tmp_zip):
            self._send_json(
                {'error': 'Could not prepare the archive; see the '
                          'fire console for the reason.'}, 500)
            return

        try:
            size = os.path.getsize(tmp_zip)
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Length', str(size))
            self.send_header(
                'Content-Disposition',
                f'attachment; filename="{fire_numbe}.zip"')
            self.end_headers()
            with open(tmp_zip, 'rb') as f:
                shutil.copyfileobj(f, self.wfile)
        finally:
            # The archive is cached, not temporary: it is keyed to the
            # contents it was built from and reused until those change.
            pass

    def handle_api_console(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        f = state.fires[fire_numbe]

        # Check for comparison images
        has_comparison = bool(
            f.last_comparison and os.path.isfile(f.last_comparison))
        has_brush = False
        if not has_comparison:
            canonical = os.path.join(state.output_root, fire_numbe)
            for d in (f.cache_dir, canonical):
                if not d:
                    continue
                if os.path.isfile(
                        os.path.join(d, f'{fire_numbe}_comparison.png')):
                    has_comparison = True
                    break
        for d in (f.cache_dir,
                  os.path.join(state.output_root, fire_numbe)):
            if not d:
                continue
            if os.path.isfile(
                    os.path.join(
                        d, f'{fire_numbe}_brush_comparison.png')):
                has_brush = True
                break

        # Snapshot mutable lists under lock to avoid iteration-during-mutation
        with state.lock:
            console_lines = list(f.console_log)
            # A result on disk that the record has lost still belongs
            # in the gallery: the pane is already showing it. Scoped to
            # this fire's own cache directory, so nothing else can be
            # picked up.
            if not f.serial_results:
                try:
                    from ..manifest import recover_serial_results
                    recover_serial_results(f, state)
                except Exception as _rexc:
                    sys.stderr.write(
                        f'[results] {f.fire_numbe}: recovery skipped: '
                        f'{_rexc}\n')
            raw_serial = list(f.serial_results)
            settings_used = [
                {'label': str(s.get('label', '')),
                 'params': dict(s.get('params', {}))}
                for s in f.serial_settings
            ]

        # Clean serial results for JSON
        serial_results = []
        for r in raw_serial:
            serial_results.append({
                # Attribution travels with the result: which source
                # layer produced it, and the exact raster consumed.
                # Without it the gallery can show a perimeter with no
                # way to say what it was derived from.
                'product': r.get('product', ''),
                'product_label': r.get('product_label', ''),
                'stack': r.get('stack', ''),
                'run_id': r.get('run_id'),
                'setting_idx': r.get('setting_idx', 0),
                'run_idx': r.get('run_idx', 0),
                'setting_label': r.get('setting_label', ''),
                'agreement_pct': r.get('agreement_pct', -1),
                'ml_area_ha': r.get('ml_area_ha', -1),
                'error': r.get('error', ''),
                'params': r.get('params', {}),
                'is_previous': r.get('is_previous', False),
            })

        # Is class_brush.exe currently running for this fire? The
        # frontend uses this to re-adopt a rebrush that started before
        # a page refresh (or from a different browser tab).
        with _rebrush_procs_lock:
            rebrush_running = fire_numbe in _rebrush_procs

        self._send_json({
            'status': f.status.value,
            'previously_accepted': f.previously_accepted,
            'previously_accepted_agreement_pct': (
                f.previously_accepted_agreement_pct),
            'lines': console_lines,
            'last_params': f.last_params,
            'agreement_pct': f.agreement_pct,
            'ml_area_ha': f.ml_area_ha,
            'available_views': list(f.available_views),
            'serial_results': serial_results,
            'settings_used': settings_used,
            'k_runs_per_setting': int(state.k_runs_per_setting),
            'has_comparison': has_comparison,
            'has_brush_comparison': has_brush,
            'rebrush_running': rebrush_running,
        })

    # -- Progress / queue / notifications / cache / abort --

    def handle_api_l2_dates(self, fire_numbe):
        """Acquisition dates available for this AOI's L2 composite.

        Reports which dates already have a product on the ramdisk, so
        the selector can show at a glance which switches are instant.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        if not getattr(fire, 'bbox_native', None):
            self._send_json({'error': 'Fire has no bbox on record.'}, 400)
            return
        try:
            from ..l2_recent import available_acq_dates
            from ..aoi_stack import aoi_stack_path, RAM_DIR
            ref = (state.rasters_by_year.get(fire.fire_year)
                   or state.raster_path)
            dates = available_acq_dates(fire.bbox_native, '',
                                        ref_raster=ref or '')
        except Exception as exc:
            self._send_json(
                {'error': f'could not list acquisition dates: {exc}'},
                500)
            return

        cur = getattr(fire, 'l2_start_date', '') or ''

        # Scenes on the AWS mirror for the same tiles, merged in. Days
        # not listed yet are queued for listing (and their scenes' cloud
        # cover for reading) at interactive priority; the client polls
        # while that runs.
        mirror_info = {'pending_days': 0, 'total_days': 0,
                       'failed_days': 0, 'busy': False}
        _mi_dates = {}
        try:
            from .. import s2_mirror
            from ..l2_recent import (tiles_intersecting_bbox,
                                     normalize_tile_id)
            if s2_mirror.index_root():
                _proj = ''
                _ds = gdal.Open(ref, gdal.GA_ReadOnly) if ref else None
                if _ds is not None:
                    _proj = _ds.GetProjection()
                    _ds = None
                _aoi_t = (tiles_intersecting_bbox(fire.bbox_native, _proj)
                          if _proj else [])
                if _aoi_t:
                    _mi = s2_mirror.dates_for_tiles(
                        _aoi_t, request_cls=s2_mirror.CLS_INTERACTIVE)
                    _mi_dates = _mi['dates']
                    mirror_info = {'pending_days': _mi['unlisted'],
                                   'total_days': _mi['total'],
                                   'failed_days': _mi['failed'],
                                   'busy': bool(_mi['busy'])}
            by_day = {d['date']: d for d in dates}
            for day in _mi_dates:
                if day not in by_day:
                    by_day[day] = {'date': day, 'tiles': [], 'zips': 0}
            dates = sorted(by_day.values(), key=lambda e: e['date'],
                           reverse=True)
            for d in dates:
                local_t = set(d.get('tiles') or [])
                scenes = _mi_dates.get(d['date']) or []
                mirror_t = {normalize_tile_id(s['tile']) for s in scenes}
                only = mirror_t - local_t
                remote = [s for s in scenes
                          if normalize_tile_id(s['tile']) in only]
                d['local_tiles'] = sorted(local_t)
                d['mirror_tiles'] = sorted(mirror_t)
                d['mirror_only_tiles'] = sorted(only)
                d['origin'] = ('local' if not only
                               else ('mirror' if not local_t
                                     else 'partial'))
                # What building from this date would download for the
                # date itself (older backfill scenes not counted).
                d['download_mb'] = int(round(
                    sum(int(s.get('size') or 0) for s in remote)
                    * s2_mirror.BAND_FRACTION_EST / 1048576.0))
                d['tiles'] = sorted(local_t | mirror_t)
                d['zips'] = int(d.get('zips') or 0) + len(remote)
        except Exception as exc:
            sys.stderr.write(f'[l2_dates] {fire_numbe}: mirror dates '
                             f'not merged: {exc}\n')

        newest = dates[0]['date'] if dates else ''
        # An empty selection means "most recent", which IS the newest
        # date -- show it ticked rather than leaving the list blank.
        effective = cur or newest
        inst = getattr(state, 'shared_root', '') or ''

        # "ready" must mean COMPLETE, not merely present.
        #
        # A .bin left behind by an interrupted or superseded build has no
        # header and no date sidecar, and marking it ready claims a
        # product the user never asked for and cannot actually use.
        # Require all three parts.
        def _complete(path):
            from ..l2_recent import date_polygons_path
            return (os.path.isfile(path)
                    and os.path.getsize(path) > 0
                    and self._hdr_exists(path)
                    and os.path.isfile(date_polygons_path(path)))

        # "ready" describes the product APPLY WOULD REUSE: the DATED
        # stack, _l2_d<date>.bin, never the undated default _l2.bin.
        # One glob for every date (the list can run to a thousand
        # dates), matched back to its date by name.
        built_by_date = {}
        try:
            import glob as _g
            pat = aoi_stack_path(fire_numbe, '*', ram_dir=RAM_DIR,
                                 instance_key=inst, post_source='l2',
                                 l2_date='*')
            for h in _g.glob(pat):
                m = re.search(r'_l2_d(\d{8})\.bin$', h)
                if m and _complete(h):
                    built_by_date.setdefault(m.group(1), []).append(h)
        except Exception as exc:
            sys.stderr.write(f'[l2_dates] {fire_numbe}: built-product '
                             f'scan failed: {exc}\n')
        for d in dates:
            hits = built_by_date.get(d['date']) or []
            d['built'] = bool(hits)
            d['sources'] = []
            if hits:
                # Which zips went into THIS product, recorded when it
                # was built. Read from the sidecar beside the stack, so
                # listing costs no zip access at all.
                try:
                    from ..l2_recent import date_polygons_path
                    side = date_polygons_path(sorted(hits)[0])
                    with open(side, encoding='utf-8') as fh:
                        d['sources'] = (json.load(fh).get('sources')
                                        or [])
                except Exception:
                    d['sources'] = []
        self._send_json({'dates': dates, 'selected': effective,
                         'newest': newest, 'mirror': mirror_info})

    def handle_api_auto_refresh_l2(self, fire_numbe):
        """Turn this fire's "auto-refresh L2" on or off (persistent).

        On: the fire's newest L2 product is kept current from local zips
        AND the AWS mirror, now and on the periodic refresh. Off: the
        local-only behaviour that predates the setting.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body()
        if body is None:
            return
        on = body.get('on') if isinstance(body, dict) else None
        if not isinstance(on, bool):
            self._send_json({'error': '"on" must be true or false'}, 400)
            return
        fire.auto_refresh_l2 = on
        try:
            _save_fire_state()
        except Exception as exc:
            sys.stderr.write(f'[auto-refresh] {fire_numbe}: state not '
                             f'saved: {exc}\n')
        if on:
            def _kick():
                try:
                    from ..prepare import refresh_auto_l2_fires
                    refresh_auto_l2_fires([fire_numbe])
                except Exception as exc:
                    sys.stderr.write(f'[auto-refresh] {fire_numbe}: '
                                     f'{type(exc).__name__}: {exc}\n')
            threading.Thread(target=_kick, daemon=True,
                             name=f'auto-l2-{fire_numbe[:24]}').start()
        self._send_json({'ok': True, 'auto_refresh_l2': on})

    def handle_api_l2_date_apply(self, fire_numbe):
        """Rebuild (or reuse) the L2 composite for a chosen start date."""
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body() or {}
        date = str(body.get('date', '')).strip()
        if date and (len(date) != 8 or not date.isdigit()):
            self._send_json({'error': 'date must be YYYYMMDD'}, 400)
            return

        prev = getattr(fire, 'l2_start_date', '') or ''
        fire.l2_start_date = date
        try:
            from ..prepare import switch_post_source, set_user_post_source
            # Rebuild through the SAME path a source switch uses, so
            # stashes, previews and the fire's post_source all end up
            # consistent. The stack path embeds the date, so a date
            # already built is found rather than recomputed.
            result = switch_post_source(fire, 'l2')
            if result.get('ok'):
                # Record it as the OPERATOR'S choice, exactly as the
                # source selector does.
                #
                # Only /post_source did this, so a product chosen
                # through Date select left user_product pointing at
                # whatever was selected before it -- and a page reload,
                # which trusts user_product, snapped the left pane back
                # to that older product. The two ways of choosing a
                # product must record the choice the same way.
                from ..prepare import product_key_for_path
                fire.user_post_source = 'l2'
                fire.user_l2_date = getattr(fire, 'l2_start_date', '') or ''
                fire.user_product = (
                    product_key_for_path(getattr(fire, 'crop_bin', ''))
                    or fire.user_product)
            if not result.get('ok'):
                fire.l2_start_date = prev      # nothing was changed
                self._send_json(
                    {'error': result.get('error', 'unknown'),
                     'busy': bool(result.get('busy'))},
                    409 if result.get('busy') else 400)
                return
            try:
                set_user_post_source(fire, 'l2')
            except Exception:
                fire.user_post_source = 'l2'
            _save_fire_state()
            self._send_json({'ok': True, 'date': date,
                             'post_source': 'l2'})
        except Exception as exc:
            # Log the traceback: an exception escaping here closes the
            # connection with no response, which the browser reports as
            # the useless "Failed to fetch". The reply below is the
            # useful half; this is so the server side is diagnosable at
            # all.
            fire.l2_start_date = prev
            sys.stderr.write(
                f'[l2_date] {fire_numbe}: apply failed: '
                f'{type(exc).__name__}: {exc}\n')
            traceback.print_exc(file=sys.stderr)
            try:
                fire.console_log.append(
                    f'  L2 date apply failed: {type(exc).__name__}: '
                    f'{exc}')
            except Exception:
                pass
            self._send_json(
                {'error': f'{type(exc).__name__}: {exc}'}, 500)

    def handle_api_progress(self, fire_numbe):
        """Live progress snapshot for a fire currently being mapped.

        Empty object when the fire is not in a running state. The poller
        in the UI uses this to render the stage-aware progress bar.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        # KGC reports its own stages and its own ETA (parsed from the
        # executable's output), so pass that through untouched.
        # _progress_snapshot() reasons about the CLI's stage order and
        # its historical timings; a kgc_* stage is not in that order,
        # so routing it through there produced an empty or meaningless
        # snapshot -- which is why the bar stayed blank while the
        # button still said "Running KGC".
        raw = dict(getattr(fire, 'progress', {}) or {})
        if str(raw.get('stage', '')).startswith('kgc_'):
            snap = raw
        else:
            snap = _progress_snapshot(fire)
        # Always include status so UI can decide whether to hide the bar.
        snap['status'] = fire.status.value
        # Also expose queue context — "you are waiting behind N".
        with state.lock:
            current = (dict(state.current_job)
                       if state.current_job else None)
            waiting = [dict(w) for w in state.waiting_jobs]
        snap['queue_current'] = current
        snap['queue_waiting'] = len(waiting)
        self._send_json(snap)

    def handle_api_fire_abort(self, fire_numbe):
        """Unified cancel — signals whichever job is currently active.

        Routes to rebrush cancel if a class_brush.exe is running, else
        falls through to the serial-mapping cancel semantics. Returns a
        structured summary the UI can trust without knowing the job
        type. Also records ``fire.last_cancel_reason`` for audit.
        """
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        body = self._read_body() or {}
        reason = str(body.get('reason', '') or '').strip()[:500]
        user = getattr(self, '_username', '') or ''
        with state.lock:
            fire.last_cancel_reason = (
                f'{datetime.datetime.now().isoformat(timespec="seconds")}'
                f'|{user}|{reason}' if reason else '')
        _save_fire_state()

        actions = []
        with _rebrush_procs_lock:
            proc = _rebrush_procs.get(fire_numbe)
        if proc is not None:
            try:
                proc.terminate()
                actions.append('rebrush_cancel_requested')
            except Exception:
                pass
        if fire.status == FireStatus.MAPPING:
            fire.serial_canceled = True
            # SIGTERM the CLI so _gpu_lock releases in seconds, not
            # minutes. Worker's cleanup waits on serial_accept_event
            # only when serial_accept_promoted is True (which /abort
            # does not set), so the user-cancel path here does not
            # stall on the event.
            _terminate_serial_proc(fire_numbe)
            actions.append('mapping_cancel_requested')

        if not actions:
            self._send_json(
                {'status': 'idle', 'actions': [],
                 'message': 'No running job on this fire.'}, 200)
            return
        self._send_json({'status': 'cancelling', 'actions': actions})
