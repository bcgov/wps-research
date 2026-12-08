"""Fire-list / per-fire navigation routes (home page, fire page, notes).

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
import signal
import subprocess
import sys
import threading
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


def _list_visible(f) -> bool:
    """Should this fire appear in the list?

    Two rules, in this order:

    1. Work in progress is ALWAYS shown. A fire disappearing the moment
       it starts mapping and reappearing when it finishes makes the list
       untrustworthy, and that is precisely when the user wants to see
       it.
    2. Otherwise, show it unless it was hidden. Deleted fires are not
       here at all -- the record is dropped outright -- so there is no
       third case to reason about.
    """
    try:
        st = getattr(getattr(f, 'status', None), 'value', '')
        if st in ('pending', 'preparing', 'mapping'):
            return True
    except Exception:
        pass
    return not getattr(f, 'hidden', False)



def _purge_web_cache(fire_name: str, why: str) -> None:
    """Delete <out_root>/.web_cache/<fire_name>/ entirely, and say so.

    The preview cache is addressed by the fire's NAME -- the creation
    worker, the cancel handler and every preview reader all derive
    <out_root>/.web_cache/<name> -- so it belongs to whichever fire
    holds that name. When a fire is deleted and another is created
    under the same name, anything left there is inherited: the old
    rectangle's previews, geo.json, stashes, date-coverage sidecars
    and hint masks, all on the OLD grid. Their product keys are
    date-based (l2_d20260923, mrap_p20260923), so a recreated fire
    with the same dates matches them exactly and serves them as its
    own -- which is how a new fire showed one source on its pinned
    grid and the other on its predecessor's footprint.

    Loud on purpose: the removal this replaces used ignore_errors and
    logged nothing, so a directory that survived could not be seen.
    """
    out_root = getattr(state, 'output_root', '') or ''
    if not out_root or not fire_name:
        return
    root = os.path.abspath(os.path.join(out_root, '.web_cache'))
    path = os.path.abspath(os.path.join(root, fire_name))
    # Names are validated at creation (no separators, no '..'), but
    # never let a derived path leave the cache root.
    if os.path.dirname(path) != root:
        sys.stderr.write(
            f'[{why}] {fire_name}: refusing to purge {path} -- not '
            f'directly inside {root}\n')
        return
    # Never raises. Creation calls this after the fire is already in
    # state.fires, so an exception here would leave a fire stuck in
    # PREPARING with no worker; a purge that fails is reported instead.
    try:
        if not os.path.isdir(path):
            return
        n_files = 0
        for _dp, _dn, _fn in os.walk(path):
            n_files += len(_fn)
        shutil.rmtree(path, ignore_errors=True)
        if os.path.isdir(path):
            left = sum(len(_fn) for _dp, _dn, _fn in os.walk(path))
            sys.stderr.write(
                f'[{why}] {fire_name}: could not fully remove its preview '
                f'cache {path}: {left} of {n_files} file(s) remain\n')
        else:
            sys.stderr.write(
                f'[{why}] {fire_name}: removed its preview cache {path} '
                f'({n_files} file(s))\n')
    except Exception as exc:
        sys.stderr.write(
            f'[{why}] {fire_name}: preview cache purge failed at {path}: '
            f'{type(exc).__name__}: {exc}\n')

class FireListRoutes:
    """Fire-list / per-fire navigation routes (home page, fire page, notes)."""


    # -- Page handlers --

    def _nav_links(self):
        """Admin and Logout links for the page header.

        Logout is shown ONLY to an admin: ordinary use needs no login,
        so offering to log out invites people to clear a session they
        do not have. Admin is shown to EVERYONE, because that button is
        how someone reaches the password prompt -- hiding it would
        leave the admin area with no route in.
        """
        is_admin = (getattr(self, '_role', '') == 'admin')
        admin_link = ('<a href="/admin" class="btn" '
                      'style="font-size:11px;padding:3px 10px">'
                      'Admin</a>')
        logout_link = ('<a href="/logout" class="btn btn-secondary" '
                       'style="font-size:11px;padding:3px 10px">'
                       'Logout</a>' if is_admin else '')
        return is_admin, admin_link, logout_link

    def handle_fire_list(self):
        is_admin, admin_link, logout_link = self._nav_links()
        years_sorted = sorted(state.rasters_by_year)
        html = render_template('fire_list.html', {
            'raster_name': os.path.basename(state.raster_path),
            'polygon_name': '(user-drawn bbox)',
            'n_fires': str(len(state.fires)),
            'admin_link': admin_link,
            'logout_link': logout_link,
            'all_years_json': json.dumps(years_sorted),
            'active_year_json': json.dumps(int(state.active_year)),
            'is_admin_json': json.dumps(bool(is_admin)),
        })
        self._send_html(html)

    def handle_fire_page(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_html('Fire not found', 404)
            return
        fire = state.fires[fire_numbe]
        # Clear the "new" badge here rather than relying on the
        # fire-list's onclick fire-and-forget fetch — page navigation
        # often cancels that request before it lands, leaving the badge
        # stuck on. Rendering this page is unambiguous proof the user
        # opened the fire.
        if getattr(fire, 'is_new', False):
            with state.lock:
                fire.is_new = False
            threading.Thread(
                target=_save_fire_state, daemon=True).start()
        html = render_template('fire_mapping.html', {
            'logout_link': self._nav_links()[2],
            'fire_numbe': fire_numbe,
            'fire_numbe_json': json.dumps(fire_numbe),
            'fire_year': str(fire.fire_year),
            'fire_size_ha': str(fire.fire_size_ha),
            'fire_status': fire.status.value,
            'auto_refresh_l2_json': json.dumps(
                bool(getattr(fire, 'auto_refresh_l2', False))),
            # Split state, known at render time.
            #
            # It used to be applied only after /prepare returned, so a
            # fire saved in split mode drew one wide pane first and
            # then jumped to two. The server has the fire in hand here;
            # saying so up front costs nothing and the layout is right
            # from the first paint.
            # true / false as saved, or null when never chosen -- so the
            # page can tell "unsplit on purpose" from "no preference".
            'split_at_load': json.dumps(
                (getattr(fire, 'ui_state', None) or {}).get('split')
                if isinstance((getattr(fire, 'ui_state', None)
                               or {}).get('split'), bool) else None),
            'padding': str(state.padding),
            'sample_rate': str(state.sample_rate),
            'min_samples': str(state.min_samples),
            'max_samples': str(state.max_samples),
        })
        self._send_html(html)

    # -- API handlers --

    @staticmethod
    def _build_progress_for(name):
        """{done,total,current} while this fire has queued builds."""
        try:
            job = (getattr(state, 'product_builds', None) or {}).get(name)
            if not job or not job.get('running'):
                return None
            return {'done': int(job.get('done', 0)),
                    'total': int(job.get('total', 0)),
                    'current': str(job.get('current', '') or '')}
        except Exception:
            return None

    def _top_up_missing_sizes(self):
        """Fill in a zero size when the layer has one now.

        A fire created before its perimeter was published starts at 0,
        and only a restart would have corrected it. This costs a dict
        lookup per zero-sized fire against the already-loaded overlay,
        and never overwrites a non-zero value.
        """
        try:
            from ..bcws import bcws_area_ha
            changed = 0
            for fire in list(state.fires.values()):
                if float(getattr(fire, 'fire_size_ha', 0) or 0) > 0:
                    continue
                ha = bcws_area_ha(state, fire.fire_numbe)
                if ha and ha > 0:
                    fire.fire_size_ha = round(float(ha), 2)
                    changed += 1
                    sys.stderr.write(
                        '[bcws] %s: perimeter area %.2f ha (was 0)\n'
                        % (fire.fire_numbe, fire.fire_size_ha))
            if changed:
                from ..persistence import _save_fire_state
                _save_fire_state()
        except Exception as exc:
            sys.stderr.write(f'[bcws] size top-up failed: {exc}\n')

    def handle_api_orphans(self):
        """Stack sets on disk that belong to no fire that still exists.

        A report, not a sweep: deleting a fire has never removed its
        imagery, so these accumulate. Nothing is removed until the
        purge endpoint is called with explicit prefixes.
        """
        try:
            from ..durable import orphan_stack_sets
            sets = orphan_stack_sets(state)
            total = sum(s['bytes'] for s in sets)
            self._send_json({
                'orphans': [{'prefix': s['prefix'], 'files': s['files'],
                             'mb': round(s['bytes'] / 1048576, 1),
                             'newest': s['newest']} for s in sets],
                'total_mb': round(total / 1048576, 1),
            })
        except Exception as exc:
            sys.stderr.write(f'[orphans] listing failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_orphans_purge(self):
        """Delete named orphan sets. Never called automatically."""
        body = self._read_body()
        if body is None:
            return
        prefixes = [p for p in (body.get('prefixes') or [])
                    if isinstance(p, str) and re.fullmatch(
                        r'[A-Za-z0-9_.-]+_[0-9a-fA-F]{6,}', p)]
        if not prefixes:
            self._send_json({'error': 'no prefixes named'}, 400)
            return
        try:
            from ..durable import purge_orphan_stack_sets
            self._send_json(purge_orphan_stack_sets(state, prefixes))
        except Exception as exc:
            sys.stderr.write(f'[orphans] purge failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_mirror_status(self):
        """State of the Sentinel-2 mirror metadata index (for the list)."""
        try:
            from .. import s2_mirror
            self._send_json(s2_mirror.status())
        except Exception as exc:
            sys.stderr.write(f'[mirror] status failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_mirror_metadata_query(self):
        """Queue listing and cloud reads for every BC scene on the
        mirror back to the floor date, at the lowest priority."""
        try:
            from .. import s2_mirror
            if not s2_mirror.index_root():
                self._send_json({'error': 'mirror index not '
                                          'initialised'}, 503)
                return
            self._send_json(s2_mirror.start_crawl())
        except Exception as exc:
            sys.stderr.write(f'[mirror] metadata query failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_mirror_auto_update(self):
        """Turn the persistent "auto-update metadata" setting on/off."""
        body = self._read_body()
        if body is None:
            return
        on = body.get('on') if isinstance(body, dict) else None
        if not isinstance(on, bool):
            self._send_json({'error': '"on" must be true or false'}, 400)
            return
        try:
            from .. import s2_mirror
            if not s2_mirror.index_root():
                self._send_json({'error': 'mirror index not '
                                          'initialised'}, 503)
                return
            self._send_json(s2_mirror.set_auto_update(on))
        except Exception as exc:
            sys.stderr.write(f'[mirror] auto-update failed: {exc}\n')
            self._send_json({'error': str(exc)}, 500)

    def handle_api_fires(self):
        self._top_up_missing_sizes()
        _now = time.time()
        with state.lock:
            fires = [
                {
                    'fire_numbe': f.fire_numbe,
                    # Dated-product builds running for this fire.
                    #
                    # Surfaced on the list so an operator who started a
                    # batch and walked away can see it is still going,
                    # rather than having to reopen the fire to find out.
                    'building': self._build_progress_for(f.fire_numbe),
                    # Creation time doubles as a cache generation: a
                    # fire recreated under a name that was deleted is a
                    # different fire, and must not be shown the old
                    # one's cached imagery.
                    'created_at': float(getattr(f, 'created_at', 0) or 0),
                    'fire_year': f.fire_year,
                    'fire_size_ha': f.fire_size_ha,
                    'status': f.status.value,
                    'auto_refresh_l2': bool(
                        getattr(f, 'auto_refresh_l2', False)),
                    'previously_accepted': f.previously_accepted,
                    'previously_accepted_agreement_pct': (
                        f.previously_accepted_agreement_pct),
                    'agreement_pct': f.agreement_pct,
                    'ml_area_ha': f.ml_area_ha,
                    'notes': f.notes,
                    'has_override': bool(
                        getattr(f, 'recommended_override', None)),
                    'is_new': bool(getattr(f, 'is_new', False)),
                    'error_msg': f.error_msg,
                    # The readable name ("Reading Sentinel-2 data"),
                    # falling back to the internal key so an older
                    # progress dict still shows something.
                    'sub_stage': ((f.progress.get('stage_label')
                                   or f.progress.get('stage', ''))
                                  if f.progress else ''),
                    'sub_stage_idx': (f.progress.get('stage_idx', 0)
                                      if f.progress else 0),
                    'sub_stage_total': (f.progress.get('total_stages', 0)
                                        if f.progress else 0),
                    'sub_stage_detail': (f.progress.get('detail', '')
                                         if f.progress else ''),
                    'sub_stage_kind': (f.progress.get('kind', '')
                                       if f.progress else ''),
                    # ETA, elapsed and time-since-last-change, so the
                    # list can say how long is left and flag a job that
                    # has stopped progressing.
                    'eta_s': (f.progress.get('eta_s')
                              if f.progress else None),
                    'progress_fraction': (f.progress.get('fraction')
                                          if f.progress else None),
                    # Computed NOW, not when the last stage message
                    # happened to be written. A long step with no
                    # callbacks (reading a large zip) left this frozen
                    # at whatever it was, so the list showed "0s
                    # elapsed" for minutes.
                    'elapsed_s': (
                        max(0.0, _now - float(f.progress['started_at']))
                        if (f.progress and f.progress.get('started_at'))
                        else (f.progress.get('elapsed_s')
                              if f.progress else None)),
                    'last_change_at': (f.progress.get('last_change_at')
                                       if f.progress else None),
                    'progress_fraction': (f.progress.get('fraction')
                                          if f.progress else None),
                    'created_at': float(getattr(f, 'created_at', 0) or 0),
                }
                for f in state.fires.values()
                if _list_visible(f)
            ]
        # Newest first. Fires with no timestamp on record sort last
        # rather than jumping to the top.
        fires.sort(key=lambda d: d.get('created_at', 0) or 0,
                   reverse=True)
        self._send_json(fires)

    def handle_api_notes(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        body = self._read_body()
        if body is None:
            return
        state.fires[fire_numbe].notes = body.get('notes', '')
        _save_notes()
        self._send_json({'status': 'saved'})

    _VALID_FN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_. -]*$')

    def handle_api_remove(self, fire_numbe):
        # No admin gate.
        #
        # Ordinary use needs no login now, so `_role` is empty for
        # everyone browsing normally and this returned 403 to every
        # delete anyone attempted. The client discarded the response
        # and navigated away, so the fire simply reappeared with no
        # error shown -- which is exactly what was reported, three
        # times, while the actual deletion code was never reached.
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        # Refuse to hide a fire while a worker is actively using its
        # cache_dir — removing the cache out from under the running
        # subprocess causes spurious failures.
        if fire.status in (FireStatus.MAPPING, FireStatus.PREPARING):
            self._send_json(
                {'error': f'Cannot remove while {fire.status.value}'}, 409)
            return
        # Drop the .web_cache/<FIRE>/ directory so memory doesn't leak
        # on hide/unhide cycles. The canonical output dir (if the fire
        # was accepted) is preserved separately. Re-preparing on unhide
        # will rebuild the cache from scratch.
        cache_dir = fire.cache_dir
        with state.lock:
            fire.hidden = True
            # Durable: survives the reload that re-keys state.fires.
            fire.removed = True
            fire.cache_dir = ''
            fire.crop_bin = ''
            fire.hint_bin = ''
            fire.perim_bin = ''
            fire.viirs_bin = ''
            fire.available_views = []
            fire.last_comparison = ''
        if cache_dir and os.path.isdir(cache_dir):
            try:
                shutil.rmtree(cache_dir, ignore_errors=True)
            except Exception:
                pass
        # And the cache at the path this NAME resolves to.
        #
        # fire.cache_dir is empty on a record recovered from disk, so
        # the block above can do nothing at all -- and the next fire
        # created under this name then inherits every preview, stash
        # and geo.json of this one, on this one's grid.
        _purge_web_cache(fire_numbe, 'remove')

        # Purge what THIS RECORD owns -- identified by the paths the
        # record itself holds, never by its name.
        #
        # A name is not an identity: the same name can be used again
        # later, and an earlier fire may already have written results
        # under it. Globbing on the name would delete another fire's
        # work. Every path below is either recorded on the FireInfo or
        # derived from one that is, so nothing outside this record's
        # own artifacts can be reached.
        removed, skipped = [], []

        def _rm(path):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                    removed.append(path)
                elif os.path.isfile(path):
                    os.remove(path)
                    removed.append(path)
            except OSError:
                pass

        # Paths the record holds directly.
        own = [getattr(fire, a, '') for a in
               ('crop_bin', 'hint_bin', 'viirs_bin', 'perim_bin')]

        # Files derived from this record's AOI stack: the band-selected
        # and scaled copies, and kgc's memoised tables. All share the
        # stack's stem, which embeds a per-AOI hash, so this cannot
        # reach another fire's stack.
        # Stop any background product builds for this fire FIRST.
        #
        # A queued batch keeps building after the delete, writing
        # stacks under the same identity hash -- so the purge below
        # removes the files and the build then recreates them, and a
        # fire made later under the same name inherits them. Clearing
        # the queue makes the purge final.
        try:
            jobs = getattr(state, 'product_builds', None) or {}
            job = jobs.get(fire_numbe)
            if job:
                with state.lock:
                    left = len(job.get('queue') or [])
                    job['queue'] = []
                    job['cancelled'] = True
                if left:
                    sys.stderr.write(
                        f'[remove] {fire_numbe}: cancelled {left} '
                        f'queued build(s)\n')
                jobs.pop(fire_numbe, None)
        except Exception as exc:
            sys.stderr.write(f'[remove] build cancel: {exc}\n')

        # Prepared download archives, which are named after the fire.
        # Left behind, a recreated fire with a matching signature could
        # be served the old fire's products.
        try:
            from ..delivery import cache_dir_for
            _dc = cache_dir_for(state.output_root)
            if _dc and os.path.isdir(_dc):
                _n = 0
                for f in glob.glob(os.path.join(_dc,
                                                f'{fire_numbe}__*.zip')):
                    try:
                        os.remove(f)
                        _n += 1
                    except OSError:
                        pass
                if _n:
                    sys.stderr.write(
                        f'[remove] {fire_numbe}: dropped {_n} cached '
                        f'download archive(s)\n')
        except Exception as exc:
            sys.stderr.write(f'[remove] download cache: {exc}\n')

        # The MANIFEST first: the authoritative list of this fire's
        # own files. Everything below is a safety net for anything
        # created before the manifest existed, or by a path that forgot
        # to record itself.
        try:
            from ..manifest import purge as _mpurge, sync_from_disk
            try:
                sync_from_disk(fire, state)
            except Exception:
                pass
            _mpurge(fire)
        except Exception as exc:
            sys.stderr.write(f'[remove] manifest purge: {exc}\n')

        # Purge by IDENTITY second, regardless of crop_bin.
        #
        # Everything below hangs off the stack this fire is pointing
        # at, so a fire in the error state -- which by definition has
        # no crop_bin -- had nothing removed at all. Recreating that ID
        # afterwards found every old product still on the ramdisk and
        # in the durable store, and offered them in the selector as
        # though they belonged to the new AOI.
        #
        # The identity hash is derived from the fire's name and the
        # instance key, so this matches this fire's files and no other.
        try:
            from ..aoi_stack import (RAM_DIR, aoi_identity_hash,
                                     sanitize_identifier)
            _inst0 = getattr(state, 'shared_root', '') or ''
            _safe0 = sanitize_identifier(fire_numbe)
            _h0 = aoi_identity_hash(fire_numbe, _inst0)
            _roots = [RAM_DIR]
            try:
                from ..durable import store_dir
                _sd0 = store_dir()
                if _sd0:
                    _roots.append(_sd0)
            except Exception:
                pass
            _gone = 0
            for _root in _roots:
                if not _root or not os.path.isdir(_root):
                    continue
                # The stacks AND the fire's pinned footprint.
                #
                # aoi_grid_<safe>_<hash>.json does not match
                # '*_stack_...', so it used to outlive the fire. Since
                # the identity hash is derived from the fire NUMBER,
                # recreating a fire with the same number inherited the
                # deleted one's footprint: every product was then built
                # on a dead fire's grid and rejected by the products
                # scan for not matching the new rectangle -- which is
                # why a freshly created fire could show no MRAP
                # composite even though one had just been built.
                _pats = [f'*_stack_{_safe0}_{_h0}*',
                         f'aoi_grid_{_safe0}_{_h0}.json']
                for _pat in _pats:
                    for f in glob.glob(os.path.join(_root, _pat)):
                        try:
                            if os.path.isdir(f):
                                shutil.rmtree(f, ignore_errors=True)
                            else:
                                os.remove(f)
                            _gone += 1
                        except OSError as exc:
                            sys.stderr.write(
                                f'[remove] {os.path.basename(f)}: '
                                f'{exc}\n')
            # Clustering work directories are NOT matched by name.
            #
            # 'kgc_K51490_*' also matches 'kgc_K51490_ash_...', and so
            # does 'kgc_K51490_[0-9a-f]*' -- the 'a' of "ash" is a hex
            # digit. Deleting one fire would have destroyed another's
            # clustering work. Ownership is decided further below by
            # reading each directory's .stack marker and comparing it
            # with THIS fire's stacks, which is the only test that
            # cannot be fooled by a name that merely starts the same
            # way. The manifest covers them too.
            if _gone:
                sys.stderr.write(
                    f'[remove] {fire_numbe}: purged {_gone} file(s) by '
                    f'identity ({_safe0}_{_h0})\n')
        except Exception as exc:
            sys.stderr.write(f'[remove] identity purge: {exc}\n')

        stack = getattr(fire, 'crop_bin', '') or ''
        if stack:
            stem = os.path.splitext(stack)[0]
            for pat in (stem + '_*.bin', stem + '_*.hdr',
                        stack + '.kgc_*', stem + '.kgc_*',
                        stack + '.kgc_backend', stem + '.hdr'):
                for f in glob.glob(pat):
                    own.append(f)
            own.append(stack)
            # kgc work directories are keyed on the fire and the stack
            # path, so match on the stack's hash rather than the name.
            try:
                from ..aoi_stack import RAM_DIR

                # Every AOI stack this fire owns, including one per L2
                # start date.
                #
                # The path-derived purge above only catches the stack
                # currently pointed at by crop_bin; a composite built
                # for an earlier date has a different post-date prefix
                # AND a '_l2_d<date>' suffix, so it survived and sat on
                # the ramdisk after the fire was gone.
                #
                # The identity hash is derived from this fire's name and
                # the instance key, and names are unique among live
                # fires, so this cannot reach another fire's stack.
                try:
                    from ..aoi_stack import (aoi_identity_hash,
                                             sanitize_identifier)
                    inst = getattr(state, 'shared_root', '') or ''
                    _safe = sanitize_identifier(fire_numbe)
                    _h = aoi_identity_hash(fire_numbe, inst)
                    for f in glob.glob(os.path.join(
                            RAM_DIR, f'*_stack_{_safe}_{_h}*')):
                        own.append(f)
                    # The durable copies too, or the next start-up
                    # restores everything this delete just removed and
                    # the fire's old dated products reappear in the
                    # selector. Deleting means starting fresh.
                    try:
                        from ..durable import store_dir
                        _sd = store_dir()
                        if _sd and os.path.isdir(_sd):
                            for f in glob.glob(os.path.join(
                                    _sd, f'*_stack_{_safe}_{_h}*')):
                                own.append(f)
                    except Exception as exc:
                        sys.stderr.write(
                            f'[remove] durable purge: {exc}\n')
                except Exception as exc:
                    sys.stderr.write(
                        f'[remove] stack purge: {exc}\n')
                tag = os.path.basename(stem)
                for d in glob.glob(os.path.join(RAM_DIR, 'kgc_*')):
                    marker = os.path.join(d, '.stack')
                    keep = False
                    try:
                        with open(marker, encoding='utf-8') as fh:
                            keep = (fh.read().strip() == stack)
                    except OSError:
                        # No marker: fall back to the stack stem, which
                        # contains the per-AOI hash.
                        keep = tag in os.path.basename(d)
                    if keep:
                        own.append(d)
            except Exception as exc:
                sys.stderr.write(f'[remove] ramdisk scan: {exc}\n')

        for pth in own:
            if pth:
                _rm(pth)

        # Accepted results: ONLY the directory this record wrote. If it
        # never accepted anything, a directory bearing its name belongs
        # to a different fire and is left alone.
        acc = getattr(fire, 'accepted_dir', '') or ''
        if acc and os.path.isdir(acc):
            _rm(acc)
        elif state.output_root:
            cand = os.path.join(state.output_root, fire_numbe)
            if os.path.isdir(cand):
                skipped.append(cand)

        # Registries keyed on the name, for this record only.
        with state.lock:
            # Drop any queued work for this fire. A job left in the
            # queue still runs, still finishes, and still pushes a
            # completion notification -- for a fire the user deleted,
            # which is where the phantom update messages came from.
            try:
                before = len(state.waiting_jobs)
                state.waiting_jobs[:] = [
                    w for w in state.waiting_jobs
                    if (w or {}).get('fire_numbe') != fire_numbe]
                dropped = before - len(state.waiting_jobs)
                if dropped:
                    sys.stderr.write(
                        f'[remove] {fire_numbe}: dropped {dropped} '
                        f'queued job(s)\n')
            except Exception as exc:
                sys.stderr.write(f'[remove] queue purge: {exc}\n')

            # Its per-product state notes go with it too.
            #
            # They are keyed by fire NUMBER, which is free for reuse
            # the instant this record goes, so a note left behind is
            # read as the next fire of that name -- which is how a
            # newly created fire showed 'withheld' rows describing the
            # deleted one's products.
            try:
                from ..prepare import forget_fire_product_states
                _ns = forget_fire_product_states(fire_numbe)
                if _ns:
                    sys.stderr.write(
                        f'[remove] {fire_numbe}: dropped {_ns} '
                        f'product state note(s)\n')
            except Exception as exc:
                sys.stderr.write(f'[remove] state notes: {exc}\n')

            # Its pending messages go with it. A completion notice for
            # a fire that no longer exists cannot be acted on and only
            # confuses whoever opens the list next.
            try:
                from ..notifications import drop_notifications_for_fire
                gone = drop_notifications_for_fire(fire_numbe)
                if gone:
                    sys.stderr.write(
                        f'[remove] {fire_numbe}: dropped {gone} '
                        f'pending notification(s)\n')
            except Exception as exc:
                sys.stderr.write(f'[remove] notification purge: '
                                 f'{exc}\n')

            for attr in ('viirs_jobs', 'viirs_subprocs'):
                d = getattr(state, attr, None)
                if isinstance(d, dict):
                    d.pop(fire_numbe, None)
            # Drop the record outright and note the name in the
            # graveyard.
            #
            # Keeping a tombstone RECORD meant two entries shared a
            # fire_numbe once the name was reused, and the deleted one's
            # flags were applied to the live fire. There is nothing left
            # to keep -- the products are purged -- so the record goes
            # and only the name is remembered.
            state.fires.pop(fire_numbe, None)
            try:
                state.deleted_fires[fire_numbe] = time.time()
            except Exception:
                state.deleted_fires = {fire_numbe: time.time()}

        sys.stderr.write(
            f'[remove] {fire_numbe}: purged {len(removed)} path(s) '
            f'belonging to this record; the name is free for reuse\n')
        for pth in removed[:25]:
            sys.stderr.write(f'[remove]   removed {pth}\n')
        for pth in skipped:
            sys.stderr.write(
                f'[remove]   KEPT {pth} -- this record never accepted '
                f'anything, so that directory is another fire\'s\n')

        _save_fire_state()
        self._send_json({'status': 'removed', 'purged': len(removed),
                         'kept': len(skipped)})

    def handle_api_unhide(self, fire_numbe):
        if getattr(self, '_role', '') != 'admin':
            self._send_json({'error': 'Admin only'}, 403)
            return
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        state.fires[fire_numbe].hidden = False
        _save_fire_state()
        self._send_json({'status': 'restored'})

    def handle_api_fires_hidden(self):
        """Return list of hidden fires (for admin restore UI)."""
        if getattr(self, '_role', '') != 'admin':
            self._send_json({'error': 'Admin only'}, 403)
            return
        fires = [
            {
                'fire_numbe': f.fire_numbe,
                'fire_year': f.fire_year,
                'fire_size_ha': f.fire_size_ha,
                'status': f.status.value,
            }
            for f in state.fires.values()
            if f.hidden and not getattr(f, 'removed', False)
        ]
        self._send_json(fires)

    # ====================================================================
    # VIIRS-web: new fire creation (bbox + dates → background prepare)
    # ====================================================================

    def handle_new_fire_page(self):
        """Render the bbox-drawing UI bound to the active year."""
        is_admin = (getattr(self, '_role', '') == 'admin')
        years_sorted = sorted(state.rasters_by_year)
        active = int(state.active_year)
        html = render_template('new_fire.html', {
            'logout_link': self._nav_links()[2],
            'active_year': str(active),
            'all_years_json': json.dumps(years_sorted),
            'active_year_json': json.dumps(active),
            'is_admin_json': json.dumps(bool(is_admin)),
            'multi_year_json': json.dumps(len(years_sorted) > 1),
        })
        self._send_html(html)

    def _resolve_year(self, y):
        try:
            yi = int(y)
        except (TypeError, ValueError):
            return None
        return yi if yi in state.rasters_by_year else None

    def handle_api_year_overview_png(self, y):
        yi = self._resolve_year(y)
        if yi is None:
            self._send_json({'error': 'unknown year'}, 404)
            return
        path = state.overview_png_by_year.get(yi)
        if not path or not os.path.isfile(path):
            self._send_json({'error': 'overview not generated'}, 404)
            return
        self._send_file(path, media_type='image/png', cache_seconds=86400)

    def handle_api_year_overview_low_png(self, y):
        """Low-resolution pyramid level (2000px tall).

        Served to the new-fire page first so the map can become
        interactive well before the full-size overview arrives."""
        yi = self._resolve_year(y)
        if yi is None:
            self._send_json({'error': 'unknown year'}, 404)
            return
        path = state.overview_low_png_by_year.get(yi)
        if not path or not os.path.isfile(path):
            # Fall back to the full-size overview so the page still
            # works if the low level somehow was not generated.
            path = state.overview_png_by_year.get(yi)
        if not path or not os.path.isfile(path):
            self._send_json({'error': 'overview not generated'}, 404)
            return
        self._send_file(path, media_type='image/png', cache_seconds=86400)

    def handle_api_year_overview_meta(self, y):
        yi = self._resolve_year(y)
        if yi is None:
            self._send_json({'error': 'unknown year'}, 404)
            return
        path = state.overview_meta_by_year.get(yi)
        if not path or not os.path.isfile(path):
            self._send_json({'error': 'overview meta not generated'}, 404)
            return
        try:
            with open(path, encoding='utf-8') as f:
                raw = f.read()
            meta = json.loads(raw)
        except Exception as exc:
            self._send_json({'error': f'parse failed: {exc}'}, 500)
            return
        meta['max_aoi_fraction'] = state.max_aoi_fraction

        # Build an ETag from the file's mtime+size so browsers can
        # use a conditional GET (If-None-Match) and get a 304 when
        # the stack file hasn't changed — avoiding a full JSON round-
        # trip on every page load / window-switch.
        try:
            st = os.stat(path)
            etag = f'"{st.st_mtime_ns}-{st.st_size}"'
        except OSError:
            etag = None

        if etag:
            client_etag = self.headers.get('If-None-Match', '')
            if client_etag == etag:
                self.send_response(304)
                self.send_header('ETag', etag)
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                return

        body = json.dumps(meta).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        if etag:
            self.send_header('ETag', etag)
        self.end_headers()
        self.wfile.write(body)

    def handle_api_tiles_overlay(self):
        """Sentinel-2 tile grid for the province view, in native CRS.

        Cached in-process after the first build: the grid is 159 fixed
        rectangles that never change, so rebuilding it per request would
        be pure waste.
        """
        cached = getattr(state, '_tiles_overlay_cache', None)
        if cached is not None:
            self._send_json(cached)
            return
        try:
            from osgeo import ogr, osr
            from ..l2_recent import TILES_SHP, normalize_tile_id
            raster = state.rasters_by_year.get(state.active_year) \
                or state.raster_path
            from osgeo import gdal
            ds_r = gdal.Open(raster, gdal.GA_ReadOnly)
            proj = ds_r.GetProjection() if ds_r else ''
            ds_r = None

            dst = osr.SpatialReference()
            dst.ImportFromWkt(proj)
            ds = ogr.Open(TILES_SHP)
            if ds is None:
                self._send_json({'tiles': []})
                return
            layer = ds.GetLayer()
            src = layer.GetSpatialRef()
            try:
                dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                if src is not None:
                    src.SetAxisMappingStrategy(
                        osr.OAMS_TRADITIONAL_GIS_ORDER)
            except AttributeError:
                pass
            ct = (None if src is None or src.IsSame(dst)
                  else osr.CoordinateTransformation(src, dst))
            out = []
            for feat in layer:
                g = feat.GetGeometryRef()
                if g is None:
                    continue
                # Densify in WGS84 before reprojecting: a tile edge is
                # curved in Albers, so a 4-corner ring draws the line
                # a couple of hundred metres off (see fire_overlays).
                g = g.Clone()
                try:
                    g.Segmentize(0.02)
                except Exception:
                    pass
                if ct is not None:
                    try:
                        g.Transform(ct)
                    except Exception:
                        continue
                if not g.GetGeometryCount():
                    continue
                ring = g.GetGeometryRef(0)
                pts = [list(ring.GetPoint_2D(i))
                       for i in range(ring.GetPointCount())]
                nm = (feat.GetField('Name')
                      if feat.GetFieldIndex('Name') >= 0 else None)
                if not nm and feat.GetFieldIndex('Row_Labels') >= 0:
                    nm = feat.GetField('Row_Labels')
                out.append({'name': normalize_tile_id(nm or ''),
                            'ring': pts})
            ds = None
            payload = {'tiles': out}
            state._tiles_overlay_cache = payload
            self._send_json(payload)
        except Exception as exc:
            self._send_json({'error': str(exc)}, 500)

    def handle_api_bcws_overlay(self):
        """Return the cached BCWS current-fire points/polygons overlay
        (already reprojected into the active raster's native CRS), or
        an empty overlay if it's never been downloaded yet -- this is
        a read of whatever's cached, not a trigger to fetch."""
        from ..bcws import load_bcws_overlay
        overlay = load_bcws_overlay(state)
        if overlay is None:
            self._send_json({'points': [], 'polygons': [],
                              'updated_at': None})
            return
        self._send_json(overlay)

    def handle_api_viirs_overlay(self):
        """Return the cached, deduplicated VIIRS accumulated-detections
        overlay for the active year (already reprojected into the
        active raster's native CRS), or an empty overlay if the
        accumulation hasn't run yet."""
        from .. import year_viirs
        overlay = year_viirs.load_viirs_overlay(state)
        self._send_json(overlay)

    def handle_api_bcws_refresh(self):
        """Admin-only: download the latest BCWS current-fire points +
        polygons from data.gov.bc.ca, reproject into the active
        raster's CRS, and cache. Synchronous -- a few small zips, this
        is a few-seconds operation, not a background job."""
        if getattr(self, '_role', '') != 'admin':
            self._send_json({'error': 'admin only'}, 403)
            return
        from ..bcws import refresh_bcws_overlay
        try:
            overlay = refresh_bcws_overlay(state)
            # The sizes come from this layer, so refresh them in the
            # same breath -- otherwise the button updates the overlay
            # while the list keeps yesterday's areas.
            try:
                from ..bcws import refresh_fire_sizes
                _sz = refresh_fire_sizes(state)
                sys.stderr.write(
                    '[bcws] sizes after manual refresh: %d updated, '
                    '%d unchanged, %d not in the layer\n'
                    % (_sz['updated'], _sz['unchanged'], _sz['absent']))
            except Exception as _exc:
                sys.stderr.write(
                    f'[bcws] size refresh failed: {_exc}\n')
        except Exception as exc:
            self._send_json({'error': f'BCWS refresh failed: {exc}'}, 500)
            return
        self._send_json({
            'status': 'ok',
            'updated_at': overlay['updated_at'],
            'n_points': overlay['n_points'],
            'n_polygons': overlay['n_polygons'],
        })

    def handle_api_fire_create(self):
        from ..validation import (
            _validate_fire_name, _validate_bbox, _validate_date_range,
        )
        from ..state import FireInfo, FireStatus
        from ..viirs_worker import submit_fire

        body = self._read_body()
        if body is None:
            return

        errors = []
        # Year
        year_raw = body.get('year', state.active_year)
        try:
            year = int(year_raw)
        except (TypeError, ValueError):
            errors.append({'field': 'year', 'message': 'year must be an integer'})
            year = None
        if year is not None and year not in state.rasters_by_year:
            errors.append({'field': 'year', 'message': f'unknown year {year}'})
            year = None

        # Name
        name_raw = body.get('name', '')
        # Removed fires do not hold their names. They are kept only so
        # the record exists; their products are gone.
        existing = list(state.fires.keys())
        try:
            name = _validate_fire_name(name_raw, existing_names=existing)
        except ValueError as exc:
            errors.append({'field': 'name', 'message': str(exc)})
            name = None

        # Bbox in raster CRS
        meta_path = (state.overview_meta_by_year.get(year)
                     if year is not None else None)
        meta = None
        if meta_path and os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding='utf-8') as f:
                    meta = json.loads(f.read())
            except Exception:
                meta = None

        bbox_clipped = None
        if year is not None and meta is not None:
            try:
                raster_extent = tuple(meta['extent_native'])
                bbox_clipped = _validate_bbox(
                    body.get('bbox_native'), raster_extent)
            except ValueError as exc:
                errors.append({'field': 'bbox_native',
                               'message': str(exc)})
            except Exception as exc:
                errors.append({'field': 'bbox_native',
                               'message': f'invalid bbox: {exc}'})

        # Dates
        start_raw = body.get('start', '')
        end_raw = body.get('end', '')
        default_start = (meta or {}).get('default_start', '') or ''
        default_end = (meta or {}).get('default_end', '') or ''
        date_pair = None
        try:
            date_pair = _validate_date_range(
                start_raw, end_raw,
                default_start=default_start,
                default_end=default_end)
        except ValueError as exc:
            errors.append({'field': 'dates', 'message': str(exc)})

        if errors:
            self._send_json({'errors': errors}, 400)
            return

        # Reproject bbox to WGS84 for the LAADS URL
        from ..overview import _bbox_to_wgs84
        try:
            bbox_wgs84 = _bbox_to_wgs84(
                meta['crs_wkt'], *bbox_clipped)
        except Exception as exc:
            self._send_json(
                {'errors': [{'field': 'bbox_native',
                             'message': f'WGS84 reproject failed: {exc}'}]},
                400)
            return
        if bbox_wgs84[2] <= bbox_wgs84[0] or bbox_wgs84[3] <= bbox_wgs84[1]:
            self._send_json(
                {'errors': [{'field': 'bbox_native',
                             'message': 'bbox crosses antimeridian or is '
                                        'degenerate after reprojection'}]},
                400)
            return

        start_date, end_date = date_pair

        # Atomic add under state.lock; refuse if name reappears in race.
        with state.lock:
            if any(f.lower() == name.lower() for f in state.fires.keys()):
                self._send_json(
                    {'errors': [{'field': 'name',
                                 'message': 'Fire name already in use'}]},
                    409)
                return
            fire = FireInfo(
                fire_numbe=name,
                fire_year=year,
                fire_size_ha=0.0,
                status=FireStatus.PREPARING,
                perimeter_type='viirs',
            )
            fire.bbox_native = tuple(float(v) for v in bbox_clipped)
            fire.created_at = time.time()
            # New incidents keep their L2 product current (local zips
            # and the AWS mirror). Incidents created before the setting
            # existed load with it off.
            fire.auto_refresh_l2 = True
            # Its BCWS perimeter area, now.
            #
            # The size refresh runs at start-up, so a fire created
            # afterwards showed 0.00 ha until the next restart -- which
            # is what a freshly created fire always looks like.
            try:
                from ..bcws import bcws_area_ha
                _ha = bcws_area_ha(state, name)
                if _ha is not None:
                    fire.fire_size_ha = round(float(_ha), 2)
                    sys.stderr.write(
                        '[bcws] %s: perimeter area %.2f ha at creation\n'
                        % (name, fire.fire_size_ha))
                else:
                    sys.stderr.write(
                        '[bcws] %s: not in the current perimeter layer; '
                        'size stays 0 until it appears\n' % name)
            except Exception as _bexc:
                sys.stderr.write(
                    f'[bcws] {name}: size lookup failed: {_bexc}\n')
            fire.bbox_wgs84 = tuple(float(v) for v in bbox_wgs84)
            fire.viirs_start_date = start_date.isoformat()
            fire.viirs_end_date = end_date.isoformat()
            import threading as _t
            fire.cancel_event = _t.Event()
            # The name is being reused, so it is no longer deleted.
            # Leaving it in the graveyard would stop the on-disk
            # scan ever reconstructing THIS fire.
            try:
                (state.deleted_fires or {}).pop(name, None)
            except Exception:
                pass
            state.fires[name] = fire

        # A new fire starts with an EMPTY preview cache.
        #
        # Anything already at .web_cache/<name> belongs to an earlier
        # fire of the same name -- removed, cancelled or crashed -- and
        # is on THAT fire's grid. Left in place it is served as this
        # fire's imagery until each file happens to be overwritten, and
        # the ones that never are (a failed render, a view this fire
        # has not produced yet) stay on the old footprint for good.
        # Cleared here, before the preview seed below writes into it
        # and before the worker starts.
        _purge_web_cache(name, 'create')
        # Nor any per-product notes or deletion records kept in memory
        # under this name by a predecessor.
        try:
            from ..prepare import forget_fire_product_states
            forget_fire_product_states(name)
        except Exception:
            pass

        # Record the fire's authoritative grid NOW, from the rectangle as
        # it falls on the province-wide pre-imagery layer -- before any
        # product exists. Every product of this fire, whichever source
        # and date, is cut to exactly this grid (aoi_stack.pin_aoi_grid).
        # A failure here is reported, not fatal: the first build pins the
        # grid from the same layer the same way.
        try:
            from ..aoi_stack import pin_aoi_grid
            pin_aoi_grid(name, fire.bbox_native,
                         instance_key=getattr(state, 'shared_root', '')
                         or '', why='recorded at creation')
        except Exception as exc:
            sys.stderr.write(
                f'[create] {name}: could not record the AOI grid at '
                f'creation ({exc}); the first build will record it\n')

        # If the user previewed before confirming, seed cache_dir with
        # the cumulative shapefile so the worker skips accumulate (the
        # dominant cost). The seed is only honoured when the request's
        # year + dates + bbox match the preview's persisted meta.json
        # exactly — otherwise fire creation falls back to a full
        # accumulate, no questions asked.
        preview_id = body.get('preview_id', '') or ''
        if (preview_id and isinstance(preview_id, str)
                and re.fullmatch(r'[A-Za-z0-9_-]+', preview_id)):
            try:
                self._seed_cache_from_preview(
                    name, preview_id, year=year,
                    start_iso=start_date.isoformat(),
                    end_iso=end_date.isoformat(),
                    bbox_native=fire.bbox_native)
            except Exception as exc:
                # Best-effort — log and fall back to a fresh accumulate.
                sys.stderr.write(
                    f'[create] preview seed failed for {name!r}: '
                    f'{exc}\n')

        try:
            submit_fire(fire)
        except Exception as exc:
            with state.lock:
                fire.status = FireStatus.ERROR
                fire.error_msg = f'failed to enqueue prepare: {exc}'
            self._send_json({'error': str(exc)}, 500)
            return

        # Background the YAML rewrite — the worker will save again on
        # any state transition, and in-memory state.fires is already
        # consistent. Keeps the create response under ~10ms.
        threading.Thread(target=_save_fire_state, daemon=True).start()
        self._send_json(
            {'name': name, 'status': fire.status.value}, 202)

    def handle_api_fire_cancel_create(self, fire_numbe):
        from ..viirs_worker import cancel_fire
        from ..state import FireStatus
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        fire = state.fires[fire_numbe]
        with state.lock:
            if fire.status not in (FireStatus.PREPARING,
                                    FireStatus.PENDING):
                self._send_json(
                    {'error': f'Cannot cancel: fire is {fire.status.value}',
                     'hint': 'Use /api/fire/<name>/remove to delete an '
                             'accepted fire instead.'}, 409)
                return
        # Signal the worker (cancel_event + SIGTERM any subproc) and drop
        # the FireInfo from the live registry immediately. The worker
        # cooperatively bails out at its next stage boundary and rmtrees
        # cache_dir from its WorkerCancelled handler. We also kick off
        # an async rmtree in case the worker had already finished;
        # rmtree(ignore_errors=True) is idempotent.
        cancel_fire(fire)
        with state.lock:
            state.fires.pop(fire_numbe, None)
        # _save_fire_state rewrites the whole YAML and can take a few
        # hundred ms with many fires. Do it off the request thread so
        # cancel feels instant; the in-memory state is already
        # consistent (fire popped above) so on-disk catch-up can lag.
        threading.Thread(target=_save_fire_state, daemon=True).start()
        cache_dir = os.path.join(state.output_root, '.web_cache',
                                 fire_numbe)
        if os.path.isdir(cache_dir):
            threading.Thread(
                target=lambda d=cache_dir: shutil.rmtree(
                    d, ignore_errors=True),
                daemon=True).start()
        self._send_json({'status': 'cancelled'})

    def handle_api_fire_clear_new(self, fire_numbe):
        fire_numbe = unquote(fire_numbe)
        if fire_numbe not in state.fires:
            self._send_json({'error': 'Fire not found'}, 404)
            return
        with state.lock:
            state.fires[fire_numbe].is_new = False
        _save_fire_state()
        self._send_json({'status': 'cleared'})

    # ====================================================================
    # VIIRS-web: hint preview (accumulate + rasterize on a user bbox)
    # ====================================================================

    _PREVIEW_LOCK = threading.Lock()
    _PREVIEW_TTL_S = 1800  # 30 min — old previews are reaped on each call

    def _preview_root(self):
        # Outside .web_cache so the cache_retention sweeper doesn't list
        # ephemeral preview dirs alongside real fires in the admin UI.
        return os.path.join(state.output_root, '_preview_cache')

    @staticmethod
    def _bbox_close(a, b, tol=1e-3):
        """True if two (xmin, ymin, xmax, ymax) tuples agree to ``tol`` in
        each component. Tolerance is in raster CRS units (metres for UTM)."""
        if not a or not b or len(a) != 4 or len(b) != 4:
            return False
        try:
            return all(abs(float(a[i]) - float(b[i])) <= tol
                       for i in range(4))
        except (TypeError, ValueError):
            return False

    def _seed_cache_from_preview(self, fire_name, preview_id, *,
                                 year, start_iso, end_iso, bbox_native):
        """Copy the preview's cumulative VIIRS shapefile into the fire's
        cache_dir so the worker skips ``accumulate``. No-op when the
        preview's meta.json doesn't match the request exactly."""
        preview_dir = os.path.join(self._preview_root(), preview_id)
        meta_path = os.path.join(preview_dir, 'meta.json')
        if not os.path.isfile(meta_path):
            return False
        try:
            with open(meta_path, encoding='utf-8') as f:
                pmeta = json.loads(f.read())
        except Exception:
            return False
        if (int(pmeta.get('year', 0) or 0) != int(year)
                or pmeta.get('start') != start_iso
                or pmeta.get('end') != end_iso
                or not self._bbox_close(pmeta.get('bbox_native'),
                                         bbox_native)):
            return False

        cache_dir = os.path.join(state.output_root, '.web_cache', fire_name)
        os.makedirs(cache_dir, exist_ok=True)
        # Copy every sidecar of the cumulative shapefile. Names follow
        # the pattern VIIRS_VNP14IMG_<startdt>_<enddt>.{shp,dbf,...}
        # written by viirs.utils.accumulate.
        copied = False
        for shp in glob.glob(os.path.join(
                preview_dir, 'VIIRS_VNP14IMG_*.shp')):
            stem = os.path.splitext(shp)[0]
            for ext in ('.shp', '.dbf', '.shx', '.prj', '.cpg'):
                src = stem + ext
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(
                        cache_dir, os.path.basename(src)))
            copied = True
            break  # one cumulative shapefile per preview
        return copied

    def _sweep_old_previews(self):
        root = self._preview_root()
        if not os.path.isdir(root):
            return
        cutoff = time.time() - self._PREVIEW_TTL_S
        for name in os.listdir(root):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            try:
                if os.path.getmtime(d) < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def handle_api_fire_preview_hint(self):
        from ..validation import _validate_bbox, _validate_date_range
        from ..viirs_worker import (
            accumulate_for_fire, _verify_viirs_bin_nonzero,
            _compute_viirs_area_ha, WorkerError,
        )
        from ..state import FireInfo
        from viirs.utils.rasterize import rasterize_shapefile
        from ..mapping import _overlay_mask_on_post
        from ..preview import (
            generate_all_previews, detect_band_groups, parse_envi_band_names,
        )
        from ..prepare import generate_redwins_hint

        body = self._read_body()
        if body is None:
            return

        errors = []
        year_raw = body.get('year', state.active_year)
        try:
            year = int(year_raw)
        except (TypeError, ValueError):
            errors.append({'field': 'year',
                           'message': 'year must be an integer'})
            year = None
        if year is not None and year not in state.rasters_by_year:
            errors.append({'field': 'year',
                           'message': f'unknown year {year}'})
            year = None

        meta_path = (state.overview_meta_by_year.get(year)
                     if year is not None else None)
        meta = None
        if meta_path and os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding='utf-8') as f:
                    meta = json.loads(f.read())
            except Exception:
                meta = None

        bbox_clipped = None
        if year is not None and meta is not None:
            try:
                raster_extent = tuple(meta['extent_native'])
                bbox_clipped = _validate_bbox(
                    body.get('bbox_native'), raster_extent)
            except ValueError as exc:
                errors.append({'field': 'bbox_native',
                               'message': str(exc)})
            except Exception as exc:
                errors.append({'field': 'bbox_native',
                               'message': f'invalid bbox: {exc}'})

        start_raw = body.get('start', '')
        end_raw = body.get('end', '')
        default_start = (meta or {}).get('default_start', '') or ''
        default_end = (meta or {}).get('default_end', '') or ''
        date_pair = None
        try:
            date_pair = _validate_date_range(
                start_raw, end_raw,
                default_start=default_start,
                default_end=default_end)
        except ValueError as exc:
            errors.append({'field': 'dates', 'message': str(exc)})

        if errors:
            self._send_json({'errors': errors}, 400)
            return

        start_date, end_date = date_pair
        ref_raster = state.rasters_by_year[year]

        # Sweep old previews and create a new dir keyed by a short token
        with self._PREVIEW_LOCK:
            self._sweep_old_previews()
            preview_id = f'p{int(time.time() * 1000)}'
            preview_dir = os.path.join(self._preview_root(), preview_id)
            os.makedirs(preview_dir, exist_ok=True)

        # Build a throwaway FireInfo to reuse the worker helpers.
        ephemeral = FireInfo(
            fire_numbe=preview_id,
            fire_year=year, fire_size_ha=0.0,
        )
        ephemeral.bbox_native = tuple(float(v) for v in bbox_clipped)
        ephemeral.viirs_start_date = start_date.isoformat()
        ephemeral.viirs_end_date = end_date.isoformat()
        ephemeral.cache_dir = preview_dir

        # Build the AOI stack for the user's bbox. The preview uses the
        # bbox as drawn (no padding), since the whole point is to
        # verify that choice. It goes to the preview dir rather than
        # /ram: it is throwaway, swept with the rest of the preview,
        # and must not collide with the real fire's ramdisk stack.
        crop_xmin, crop_ymin, crop_xmax, crop_ymax = ephemeral.bbox_native
        crop_bin = os.path.join(preview_dir, 'preview_crop.bin')
        try:
            from ..aoi_stack import build_aoi_stack, AoiStackError
            build_aoi_stack(crop_bin, crop_xmin, crop_ymin,
                            crop_xmax, crop_ymax)
        except Exception as exc:
            self._send_json(
                {'errors': [{'field': 'bbox_native',
                             'message': f'AOI stack build failed: {exc}'}]},
                500)
            return

        # ---- Try VIIRS accumulate + rasterize (best-effort) ----
        hint_bin = None
        hint_source = 'viirs'
        acc_shp = None
        area_ha = 0.0

        try:
            acc_shp = accumulate_for_fire(
                ephemeral, preview_dir, ref_raster)
        except (WorkerError, Exception) as exc:
            sys.stderr.write(
                f'[preview_hint] VIIRS accumulate returned no data '
                f'({exc}) — will fall back to red wins.\n')
            acc_shp = None

        if acc_shp:
            crop_rast_dir = os.path.join(preview_dir, '_viirs_crop')
            os.makedirs(crop_rast_dir, exist_ok=True)
            try:
                viirs_bin = rasterize_shapefile(
                    shp_path=acc_shp, ref_image=crop_bin,
                    output_dir=crop_rast_dir, buffer_m=375.0,
                )
                if viirs_bin and os.path.isfile(viirs_bin):
                    _verify_viirs_bin_nonzero(viirs_bin)
                    hint_bin = viirs_bin
                    area_ha = _compute_viirs_area_ha(viirs_bin)
            except Exception as exc:
                sys.stderr.write(
                    f'[preview_hint] VIIRS rasterize/verify failed '
                    f'({exc}) — will fall back to red wins.\n')
                hint_bin = None

        # ---- Fallback: red wins on post-fire bands ----
        if not hint_bin:
            hint_source = 'redwins_post'
            band_names = parse_envi_band_names(crop_bin)
            if not band_names:
                from osgeo import gdal as _gdal
                ds_tmp = _gdal.Open(crop_bin, _gdal.GA_ReadOnly)
                if ds_tmp:
                    try:
                        n = ds_tmp.RasterCount
                    finally:
                        ds_tmp = None
                    band_names = [f'band {i + 1}' for i in range(n)]
            groups = detect_band_groups(band_names)
            post_indices = groups.get('post', [])
            if len(post_indices) < 3:
                # Last resort: just use bands 1, 2, 3.
                post_indices = [1, 2, 3]
            redwins_path = os.path.join(preview_dir, 'redwins_hint.bin')
            # generate_redwins_hint returns the fire-pixel count, or -1
            # on failure. 0 is a valid file but an empty hint -- the
            # preview still renders it (an empty overlay is exactly the
            # feedback the user needs), it just reports 0 ha.
            n_fire = generate_redwins_hint(
                crop_bin, post_indices, redwins_path)
            if n_fire >= 0:
                hint_bin = redwins_path
                try:
                    from osgeo import gdal as _gdal
                    ds_rw = _gdal.Open(redwins_path, _gdal.GA_ReadOnly)
                    if ds_rw:
                        gt_rw = ds_rw.GetGeoTransform()
                        ds_rw = None
                        pixel_m2 = abs(gt_rw[1] * gt_rw[5])
                        area_ha = n_fire * pixel_m2 / 10000.0
                except Exception:
                    area_ha = 0.0
            else:
                self._send_json(
                    {'errors': [{
                        'field': 'dates',
                        'message': 'No VIIRS data available and '
                                   'red-wins fallback also failed.'
                    }]}, 200)
                return

        ephemeral.crop_bin = crop_bin
        ephemeral.hint_bin = hint_bin
        ephemeral.viirs_bin = hint_bin if hint_source == 'viirs' else ''
        # The preview module looks at fire.cache_dir/previews/.
        generate_all_previews(crop_bin, preview_dir, preview_id)
        _overlay_mask_on_post(
            ephemeral, hint_bin, 'hint', (0.0, 0.8, 0.2))

        # Persist a small meta.json so handle_api_fire_create can validate
        # that a preview_id passed by the client still matches the form.
        try:
            meta_blob = {
                'year': year,
                'start': start_date.isoformat(),
                'end': end_date.isoformat(),
                'bbox_native': list(ephemeral.bbox_native),
                'hint_source': hint_source,
            }
            if acc_shp:
                meta_blob['acc_shp'] = os.path.basename(acc_shp)
            with open(os.path.join(preview_dir, 'meta.json'), 'w',
                      encoding='utf-8') as f:
                f.write(json.dumps(meta_blob))
        except OSError as exc:
            sys.stderr.write(
                f'[preview] meta.json write failed: {exc}\n')

        out = {
            'preview_id': preview_id,
            'start': start_date.isoformat(),
            'end': end_date.isoformat(),
            'bbox_native': list(ephemeral.bbox_native),
            'area_ha': area_ha,
            'hint_source': hint_source,
            'views': {
                'hint': f'/api/fire/preview_hint/{preview_id}/hint.png',
                'post': f'/api/fire/preview_hint/{preview_id}/post.png',
            },
        }
        self._send_json(out)

    def handle_api_fire_preview_hint_png(self, preview_id, view):
        # Whitelist views; only serve PNGs that exist under the preview dir.
        if view not in ('hint', 'post', 'pre'):
            self._send_json({'error': 'unknown view'}, 404)
            return
        path = os.path.join(self._preview_root(), preview_id,
                            'previews', f'{view}.png')
        if not os.path.isfile(path):
            self._send_json({'error': 'preview not found'}, 404)
            return
        self._send_file(path, media_type='image/png')
