"""On-disk persistence — fire_state.yaml, sessions, settings, notes, IPs.

Stateful helpers read shared state through the module-level ``state``
attribute, set by :func:`init` at server boot. Cross-module dependencies
(rebrush procs, notification push, ML metrics) are wired by ``init``.
"""

import math
import os
import shutil
import sys
import threading
import time

from .state import AppState, FireStatus
from .io_utils import _atomic_yaml_dump

state: AppState = None

# Wired by init():
_rebrush_procs: dict = None
_rebrush_procs_lock: threading.Lock = None
_compute_agreement_cb = None
_compute_ml_area_cb = None
_push_notification_cb = None


def init(app_state: AppState,
         rebrush_procs: dict, rebrush_procs_lock: threading.Lock,
         compute_agreement_cb, compute_ml_area_cb,
         push_notification_cb):
    global state, _rebrush_procs, _rebrush_procs_lock
    global _compute_agreement_cb, _compute_ml_area_cb, _push_notification_cb
    state = app_state
    _rebrush_procs = rebrush_procs
    _rebrush_procs_lock = rebrush_procs_lock
    _compute_agreement_cb = compute_agreement_cb
    _compute_ml_area_cb = compute_ml_area_cb
    _push_notification_cb = push_notification_cb


def _save_sessions():
    """Persist sessions to disk (tokens are already hashed in memory)."""
    if not state.session_file:
        return
    try:
        with state.lock:
            snap = dict(state.sessions)
        _atomic_yaml_dump(state.session_file, snap)
    except Exception as exc:
        sys.stderr.write(f'[save] WARNING: Failed to save sessions: {exc}\n')
        sys.stderr.flush()


def _save_settings():
    """Persist recommended settings to shared_root (not per-year)."""
    try:
        settings_path = state.settings_file or os.path.join(
            state.shared_root or state.output_root,
            'recommended_settings.yaml')
        payload = {
            'k_runs_per_setting': int(state.k_runs_per_setting),
            'k_jitter': int(state.k_jitter),
            'max_aoi_fraction': float(state.max_aoi_fraction),
            'settings': [
                {'label': str(s.get('label', '')),
                 'params': dict(s.get('params', {}))}
                for s in state.recommended_settings
            ],
        }
        _atomic_yaml_dump(settings_path, payload, mode=0o644)
    except Exception as exc:
        sys.stderr.write(
            f'[save] WARNING: Failed to save settings: {exc}\n')
        sys.stderr.flush()


def _save_notes():
    """Persist all fire notes to notes.yaml."""
    try:
        notes_path = os.path.join(state.output_root, 'notes.yaml')
        with state.lock:
            notes_data = {fn: fire.notes
                          for fn, fire in state.fires.items()
                          if fire.notes}
        _atomic_yaml_dump(notes_path, notes_data, mode=0o644)
    except Exception as exc:
        sys.stderr.write(
            f'[save] WARNING: Failed to save notes: {exc}\n')
        sys.stderr.flush()


def _rebased(path: str) -> str:
    """Move a recorded path onto the CURRENT output directory.

    fire_state.yaml stores absolute paths. The output directory used to
    be named after the raster file, so it changed every night; it is
    now named after the year, and the first start-up after that change
    renames it. Every path recorded under the old name then points at a
    directory that no longer exists -- so the cache looked missing,
    crop_bin and the hint were not restored, and fires that had all
    their data sitting on disk were sent back to be re-prepared.

    Rewriting the prefix finds the data where it actually is. A path
    that already resolves is returned untouched.
    """
    if not path or os.path.exists(path):
        return path
    try:
        root = getattr(state, 'output_root', '') or ''
        if not root:
            return path
        # Split at the '<something>_mapping_results' segment and graft
        # the remainder onto the current root.
        parts = path.replace('\\', '/').split('/')
        for i, seg in enumerate(parts):
            if seg.endswith('_mapping_results'):
                cand = os.path.join(root, *parts[i + 1:])
                if os.path.exists(cand):
                    sys.stderr.write(
                        f'[load] rebased {path} -> {cand}\n')
                    return cand
                return path
    except Exception:
        pass
    return path


def _carry_forward_identity(state_path: str, data: dict) -> None:
    """Never let a save erase what identifies a fire.

    The entry fields are written conditionally -- ``if fire.bbox_native:``
    and so on -- so a save taken while a fire is only partly in memory
    drops them from the file, and they are gone for good. That is how a
    fire ends up reporting "no bbox or date range on record" when its
    imagery is sitting on disk: nothing lost the data, a save lost the
    RECORD of it.

    Anything the previous file had and this save does not is put back.
    Only identity fields, and only when absent -- a value the caller
    actually set always wins.
    """
    keep = ('bbox_native', 'bbox_wgs84', 'viirs_start_date',
            'viirs_end_date', 'fire_year', 'created_at', 'padding',
            # Written only when non-zero, so a save taken while the
            # BCWS lookup had not answered -- or while the incident was
            # absent from a refreshed BCWS layer -- dropped the size
            # from the file for good. That is why a fire that showed
            # 8,769 ha yesterday shows 0.0 today. Same for the ML area,
            # which is written only when a result exists.
            # NOT fire_size_ha: that comes from the BCWS perimeter
            # layer, refreshed at every start-up, and carrying an old
            # value forward would resurrect a figure the published
            # layer no longer supports. ml_area_ha stays -- it is our
            # own measurement of an accepted result, not an external
            # feed.
            'ml_area_ha',
            # The AOI dimensions and the accumulation window.
            #
            # Written only when non-zero, so one save taken before a
            # prepare finished dropped them -- and since a fire whose
            # stack is in the durable store now keeps its ready status
            # instead of re-preparing, nothing recomputed them. The
            # header then read "AOI: 0x0 px - Accum: ? -> ?" for a fire
            # that was perfectly intact.
            'crop_w', 'crop_h', 'acc_start', 'acc_end')
    try:
        import yaml            # imported locally, as elsewhere here
        if not os.path.isfile(state_path):
            return
        with open(state_path, encoding='utf-8') as f:
            prev = yaml.safe_load(f) or {}
        if not isinstance(prev, dict):
            return
    except Exception:
        # A previous file that cannot be read is not a reason to fail
        # the save; it only means there is nothing to carry forward.
        return
    restored = 0
    for fn, entry in data.items():
        if fn == 'deleted_fires' or not isinstance(entry, dict):
            continue
        old = prev.get(fn)
        if not isinstance(old, dict):
            continue

        # A fire RECREATED under a name that was deleted is a different
        # fire.
        #
        # This matches on name, so without the check a new AOI drawn
        # over different ground would inherit the old one's bounding box
        # and date range -- and then be prepared over the wrong
        # extent. The creation timestamp distinguishes them: a new fire
        # is newer than the record it would otherwise inherit from.
        try:
            t_new = float(entry.get('created_at') or 0)
            t_old = float(old.get('created_at') or 0)
        except (TypeError, ValueError):
            t_new = t_old = 0.0
        if t_new and t_old and t_new > t_old + 1.0:
            sys.stderr.write(
                f'[save] {fn}: recreated since the last save; not '
                f'carrying forward the previous record\n')
            continue

        for k in keep:
            if k not in entry and k in old:
                entry[k] = old[k]
                restored += 1
    if restored:
        sys.stderr.write(
            f'[save] carried forward {restored} identity field(s) the '
            f'in-memory state was missing\n')


def _save_ip_list():
    """Persist approved, blocked, revoked and pending IPs to disk."""
    if not state.ip_file:
        return
    try:
        with state.lock:
            data = {
                'approved': dict(state.approved_ips),
                'blocked': dict(state.blocked_ips),
                'pending': dict(state.pending_ips),
                # 'revoked' is no longer written: revocation and
                # blocking were the same denial with two names, so they
                # are one list now. Existing files are migrated into
                # 'blocked' at start-up.
            }
        _atomic_yaml_dump(state.ip_file, data)
    except Exception as exc:
        sys.stderr.write(
            f'[save] WARNING: Failed to save IP list: {exc}\n')


def _save_fire_state():
    """Persist per-fire state to fire_state.yaml so mapped fires survive restart."""
    # Refuse to overwrite a file we couldn't parse on boot. Without this
    # guard, a corrupt-but-recoverable fire_state.yaml would be clobbered
    # by the next save with the stripped init-from-GDF state, permanently
    # destroying ACCEPTED/MAPPED markers that were still in the old file.
    if state.fire_state_load_failed:
        return
    try:
        data = {}
        # Names the user deleted. Persisted so a restart cannot bring
        # them back via the output-directory scan.
        try:
            # Tombstoned names never get a fire entry written.
            for _dead in list(
                    (getattr(state, 'deleted_fires', {}) or {}).keys()):
                data.pop(_dead, None)
            data['deleted_fires'] = {
                str(k): float(v) for k, v in
                (getattr(state, 'deleted_fires', {}) or {}).items()}
        except Exception:
            pass
        # Hold the lock across the entire snapshot so no fire attribute is
        # read while another thread is mutating it. state.lock is an RLock
        # so any inner helpers that re-acquire it remain safe.
        with state.lock:
            for fn, fire in state.fires.items():
                # A removed fire is not persisted at all.
                #
                # Keeping a tombstone entry meant two records shared a
                # fire_numbe once the name was reused, and the loader
                # applied the DELETED record's flags to the LIVE fire of
                # the same name -- which hid three freshly created fires
                # from the list. Its products are already purged, so
                # there is nothing left to remember.
                # Removed fires are not written, and neither is any
                # record whose NAME carries the tombstone marker.
                #
                # An earlier fix re-keyed deleted fires to
                # "<name>~removed~<ts>" in state.fires. This file is
                # keyed by that dict key, so the marker was written back
                # as the fire's NUMBER, reloaded as a genuine fire,
                # re-prepared, notified about, and tombstoned again on
                # the next delete -- which is how a cleared list grew to
                # 28 phantom fires.
                if getattr(fire, 'removed', False):
                    continue
                if '~removed' in str(fn) or '~removed' in str(
                        getattr(fire, 'fire_numbe', '')):
                    continue
                # Only persist fires with meaningful state beyond PENDING
                if (fire.status == FireStatus.PENDING and not fire.hidden
                        and not fire.cache_dir):
                    continue
                entry = {
                    'status': fire.status.value,
                    'hidden': fire.hidden,
                }
                if fire.cache_dir:
                    entry['cache_dir'] = fire.cache_dir
                if fire.crop_bin:
                    entry['crop_bin'] = fire.crop_bin
                if fire.hint_bin:
                    entry['hint_bin'] = fire.hint_bin
                if fire.perim_bin:
                    entry['perim_bin'] = fire.perim_bin
                if fire.viirs_bin:
                    entry['viirs_bin'] = fire.viirs_bin
                if fire.crop_w:
                    entry['crop_w'] = fire.crop_w
                    entry['crop_h'] = fire.crop_h
                if fire.padding_used:
                    entry['padding_used'] = fire.padding_used
                if fire.acc_start:
                    entry['acc_start'] = fire.acc_start
                    entry['acc_end'] = fire.acc_end
                if fire.perimeter_type:
                    entry['perimeter_type'] = fire.perimeter_type
                if fire.hint_mode:
                    entry['hint_mode'] = fire.hint_mode
                entry['exclude_b8'] = bool(
                    getattr(fire, 'exclude_b8', True))
                entry['exclude_pre_fire'] = bool(
                    getattr(fire, 'exclude_pre_fire', True))
                entry['exclude_diff'] = bool(
                    getattr(fire, 'exclude_diff', True))
                entry['diff_only'] = bool(
                    getattr(fire, 'diff_only', False))
                entry['clip_to_bcws'] = bool(
                    getattr(fire, 'clip_to_bcws', False))
                if getattr(fire, 'accepted_dir', ''):
                    entry['accepted_dir'] = fire.accepted_dir
                if getattr(fire, 'l2_start_date', ''):
                    entry['l2_start_date'] = fire.l2_start_date
                # Always written, so a record saved from now on says
                # on or off explicitly; a record without it predates the
                # setting and loads as off.
                entry['auto_refresh_l2'] = bool(
                    getattr(fire, 'auto_refresh_l2', False))
                if getattr(fire, 'user_product', ''):
                    entry['user_product'] = fire.user_product
                if getattr(fire, 'band_override', None):
                    entry['band_override'] = list(fire.band_override)
                if getattr(fire, 'scaling', None):
                    entry['scaling'] = dict(fire.scaling)
                if getattr(fire, 'kgc_params', None):
                    entry['kgc_params'] = dict(fire.kgc_params)
                if getattr(fire, 'ui_state', None):
                    entry['ui_state'] = dict(fire.ui_state)
                entry['restrict_hint_bcws'] = bool(
                    getattr(fire, 'restrict_hint_bcws', False))
                if fire.post_source:
                    entry['post_source'] = fire.post_source
                if getattr(fire, 'created_at', 0):
                    entry['created_at'] = float(fire.created_at)
                if fire.sample_size:
                    entry['sample_size'] = fire.sample_size
                if fire.available_views:
                    entry['available_views'] = list(fire.available_views)
                if fire.last_comparison:
                    entry['last_comparison'] = fire.last_comparison
                if fire.last_params:
                    entry['last_params'] = dict(fire.last_params)
                if fire.ml_area_ha >= 0:
                    entry['ml_area_ha'] = fire.ml_area_ha
                if fire.agreement_pct >= 0:
                    entry['agreement_pct'] = fire.agreement_pct
                if fire.previously_accepted:
                    entry['previously_accepted'] = True
                if fire.previously_accepted_agreement_pct >= 0:
                    entry['previously_accepted_agreement_pct'] = (
                        fire.previously_accepted_agreement_pct)
                if fire.recommended_override:
                    entry['recommended_override'] = [
                        {'label': str(s.get('label', '')),
                         'params': dict(s.get('params', {}))}
                        for s in fire.recommended_override
                    ]
                if fire.last_cancel_reason:
                    entry['last_cancel_reason'] = str(
                        fire.last_cancel_reason)
                if fire.rebrush_dirty:
                    entry['rebrush_dirty'] = True
                # VIIRS-web fields
                if fire.bbox_native:
                    entry['bbox_native'] = list(fire.bbox_native)
                if fire.bbox_wgs84:
                    entry['bbox_wgs84'] = list(fire.bbox_wgs84)
                if fire.viirs_start_date:
                    entry['viirs_start_date'] = fire.viirs_start_date
                if fire.viirs_end_date:
                    entry['viirs_end_date'] = fire.viirs_end_date
                if fire.is_new:
                    entry['is_new'] = True
                if fire.fire_year:
                    entry['fire_year'] = int(fire.fire_year)
                if fire.fire_size_ha:
                    entry['fire_size_ha'] = float(fire.fire_size_ha)
                if getattr(fire, 'hint_size_ha', 0):
                    entry['hint_size_ha'] = float(fire.hint_size_ha)
                if fire.error_msg:
                    entry['error_msg'] = str(fire.error_msg)
                # Persist serial gallery state so the results gallery
                # survives restart. Without this, fire.serial_results
                # defaults back to [] on boot and the left-pane ML overlay
                # (restored from the canonical classified.bin) appears
                # without the per-run cards.
                if fire.serial_results:
                    entry['serial_results'] = [
                        {k: v for k, v in r.items()}
                        for r in fire.serial_results
                    ]
                if fire.serial_settings:
                    entry['serial_settings'] = [
                        {'label': str(s.get('label', '')),
                         'params': dict(s.get('params', {}))}
                        for s in fire.serial_settings
                    ]
                data[fn] = entry

        state_path = os.path.join(state.output_root, 'fire_state.yaml')
        _carry_forward_identity(state_path, data)
        _atomic_yaml_dump(state_path, data, mode=0o644)

        # Mirror each fire's settings into its own manifest, written
        # together with the YAML so the two cannot drift.
        #
        # fire_state.yaml stays the file the server loads from. The
        # manifest is the complete per-fire record -- its files AND its
        # settings, in one place beside its data -- and the safety net
        # that fills in anything the YAML later loses.
        _mn_ok = _mn_fail = 0
        for _f in list(state.fires.values()):
            try:
                from .manifest import save_state as _msave
                if _msave(_f):
                    _mn_ok += 1
                else:
                    _mn_fail += 1
            except Exception as _mexc:
                _mn_fail += 1
                sys.stderr.write(
                    f'[manifest] {getattr(_f, "fire_numbe", "?")}: '
                    f'state mirror failed: {_mexc}\n')
        if _mn_fail:
            sys.stderr.write(
                f'[manifest] state mirrored for {_mn_ok} fire(s), '
                f'{_mn_fail} failed\n')
    except Exception as exc:
        sys.stderr.write(
            f'[save] WARNING: Failed to save fire state: {exc}\n')
        sys.stderr.flush()


def _load_fire_state():
    """Restore per-fire state from fire_state.yaml after init_fires_from_disk.

    Creates new FireInfo entries for fires that exist only in
    fire_state.yaml (i.e. weren't observed via the canonical accepted
    dir or .web_cache scan) — typical for an admin-removed fire that
    later needs to be unhidden.
    """
    from .state import FireInfo
    state_path = os.path.join(state.output_root, 'fire_state.yaml')
    if not os.path.isfile(state_path):
        return

    try:
        import yaml
        with open(state_path) as f:
            data = yaml.safe_load(f) or {}
        # Restore the graveyard BEFORE any fire is reconstructed, so the
        # scan and the entries below both see it.
        try:
            state.deleted_fires = {
                str(k): float(v) for k, v in
                (data.get('deleted_fires') or {}).items()}
            if state.deleted_fires:
                sys.stderr.write(
                    f'[persistence] {len(state.deleted_fires)} deleted '
                    f'fire name(s) on record\n')
        except Exception:
            state.deleted_fires = {}
    except Exception as exc:
        # Rotate the unparseable file aside so the refuse-to-save guard
        # in _save_fire_state does not need the original path free, and
        # an operator has something to inspect/recover. Then flip the
        # load-failed flag to block future saves from clobbering the
        # on-disk original.
        backup = f'{state_path}.corrupt-{int(time.time())}'
        try:
            shutil.copy2(state_path, backup)
            # AUDIT-M5: fsync the .corrupt copy and its parent dir so the
            # only evidence of the corruption survives a subsequent crash.
            fd = os.open(backup, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            dir_fd = os.open(
                os.path.dirname(backup) or '.', os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            backup = '<copy failed>'
        sys.stderr.write(
            f'[load] CRITICAL: fire_state.yaml failed to parse ({exc}). '
            f'Copied aside to {backup}. Saves are now blocked; '
            f'investigate and restart before next save.\n')
        sys.stderr.flush()
        state.fire_state_load_failed = True
        return

    restored = 0
    # Top-level keys that are NOT fires.
    #
    # This file mixes per-fire records with bookkeeping written at the
    # same level, and the loop below treats every key as a fire name --
    # so 'deleted_fires' was loaded as a fire called "deleted_fires" and
    # appeared in the list as a zombie row. Metadata keys are removed
    # before the loop; each is read explicitly where it is needed.
    for meta in ('deleted_fires', 'schema', 'version', 'saved_at',
                 'active_year', 'settings'):
        if isinstance(data.get(meta), (dict, list, str, int, float)) \
                and meta in data:
            data.pop(meta, None)

    # Discard tombstone records written by the earlier bug. They are not
    # fires; they are the marker leaking into the name.
    _garbage = [k for k in list(data.keys()) if '~removed' in str(k)]
    if _garbage:
        for k in _garbage:
            data.pop(k, None)
        sys.stderr.write(
            f'[persistence] discarded {len(_garbage)} tombstone '
            f'record(s) left by the removal bug: '
            f'{", ".join(_garbage[:5])}'
            + (' ...' if len(_garbage) > 5 else '') + '\n')

    for fn, entry in data.items():
        # A fire record is a mapping. Anything else at this level is
        # bookkeeping that slipped past the filter above.
        if not isinstance(entry, dict):
            sys.stderr.write(
                f'[persistence] ignoring non-fire key {fn!r}\n')
            continue
        if fn not in state.fires:
            # Synthesize a skeleton FireInfo so persisted state for fires
            # not visible on disk (e.g. hidden + cache wiped) can be
            # restored. Fields populated below will fill in the rest.
            try:
                fire = FireInfo(
                    fire_numbe=fn,
                    fire_year=int(entry.get('fire_year',
                                            state.active_year or 0) or 0),
                    fire_size_ha=float(entry.get('fire_size_ha', 0) or 0),
                    perimeter_type='viirs',
                )
            except Exception:
                continue
            # Removed fires are no longer written, so anything read
            # here is a live record.
            fire.removed = False
            state.fires[fn] = fire
        else:
            fire = state.fires[fn]
            # init_fires_from_disk Pass 2 fills these with placeholder
            # values (active_year / 0.0) for any fire reconstructed
            # from .web_cache/<NAME>/. Without this overlay, the YAML's
            # authoritative values would be silently dropped — wrong
            # year picks the wrong reference raster on re-prepare; zero
            # area shows up in the UI.
            saved_year = entry.get('fire_year')
            if saved_year is not None:
                try:
                    fire.fire_year = int(saved_year)
                except (TypeError, ValueError):
                    pass
            try:
                fire.hint_size_ha = float(
                    entry.get('hint_size_ha', 0) or 0)
            except (TypeError, ValueError):
                fire.hint_size_ha = 0.0
            saved_size = entry.get('fire_size_ha')
            if saved_size is not None:
                try:
                    fire.fire_size_ha = float(saved_size)
                except (TypeError, ValueError):
                    pass

        # A deleted fire is deleted.
        #
        # The tombstone is authoritative. A lingering entry -- from a
        # save that raced the delete, or a file restored from a backup
        # -- must not put the fire back in the list, and the "its cache
        # is intact, so un-hide it" rule below must not apply to it
        # either: background work recreates a cache directory routinely
        # (a preview render makes one), so presence of that directory
        # says nothing about intent.
        try:
            if fn in (getattr(state, 'deleted_fires', {}) or {}):
                sys.stderr.write(
                    '[persistence] %s: deleted; not restoring it\n' % fn)
                continue
        except Exception:
            pass

        # Dimensions and accumulation dates, if the record lost them.
        #
        # The BOUNDING BOX defines the AOI; a stack is only evidence of
        # it. Reading the size back from the stack first cemented a
        # stale one: a file built before pixel-snapping is a column too
        # wide, the fire then reported that width, and every correctly
        # built product was rejected against it. The stack is used only
        # when there is no bbox to derive from.
        try:
            if not getattr(fire, 'crop_w', 0):
                bn = getattr(fire, 'bbox_native', None)
                if bn:
                    _px = 19.987419804619901

                    def _snapv(v, eps=1e-6):
                        r = round(v)
                        return float(r) if abs(v - r) < eps else v

                    _w = int(math.ceil(_snapv(
                        (float(bn[2]) - float(bn[0])) / _px)))
                    _h = int(math.ceil(_snapv(
                        (float(bn[3]) - float(bn[1])) / _px)))
                    if _w > 0 and _h > 0:
                        fire.crop_w, fire.crop_h = _w, _h
                        sys.stderr.write(
                            '[persistence] %s: AOI size %dx%d derived '
                            'from bbox_native %s\n'
                            % (fn, _w, _h, tuple(round(float(v), 1)
                                                 for v in bn)))
            if not getattr(fire, 'crop_w', 0):
                from .durable import _grid_of
                g = _grid_of(getattr(fire, 'crop_bin', '') or '')
                if g:
                    fire.crop_w, fire.crop_h = int(g[0]), int(g[1])
                    sys.stderr.write(
                        '[persistence] %s: AOI size %dx%d read back '
                        'from its stack (no bbox on record)\n'
                        % (fn, g[0], g[1]))
        except Exception as _sexc:
            sys.stderr.write(
                '[persistence] %s: could not determine the AOI size: '
                '%s\n' % (fn, _sexc))
        try:
            if not getattr(fire, 'acc_start', ''):
                if getattr(fire, 'viirs_start_date', ''):
                    fire.acc_start = fire.viirs_start_date
                    fire.acc_end = getattr(fire, 'viirs_end_date', '')
        except Exception:
            pass

        # State the grid situation plainly, every load.
        #
        # A fire whose stack is not on the grid its bbox implies will
        # have every correctly built product rejected against it, and
        # that used to be invisible until products went missing from
        # the selector.
        try:
            from .aoi_stack import (stack_grid_is_canonical,
                                    stack_covers_bbox)
            _cb = getattr(fire, 'crop_bin', '') or ''
            _bn = getattr(fire, 'bbox_native', None)
            if _cb and _bn:
                _canon = stack_grid_is_canonical(_cb, _bn)
                _cov = stack_covers_bbox(_cb, _bn)
                _g2 = None
                try:
                    from .durable import _grid_of
                    _g2 = _grid_of(_cb)
                except Exception:
                    _g2 = None
                sys.stderr.write(
                    '[persistence] %s: reference stack %s is %s, '
                    'covers_aoi=%s on_bbox_grid=%s%s\n'
                    % (fn, os.path.basename(_cb),
                       (f'{_g2[0]}x{_g2[1]}' if _g2 else 'unreadable'),
                       _cov, _canon,
                       ('  <-- it will be rebuilt on first use'
                        if _canon is False else '')))
        except Exception as _gexc:
            sys.stderr.write(
                '[persistence] %s: grid check failed: %s\n' % (fn, _gexc))

        # Fill any gap from the fire's own manifest.
        #
        # Gap-filling only: whatever the YAML supplied above wins. This
        # is what makes a fire survive a truncated or partially
        # rewritten fire_state.yaml -- the settings and the results
        # come back from the record beside its data.
        try:
            from .manifest import restore_state
            restore_state(fire)
        except Exception as _mexc:
            sys.stderr.write(
                f'[manifest] {fn}: state restore skipped: {_mexc}\n')

        # Restore hidden flag.
        #
        # ...unless the fire plainly still exists. A removal clears
        # cache_dir and deletes the directory, so a record marked hidden
        # whose cache is still on disk was hidden by the stale-tombstone
        # bug rather than by anyone's decision. Un-hiding it puts fires
        # back in the list that would otherwise be invisible with no way
        # to recover them from the UI.
        if entry.get('hidden'):
            cache_ok = False
            try:
                cd = entry.get('cache_dir') or getattr(fire, 'cache_dir', '')
                cache_ok = bool(cd) and os.path.isdir(cd) and bool(
                    os.listdir(cd))
            except OSError:
                cache_ok = False
            if cache_ok and not entry.get('removed'):
                sys.stderr.write(
                    f'[persistence] {fn}: marked hidden but its cache is '
                    f'intact; restoring it to the list\n')
                fire.hidden = False
            else:
                fire.hidden = True

        # VIIRS-web fields — always restored, regardless of cache_dir
        bn = entry.get('bbox_native')
        if isinstance(bn, list) and len(bn) == 4:
            try:
                fire.bbox_native = tuple(float(v) for v in bn)
            except (TypeError, ValueError):
                pass
        bw = entry.get('bbox_wgs84')
        if isinstance(bw, list) and len(bw) == 4:
            try:
                fire.bbox_wgs84 = tuple(float(v) for v in bw)
            except (TypeError, ValueError):
                pass
        if entry.get('viirs_start_date'):
            fire.viirs_start_date = str(entry['viirs_start_date'])
        if entry.get('viirs_end_date'):
            fire.viirs_end_date = str(entry['viirs_end_date'])
        if entry.get('is_new'):
            fire.is_new = True
        if entry.get('error_msg'):
            fire.error_msg = str(entry['error_msg'])

        # Restore per-fire recommended override (independent of cache_dir)
        override = entry.get('recommended_override')
        if isinstance(override, list) and override:
            clean = []
            for row in override:
                if not isinstance(row, dict):
                    continue
                clean.append({
                    'label': str(row.get('label', '') or ''),
                    'params': dict(row.get('params', {}) or {}),
                })
            if clean:
                fire.recommended_override = clean
        if entry.get('last_cancel_reason'):
            fire.last_cancel_reason = str(entry['last_cancel_reason'])
        if entry.get('rebrush_dirty'):
            fire.rebrush_dirty = bool(entry['rebrush_dirty'])
        # Restored for every fire, accepted ones included. Absent means
        # the record predates the setting: it stays off (the default).
        if 'auto_refresh_l2' in entry:
            fire.auto_refresh_l2 = bool(entry.get('auto_refresh_l2'))

        saved_status = entry.get('status', 'pending')

        # Don't downgrade: if init_fires_from_disk already found ACCEPTED,
        # only restore supplementary fields, not status
        if fire.status == FireStatus.ACCEPTED and saved_status != 'accepted':
            # Just restore hidden and skip — the accepted state from disk
            # is authoritative
            continue

        # Restore cache paths — but only if they still exist on disk
        cache_dir = _rebased(entry.get('cache_dir', ''))
        if cache_dir and os.path.isdir(cache_dir):
            fire.cache_dir = cache_dir
            fire.crop_bin = entry.get('crop_bin', '')
            fire.hint_bin = entry.get('hint_bin', '')
            fire.perim_bin = entry.get('perim_bin', '')
            fire.viirs_bin = entry.get('viirs_bin', '')
            fire.crop_w = entry.get('crop_w', 0)
            fire.crop_h = entry.get('crop_h', 0)
            # Always 0: a fire saved with padding must not come back
            # on a different grid than the one it will be rebuilt on.
            fire.padding_used = 0.0
            fire.acc_start = entry.get('acc_start', '')
            fire.acc_end = entry.get('acc_end', '')
            fire.perimeter_type = entry.get('perimeter_type', '')
            fire.hint_mode = entry.get('hint_mode', 'redwins_post')
            fire.exclude_b8 = bool(entry.get('exclude_b8', True))
            fire.exclude_pre_fire = bool(
                entry.get('exclude_pre_fire', True))
            fire.exclude_diff = bool(entry.get('exclude_diff', True))
            fire.diff_only = bool(entry.get('diff_only', False))
            fire.clip_to_bcws = bool(entry.get('clip_to_bcws', False))
            fire.accepted_dir = _rebased(
                entry.get('accepted_dir', '') or '')
            fire.l2_start_date = entry.get('l2_start_date', '') or ''
            fire.user_product = entry.get('user_product', '') or ''
            fire.band_override = list(entry.get('band_override', []) or [])
            fire.scaling = dict(entry.get('scaling', {}) or {})
            fire.kgc_params = dict(entry.get('kgc_params', {}) or {})
            fire.ui_state = dict(entry.get('ui_state', {}) or {})
            fire.restrict_hint_bcws = bool(
                entry.get('restrict_hint_bcws', False))
            fire.post_source = entry.get('post_source', 'l2')
            # Older state files may have per-mode hint renders saved as
            # selectable views (hint_redwins_post, ...). They are not
            # views, and leaving them in makes the client reject real
            # ones, so strip them on load rather than requiring the
            # fire to be recreated.
            if fire.available_views:
                fire.available_views = [
                    v for v in fire.available_views
                    if not str(v).startswith('hint_')]
            try:
                fire.created_at = float(entry.get('created_at', 0) or 0)
            except (TypeError, ValueError):
                fire.created_at = 0.0
            if not fire.created_at:
                # Pre-existing fire: fall back to the cache directory's
                # creation time so the ordering is still meaningful
                # rather than dumping every old fire at the bottom.
                try:
                    if fire.cache_dir and os.path.isdir(fire.cache_dir):
                        fire.created_at = os.path.getmtime(fire.cache_dir)
                except OSError:
                    pass
            fire.sample_size = entry.get('sample_size', 0)
            # Drop view keys whose preview PNG is gone from disk.
            # Manual .web_cache wipes leave fire_state.yaml claiming
            # views that no longer exist; the UI then asks for them and
            # gets a 404 ("View ... not available"). Filter here so all
            # callers see a self-consistent list.
            saved_views = entry.get('available_views', []) or []
            previews_dir = os.path.join(cache_dir, 'previews')
            fire.available_views = [
                v for v in saved_views
                if os.path.isfile(os.path.join(previews_dir, f'{v}.png'))
            ]
            fire.last_comparison = entry.get('last_comparison', '')
            fire.last_params = entry.get('last_params', {})
            fire.ml_area_ha = entry.get('ml_area_ha', -1.0)
            fire.agreement_pct = entry.get('agreement_pct', -1.0)
            fire.previously_accepted = entry.get(
                'previously_accepted', False)
            fire.previously_accepted_agreement_pct = float(
                entry.get('previously_accepted_agreement_pct', -1.0))

            # Restore serial gallery. Each entry's classified.bin must
            # still be on disk — drop entries whose files were deleted
            # out of band (manual cleanup, external wipe). The 'previous
            # accepted snapshot' run (is_previous=True) is restored
            # unconditionally; its backing files live in accepted output,
            # not the .web_cache directory.
            saved_serial = entry.get('serial_results')
            if isinstance(saved_serial, list) and saved_serial:
                clean_serial = []
                for r in saved_serial:
                    if not isinstance(r, dict):
                        continue
                    clf = r.get('classified', '')
                    if r.get('is_previous'):
                        clean_serial.append(dict(r))
                        continue
                    if clf and os.path.isfile(clf):
                        clean_serial.append(dict(r))
                if clean_serial:
                    fire.serial_results = clean_serial

            saved_settings = entry.get('serial_settings')
            if isinstance(saved_settings, list) and saved_settings:
                clean_settings = []
                for s in saved_settings:
                    if not isinstance(s, dict):
                        continue
                    clean_settings.append({
                        'label': str(s.get('label', '') or ''),
                        'params': dict(s.get('params', {}) or {}),
                    })
                if clean_settings:
                    fire.serial_settings = clean_settings

            # Fallback: if fire_state.yaml predates the serial_results
            # persistence change, reconstruct a partial gallery by
            # scanning the cache dir for per-run classified.bin files.
            # Setting labels and params are lost (they lived only in
            # memory), but run_id, file paths, agreement_pct, and
            # ml_area_ha can be recovered. Accept/Rebrush still work.
            if not fire.serial_results:
                try:
                    import re as _re
                    pat = _re.compile(
                        r'^' + _re.escape(fn)
                        + r'_serial_(\d+)_classified\.bin$')
                    scanned = []
                    for name in os.listdir(cache_dir):
                        m = pat.match(name)
                        if not m:
                            continue
                        rid = int(m.group(1))
                        clf = os.path.join(cache_dir, name)
                        comp = os.path.join(
                            cache_dir, f'{fn}_serial_{rid}.png')
                        entry_ = {
                            'run_id': rid,
                            'setting_idx': 0,
                            'run_idx': 0,
                            'setting_label': '',
                            'params': {},
                            'classified': clf,
                            'comparison': comp if os.path.isfile(comp)
                                          else '',
                            'agreement_pct': _compute_agreement_cb(
                                fire, clf_path=clf),
                            'ml_area_ha': _compute_ml_area_cb(fire, clf),
                        }
                        scanned.append(entry_)
                    if scanned:
                        scanned.sort(key=lambda r: r['run_id'])
                        fire.serial_results = scanned
                        sys.stderr.write(
                            f'[load] Rebuilt {len(scanned)} serial '
                            f'gallery entries for {fn} from cache scan '
                            f'(no persisted serial_results).\n')
                except Exception as exc:
                    sys.stderr.write(
                        f'[load] WARNING: serial gallery rebuild '
                        f'failed for {fn}: {exc}\n')
                    sys.stderr.flush()

            # Validate critical files exist before restoring status
            if saved_status in ('ready', 'mapped'):
                # A file missing from the RAMDISK is not a missing
                # file.
                #
                # /ram is tmpfs, so a reboot empties it while the
                # durable store on real disk still holds every stack.
                # Treating that as "the saved state is corrupt" sent
                # every fire back to PENDING and re-prepared it from
                # scratch -- minutes of rebuilding, after a restart in
                # which nothing had actually changed. ensure_aoi_stack()
                # restores from the store on first use, so a fire whose
                # stack is in the store is ready, not pending.
                def _have(path):
                    if not path:
                        return False
                    if os.path.isfile(path):
                        return True
                    try:
                        from .durable import store_dir
                        d = store_dir()
                        return bool(d) and os.path.isfile(
                            os.path.join(d, os.path.basename(path)))
                    except Exception:
                        return False

                crop_ok = _have(fire.crop_bin)
                hint_ok = _have(fire.hint_bin)
                if crop_ok and not os.path.isfile(fire.crop_bin or ''):
                    sys.stderr.write(
                        '[persistence] %s: stack is in the durable '
                        'store, not on the ramdisk; keeping its saved '
                        'status instead of re-preparing\n' % fn)
                if crop_ok and hint_ok:
                    fire.status = FireStatus(saved_status)
                    restored += 1
                else:
                    fire.status = FireStatus.PENDING
                    # Pass-2 init_fires_from_disk planted 'interrupted;
                    # retry create' when it found this fire's .web_cache
                    # dir. Now that we've verified the saved state is
                    # actually corrupt (files missing) and downgraded to
                    # PENDING, the placeholder error message is stale;
                    # leaving it makes the UI show "PENDING" alongside
                    # an unrelated error.
                    fire.error_msg = ''
            elif saved_status == 'accepted':
                fire.status = FireStatus.ACCEPTED
                restored += 1
            elif saved_status == 'error':
                fire.status = FireStatus.ERROR
                restored += 1
            # MAPPING/PREPARING on disk means crashed mid-work — reset
            elif saved_status in ('mapping', 'preparing'):
                # Check if a mapped result exists in cache
                comp = os.path.join(
                    cache_dir, f'{fn}_comparison.png')
                if os.path.isfile(comp):
                    fire.status = FireStatus.MAPPED
                    fire.last_comparison = comp
                    restored += 1
                else:
                    fire.status = FireStatus.READY
        elif saved_status == 'accepted':
            fire.status = FireStatus.ACCEPTED
        elif saved_status == 'error':
            # ERROR fires don't necessarily have a cache_dir on disk
            # (e.g., LAADS auth failed before any artefact was written).
            # Restore them so the operator sees the original failure
            # message rather than a silent transition to PENDING.
            fire.status = FireStatus.ERROR
            restored += 1

    if restored:
        sys.stderr.write(
            f'[load] Restored state for {restored} fire(s) '
            f'from fire_state.yaml\n')
        sys.stderr.flush()


def _save_active_year():
    """Persist the currently-active year so it survives restarts."""
    if not state.shared_root:
        return
    try:
        path = os.path.join(state.shared_root, 'active_year.yaml')
        _atomic_yaml_dump(path, {'active_year': int(state.active_year)},
                          mode=0o644)
    except Exception as exc:
        sys.stderr.write(
            f'[save] WARNING: Failed to save active year: {exc}\n')
        sys.stderr.flush()


def _switch_year(year: int) -> tuple[bool, str]:
    """Re-point active-year state to *year* without restarting the server.

    Fails fast if any long-running job is in flight (one-shot mapping,
    batch mapping, rebrush). Returns (ok, message). On success the caller
    should persist and notify clients to reload.
    """
    if not isinstance(year, int):
        return False, 'year must be an int'
    if year not in state.rasters_by_year:
        return False, f'unknown year {year}'
    if year == state.active_year:
        return True, 'already active'

    # Busy checks — refuse mid-job rather than corrupting in-flight state.
    with state.lock:
        if state.current_job is not None:
            return False, ('A mapping job is running '
                           f'(fire {state.current_job.get("fire_numbe")}). '
                           'Wait for it to finish or cancel it.')
        if state.batch_status and state.batch_status.get('running'):
            return False, ('A batch mapping is running '
                           f'(fire {state.batch_status.get("current_fire") or "?"}). '
                           'Cancel it from the fire list or wait.')
    # Rebrush workers run outside _gpu_lock — check explicitly so the
    # switch doesn't wipe fire_state.yaml out from under a running
    # class_brush.exe.
    with _rebrush_procs_lock:
        if _rebrush_procs:
            active = ', '.join(sorted(_rebrush_procs.keys())[:3])
            more = ('' if len(_rebrush_procs) <= 3
                    else f' (+{len(_rebrush_procs) - 3} more)')
            return False, (f'A rebrush is running on fire {active}{more}. '
                           'Cancel it or wait.')

    from batch_fire_mapping.run_fire_mapping import get_raster_info

    new_raster = state.rasters_by_year[year]
    new_outdir = state.outdirs_by_year[year]

    # Persist current year's state before swapping so nothing is lost.
    _save_fire_state()

    try:
        crs_wkt, gt, W, H = get_raster_info(new_raster)
    except Exception as exc:
        return False, f'Failed to read raster: {exc}'

    # Atomic swap under the state lock. Fires are rebuilt from disk
    # against the new outdir; the polygon-driven init step is gone.
    with state.lock:
        state.active_year    = year
        state.raster_path    = new_raster
        state.output_root    = new_outdir
        state.raster_crs     = crs_wkt
        state.raster_gt      = gt
        state.raster_W       = W
        state.raster_H       = H
        state.fires          = {}
        state.init_fires_from_disk()

    _load_fire_state()
    _save_active_year()

    sys.stderr.write(
        f'[switch_year] Active year -> {year}, {len(state.fires)} fire(s)\n')
    sys.stderr.flush()
    _push_notification_cb(
        None, 'info',
        f'Active year switched to {year}',
        f'{len(state.fires)} fire(s) loaded. Reload the page to see the '
        'new fire list.',
        action={'url': '/', 'label': 'Reload fire list'})
    return True, 'ok'
