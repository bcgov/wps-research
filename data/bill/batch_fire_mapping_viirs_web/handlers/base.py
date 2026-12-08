"""Base FireHandler mixin: route tables, auth gate, response helpers.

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
from urllib.parse import urlparse, unquote, parse_qs, quote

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


class BaseHandler:
    # -- Routing tables (compiled once) --
    ROUTES_GET = [
        (re.compile(r'^/$'), 'handle_fire_list'),
        (re.compile(r'^/login$'), 'handle_login_page'),
        (re.compile(r'^/logout$'), 'handle_logout'),
        (re.compile(r'^/admin$'), 'handle_admin_page'),
        (re.compile(r'^/new_fire$'), 'handle_new_fire_page'),
        (re.compile(r'^/api/year/(?P<y>\d+)/overview\.png$'),
         'handle_api_year_overview_png'),
        (re.compile(r'^/api/year/(?P<y>\d+)/overview_low\.png$'),
         'handle_api_year_overview_low_png'),
        (re.compile(r'^/api/year/(?P<y>\d+)/overview_meta$'),
         'handle_api_year_overview_meta'),
        (re.compile(r'^/api/bcws/overlay$'), 'handle_api_bcws_overlay'),
        (re.compile(r'^/api/tiles/overlay$'), 'handle_api_tiles_overlay'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/manifest$'),
         'handle_api_fire_manifest'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/overlays$'),
         'handle_api_fire_overlays'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/date_plot$'),
         'handle_api_fire_date_plot'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/geo$'),
         'handle_api_fire_geo'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/bcws_mask$'),
         'handle_api_bcws_mask'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/bands$'),
         'handle_api_bands'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/next_coverage$'),
         'handle_api_next_coverage'),
        (re.compile(r'^/api/acq_plans/status$'),
         'handle_api_acq_plans_status'),
        (re.compile(r'^/api/acq_plans/diag$'),
         'handle_api_acq_plans_diag'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/diagnose$'),
         'handle_api_fire_diagnose'),
        (re.compile(r'^/api/viirs/overlay$'), 'handle_api_viirs_overlay'),
        (re.compile(
            r'^/api/fire/preview_hint/(?P<preview_id>[A-Za-z0-9_-]+)/'
            r'(?P<view>[A-Za-z0-9_-]+)\.png$'),
         'handle_api_fire_preview_hint_png'),
        (re.compile(r'^/fire/(?P<fire_numbe>[^/]+)$'), 'handle_fire_page'),
        (re.compile(r'^/api/fires$'), 'handle_api_fires'),
        (re.compile(r'^/api/settings$'), 'handle_api_settings_get'),
        (re.compile(r'^/api/memory$'), 'handle_api_memory'),
        (re.compile(r'^/api/access/status$'), 'handle_api_access_status'),
        (re.compile(r'^/api/batch/status$'), 'handle_api_batch_status'),
        (re.compile(r'^/api/admin/ips$'), 'handle_api_admin_ips'),
        (re.compile(r'^/api/admin/queue$'), 'handle_api_admin_queue'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/preview/(?P<view>[^/]+)$'),
         'handle_api_preview'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/comparison$'),
         'handle_api_comparison'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/brush_comparison$'),
         'handle_api_brush_comparison'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/status$'),
         'handle_api_status'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/download_imagery$'),
         'handle_api_download_imagery'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/download_status$'),
         'handle_api_download_status'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/download$'),
         'handle_api_download'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/console$'),
         'handle_api_console'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/serial_results$'),
         'handle_api_serial_results'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/recommended$'),
         'handle_api_recommended_get'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/serial/(?P<run_id>[0-9]+)/image$'),
         'handle_api_serial_image'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/ml_mask$'),
         'handle_api_ml_mask'),
        (re.compile(r'^/api/report$'), 'handle_api_report'),
        (re.compile(r'^/api/fires/hidden$'), 'handle_api_fires_hidden'),
        (re.compile(r'^/api/years$'), 'handle_api_years'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/progress$'),
         'handle_api_progress'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/l2_dates$'),
         'handle_api_l2_dates'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/mrap_dates$'),
         'handle_api_mrap_dates'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/cloud_cover$'),
         'handle_api_cloud_cover'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/sources$'),
         'handle_api_sources'),
        (re.compile(r'^/api/orphans$'), 'handle_api_orphans'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/products$'),
         'handle_api_products'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/build_status$'),
         'handle_api_build_status'),
        (re.compile(r'^/api/mirror/status$'), 'handle_api_mirror_status'),

        (re.compile(r'^/api/queue$'), 'handle_api_queue'),
        (re.compile(r'^/api/notifications$'),
         'handle_api_notifications_get'),
        (re.compile(r'^/api/cache/status$'), 'handle_api_cache_status'),
        (re.compile(r'^/static/(?P<path>.+)$'), 'handle_static'),
    ]
    ROUTES_POST = [
        # Applying a start date REBUILDS the composite, so it is a
        # POST. It was registered in ROUTES_GET, which is why the
        # listing worked and Apply came back 404.
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/l2_date$'),
         'handle_api_l2_date_apply'),
        (re.compile(r'^/login$'), 'handle_login_post'),
        (re.compile(r'^/api/bcws/refresh$'), 'handle_api_bcws_refresh'),
        # POST: it triggers a refresh. It was registered under GET, so
        # the Retry download button's POST never matched and 404'd --
        # the same mistake as rename and exclude_b8.
        (re.compile(r'^/api/acq_plans/refresh$'),
         'handle_api_acq_plans_refresh'),
        (re.compile(r'^/api/fire/create$'), 'handle_api_fire_create'),
        # POST: the client uploads the two rendered frames, so this
        # takes a body even though the response is a download.
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/interlaced_gif$'),
         'handle_api_interlaced_gif'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/rename$'),
         'handle_api_fire_rename'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/erase$'),
         'handle_api_erase'),
        (re.compile(r'^/api/fire/(?P<fire_numbe>[^/]+)/bands$'),
         'handle_api_bands'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/erase_revert$'),
         'handle_api_erase_revert'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/exclude_b8$'),
         'handle_api_exclude_b8'),
        (re.compile(r'^/api/fire/preview_hint$'),
         'handle_api_fire_preview_hint'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/cancel_create$'),
         'handle_api_fire_cancel_create'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/clear_new$'),
         'handle_api_fire_clear_new'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/prepare$'),
         'handle_api_prepare'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/hint_mode$'),
         'handle_api_hint_mode'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/post_source$'),
         'handle_api_post_source'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/date_plot/rebuild$'),
         'handle_api_date_plot_rebuild'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/accept$'),
         'handle_api_accept'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/map$'),
         'handle_api_map'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/remove$'),
         'handle_api_remove'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/sources/delete$'),
         'handle_api_sources_delete'),
        (re.compile(r'^/api/orphans/purge$'), 'handle_api_orphans_purge'),
        (re.compile(r'^/api/settings$'), 'handle_api_settings_post'),
        (re.compile(r'^/api/batch/map$'), 'handle_api_batch_map'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/notes$'),
         'handle_api_notes'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/serial_map$'),
         'handle_api_serial_map'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/kgc_map$'),
         'handle_api_kgc_map'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/kgc_cancel$'),
         'handle_api_kgc_cancel'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/recommended$'),
         'handle_api_recommended_post'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/serial/(?P<run_id>[0-9]+)/accept$'),
         'handle_api_serial_accept'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/serial/cancel$'),
         'handle_api_serial_cancel'),
        (re.compile(r'^/api/admin/ip/(?P<action>approve|block|revoke|restore|unrevoke|unblock)$'),
         'handle_api_admin_ip_action'),
        (re.compile(r'^/api/admin/known/clear$'),
         'handle_api_admin_known_clear'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/build_products$'),
         'handle_api_build_products'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/auto_refresh_l2$'),
         'handle_api_auto_refresh_l2'),
        (re.compile(r'^/api/mirror/metadata_query$'),
         'handle_api_mirror_metadata_query'),
        (re.compile(r'^/api/mirror/auto_update$'),
         'handle_api_mirror_auto_update'),
        (re.compile(r'^/api/client/info$'), 'handle_api_client_info'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/unhide$'),
         'handle_api_unhide'),
        (re.compile(r'^/api/batch/cancel$'), 'handle_api_batch_cancel'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/rebrush$'),
         'handle_api_rebrush'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/rebrush/cancel$'),
         'handle_api_rebrush_cancel'),
        (re.compile(
            r'^/api/fire/(?P<fire_numbe>[^/]+)/abort$'),
         'handle_api_fire_abort'),
        (re.compile(r'^/api/notifications/ack$'),
         'handle_api_notifications_ack'),
        (re.compile(r'^/api/cache/sweep$'), 'handle_api_cache_sweep'),
        (re.compile(r'^/api/year/switch$'), 'handle_api_year_switch'),
    ]

    # Paths that bypass IP checks (pending page needs CSS/logo + status poll)
    _IP_EXEMPT = {'/api/access/status', '/static/style.css',
                  '/static/BC-Wildfire-Service-logo.png'}
    # Paths that bypass ALL auth (login page, static assets for login)
    _NO_SESSION = {'/login', '/static/style.css',
                   '/static/BC-Wildfire-Service-logo.png'}

    # Everything that must still prove admin. Checked by prefix so a
    # future /admin/... or /api/admin/... route is covered the moment
    # it is added, rather than silently becoming public.
    _ADMIN_PREFIXES = ('/admin', '/api/admin')

    # How long an admin sign-in stays good for the admin area.
    #
    # The session itself lasts longer -- it is what keeps the Logout
    # button and the admin role visible. This is narrower: re-entering
    # the admin area after a break asks for the password again, so
    # walking away from an unlocked browser does not leave the admin
    # pages open to whoever sits down next.
    _ADMIN_REVERIFY_S = 15 * 60

    @staticmethod
    def _admin_fresh(sess) -> bool:
        """Has this session proved the admin password recently?"""
        if not sess or sess.get('role') != 'admin':
            return False
        try:
            return (time.time() - float(sess.get('admin_verified_at', 0))
                    ) <= BaseHandler._ADMIN_REVERIFY_S
        except (TypeError, ValueError):
            return False

    @classmethod
    def _is_admin_path(cls, path: str) -> bool:
        return any(path == p or path.startswith(p + '/')
                   for p in cls._ADMIN_PREFIXES)


    def _route(self, routes):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        for pattern, handler_name in routes:
            m = pattern.match(path)
            if m:
                getattr(self, handler_name)(**m.groupdict())
                return True
        return False

    # ================================================================
    # Authentication & IP access control (cookie-based sessions)
    # ================================================================

    def _get_cookie(self, name: str) -> str:
        """Extract a cookie value from the Cookie header."""
        raw = self.headers.get('Cookie', '')
        for part in raw.split(';'):
            part = part.strip()
            if part.startswith(name + '='):
                return part[len(name) + 1:]
        return ''

    def _client_ip(self) -> str:
        """Get the client IP, respecting --trust_proxy."""
        raw = self.client_address[0]
        if getattr(state, 'trust_proxy', False):
            xff = self.headers.get('X-Forwarded-For', '')
            if xff:
                raw = xff.split(',')[-1].strip()
        return _normalize_ip(raw)

    def _session_hash(self) -> str:
        """Return the SHA-256 hash of the session cookie, or '' if none.

        Used to key per-session notifications. Safe to call after
        _check_session has set or cleared ``self._session_hash_cached``.
        """
        return getattr(self, '_session_hash_cached', '') or ''

    def _check_session(self) -> str | None:
        """Check session cookie. Returns role or None."""
        self._username = ''
        self._role = ''
        self._session_hash_cached = ''

        # No passwords configured → everyone is admin
        if not state.admin_password and not state.user_password:
            self._role = 'admin'
            return 'admin'

        raw_token = self._get_cookie('session')
        if not raw_token:
            return None
        token = _hash_token(raw_token)

        with state.lock:
            if token not in state.sessions:
                return None
            session = state.sessions[token]

            # Check expiry
            try:
                created = datetime.datetime.fromisoformat(
                    session['created_at'])
                age = (datetime.datetime.now() - created).total_seconds()
                if age > _SESSION_MAX_AGE:
                    del state.sessions[token]
                    _save_sessions()
                    return None
            except (KeyError, ValueError):
                del state.sessions[token]
                return None

        self._username = session.get('username', '')
        self._role = session.get('role', 'user')
        self._session_hash_cached = token
        return self._role

    def _check_ip(self, role: str) -> bool:
        """Check IP access. Admins auto-approve. Returns True if allowed."""
        ip = self._client_ip()
        username = getattr(self, '_username', '')

        save_needed = False
        with state.lock:
            # Blocked IPs are blocked even for admins
            if ip in state.blocked_ips:
                blocked = True
            else:
                blocked = False

            if not blocked:
                if role == 'admin':
                    if ip not in state.approved_ips:
                        state.approved_ips[ip] = {
                            'username': username,
                            'role': 'admin',
                            'approved_by': 'auto (admin)',
                            'timestamp': datetime.datetime.now().isoformat(
                                timespec='seconds'),
                        }
                        save_needed = True
                    else:
                        state.approved_ips[ip]['username'] = username
                        state.approved_ips[ip]['role'] = 'admin'
                    state.pending_ips.pop(ip, None)
                    approved_admin = True
                    approved_user = False
                elif ip in state.approved_ips:
                    state.approved_ips[ip]['username'] = username
                    state.approved_ips[ip]['role'] = 'user'
                    approved_admin = False
                    approved_user = True
                else:
                    # Unknown IP → pending
                    now = datetime.datetime.now().isoformat(
                        timespec='seconds')
                    if ip not in state.pending_ips:
                        state.pending_ips[ip] = {
                            'username': username,
                            'first_seen': now,
                            'last_seen': now,
                        }
                    else:
                        state.pending_ips[ip]['last_seen'] = now
                        state.pending_ips[ip]['username'] = username
                    approved_admin = False
                    approved_user = False

        if blocked:
            self._send_html(render_template('pending.html', {
                'ip': ip,
                'title': 'Access Denied',
                'message': 'Your IP address has been blocked by an '
                           'administrator.',
                'auto_refresh': 'false',
            }), 403)
            return False

        if save_needed:
            _save_ip_list()
        if approved_admin or approved_user:
            return True

        self._send_html(render_template('pending.html', {
            'ip': ip,
            'title': 'Access Pending',
            'message': 'Your IP address has been registered. '
                       'An administrator will review your access request.',
            'auto_refresh': 'true',
        }))
        return False

    def _redirect(self, url, status=302):
        self.send_response(status)
        self.send_header('Location', url)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()

    def _gate(self) -> str | None:
        """Full auth + IP gate. Returns role or None."""
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        # Login page and static assets — no session needed
        if path in self._NO_SESSION or path.startswith('/static/'):
            self._role = ''
            self._username = ''
            return 'none'

        # Ordinary use needs no login.
        #
        # Only the admin area is protected now. A session still confers
        # 'admin' when one exists, so an admin who has logged in keeps
        # their role everywhere; everyone else browses as 'user'
        # without being asked for anything.
        role = self._check_session()
        if role == 'admin' and self._is_admin_path(path):
            # Signed in, but how long ago? The admin area re-asks.
            tok = self._get_cookie('session')
            sess = (state.sessions.get(_hash_token(tok))
                    if tok else None) or {}
            if not self._admin_fresh(sess):
                self._redirect('/login?next=' + quote(path, safe=''))
                return None
            # Still using it: keep the clock running rather than
            # interrupting someone mid-task.
            try:
                with state.lock:
                    sess['admin_verified_at'] = time.time()
            except Exception:
                pass
        if role is not None and role != 'admin' \
                and self._is_admin_path(path):
            # A leftover 'user' session from before logins were dropped
            # would otherwise reach the handler and be met with a bare
            # 403. Ask for admin credentials instead, which is what the
            # visitor actually needs to supply.
            self._redirect('/login?next=' + quote(path, safe=''))
            return None
        if role is None:
            if self._is_admin_path(path):
                # The admin area is the ONE place that still demands
                # credentials. Send the browser to the login page
                # rather than a bare 403 so there is somewhere to type
                # them.
                self._redirect('/login?next=' + quote(path, safe=''))
                return None
            self._role = 'user'
            self._username = ''
            role = 'user'

        # IP-exempt paths (access-status polling)
        if path in self._IP_EXEMPT:
            return role

        # IP access control: open by default, still tracked.
        #
        # Requiring approval would reintroduce the barrier that removing
        # the login was meant to lift -- analysts would wait on a
        # pending page instead of a password prompt. So every address is
        # allowed unless an admin has closed the gate on it, and every
        # address is still RECORDED, which is what makes closing the
        # gate possible: the admin cannot revoke an address they have
        # never seen.
        if self._is_admin_path(path):
            if not self._check_ip(role):
                return None
        else:
            if not self._track_ip(role):
                return None

        return role

    # How stale a last_seen may get before the IP list is rewritten.
    # Saving on every request would rewrite the file continuously for
    # no benefit; five minutes keeps "who has used this" useful while
    # costing almost nothing.
    _IP_TOUCH_INTERVAL = 300

    # Browser families worth naming, in the order they must be tested:
    # several send more than one of these tokens, and the FIRST match
    # here is the one that identifies the browser rather than the
    # engine it is built on. Edge before Chrome, Chrome before Safari.
    _UA_RULES = (
        ('Edg/', 'Edge'),
        ('OPR/', 'Opera'),
        ('Chrome/', 'Chrome'),
        ('Firefox/', 'Firefox'),
        ('Version/', 'Safari'),
    )

    # Operating systems, most specific first: an iPad reports "Mac OS
    # X" too, and Android reports Linux, so order decides correctness.
    _OS_RULES = (
        ('iPhone', 'iOS'),
        ('iPad', 'iPadOS'),
        ('Android', 'Android'),
        ('Windows NT 10', 'Windows 10/11'),
        ('Windows NT', 'Windows'),
        ('Mac OS X', 'macOS'),
        ('CrOS', 'ChromeOS'),
        ('Linux', 'Linux'),
    )

    def _os_name(self) -> str:
        """Readable operating system from the User-Agent header."""
        ua = self.headers.get('User-Agent') or ''
        if not ua:
            return ''
        for token, name in self._OS_RULES:
            if token in ua:
                return name
        return ''

    def _browser_name(self) -> str:
        """Readable 'Name version' from the User-Agent header.

        A full UA string is unreadable in a table; the family and major
        version answer the question actually being asked, which is what
        someone is using to reach the server. The raw string is kept
        alongside for anything this misses.
        """
        ua = self.headers.get('User-Agent') or ''
        if not ua:
            return ''
        for token, name in self._UA_RULES:
            i = ua.find(token)
            if i < 0:
                continue
            ver = ua[i + len(token):].split(' ')[0].split('.')[0]
            return f'{name} {ver}'.strip() if ver.isdigit() else name
        # Not a browser we know: keep something identifiable rather
        # than an empty cell.
        return ua.split(' ')[0][:40]

    def _track_ip(self, role: str) -> bool:
        """Record this address and say whether it may proceed.

        Returns False (and sends the refusal) only for an address an
        admin has explicitly closed.
        """
        ip = self._client_ip()
        now_iso = datetime.datetime.now().isoformat(timespec='seconds')
        now_s = time.time()
        save_needed = False

        with state.lock:
            if ip in state.blocked_ips:
                # The one denial state.
                #
                # "Revoked" used to be separate, on the reasoning that
                # withdrawing access differs from refusing it. In
                # practice both mean "this address is not to be
                # served", both are set by an admin, and two lists that
                # deny identically are two chances to disagree about
                # who is shut out.
                info = state.blocked_ips[ip]
                info['last_seen'] = now_iso
                blocked = 'blocked'
            else:
                blocked = False
                entry = state.approved_ips.get(ip)
                if entry is None:
                    # First sighting. Recorded as auto-allowed so the
                    # admin page can tell these apart from addresses
                    # somebody deliberately approved.
                    state.approved_ips[ip] = {
                        'username': getattr(self, '_username', '') or '',
                        'role': role or 'user',
                        'auto': True,
                        'first_seen': now_iso,
                        'last_seen': now_iso,
                        'timestamp': now_iso,
                        'browser': self._browser_name(),
                        'os': self._os_name(),
                        'user_agent': (self.headers.get('User-Agent')
                                       or '')[:300],
                        'ever_admin': (role == 'admin'),
                        'hits': 1,
                    }
                    save_needed = True
                    sys.stderr.write(f'[access] new address {ip}\n')
                else:
                    entry['last_seen'] = now_iso
                    try:
                        entry['hits'] = int(entry.get('hits', 0)) + 1
                    except (TypeError, ValueError):
                        entry['hits'] = 1
                    # Keep the browser current: the same address can be
                    # a different machine tomorrow, and the last one
                    # seen is the useful answer.
                    b = self._browser_name()
                    if b and entry.get('browser') != b:
                        entry['browser'] = b
                        entry['user_agent'] = (
                            self.headers.get('User-Agent') or '')[:300]
                        save_needed = True
                    o = self._os_name()
                    if o and entry.get('os') != o:
                        entry['os'] = o
                        save_needed = True
                    if not entry.get('first_seen'):
                        entry['first_seen'] = entry.get('timestamp',
                                                        now_iso)
                    if role == 'admin':
                        # Sticky. An address that has ever signed in as
                        # admin stays marked as one: the session
                        # expires, but the fact that somebody there
                        # holds the password does not, and that is the
                        # thing worth knowing when reading this list.
                        if not entry.get('ever_admin'):
                            entry['ever_admin'] = True
                            save_needed = True
                        entry['role'] = 'admin'
                    elif entry.get('ever_admin'):
                        entry['role'] = 'admin'
                    last = entry.get('_last_saved', 0)
                    if now_s - float(last or 0) > self._IP_TOUCH_INTERVAL:
                        entry['_last_saved'] = now_s
                        save_needed = True
                # An address that was pending under the old approval
                # flow is no longer waiting for anything.
                state.pending_ips.pop(ip, None)

        if save_needed:
            try:
                _save_ip_list()
            except Exception as exc:
                sys.stderr.write(
                    f'[access] could not save the IP list: {exc}\n')

        if blocked:
            self.send_error(403, 'Access from this address is blocked.')
            return False
        return True

    def do_GET(self):
        if self._gate() is None:
            return
        if not self._route(self.ROUTES_GET):
            self.send_error(404)

    def do_POST(self):
        if self._gate() is None:
            return
        # CSRF protection — exempt login form, require header on API calls
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path != '/login':
            origin = self.headers.get('Origin', '')
            x_req = self.headers.get('X-Requested-With', '')
            if origin:
                # Accept if origin matches startup-computed set OR
                # the Host header the client actually connected to
                # (same-origin: browser sets Origin = scheme://host)
                allowed = set(state.allowed_origins)
                host_hdr = self.headers.get('Host', '')
                if host_hdr:
                    allowed.add(f'http://{host_hdr}')
                if origin not in allowed:
                    self.send_error(403, 'Cross-origin request blocked')
                    return
            elif not x_req:
                # X-Requested-With triggers CORS preflight, so
                # cross-origin requests with this header are blocked
                # by the browser (server sends no CORS headers).
                self.send_error(403, 'Missing origin header')
                return
        if not self._route(self.ROUTES_POST):
            self.send_error(404)

    # -- Response helpers --

    # Below this size compression costs more than it saves.
    _GZIP_MIN_BYTES = 1024

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode()
        raw_len = len(body)
        encoding = None

        # The overlays payload alone is ~1.5 MB of coordinate text and
        # compresses roughly 7x. Only applied when the client actually
        # advertises gzip, and never for tiny bodies where the header
        # overhead would dominate.
        try:
            accepts = (self.headers.get('Accept-Encoding') or '').lower()
            if 'gzip' in accepts and raw_len >= self._GZIP_MIN_BYTES:
                import gzip as _gzip
                packed = _gzip.compress(body, 6)
                # Guard against incompressible payloads growing.
                if len(packed) < raw_len:
                    body = packed
                    encoding = 'gzip'
        except Exception as exc:
            sys.stderr.write(f'[gzip] skipped: {exc}\n')

        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        if encoding:
            self.send_header('Content-Encoding', encoding)
            # Surfaced so the browser console can confirm compression
            # is actually happening rather than silently disabled.
            self.send_header('X-Uncompressed-Bytes', str(raw_len))
            self.send_header('Access-Control-Expose-Headers',
                             'X-Uncompressed-Bytes')
            self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_html(self, html, status=200):
        body = html.encode()
        self.send_response(status)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath, media_type=None, cache_seconds=None,
                   extra_headers=None, revalidate=False):
        if not os.path.isfile(filepath):
            self.send_error(404)
            return
        # revalidate: the browser keeps the file but checks it on each
        # use, by a checksum of the file (its size and modification
        # time) -- an unchanged preview costs a tiny "304 not modified",
        # a re-rendered one is always fetched fresh. "immutable for a
        # day" kept a re-rendered preview stale for up to a day, because
        # its URL is keyed on the stack, not on the picture.
        etag = None
        if revalidate:
            try:
                _st = os.stat(filepath)
                etag = f'"{_st.st_size:x}-{_st.st_mtime_ns:x}"'
            except OSError:
                etag = None
            _inm = ''
            try:
                _inm = self.headers.get('If-None-Match') or ''
            except Exception:
                _inm = ''
            if etag and etag in [t.strip() for t in _inm.split(',')]:
                self.send_response(304)
                self.send_header('ETag', etag)
                self.send_header('Cache-Control', 'private, no-cache')
                for _k, _v in (extra_headers or {}).items():
                    try:
                        self.send_header(_k, _v)
                    except Exception:
                        pass
                self.end_headers()
                return
        if media_type is None:
            media_type = (mimetypes.guess_type(filepath)[0]
                          or 'application/octet-stream')
        with open(filepath, 'rb') as f:
            data = f.read()
        self.send_response(200)
        self.send_header('Content-Type', media_type)
        self.send_header('Content-Length', str(len(data)))
        if revalidate and etag:
            self.send_header('ETag', etag)
            self.send_header('Cache-Control', 'private, no-cache')
        elif cache_seconds is not None:
            # Safe to cache aggressively when the URL is itself
            # content-keyed (the caller's query string changes
            # whenever the underlying file does) -- "immutable" tells
            # the browser not to even revalidate with the server
            # until the URL changes, which is the whole point: a
            # 50-100MB+ overview PNG should be fetched once per
            # raster, not once per page load.
            self.send_header(
                'Cache-Control',
                f'public, max-age={cache_seconds}, immutable')
        # Extra headers let a response describe itself -- notably the
        # georeferencing of the raster a preview was rendered from.
        # Attaching it to the IMAGE removes any chance of the client
        # pairing a picture with the wrong geotransform, which
        # every name-based lookup scheme is prone to.
        for _k, _v in (extra_headers or {}).items():
            try:
                self.send_header(_k, _v)
            except Exception:
                pass
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # The client went away mid-transfer -- navigating off the
            # page while a ~100 MB overview PNG is still downloading
            # does this routinely. It is a normal client-side event,
            # not a server fault, so log one line instead of dumping a
            # traceback that looks like a crash.
            sys.stderr.write(
                f'[http] client disconnected during '
                f'{os.path.basename(filepath)}; transfer aborted\n')

    _MAX_BODY = 1_000_000  # 1 MB

    def _read_body(self) -> dict | None:
        """Read and parse JSON body. Returns None (and sends 413/400) on error."""
        try:
            length = int(self.headers.get('Content-Length', 0))
        except (TypeError, ValueError):
            self.send_error(400, 'Malformed Content-Length')
            return None
        if length < 0:
            self.send_error(400, 'Malformed Content-Length')
            return None
        if length == 0:
            return {}
        if length > self._MAX_BODY:
            self.send_error(413, 'Request body too large')
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    # -- Logging --

    # Endpoints the UI polls on a timer. They succeed hundreds of times
    # an hour and their log lines drown out everything that matters --
    # in a recent session the extraction progress was buried under a
    # solid wall of "GET /api/fires 200". Successful polls are dropped;
    # non-200 responses are still logged, since a failing poll IS worth
    # seeing.
    _QUIET_POLL_PATHS = ('/api/fires', '/api/notifications',
                         '/api/queue', '/api/batch/status',
                         '/api/mirror/status')

    def log_message(self, format, *args):
        # Print only non-static requests to keep terminal clean
        msg = format % args
        if '/static/' in msg:
            return
        if ' 200 ' in msg and any(p in msg
                                  for p in self._QUIET_POLL_PATHS):
            return
        sys.stderr.write(
            f'[{self.log_date_time_string()}] {msg}\n')


# =========================================================================
# Server factory
# =========================================================================
