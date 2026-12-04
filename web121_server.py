"""Local HTTP AI backend & static server for mobile/web 121-cell Chinese Checkers testing.

Runs on the owner's Mac while serving:
- REST API for strict121 gameplay using existing audited engines (champion v3, C-PVS, Python search, opening book)
- Optional live WDL/endgame-proof analysis via wdl121_display.WDLAnalysis (isolated from playing engines)
- Automatic local archival of expert test games under logs/expert_web_games/ (gitignored)
- Static files from docs/ (identical to GitHub Pages frontend) with full CORS headers
"""
import argparse
from dataclasses import dataclass, field
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import rules121 as rules
from engine121 import Search121
from opening121 import BookEngine
from wdl121_display import WDLAnalysis, terminal_text

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / 'docs'
DEFAULT_LOG_DIR = ROOT / 'logs' / 'expert_web_games'

ENGINE_CATALOG = (
    {'id': 'human', 'label': '人类', 'short': '你', 'is_ai': False},
    {'id': 'v3', 'label': '现役神经网络 v3', 'short': '现役 v3', 'is_ai': True},
    {'id': 'c_pvs', 'label': 'C-PVS 121格', 'short': 'C-PVS', 'is_ai': True},
    {'id': 'python', 'label': 'Python参考搜索', 'short': 'Python搜索', 'is_ai': True},
)
VALID_ENGINE_IDS = {item['id'] for item in ENGINE_CATALOG}
ENGINE_SHORT = {item['id']: item['short'] for item in ENGINE_CATALOG}


def analysis_badge(text):
    if text.startswith('规则已证'):
        return '最优应对 · 已证'
    if text.startswith('续弈估计'):
        return '128模拟 · 续弈估计'
    return '实验模型 · 未校准'


def can_undo_session(game, ai):
    if not game.history:
        return False
    # Human playing second (P2) vs AI (P1): don't undo AI's lone opening move before human has moved.
    if ai[1] != 'human' and ai[2] == 'human' and len(game.history) < 2:
        return False
    return True


def legal_moves_by_start(board, player):
    grouped = {}
    for start, path in rules.get_all_moves(board, player):
        grouped.setdefault(str(start), []).append(list(path))
    return grouped


@dataclass
class GameSession:
    session_id: str
    game: rules.Game
    ai: dict
    use_book: bool
    bottom_first: bool
    tester_name: str = ''
    generation: int = 0
    last_move: list = None
    last_source: str = ''
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    moves_log: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    analysis: object = None
    analysis_enabled: bool = False
    analysis_last_poll: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


THINK_SECONDS = (2.0, 3.5, 5.0, 6.5, 7.0)


def think_seconds(level):
    if level is None:
        return None
    if type(level) is not int or not 1 <= level <= len(THINK_SECONDS):
        raise ValueError('思考档位须为1至5的整数')
    return THINK_SECONDS[level-1]


class EnginePool:
    """Lazy-loaded, thread-safe registry of read-only playing engines (never modifies champion)."""

    def __init__(self, factories=None):
        self._lock = threading.Lock()
        self._raw = {}
        self._wrapped = {}
        self._factories = factories or {}

    def _build_raw(self, engine_id):
        if engine_id in self._factories:
            return self._factories[engine_id]()
        if engine_id == 'python':
            return Search121()
        if engine_id == 'c_pvs':
            from engine_c121 import CSearch121
            return CSearch121()
        if engine_id == 'v3':
            from neural121_registry import load_registered
            return load_registered()
        raise ValueError(f'未知引擎类型：{engine_id}')

    def get(self, engine_id, use_book=True):
        if engine_id == 'human':
            return None
        key = (engine_id, bool(use_book))
        with self._lock:
            if key in self._wrapped:
                return self._wrapped[key]
            if engine_id not in self._raw:
                self._raw[engine_id] = self._build_raw(engine_id)
            raw = self._raw[engine_id]
            engine = BookEngine(raw) if use_book else raw
            self._wrapped[key] = engine
            return engine

    def think(self, engine_id, use_book, board, player, ply, repetitions, seconds=None):
        engine = self.get(engine_id, use_book)
        with self._lock:
            t0 = time.monotonic()
            args = (board.copy(), player, ply, repetitions.copy())
            if seconds is None:
                path, info = engine.think(*args)
            else:
                path = engine.book.choose(*args) if use_book else None
                if path is not None:
                    info = {'book_hit': True, 'nodes': 0}
                elif engine_id == 'v3':
                    raw = engine.engine if use_book else engine
                    path, info = raw.think(*args, time_limit=seconds)
                else:
                    from copy import copy
                    timed = copy(engine.engine if use_book else engine)
                    timed.seconds = seconds
                    timed.max_depth = 62
                    path, info = timed.think(*args)
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return path, info or {}, elapsed_ms


class Web121Service:
    """Stateful multi-session game + analysis service backing the HTTP API."""

    def __init__(
        self,
        engine_pool=None,
        analysis_factory=WDLAnalysis,
        log_dir=DEFAULT_LOG_DIR,
        max_sessions=64,
        session_ttl=21600.0,
        analysis_idle_timeout=25.0,
    ):
        self.engines = engine_pool or EnginePool()
        self.analysis_factory = analysis_factory
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.max_sessions = max_sessions
        self.session_ttl = session_ttl
        self.analysis_idle_timeout = analysis_idle_timeout
        self._sessions = {}
        self._sessions_lock = threading.Lock()
        self._stop_watchdog = threading.Event()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name='web121-watchdog', daemon=True)
        self._watchdog.start()

    def _watchdog_loop(self):
        while not self._stop_watchdog.wait(5.0):
            now = time.time()
            mono = time.monotonic()
            expired = []
            with self._sessions_lock:
                items = list(self._sessions.items())
            for sid, sess in items:
                if now - sess.updated_at > self.session_ttl:
                    expired.append(sid)
                    continue
                with sess.lock:
                    if (
                        sess.analysis is not None
                        and sess.analysis_enabled
                        and mono - sess.analysis_last_poll > self.analysis_idle_timeout
                    ):
                        sess.analysis_enabled = False
                        sess.analysis.update(sess.game, sess.generation, paused=True)
            for sid in expired:
                self._drop_session(sid)

    def _drop_session(self, sid):
        with self._sessions_lock:
            sess = self._sessions.pop(sid, None)
        if sess is not None and sess.analysis is not None:
            try:
                sess.analysis.close()
            except Exception:
                pass

    def close(self):
        self._stop_watchdog.set()
        with self._sessions_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            if sess.analysis is not None:
                try:
                    sess.analysis.close()
                except Exception:
                    pass

    def _persist_session(self, sess):
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            winner, reason = sess.game.result()
            payload = {
                'schema': 'expert-web121-game-v1',
                'profile': rules.PROFILE,
                'session_id': sess.session_id,
                'tester_name': sess.tester_name,
                'created_at': sess.created_at,
                'updated_at': sess.updated_at,
                'ai': {'1': sess.ai[1], '2': sess.ai[2]},
                'use_book': sess.use_book,
                'bottom_first': sess.bottom_first,
                'ply': sess.game.ply,
                'result': {'winner': winner, 'reason': reason},
                'moves': sess.moves_log,
                'notes': sess.notes,
                'final_board': list(sess.game.board),
            }
            target = self.log_dir / f'{sess.session_id}.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(target)
        except Exception:
            # Never break live gameplay due to disk logging error
            pass

    def _get_session(self, session_id):
        if not session_id or not isinstance(session_id, str):
            raise KeyError('缺少有效的对局编号 session_id')
        with self._sessions_lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError('对局不存在或已过期，请开始新对局')
        return sess

    def _serialize_state(self, sess):
        winner, reason = sess.game.result()
        ongoing = winner is None
        current_is_ai = ongoing and sess.ai[sess.game.player] != 'human'
        moves = {} if (not ongoing or current_is_ai) else legal_moves_by_start(sess.game.board, sess.game.player)
        return {
            'session_id': sess.session_id,
            'profile': rules.PROFILE,
            'board': list(sess.game.board),
            'player': sess.game.player,
            'ply': sess.game.ply,
            'turn_no': sess.game.ply // 2 + 1,
            'ai': {'1': sess.ai[1], '2': sess.ai[2]},
            'ai_short': {'1': ENGINE_SHORT[sess.ai[1]], '2': ENGINE_SHORT[sess.ai[2]]},
            'use_book': sess.use_book,
            'bottom_first': sess.bottom_first,
            'tester_name': sess.tester_name,
            'goal_counts': {
                '1': sum(sess.game.board[i] == 1 for i in rules.GOAL[1]),
                '2': sum(sess.game.board[i] == 2 for i in rules.GOAL[2]),
            },
            'result': {
                'winner': winner,
                'reason': reason,
                'text': terminal_text(sess.game),
                'truncated': reason == 'max_ply',
            },
            'need_ai': current_is_ai,
            'can_undo': can_undo_session(sess.game, sess.ai),
            'legal_moves': moves,
            'last_move': list(sess.last_move) if sess.last_move else None,
            'last_source': sess.last_source,
            'generation': sess.generation,
            'notes_count': len(sess.notes),
            'history_len': len(sess.game.history),
        }

    def health(self, auth_required=False):
        return {
            'ok': True,
            'profile': rules.PROFILE,
            'auth_required': bool(auth_required),
            'engines': list(ENGINE_CATALOG),
            'coords': [list(c) for c in rules.COORDS],
            'home': {'1': sorted(rules.HOME[1]), '2': sorted(rules.HOME[2])},
        }

    def new_game(self, ai_p1='human', ai_p2='v3', use_book=True, bottom_first=True, tester_name='', auto_ai=False, think_level=None):
        think_seconds(think_level)
        if ai_p1 not in VALID_ENGINE_IDS or ai_p2 not in VALID_ENGINE_IDS:
            raise ValueError('无效的棋手类型')
        # Pre-validate selected AI engines before creating the session
        for eid in (ai_p1, ai_p2):
            if eid != 'human':
                self.engines.get(eid, bool(use_book))

        stamp = time.strftime('%Y%m%d_%H%M%S')
        sid = f'{stamp}_{secrets.token_hex(4)}'
        sess = GameSession(
            session_id=sid,
            game=rules.Game(),
            ai={1: ai_p1, 2: ai_p2},
            use_book=bool(use_book),
            bottom_first=bool(bottom_first),
            tester_name=str(tester_name or '').strip()[:40],
            generation=1,
        )
        with self._sessions_lock:
            if len(self._sessions) >= self.max_sessions:
                oldest = min(self._sessions.values(), key=lambda s: s.updated_at).session_id
                old_sess = self._sessions.pop(oldest, None)
                if old_sess is not None and old_sess.analysis is not None:
                    try:
                        old_sess.analysis.close()
                    except Exception:
                        pass
            self._sessions[sid] = sess
        self._persist_session(sess)
        if auto_ai and ai_p1 != 'human':
            return self.play_ai_step(sid, think_level)
        return self._serialize_state(sess)

    def get_state(self, session_id):
        sess = self._get_session(session_id)
        with sess.lock:
            sess.updated_at = time.time()
            return self._serialize_state(sess)

    def play_human_move(self, session_id, path, auto_ai=False, expected_ply=None, think_level=None):
        think_seconds(think_level)
        sess = self._get_session(session_id)
        if not isinstance(path, list) or len(path) < 2 or not all(type(x) is int for x in path):
            raise ValueError('走法路径格式无效')
        ai_needed = False
        with sess.lock:
            # Idempotent retry support: if client retried an already-applied move due to flaky network, return current state cleanly.
            if expected_ply is not None and sess.game.ply > int(expected_ply):
                state = self._serialize_state(sess)
                if auto_ai and state['need_ai']:
                    ai_needed = True
                else:
                    return state
            else:
                winner, _ = sess.game.result()
                if winner is not None:
                    raise ValueError('当前对局已结束')
                if sess.ai[sess.game.player] != 'human':
                    raise ValueError('当前轮到 AI 行棋，请稍候')
                if not rules.valid_path(sess.game.board, sess.game.player, path):
                    raise ValueError('该走法不符合 strict121 规则')
                mover = sess.game.player
                ply_before = sess.game.ply
                sess.game.play(path)
                sess.last_move = list(path)
                sess.last_source = ''
                sess.updated_at = time.time()
                sess.moves_log.append({
                    'ply': ply_before,
                    'player': mover,
                    'path': list(path),
                    'source': 'human',
                    'timestamp': sess.updated_at,
                })
                winner_after, _ = sess.game.result()
                ai_needed = bool(auto_ai and winner_after is None and sess.ai[sess.game.player] != 'human')
                if not ai_needed and sess.analysis is not None:
                    sess.analysis.update(sess.game, sess.generation, paused=not sess.analysis_enabled)
                self._persist_session(sess)
                if not ai_needed:
                    return self._serialize_state(sess)

        # Execute immediate AI reply inside the same HTTP round-trip to halve mobile latency
        return self.play_ai_step(session_id, think_level)

    def play_ai_step(self, session_id, think_level=None):
        seconds = think_seconds(think_level)
        sess = self._get_session(session_id)
        with sess.lock:
            winner, _ = sess.game.result()
            if winner is not None:
                return self._serialize_state(sess)
            player = sess.game.player
            engine_id = sess.ai[player]
            if engine_id == 'human':
                raise ValueError('当前轮到人类行棋')
            board_snap = sess.game.board.copy()
            ply_snap = sess.game.ply
            reps_snap = sess.game.repetitions.copy()
            gen_snap = sess.generation
            use_book = sess.use_book

        # Run AI search outside session lock so health/cancel/undo won't deadlock
        path, info, elapsed_ms = self.engines.think(engine_id, use_book, board_snap, player, ply_snap, reps_snap, seconds)
        if not path:
            raise RuntimeError('AI 未返回有效走法')

        with sess.lock:
            # Discard stale move if session was undone or reset while AI was thinking
            if sess.generation != gen_snap or sess.game.ply != ply_snap or sess.game.player != player:
                return self._serialize_state(sess)
            if not rules.valid_path(sess.game.board, player, path):
                raise RuntimeError('搜索返回非法走法')
            sess.game.play(path)
            sess.last_move = list(path)
            is_book = bool(info.get('book_hit'))
            sess.last_source = '上一AI步：开局库' if is_book else '上一AI步：引擎搜索'
            sess.updated_at = time.time()
            sess.moves_log.append({
                'ply': ply_snap,
                'player': player,
                'path': list(path),
                'source': 'opening_book' if is_book else f'engine:{engine_id}',
                'elapsed_ms': elapsed_ms,
                'think_level': think_level,
                'nodes': info.get('nodes'),
                'timestamp': sess.updated_at,
            })
            if sess.analysis is not None:
                sess.analysis.update(sess.game, sess.generation, paused=not sess.analysis_enabled)
            self._persist_session(sess)
            state = self._serialize_state(sess)
            state['ai_move'] = {
                'path': list(path),
                'player': player,
                'book_hit': is_book,
                'elapsed_ms': elapsed_ms,
                'think_level': think_level,
                'nodes': info.get('nodes'),
            }
            return state

    def undo(self, session_id):
        sess = self._get_session(session_id)
        with sess.lock:
            if not can_undo_session(sess.game, sess.ai):
                raise ValueError('当前没有可悔棋的走法')
            sess.generation += 1
            undone_plies = 0
            sess.game.undo()
            undone_plies += 1
            has_ai = any(v != 'human' for v in sess.ai.values())
            has_human = any(v == 'human' for v in sess.ai.values())
            if has_ai and has_human:
                while sess.game.history and sess.ai[sess.game.player] != 'human':
                    sess.game.undo()
                    undone_plies += 1
            sess.last_move = None
            sess.last_source = ''
            sess.updated_at = time.time()
            sess.moves_log.append({
                'event': 'undo',
                'undone_plies': undone_plies,
                'ply_after': sess.game.ply,
                'timestamp': sess.updated_at,
            })
            if sess.analysis is not None:
                sess.analysis.update(sess.game, sess.generation, paused=not sess.analysis_enabled)
            self._persist_session(sess)
            return self._serialize_state(sess)

    def get_analysis(self, session_id, enabled=True):
        sess = self._get_session(session_id)
        with sess.lock:
            sess.updated_at = time.time()
            sess.analysis_enabled = bool(enabled)
            sess.analysis_last_poll = time.monotonic()
            if not enabled:
                if sess.analysis is not None:
                    sess.analysis.update(sess.game, sess.generation, paused=True)
                return {
                    'enabled': False,
                    'status': 'paused',
                    'text': '分析已收起',
                    'badge': '实验模型 · 未校准',
                    'proven_any': False,
                    'root_probs': None,
                    'simulations': 0,
                    'speed': 0.0,
                    'pondering': False,
                    'player': sess.game.player,
                    'ply': sess.game.ply,
                    'generation': sess.generation,
                    'candidates': [],
                }
            if sess.analysis is None:
                sess.analysis = self.analysis_factory()
            sess.analysis.update(sess.game, sess.generation, animation=False, paused=False)
            a = sess.analysis
            cands = []
            for c in a.candidates:
                cands.append({
                    'rank': int(c['rank']),
                    'path': list(c['path']),
                    'visits': int(c['visits']),
                    'wdl': [float(x) for x in c['wdl']] if c['wdl'] is not None else None,
                    'estimated_visits': int(c.get('estimated_visits', c['visits'])),
                    'partial': bool(c.get('partial', False)),
                    'proven': bool(c.get('proven', False)),
                    'reference': bool(c.get('reference', False)),
                })
            return {
                'enabled': True,
                'status': a.status,
                'text': a.text,
                'badge': analysis_badge(a.text),
                'proven_any': any(c['proven'] for c in cands),
                'root_probs': [float(x) for x in a.root_probs] if a.root_probs is not None else None,
                'simulations': int(a.simulations),
                'speed': round(float(a.speed), 1),
                'pondering': bool(a.pondering),
                'player': sess.game.player,
                'ply': sess.game.ply,
                'generation': sess.generation,
                'candidates': cands,
            }

    def add_note(self, session_id, note, tester_name=None):
        sess = self._get_session(session_id)
        text = str(note or '').strip()
        if not text:
            raise ValueError('备注内容不能为空')
        with sess.lock:
            if tester_name is not None and str(tester_name).strip():
                sess.tester_name = str(tester_name).strip()[:40]
            sess.notes.append({
                'ply': sess.game.ply,
                'text': text[:500],
                'timestamp': time.time(),
            })
            sess.updated_at = time.time()
            self._persist_session(sess)
            return {'ok': True, 'notes_count': len(sess.notes)}


def make_handler(service, static_dir=STATIC_DIR, token=''):
    static_root = Path(static_dir).resolve()
    required_token = (token or '').strip()

    class Web121Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format, *args):
            # Quiet standard stderr noise unless debugging
            if os.environ.get('CC121_WEB_VERBOSE') == '1':
                super().log_message(format, *args)

        def _send_cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-CC121-Token')
            self.send_header('Access-Control-Allow-Private-Network', 'true')

        def _send_body(self, code, data, content_type, cache_control='no-store'):
            use_gzip = len(data) >= 512 and 'gzip' in (self.headers.get('Accept-Encoding') or '').lower()
            payload = gzip.compress(data, compresslevel=5) if use_gzip else data
            self.send_response(code)
            self._send_cors()
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', cache_control)
            if use_gzip:
                self.send_header('Content-Encoding', 'gzip')
                self.send_header('Vary', 'Accept-Encoding')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, code, payload):
            raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            self._send_body(code, raw, 'application/json; charset=utf-8', cache_control='no-store')

        def _check_auth(self, query):
            if not required_token:
                return True
            hdr = (self.headers.get('X-CC121-Token') or '').strip()
            qtok = (query.get('token', [''])[0] or '').strip()
            return secrets.compare_digest(hdr, required_token) or secrets.compare_digest(qtok, required_token)

        def _read_json(self):
            length = int(self.headers.get('Content-Length') or '0')
            if length <= 0:
                return {}
            if length > 1024 * 64:
                raise ValueError('请求体过大')
            body = self.rfile.read(length)
            return json.loads(body.decode('utf-8'))

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == '/api/health':
                self._send_json(HTTPStatus.OK, service.health(auth_required=bool(required_token)))
                return

            if path.startswith('/api/'):
                if not self._check_auth(query):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {'error': '访问口令无效或未填写'})
                    return
                try:
                    if path == '/api/game/state':
                        sid = query.get('session_id', [''])[0]
                        self._send_json(HTTPStatus.OK, service.get_state(sid))
                        return
                    if path == '/api/game/analysis':
                        sid = query.get('session_id', [''])[0]
                        enabled = query.get('enabled', ['1'])[0] != '0'
                        self._send_json(HTTPStatus.OK, service.get_analysis(sid, enabled=enabled))
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {'error': '未知接口'})
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {'error': exc.args[0] if exc.args else str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': str(exc)})
                return

            # Serve static frontend files from docs/
            rel = 'index.html' if path in ('/', '') else path.lstrip('/')
            target = (static_root / rel).resolve()
            if not target.is_relative_to(static_root) or not target.is_file():
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            ctype = (mime or 'application/octet-stream') + (
                '; charset=utf-8' if (mime or '').startswith('text/') or mime == 'application/javascript' else ''
            )
            cache = 'no-cache' if target.name == 'index.html' else 'public, max-age=600'
            self._send_body(HTTPStatus.OK, data, ctype, cache_control=cache)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if not path.startswith('/api/'):
                self._send_json(HTTPStatus.NOT_FOUND, {'error': '未知接口'})
                return
            if not self._check_auth(query):
                self._send_json(HTTPStatus.UNAUTHORIZED, {'error': '访问口令无效或未填写'})
                return
            try:
                body = self._read_json()
                if path == '/api/game/new':
                    res = service.new_game(
                        ai_p1=body.get('ai_p1', 'human'),
                        ai_p2=body.get('ai_p2', 'v3'),
                        use_book=body.get('use_book', True),
                        bottom_first=body.get('bottom_first', True),
                        tester_name=body.get('tester_name', ''),
                        auto_ai=bool(body.get('auto_ai', False)),
                        think_level=body.get('think_level'),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == '/api/game/move':
                    res = service.play_human_move(
                        body.get('session_id'),
                        body.get('path'),
                        auto_ai=bool(body.get('auto_ai', False)),
                        think_level=body.get('think_level'),
                        expected_ply=body.get('expected_ply'),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == '/api/game/ai_step':
                    res = service.play_ai_step(body.get('session_id'), body.get('think_level'))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == '/api/game/undo':
                    res = service.undo(body.get('session_id'))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == '/api/game/note':
                    res = service.add_note(
                        body.get('session_id'),
                        body.get('note'),
                        tester_name=body.get('tester_name'),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {'error': '未知接口'})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {'error': exc.args[0] if exc.args else str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': str(exc)})

    return Web121Handler


def _detect_lan_ip():
    if sys.platform == 'darwin':
        for iface in ('en0', 'en1'):
            try:
                out = subprocess.check_output(
                    ['ipconfig', 'getifaddr', iface], stderr=subprocess.DEVNULL, text=True, timeout=1.5
                ).strip()
                if out and not out.startswith(('127.', '198.18.', '169.254.')):
                    return out
            except Exception:
                pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(('127.', '198.18.', '169.254.')):
                return ip
    except Exception:
        pass
    return None


def create_server(host='0.0.0.0', port=8765, service=None, static_dir=STATIC_DIR, token=''):
    svc = service or Web121Service()
    handler = make_handler(svc, static_dir=static_dir, token=token)
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd, svc


def main():
    parser = argparse.ArgumentParser(description='中国跳棋 121格 本地 AI Web 服务（配合 GitHub Pages 手机端测试）')
    parser.add_argument('--host', default=os.environ.get('CC121_WEB_HOST', '0.0.0.0'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('CC121_WEB_PORT', '8765')))
    parser.add_argument('--token', default=os.environ.get('CC121_WEB_TOKEN', ''), help='可选访问口令（防陌生人占用本机算力）')
    parser.add_argument('--preload', action='store_true', help='启动时预加载现役 v3 与 C-PVS 引擎')
    args = parser.parse_args()

    httpd, svc = create_server(host=args.host, port=args.port, token=args.token)
    if args.preload:
        print('正在预加载现役冠军 v3 与 C-PVS 引擎…', flush=True)
        for eid in ('v3', 'c_pvs'):
            try:
                svc.engines.get(eid, True)
            except Exception as exc:
                print(f'  预加载 {eid} 跳过：{exc}', flush=True)

    lan_ip = _detect_lan_ip()
    print('=' * 64)
    print('中国跳棋 121格 · 本地 AI 服务器已启动 (strict121)')
    print(f'  本机访问：http://127.0.0.1:{args.port}/')
    if lan_ip:
        print(f'  同 Wi-Fi 手机测试：http://{lan_ip}:{args.port}/')
    print(f'  专家对局自动存档目录：{svc.log_dir}')
    if args.token:
        print('  访问口令保护：已开启（在前端链接中附带 &token=<你的口令>）')
    else:
        print('  访问口令保护：未开启（如需防外部滥用，可加 --token 自定义口令）')
    print('-' * 64)
    print('  公网手机测试（推荐二选一，免费 HTTPS）：')
    print(f'  1) 零安装 SSH 隧道：ssh -R 80:127.0.0.1:{args.port} nokey@localhost.run')
    print(f'  2) Cloudflare 隧道：cloudflared tunnel --url http://127.0.0.1:{args.port}')
    print('  拿到 https://xxxx 地址后，发送给专家的 GitHub Pages 链接：')
    tok_part = f'&token={args.token}' if args.token else ''
    print(f'  https://liuzr-523.github.io/chinese-checkers/?api=https://你的隧道地址{tok_part}')
    print('=' * 64, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n正在停止本地 AI 服务器并释放后台分析线程…')
    finally:
        httpd.server_close()
        svc.close()


if __name__ == '__main__':
    main()
