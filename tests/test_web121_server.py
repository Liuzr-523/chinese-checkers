"""Tests for local HTTP AI backend (web121_server.py) and static GitHub Pages frontend serving."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import rules121 as r
import web121_server as srv


class FakeEngine:
    def __init__(self, name='fake-ai', book_hit=False):
        self.name = name
        self.book_hit = book_hit
        self.calls = []

    def think(self, board, player, ply=0, repetitions=None):
        self.calls.append((player, ply))
        moves = r.get_all_moves(board, player)
        return list(moves[0][1]), {'engine': self.name, 'book_hit': self.book_hit}


class FakeAnalysis:
    def __init__(self):
        self.status = 'ready'
        self.text = '实验候选·模型估计·未校准：P1胜 51.0%  和 2.5%  P2胜 46.5%'
        self.root_probs = [0.51, 0.025, 0.465]
        self.simulations = 128
        self.speed = 1200.0
        self.pondering = True
        self.candidates = [
            dict(rank=1, path=[3, 16], visits=60, wdl=[0.51, 0.025, 0.465], estimated_visits=60, partial=False),
            dict(rank=2, path=[5, 16], visits=30, wdl=[0.50, 0.025, 0.475], estimated_visits=30, partial=False),
            dict(rank=3, path=[6, 15], visits=20, wdl=[0.49, 0.030, 0.480], estimated_visits=20, partial=False),
        ]
        self.paused_calls = 0
        self.closed = False

    def update(self, game, generation, animation=False, paused=False):
        if paused:
            self.paused_calls += 1
            self.pondering = False
        else:
            self.pondering = True
        return self.text

    def close(self):
        self.closed = True


class Web121ServerTests(unittest.TestCase):
    def test_think_level_budget_and_validation_before_move(self):
        self.assertEqual([srv.think_seconds(n) for n in range(1, 6)], [2, 3.5, 5, 6.5, 7])
        for invalid in (0, 6, True, '2', 2.5):
            with self.assertRaises(ValueError):
                srv.think_seconds(invalid)
        self.assertIsNone(srv.think_seconds(None))

    def _start_server(self, token='', log_dir=None, analysis_factory=FakeAnalysis):
        fake_v3 = FakeEngine('fake-v3', book_hit=False)
        fake_c = FakeEngine('fake-c', book_hit=False)
        pool = srv.EnginePool(factories={'v3': lambda: fake_v3, 'c_pvs': lambda: fake_c, 'python': lambda: fake_c})
        service = srv.Web121Service(engine_pool=pool, analysis_factory=analysis_factory, log_dir=log_dir)
        httpd, _ = srv.create_server(host='127.0.0.1', port=0, service=service, token=token)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        def cleanup():
            httpd.shutdown()
            httpd.server_close()
            service.close()
            thread.join(timeout=2.0)

        self.addCleanup(cleanup)
        return f'http://127.0.0.1:{port}', service, fake_v3

    def _req(self, base, path, method='GET', body=None, token=None):
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        if token:
            headers['X-CC121-Token'] = token
        req = Request(base + path, data=data, headers=headers, method=method)
        with urlopen(req, timeout=5.0) as resp:
            raw = resp.read()
            ctype = resp.headers.get('Content-Type', '')
            payload = json.loads(raw.decode('utf-8')) if 'application/json' in ctype else raw.decode('utf-8')
            return resp.status, dict(resp.headers), payload

    def test_static_frontend_cors_and_health(self):
        base, _, _ = self._start_server()
        code, headers, html = self._req(base, '/')
        self.assertEqual(code, 200)
        self.assertIn('中国跳棋', html)
        self.assertEqual(headers.get('Access-Control-Allow-Origin'), '*')

        code, _, health = self._req(base, '/api/health')
        self.assertEqual(code, 200)
        self.assertTrue(health['ok'])
        self.assertEqual(health['profile'], r.PROFILE)
        self.assertEqual(len(health['coords']), 121)

        # Preflight OPTIONS succeeds with CORS headers
        req = Request(base + '/api/game/new', method='OPTIONS')
        with urlopen(req, timeout=5.0) as resp:
            self.assertEqual(resp.status, 204)
            self.assertEqual(resp.headers.get('Access-Control-Allow-Origin'), '*')

    def test_full_game_flow_bottom_first_ai_reply_undo_analysis_and_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / 'games'
            base, _, fake_v3 = self._start_server(log_dir=log_dir)

            # Create human-first (at bottom) vs v3 game without book so FakeEngine is exercised
            code, _, st = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'human',
                'ai_p2': 'v3',
                'use_book': False,
                'bottom_first': True,
                'tester_name': '测试专家',
            })
            self.assertEqual(code, 200)
            sid = st['session_id']
            self.assertTrue(st['bottom_first'])
            self.assertEqual(st['player'], 1)
            self.assertFalse(st['need_ai'])
            self.assertFalse(st['can_undo'])
            self.assertTrue(st['legal_moves'])

            # Reject illegal move
            with self.assertRaises(HTTPError) as ctx:
                self._req(base, '/api/game/move', 'POST', {'session_id': sid, 'path': [0, 120]})
            self.assertEqual(ctx.exception.code, 400)

            # Play a legal human move
            first_start = next(iter(st['legal_moves']))
            first_path = st['legal_moves'][first_start][0]
            _, _, st2 = self._req(base, '/api/game/move', 'POST', {'session_id': sid, 'path': first_path})
            self.assertEqual(st2['ply'], 1)
            self.assertEqual(st2['player'], 2)
            self.assertTrue(st2['need_ai'])

            # Trigger AI reply
            _, _, st3 = self._req(base, '/api/game/ai_step', 'POST', {'session_id': sid})
            self.assertEqual(st3['ply'], 2)
            self.assertEqual(st3['player'], 1)
            self.assertFalse(st3['need_ai'])
            self.assertTrue(st3['can_undo'])
            self.assertEqual(fake_v3.calls, [(2, 1)])
            self.assertIn('ai_move', st3)

            # Enable and then pause live analysis
            _, _, ana = self._req(base, f'/api/game/analysis?session_id={sid}&enabled=1')
            self.assertTrue(ana['enabled'])
            self.assertEqual(ana['status'], 'ready')
            self.assertEqual(ana['badge'], '实验模型 · 未校准')
            self.assertEqual(len(ana['candidates']), 3)

            _, _, ana_off = self._req(base, f'/api/game/analysis?session_id={sid}&enabled=0')
            self.assertFalse(ana_off['enabled'])
            self.assertEqual(ana_off['status'], 'paused')

            # Save an expert review note
            _, _, note_res = self._req(base, '/api/game/note', 'POST', {
                'session_id': sid,
                'note': '第2手应对稳健，继续观察中盘跳桥。',
            })
            self.assertEqual(note_res['notes_count'], 1)

            # Undo reverts both AI + human moves back to ply 0
            _, _, st_undo = self._req(base, '/api/game/undo', 'POST', {'session_id': sid})
            self.assertEqual(st_undo['ply'], 0)
            self.assertEqual(st_undo['player'], 1)
            self.assertEqual(st_undo['board'], r.init_board())

            # Verify persisted local game archive JSON
            saved = log_dir / f'{sid}.json'
            self.assertTrue(saved.is_file())
            record = json.loads(saved.read_text(encoding='utf-8'))
            self.assertEqual(record['schema'], 'expert-web121-game-v1')
            self.assertEqual(record['tester_name'], '测试专家')
            self.assertEqual(len(record['notes']), 1)
            self.assertGreaterEqual(len(record['moves']), 3)

    def test_human_second_opening_undo_guard_and_token_auth(self):
        base, _, _ = self._start_server(token='secret42')

        # Health endpoint stays reachable and reports auth_required=True
        _, _, h = self._req(base, '/api/health')
        self.assertTrue(h['auth_required'])

        # Missing or wrong token returns 401
        with self.assertRaises(HTTPError) as ctx:
            self._req(base, '/api/game/new', 'POST', {'ai_p1': 'v3', 'ai_p2': 'human'})
        self.assertEqual(ctx.exception.code, 401)

        # Valid token creates human-second game (AI P1 moves first, human stays at bottom)
        _, _, st = self._req(base, '/api/game/new', 'POST', {
            'ai_p1': 'v3', 'ai_p2': 'human', 'use_book': False, 'bottom_first': False,
        }, token='secret42')
        sid = st['session_id']
        self.assertTrue(st['need_ai'])
        _, _, st1 = self._req(base, '/api/game/ai_step', 'POST', {'session_id': sid}, token='secret42')
        self.assertEqual(st1['ply'], 1)
        self.assertEqual(st1['player'], 2)
        # Human hasn't moved yet -> can_undo must be False
        self.assertFalse(st1['can_undo'])
        with self.assertRaises(HTTPError) as ctx2:
            self._req(base, '/api/game/undo', 'POST', {'session_id': sid}, token='secret42')
        self.assertEqual(ctx2.exception.code, 400)

    def test_merged_auto_ai_idempotent_retry_and_gzip_compression(self):
        import gzip
        base, _, fake_v3 = self._start_server()

        # 1) Static JS served with gzip when requested
        req = Request(base + '/app.js', headers={'Accept-Encoding': 'gzip'})
        with urlopen(req, timeout=5.0) as resp:
            self.assertEqual(resp.headers.get('Content-Encoding'), 'gzip')
            raw = resp.read()
            decoded = gzip.decompress(raw).decode('utf-8')
            self.assertLess(len(raw), len(decoded) * 0.45)
            self.assertIn('hitTestBoardPos', decoded)

        # 2) Single round-trip human move + auto_ai reply + idempotent retry
        _, _, st = self._req(base, '/api/game/new', 'POST', {
            'ai_p1': 'human', 'ai_p2': 'v3', 'use_book': False, 'bottom_first': True,
        })
        sid = st['session_id']
        path = st['legal_moves'][next(iter(st['legal_moves']))][0]
        _, _, st2 = self._req(base, '/api/game/move', 'POST', {
            'session_id': sid, 'path': path, 'auto_ai': True, 'expected_ply': 0,
        })
        self.assertEqual(st2['ply'], 2)
        self.assertEqual(st2['player'], 1)
        self.assertIn('ai_move', st2)
        self.assertEqual(len(fake_v3.calls), 1)

        # Simulated retry of the exact same request must be idempotent (no duplicate move)
        _, _, st2_retry = self._req(base, '/api/game/move', 'POST', {
            'session_id': sid, 'path': path, 'auto_ai': True, 'expected_ply': 0,
        })
        self.assertEqual(st2_retry['ply'], 2)
        self.assertEqual(len(fake_v3.calls), 1)

        # 3) Human-second new_game with auto_ai=True returns AI opening move in one round-trip
        _, _, st_sec = self._req(base, '/api/game/new', 'POST', {
            'ai_p1': 'v3', 'ai_p2': 'human', 'use_book': False, 'bottom_first': False, 'auto_ai': True,
        })
        self.assertEqual(st_sec['ply'], 1)
        self.assertEqual(st_sec['player'], 2)
        self.assertIn('ai_move', st_sec)


if __name__ == '__main__':
    unittest.main()
