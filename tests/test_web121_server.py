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

    def _start_server(self, token='', log_dir=None, submissions_dir=None, analysis_factory=FakeAnalysis):
        fake_v3 = FakeEngine('fake-v3', book_hit=False)
        fake_c = FakeEngine('fake-c', book_hit=False)
        pool = srv.EnginePool(factories={'v3': lambda: fake_v3, 'c_pvs': lambda: fake_c, 'python': lambda: fake_c})
        service = srv.Web121Service(
            engine_pool=pool,
            analysis_factory=analysis_factory,
            log_dir=log_dir,
            submissions_dir=submissions_dir,
        )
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

    def test_submit_expert_record_prioritizes_human_beat_v3_and_verifies_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / 'games'
            sub_dir = Path(tmp) / 'submissions'
            base, service, _ = self._start_server(log_dir=log_dir, submissions_dir=sub_dir)

            # Classification guard checks (never mislabel draw / max_ply / AI win as human_beat_v3)
            self.assertTrue(srv.classify_game_for_training({1: 'human', 2: 'v3'}, 1, 'all_pieces_in_goal')['human_beat_v3'])
            self.assertTrue(srv.classify_game_for_training({1: 'v3', 2: 'human'}, 2, 'all_pieces_in_goal')['human_beat_v3'])
            self.assertFalse(srv.classify_game_for_training({1: 'human', 2: 'v3'}, 2, 'all_pieces_in_goal')['human_beat_v3'])
            self.assertFalse(srv.classify_game_for_training({1: 'human', 2: 'v3'}, 0, 'max_ply')['human_beat_v3'])
            self.assertFalse(srv.classify_game_for_training({1: 'human', 2: 'v3'}, 0, 'equal_turn_goal_draw')['human_beat_v3'])
            self.assertFalse(srv.classify_game_for_training({1: 'human', 2: 'c_pvs'}, 1, 'all_pieces_in_goal')['human_beat_v3'])

            # 1) Create a game, verify 0-ply submission is rejected
            _, _, st0 = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'human', 'ai_p2': 'v3', 'use_book': False, 'bottom_first': True, 'tester_name': '测试大师',
            })
            sid_ongoing = st0['session_id']
            with self.assertRaises(HTTPError) as ctx0:
                self._req(base, '/api/game/submit', 'POST', {'session_id': sid_ongoing})
            self.assertEqual(ctx0.exception.code, 400)

            # Play, undo, open analysis, then play again and submit midgame -> clean_blind_test must be False and paths must exclude undone moves
            p_first = st0['legal_moves'][next(iter(st0['legal_moves']))][0]
            self._req(base, '/api/game/move', 'POST', {'session_id': sid_ongoing, 'path': p_first, 'auto_ai': True})
            self._req(base, '/api/game/undo', 'POST', {'session_id': sid_ongoing})
            self._req(base, f'/api/game/analysis?session_id={sid_ongoing}&enabled=1')
            self._req(base, '/api/game/move', 'POST', {'session_id': sid_ongoing, 'path': p_first, 'auto_ai': True})
            _, _, sub_mid = self._req(base, '/api/game/submit', 'POST', {
                'session_id': sid_ongoing, 'tester_name': '测试大师', 'note': '中盘测试提交',
            })
            self.assertTrue(sub_mid['ok'])
            self.assertFalse(sub_mid['human_beat_v3'])
            self.assertFalse(sub_mid['clean_blind_test'])
            self.assertEqual(sub_mid['training_tier'], 'human_vs_v3_other')
            self.assertEqual(sub_mid['human_beat_v3_count'], 0)
            self.assertEqual(sub_mid['total_submissions'], 1)
            mid_file = sub_dir / 'all' / f"{sub_mid['submission_id']}.json"
            self.assertTrue(mid_file.is_file())
            mid_rec = json.loads(mid_file.read_text(encoding='utf-8'))
            self.assertEqual(len(mid_rec['paths']), 2)  # undone moves stripped
            self.assertEqual(mid_rec['undo_count'], 1)
            self.assertTrue(mid_rec['analysis_used'])
            self.assertFalse((sub_dir / 'human_beat_v3').exists())

            # 2) Play a complete real strict121 game where Human (P1) legitimately beats v3 (P2)
            # Use greedy advance for P1 and minimal moves for P2 via direct session play to reach genuine all_pieces_in_goal
            _, _, st_win = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'human', 'ai_p2': 'v3', 'use_book': False, 'bottom_first': True, 'tester_name': '跳棋高手',
            })
            sid_win = st_win['session_id']
            sess = service._get_session(sid_win)

            def dist_to_tip(pos, tip):
                q1, r1 = r.COORDS[pos]
                q2, r2 = r.COORDS[tip]
                return max(abs(q1 - q2), abs(r1 - r2), abs((q1 + r1) - (q2 + r2)))

            # Construct a real legal game where P1 rapidly fills GOAL[1] while P2 stays back
            for _ in range(180):
                w, _ = sess.game.result()
                if w is not None:
                    break
                p = sess.game.player
                moves = r.get_all_moves(sess.game.board, p)
                if p == 1:
                    # Prefer moves that move pieces closer to tip 120 and into GOAL[1]
                    chosen = max(
                        moves,
                        key=lambda sp: (
                            (sp[1][-1] in r.GOAL[1]) - (sp[0] in r.GOAL[1]),
                            dist_to_tip(sp[0], 120) - dist_to_tip(sp[1][-1], 120),
                            r.COORDS[sp[1][-1]][1] - r.COORDS[sp[0]][1],
                        ),
                    )[1]
                else:
                    # Keep P2 slow (move backward/sideways away from tip 0) without repeating
                    chosen = min(
                        moves,
                        key=lambda sp: (
                            sess.game.repetitions.get((tuple(r.apply_move(sess.game.board, sp[1])), 1), 0),
                            dist_to_tip(sp[0], 0) - dist_to_tip(sp[1][-1], 0),
                        ),
                    )[1]
                rec = {'ply': sess.game.ply, 'player': p, 'path': list(chosen), 'source': 'human' if p == 1 else 'engine:v3'}
                sess.game.play(chosen)
                sess.moves_log.append(rec)
                sess.active_moves.append(dict(rec))

            final_winner, final_reason = sess.game.result()
            self.assertEqual(final_winner, 1, f'Expected P1 win, got {(final_winner, final_reason)}')
            self.assertNotEqual(final_reason, 'max_ply')

            # Check serialized state flags highlight human_beat_v3
            _, _, st_end = self._req(base, f'/api/game/state?session_id={sid_win}')
            self.assertTrue(st_end['training_flags']['human_beat_v3'])
            self.assertTrue(st_end['training_flags']['clean_blind_test'])

            # Formally submit the winning game
            _, _, sub_win = self._req(base, '/api/game/submit', 'POST', {
                'session_id': sid_win, 'tester_name': '跳棋高手', 'note': '后排接力破局击败v3',
            })
            self.assertTrue(sub_win['human_beat_v3'])
            self.assertEqual(sub_win['training_tier'], 'priority_human_beat_v3')
            self.assertTrue(sub_win['clean_blind_test'])
            self.assertTrue(sub_win['replay_verified'])
            self.assertEqual(sub_win['human_beat_v3_count'], 1)
            self.assertEqual(sub_win['total_submissions'], 2)
            self.assertTrue((sub_dir / 'human_beat_v3' / f"{sub_win['submission_id']}.json").is_file())

            # Idempotent re-submit on same snapshot updates note without inflating count
            _, _, sub_win2 = self._req(base, '/api/game/submit', 'POST', {
                'session_id': sid_win, 'tester_name': '跳棋高手', 'note': '补充：中盘3连跳关键',
            })
            self.assertTrue(sub_win2['updated'])
            self.assertEqual(sub_win2['submission_id'], sub_win['submission_id'])
            self.assertEqual(sub_win2['human_beat_v3_count'], 1)
            self.assertEqual(sub_win2['total_submissions'], 2)

            # List & filter endpoints
            _, _, lst_v3 = self._req(base, '/api/submissions?only=human_beat_v3')
            self.assertEqual(lst_v3['human_beat_v3_count'], 1)
            self.assertEqual(lst_v3['total_count'], 2)
            self.assertEqual(len(lst_v3['items']), 1)
            self.assertEqual(lst_v3['items'][0]['submit_note'], '补充：中盘3连跳关键')

            # Export JSONL endpoint
            _, hdrs, raw_jsonl = self._req(base, '/api/submissions/export?only=human_beat_v3')
            self.assertIn('human_beat_v3_121.jsonl', hdrs.get('Content-Disposition', ''))
            exported_rows = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
            self.assertEqual(len(exported_rows), 1)
            self.assertEqual(exported_rows[0]['trajectory_sha256'], sub_win['trajectory_sha256'])
            self.assertEqual(len(exported_rows[0]['paths']), sess.game.ply)

            # Verify full compatibility with history121_exclusions (zero issues / zero incomplete / all plies replayed)
            import history121_exclusions as hexcl
            manifest = hexcl.collect_history(sub_dir)
            self.assertEqual(manifest['issues'], [])
            self.assertEqual(manifest['incomplete'], [])
            self.assertEqual(manifest['coverage'].get('replayed_records'), 2)
            self.assertEqual(manifest['coverage'].get('duplicate_content_files_skipped'), 1)
            self.assertGreaterEqual(len(manifest['orbits']), sess.game.ply)


    def _play_to_one_move_before_p1_win(self, sess, ai_source='engine:v3'):
        def dist_to_tip(pos, tip):
            q1, r1 = r.COORDS[pos]
            q2, r2 = r.COORDS[tip]
            return max(abs(q1 - q2), abs(r1 - r2), abs((q1 + r1) - (q2 + r2)))

        for _ in range(180):
            p = sess.game.player
            moves = r.get_all_moves(sess.game.board, p)
            if p == 1:
                chosen = max(
                    moves,
                    key=lambda sp: (
                        (sp[1][-1] in r.GOAL[1]) - (sp[0] in r.GOAL[1]),
                        dist_to_tip(sp[0], 120) - dist_to_tip(sp[1][-1], 120),
                        r.COORDS[sp[1][-1]][1] - r.COORDS[sp[0]][1],
                    ),
                )[1]
                # Stop right before the winning move so caller can execute it via HTTP /api/game/move
                next_board = r.apply_move(sess.game.board, chosen)
                next_w, next_reason = r.terminal(next_board, 2, sess.game.ply + 1, sess.game.repetitions)
                if next_w == 1 and next_reason != 'max_ply':
                    return list(chosen)
            else:
                chosen = min(
                    moves,
                    key=lambda sp: (
                        sess.game.repetitions.get((tuple(r.apply_move(sess.game.board, sp[1])), 1), 0),
                        dist_to_tip(sp[0], 0) - dist_to_tip(sp[1][-1], 0),
                    ),
                )[1]
            rec = {'ply': sess.game.ply, 'player': p, 'path': list(chosen), 'source': 'human' if p == 1 else ai_source}
            sess.game.play(chosen)
            sess.moves_log.append(rec)
            sess.active_moves.append(dict(rec))
        raise AssertionError('未能构造出 P1 真实终局获胜局面')

    def test_auto_archive_on_win_with_real_winrate_curve_and_initial_setting_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / 'games'
            sub_dir = Path(tmp) / 'submissions'
            base, service, _ = self._start_server(log_dir=log_dir, submissions_dir=sub_dir)

            # 1) Human (P1) vs v3 (P2): final move via HTTP /api/game/move MUST auto-archive with real winrate curve!
            _, _, st_v3 = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'human',
                'ai_p2': 'v3',
                'use_book': False,
                'bottom_first': True,
                'think_level': 2,
                'tester_name': '自动归档测试员',
            })
            sid_v3 = st_v3['session_id']
            sess_v3 = service._get_session(sid_v3)
            winning_path_v3 = self._play_to_one_move_before_p1_win(sess_v3, ai_source='engine:v3')

            # Execute the decisive winning move via HTTP (NO manual /api/game/submit call!)
            code, _, st_after = self._req(base, '/api/game/move', 'POST', {
                'session_id': sid_v3,
                'path': winning_path_v3,
                'auto_ai': True,
                'think_level': 2,
            })
            self.assertEqual(code, 200)
            self.assertEqual(st_after['result']['winner'], 1)
            tf = st_after['training_flags']
            self.assertTrue(tf['already_submitted'])
            self.assertTrue(tf['auto_archived'])
            self.assertTrue(tf['human_beat_ai'])
            self.assertTrue(tf['human_beat_v3'])
            self.assertEqual(tf['archive_subdir'], 'human_beat_v3')
            sub_id_v3 = tf['submitted_id']
            self.assertTrue(sub_id_v3.startswith('win_v3_p1_'))

            # Check files landed automatically in BOTH all/ and human_beat_v3/
            all_path = sub_dir / 'all' / f'{sub_id_v3}.json'
            prio_path = sub_dir / 'human_beat_v3' / f'{sub_id_v3}.json'
            self.assertTrue(all_path.is_file())
            self.assertTrue(prio_path.is_file())
            rec = json.loads(all_path.read_text(encoding='utf-8'))
            self.assertEqual(rec['schema'], 'expert-submission121-v2')
            self.assertTrue(rec['auto_submitted'])
            self.assertTrue(rec['replay_verified'])
            self.assertEqual(rec['initial_settings']['ai_p1'], 'human')
            self.assertEqual(rec['initial_settings']['ai_p2'], 'v3')
            self.assertEqual(rec['initial_settings']['matchup_type'], 'human_vs_v3')
            self.assertEqual(rec['initial_settings']['initial_think_level'], 2)
            self.assertEqual(rec['initial_settings']['initial_think_seconds'], 3.5)
            self.assertTrue(rec['labels']['human_beat_ai'])
            self.assertTrue(rec['labels']['human_beat_v3'])
            self.assertTrue(rec['labels']['human_won_as_first'])
            self.assertEqual(rec['labels']['outcome_for_p1'], 1)

            # Verify full-game winrate prediction curve & training highlights computed automatically
            curve = rec['winrate_curve']
            self.assertEqual(len(curve), rec['ply'] + 1)
            self.assertTrue(rec['winrate_curve_meta']['has_wdl_curve'])
            self.assertTrue(rec['winrate_curve_meta']['has_v3_curve'])
            self.assertEqual(curve[-1]['terminal_exact_p1'], [1.0, 0.0, 0.0])
            for pt in curve[:-1]:
                self.assertEqual(len(pt['wdl_p1']), 3)
                self.assertAlmostEqual(sum(pt['wdl_p1']), 1.0, places=3)
                self.assertGreaterEqual(pt['expected_score_p1'], 0.0)
                self.assertLessEqual(pt['expected_score_p1'], 1.0)
                self.assertGreaterEqual(pt['v3_value_p1'], -1.0)
                self.assertLessEqual(pt['v3_value_p1'], 1.0)
                self.assertGreaterEqual(pt['played_move_v3_rank'], 1)
                self.assertGreater(pt['played_move_v3_prior'], 0.0)
                self.assertIsNotNone(pt['p1_win_delta'])
            hl = rec['training_highlights']
            self.assertTrue(len(hl['turning_points']) >= 1)
            self.assertIsNotNone(hl['wdl_brier_p1'])
            self.assertIsNotNone(hl['v3_value_mse_p1'])

            # Post-game note syncs into already-archived file without duplicating count
            _, _, note_res = self._req(base, '/api/game/note', 'POST', {
                'session_id': sid_v3,
                'note': '自动归档后补记：右路连跳破局',
            })
            self.assertTrue(note_res['synced_archive'])
            rec_updated = json.loads(all_path.read_text(encoding='utf-8'))
            self.assertEqual(rec_updated['submit_note'], '自动归档后补记：右路连跳破局')

            # 2) Human (P1) vs c_pvs (P2): auto-archives into human_beat_other_ai/ (NOT human_beat_v3/)
            _, _, st_c = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'human', 'ai_p2': 'c_pvs', 'use_book': False, 'bottom_first': True, 'tester_name': '测试员B',
            })
            sid_c = st_c['session_id']
            sess_c = service._get_session(sid_c)
            winning_path_c = self._play_to_one_move_before_p1_win(sess_c, ai_source='engine:c_pvs')
            _, _, st_c_end = self._req(base, '/api/game/move', 'POST', {
                'session_id': sid_c, 'path': winning_path_c, 'auto_ai': True,
            })
            tf_c = st_c_end['training_flags']
            self.assertTrue(tf_c['auto_archived'])
            self.assertTrue(tf_c['human_beat_ai'])
            self.assertFalse(tf_c['human_beat_v3'])
            self.assertEqual(tf_c['archive_subdir'], 'human_beat_other_ai')
            sub_id_c = tf_c['submitted_id']
            self.assertTrue(sub_id_c.startswith('win_c_pvs_p1_'))
            self.assertTrue((sub_dir / 'human_beat_other_ai' / f'{sub_id_c}.json').is_file())
            self.assertFalse((sub_dir / 'human_beat_v3' / f'{sub_id_c}.json').exists())

            # 3) AI (v3 as P1) defeats Human (P2) via /api/game/ai_step with MCTS search telemetry -> auto-archived to all/
            _, _, st_ai_win = self._req(base, '/api/game/new', 'POST', {
                'ai_p1': 'v3', 'ai_p2': 'human', 'use_book': False, 'bottom_first': False, 'tester_name': '测试员C',
            })
            sid_aiw = st_ai_win['session_id']
            sess_aiw = service._get_session(sid_aiw)
            ai_win_path = self._play_to_one_move_before_p1_win(sess_aiw, ai_source='human')

            class WinningV3Stub:
                def think(self, board, player, ply=0, repetitions=None, *, time_limit=None):
                    return list(ai_win_path), {
                        'nodes': 64,
                        'root_visits': 64,
                        'root_q': 0.94,
                        'max_depth': 7,
                        'mean_depth': 4.2,
                        'root_visited_actions': 3,
                        'paths': [list(ai_win_path)],
                        'visits': [64],
                        'priors': [0.85],
                        'policy': [1.0],
                        'child_q': [0.96],
                    }

            service.engines._wrapped[('v3', False)] = WinningV3Stub()
            _, _, st_aiw_end = self._req(base, '/api/game/ai_step', 'POST', {'session_id': sid_aiw, 'think_level': 1})
            tf_aiw = st_aiw_end['training_flags']
            self.assertEqual(st_aiw_end['result']['winner'], 1)
            self.assertTrue(tf_aiw['auto_archived'])
            self.assertTrue(tf_aiw['ai_beat_human'])
            self.assertFalse(tf_aiw['human_beat_ai'])
            self.assertFalse(tf_aiw['human_beat_v3'])
            self.assertEqual(tf_aiw['archive_subdir'], 'all')
            sub_id_aiw = tf_aiw['submitted_id']
            self.assertTrue(sub_id_aiw.startswith('loss_v3_p2_'))
            aiw_rec = json.loads((sub_dir / 'all' / f'{sub_id_aiw}.json').read_text(encoding='utf-8'))
            self.assertEqual(aiw_rec['step_records'][-1]['ai_search']['root_q_p1'], 0.94)
            self.assertEqual(aiw_rec['winrate_curve'][-2]['v3_root_q_p1'], 0.94)
            self.assertFalse((sub_dir / 'human_beat_v3' / f'{sub_id_aiw}.json').exists())

            # Filter endpoints: human_beat_v3 = 1, human_beat_ai = 2, all = 3
            _, _, lst_v3 = self._req(base, '/api/submissions?only=human_beat_v3')
            _, _, lst_ai = self._req(base, '/api/submissions?only=human_beat_ai')
            self.assertEqual(lst_v3['human_beat_v3_count'], 1)
            self.assertEqual(lst_v3['human_beat_ai_count'], 2)
            self.assertEqual(lst_v3['total_count'], 3)
            self.assertEqual(len(lst_v3['items']), 1)
            self.assertEqual(len(lst_ai['items']), 2)

            # Detail endpoint returns full winrate_curve and blocks path traversal
            _, _, detail = self._req(base, f'/api/submissions/detail?id={sub_id_v3}')
            self.assertEqual(detail['submission_id'], sub_id_v3)
            self.assertEqual(len(detail['winrate_curve']), rec['ply'] + 1)
            with self.assertRaises(HTTPError) as bad_ctx:
                self._req(base, '/api/submissions/detail?id=../config')
            self.assertEqual(bad_ctx.exception.code, 400)

            # Export human_beat_ai JSONL includes both games
            _, hdrs_ai, raw_ai = self._req(base, '/api/submissions/export?only=human_beat_ai')
            self.assertIn('human_beat_ai_121.jsonl', hdrs_ai.get('Content-Disposition', ''))
            self.assertEqual(len([ln for ln in raw_ai.splitlines() if ln.strip()]), 2)

            # Full history121_exclusions compatibility check across all/, human_beat_v3/, human_beat_other_ai/, config.json, submissions.jsonl
            import history121_exclusions as hexcl
            manifest = hexcl.collect_history(sub_dir)
            self.assertEqual(manifest['issues'], [])
            self.assertEqual(manifest['incomplete'], [])
            self.assertEqual(manifest['coverage'].get('replayed_records'), 3)
            self.assertEqual(manifest['coverage'].get('duplicate_content_files_skipped'), 2)


if __name__ == '__main__':
    unittest.main()
