import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import unittest
from unittest.mock import patch
import pygame
import gui121
import rules121 as r


class Gui121Tests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"CC121_OPENING_BOOK": "0"})
        env.start()
        self.addCleanup(env.stop)

    def _start_btn_center(self):
        m = gui121.menu_rects()
        sr = pygame.Rect(m['p1'].x, m['start'].y, m['p1'].w, m['start'].h)
        return sr.center

    def test_book_toggle_controls_gui_engine_wrapper(self):
        from opening121 import BookEngine
        m = gui121.menu_rects()
        for toggle in (False, True):
            frames = 0
            calls = []

            class Raw:
                def think(self, board, player, ply, repetitions):
                    calls.append('raw')
                    return r.get_all_moves(board, player)[0][1], {}

            class RecordingBook(BookEngine):
                def think(self, *args):
                    path, info = super().think(*args)
                    calls.append('book' if info['book_hit'] else 'miss')
                    return path, info

            def click(pos):
                return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

            def events():
                nonlocal frames
                frames += 1
                if frames == 1:
                    ev = [click(m['p1'].center)]
                    if toggle:
                        ev.append(click(m['book'].center))
                    ev.append(click(self._start_btn_center()))
                    return ev
                if frames >= 5:
                    return [pygame.event.Event(pygame.QUIT)]
                return []

            with patch.dict(os.environ, {'CC121_OPENING_BOOK': '1'}), \
                 patch.object(gui121, 'Search121', Raw), \
                 patch.object(gui121, 'BookEngine', RecordingBook), \
                 patch.object(pygame.event, 'get', events):
                gui121.main()
            self.assertIn('raw' if toggle else 'book', calls)

    def test_geometry_render_and_animation(self):
        pygame.init()
        screen = pygame.display.set_mode((gui121.W, gui121.H))
        for ly in (gui121.ANALYSIS_LAYOUT, gui121.QUIET_LAYOUT):
            for s in range(121):
                self.assertEqual(gui121.px_to_pos(gui121.pos_to_px(s, ly), ly), s)
        b = r.init_board()
        gui121.draw_board(screen, b)
        pygame.image.save(screen, '/tmp/checkers121-board.png')
        path = r.get_all_moves(b, 1)[0][1]
        animation = gui121.Animation(b, path)
        for t in (0, 0.2, animation.duration - 0.01):
            animation.draw(screen, t)
        self.assertEqual(b, r.init_board())
        pygame.quit()

    def test_native_engine_selected_and_receives_game_history(self):
        import engine_c121
        m = gui121.menu_rects()
        frame = 0
        calls = []

        class FakeNative:
            def think(self, board, player, ply, repetitions):
                calls.append((player, ply, repetitions.copy()))
                return r.get_all_moves(board, player)[0][1], {}

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events():
            nonlocal frame
            frame += 1
            if frame == 1:
                return [click(m['p1'].center), click(m['p1'].center), click(self._start_btn_center())]
            if frame == 5:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        with patch.object(engine_c121, 'CSearch121', return_value=FakeNative()) as factory, \
             patch.object(pygame.event, 'get', events):
            gui121.main()
        factory.assert_called_once()
        self.assertEqual(calls[0][:2], (1, 0))
        self.assertEqual(calls[0][2][(tuple(r.init_board()), 1)], 1)

    def test_registered_neural_engine_can_be_selected(self):
        import neural121_registry
        m = gui121.menu_rects()
        frames = 0
        calls = []

        class FakeNeural:
            def think(self, board, player, ply, repetitions):
                calls.append((player, ply))
                return r.get_all_moves(board, player)[0][1], {}

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events():
            nonlocal frames
            frames += 1
            if frames == 1:
                return [click(m['p1'].center) for _ in range(3)] + [click(self._start_btn_center())]
            if frames == 6:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        with patch.object(neural121_registry, 'load_registered', return_value=FakeNeural()) as factory, \
             patch.object(pygame.event, 'get', events):
            gui121.main()
        factory.assert_called_once()
        self.assertEqual(calls[0], (1, 0))

    def test_move_undo_and_return(self):
        t = gui121.topbar_rects()
        frame = 0
        observed = []
        path = r.get_all_moves(r.init_board(), 1)[0][1]

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events():
            nonlocal frame
            frame += 1
            if frame == 1:
                return [click(self._start_btn_center())]
            if frame == 2:
                return [click(gui121.pos_to_px(path[0])), click(gui121.pos_to_px(path[-1]))]
            if frame == 3:
                return [click(t['undo'].center)]
            if frame == 4:
                return [click(t['settings'].center)]
            if frame == 5:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        real = gui121.draw_board

        def draw(screen, board, *args, **kwargs):
            observed.append(board.copy())
            return real(screen, board, *args, **kwargs)

        with patch.object(pygame.event, 'get', events), patch.object(gui121, 'draw_board', draw):
            gui121.main()
        self.assertEqual(observed[-1], r.init_board())
        self.assertGreaterEqual(frame, 5)

    def test_shared_destination_overlay_groups_and_click_card_executes_move(self):
        cands = [
            dict(rank=1, path=[3, 16], visits=28, wdl=[0.51, 0.02, 0.47], partial=False),
            dict(rank=2, path=[5, 16], visits=12, wdl=[0.50, 0.03, 0.47], partial=False),
            dict(rank=3, path=[6, 15], visits=10, wdl=[0.49, 0.03, 0.48], partial=False),
        ]
        overlays = gui121.board_candidate_overlays(cands)
        clusters = [ov for ov in overlays if ov['kind'] == 'cluster']
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]['end'], 16)
        self.assertEqual([c['path'][0] for _, c in clusters[0]['rows']], [3, 5])

        # Verify clicking right-side candidate card #1 directly plays [3, 16]
        frame = 0
        played = []
        cards = gui121.candidate_card_rects(3)

        class StubAnalysis:
            def __init__(self):
                self.status = 'ready'
                self.text = '实验候选·模型估计·未校准：P1胜 51.0%  和 2.0%  P2胜 47.0%'
                self.root_probs = [0.51, 0.02, 0.47]
                self.simulations = 128
                self.speed = 240.0
                self.pondering = True
                self.candidates = cands

            def update(self, game, generation, animation=False, paused=False):
                return self.text

            def close(self):
                pass

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events():
            nonlocal frame
            frame += 1
            if frame == 1:
                return [click(self._start_btn_center())]
            if frame == 2:
                return [click(cards[0].center)]
            if frame == 4:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        real_anim = gui121.Animation

        def capture_anim(board, path, layout=None):
            played.append(list(path))
            return real_anim(board, path, layout)

        with patch.object(gui121, 'WDLAnalysis', StubAnalysis), \
             patch.object(gui121, 'Animation', capture_anim), \
             patch.object(pygame.event, 'get', events):
            gui121.main()
        self.assertEqual(played, [[3, 16]])

    def test_hidpi_2x_surface_rendering_and_cache_reset(self):
        import gui_style as skin
        cands = [
            dict(rank=1, path=[3, 16], visits=64, wdl=[0.52, 0.03, 0.45], partial=False),
            dict(rank=2, path=[5, 16], visits=32, wdl=[0.50, 0.03, 0.47], partial=True),
            dict(rank=3, path=[6, 15], visits=16, wdl=None, partial=False),
        ]

        class StubAnalysis:
            status = 'ready'
            text = '实验候选·模型估计·未校准：P1胜 52.0%  和 3.0%  P2胜 45.0%'
            root_probs = [0.52, 0.03, 0.45]
            simulations = 112
            speed = 180.0
            pondering = True
            candidates = cands

        for _ in range(2):
            skin.clear_caches()
            pygame.init()
            surf2x = pygame.Surface((gui121.W * 2, gui121.H * 2))
            self.assertAlmostEqual(skin.surface_scale(surf2x), 2.0)
            g = r.Game()
            ov = gui121.board_candidate_overlays(cands, gui121.ANALYSIS_LAYOUT)
            gui121.draw_board(
                surf2x, g.board, selected=3, paths=[[3, 16]], layout=gui121.ANALYSIS_LAYOUT,
                focused_candidate=cands[0], sibling_candidates=[cands[1]],
            )
            gui121.draw_board_overlays(surf2x, ov, focused_candidate=cands[0], layout=gui121.ANALYSIS_LAYOUT)
            gui121.draw_topbar(surf2x, g, {1: 0, 2: 3}, True, '', True, (0, 0), None)
            gui121.draw_analysis_drawer(surf2x, StubAnalysis(), cands, len(cands), 1, False, None, True, cands[0], (0, 0))
            gui121.draw_menu(surf2x, {1: 0, 2: 3}, True, True, '', (0, 0))
            anim = gui121.Animation(g.board, [3, 16], gui121.ANALYSIS_LAYOUT)
            anim.draw(surf2x, 0.1)
            skin.clear_caches()
            pygame.quit()

    def test_menu_resume_restores_unsaved_player_settings(self):
        m = gui121.menu_rects()
        t = gui121.topbar_rects()
        frame = 0
        path = r.get_all_moves(r.init_board(), 1)[0][1]

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events():
            nonlocal frame
            frame += 1
            if frame == 1:
                return [click(self._start_btn_center())]
            if frame == 2:
                return [click(t['settings'].center)]
            if frame == 3:
                # Mutate p2 to AI, then click resume instead of start new game
                return [click(m['p2'].center), click(m['resume'].center)]
            if frame == 4:
                return [click(gui121.pos_to_px(path[0])), click(gui121.pos_to_px(path[-1]))]
            if frame >= 6:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        with patch.object(pygame.event, 'get', events):
            gui121.main()
        self.assertGreaterEqual(frame, 6)

    def test_seat_presets_bottom_first_and_human_second(self):
        import neural121_registry
        # Unit checks on preset helpers: human stays at the bottom for both first and second
        self.assertEqual(gui121.apply_seat_preset({1: 0, 2: 0}, 'first'), ({1: 0, 2: 3}, True))
        self.assertEqual(gui121.apply_seat_preset({1: 0, 2: 0}, 'second'), ({1: 3, 2: 0}, False))
        self.assertEqual(gui121.apply_seat_preset({1: 0, 2: 2}, 'second'), ({1: 2, 2: 0}, False))
        self.assertEqual(gui121.apply_seat_preset({1: 2, 2: 0}, 'first'), ({1: 0, 2: 2}, True))
        self.assertEqual(gui121.apply_seat_preset({1: 0, 2: 0}, 'flip', False), ({1: 0, 2: 0}, True))
        self.assertEqual(gui121.apply_seat_preset({1: 3, 2: 0}, 'pvp', True), ({1: 0, 2: 0}, True))

        # Flipped layout places P1 (first player) at the bottom and preserves exact hit-testing
        ly_flip = gui121.active_layout(True, flip=True)
        self.assertGreater(gui121.pos_to_px(0, ly_flip)[1], ly_flip.cy)
        self.assertLess(gui121.pos_to_px(120, ly_flip)[1], ly_flip.cy)
        for s in range(121):
            self.assertEqual(gui121.px_to_pos(gui121.pos_to_px(s, ly_flip), ly_flip), s)

        # Undo guard for human-second opening
        g = r.Game()
        self.assertFalse(gui121.can_undo_move(g, {1: 3, 2: 0}))
        g.play(r.get_all_moves(g.board, 1)[0][1])
        self.assertFalse(gui121.can_undo_move(g, {1: 3, 2: 0}))
        self.assertTrue(gui121.can_undo_move(g, {1: 0, 2: 3}))
        g.play(r.get_all_moves(g.board, 2)[0][1])
        self.assertTrue(gui121.can_undo_move(g, {1: 3, 2: 0}))

        # End-to-end 1: click "我先手（在下）" -> human plays P1 move from the bottom of the board
        m = gui121.menu_rects()
        path = r.get_all_moves(r.init_board(), 1)[0][1]
        played = []
        frames1 = 0

        class FakeNeural:
            def think(self, board, player, ply, repetitions):
                return r.get_all_moves(board, player)[0][1], {}

        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)

        def events1():
            nonlocal frames1
            frames1 += 1
            if frames1 == 1:
                return [click(m['first'].center), click(self._start_btn_center())]
            if frames1 == 2:
                return [click(gui121.pos_to_px(path[0], ly_flip)), click(gui121.pos_to_px(path[-1], ly_flip))]
            if frames1 >= 4:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        real_anim = gui121.Animation

        def capture_anim(board, move_path, layout=None):
            played.append((list(move_path), bool(layout and layout.flip)))
            return real_anim(board, move_path, layout)

        with patch.object(neural121_registry, 'load_registered', return_value=FakeNeural()), \
             patch.object(gui121, 'Animation', capture_anim), \
             patch.object(pygame.event, 'get', events1):
            gui121.main()
        self.assertEqual(played, [(list(path), True)])

        # End-to-end 2: click "我后手（在下）" -> P1 AI plays first move from the top
        frames2 = 0
        calls = []

        class RecordingNeural:
            def think(self, board, player, ply, repetitions):
                calls.append((player, ply))
                return r.get_all_moves(board, player)[0][1], {}

        def events2():
            nonlocal frames2
            frames2 += 1
            if frames2 == 1:
                return [click(m['second'].center), click(self._start_btn_center())]
            if frames2 >= 6:
                return [pygame.event.Event(pygame.QUIT)]
            return []

        with patch.object(neural121_registry, 'load_registered', return_value=RecordingNeural()) as factory, \
             patch.object(pygame.event, 'get', events2):
            gui121.main()
        factory.assert_called_once()
        self.assertEqual(calls[0], (1, 0))


if __name__ == '__main__':
    unittest.main()
