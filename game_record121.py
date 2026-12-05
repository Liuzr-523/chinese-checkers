"""Automated strict121 game classification, replay verification, and winrate-curve builder.

Used when games finish in web121_server.py to automatically annotate training metadata
from the initial game settings (human vs AI, winner/side, book/think budgets, clean blind test)
and attach full-game winrate prediction curves & training diagnostics (WDL curve, champion v3
value/policy surprise, turning points, blindspots) without mutating any registered model.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np

import rules121 as rules
from wdl121_display import DEFAULT_POINTER as DEFAULT_WDL_POINTER
from wdl121_display import p1_perspective_probabilities, terminal_text

ROOT = Path(__file__).resolve().parent
CHAMPION_REGISTRY_PATH = ROOT / 'nn_checkpoints' / 'models' / 'champions' / 'neural121.json'


def read_v3_registry_meta():
    try:
        if CHAMPION_REGISTRY_PATH.is_file():
            entry = json.loads(CHAMPION_REGISTRY_PATH.read_text(encoding='utf-8'))
            return {
                'version': entry.get('version'),
                'sha256': entry.get('sha256'),
                'simulations': entry.get('simulations'),
                'encoding': entry.get('encoding'),
                'policy_temperature': float(entry.get('policy_temperature', 1.0)),
            }
    except Exception:
        pass
    return None


def build_initial_settings(ai_p1, ai_p2, use_book, bottom_first, think_level=None, think_secs=None, tester_name='', created_at=None):
    """Build immutable game-start configuration snapshot for automatic post-game annotation."""
    ai = {1: ai_p1, 2: ai_p2}
    human_sides = [p for p in (1, 2) if ai[p] == 'human']
    ai_sides = [p for p in (1, 2) if ai[p] != 'human']
    human_side = human_sides[0] if len(human_sides) == 1 else None
    ai_side = ai_sides[0] if len(ai_sides) == 1 else None
    ai_engine = ai[ai_side] if (human_side is not None and ai_side is not None) else None

    if human_side is not None and ai_engine is not None:
        matchup_type = f'human_vs_{ai_engine}'
    elif len(human_sides) == 2:
        matchup_type = 'human_pvp'
    else:
        matchup_type = 'ai_vs_ai'

    return {
        'profile': rules.PROFILE,
        'ai_p1': ai_p1,
        'ai_p2': ai_p2,
        'matchup_type': matchup_type,
        'human_side': human_side,
        'ai_side': ai_side,
        'ai_engine': ai_engine,
        'use_book': bool(use_book),
        'bottom_first': bool(bottom_first),
        'initial_think_level': think_level,
        'initial_think_seconds': think_secs,
        'tester_name': str(tester_name or '').strip()[:40],
        'created_at': float(created_at if created_at is not None else time.time()),
    }


def classify_game_for_training(ai, winner, reason):
    """Classify a strict121 game from initial sides and outcome without fabricating labels."""
    is_real_terminal = winner is not None and reason != 'max_ply'
    decisive_result = bool(is_real_terminal and winner in (1, 2))
    human_sides = [p for p in (1, 2) if ai[p] == 'human']
    ai_sides = [p for p in (1, 2) if ai[p] != 'human']
    human_side = human_sides[0] if len(human_sides) == 1 else None
    ai_side = ai_sides[0] if len(ai_sides) == 1 else None
    ai_engine = ai[ai_side] if (human_side is not None and ai_side is not None) else None

    is_human_vs_ai = (human_side is not None and ai_side is not None)
    is_human_vs_v3 = bool(is_human_vs_ai and ai_engine == 'v3')
    v3_side = ai_side if is_human_vs_v3 else (1 if ai[1] == 'v3' else (2 if ai[2] == 'v3' else None))

    human_beat_ai = bool(is_human_vs_ai and decisive_result and winner == human_side)
    human_beat_v3 = bool(is_human_vs_v3 and decisive_result and winner == human_side)
    ai_beat_human = bool(is_human_vs_ai and decisive_result and winner == ai_side)
    human_drew_ai = bool(is_human_vs_ai and is_real_terminal and winner == 0)

    if is_real_terminal:
        outcome_for_p1 = 1 if winner == 1 else (-1 if winner == 2 else 0)
    else:
        outcome_for_p1 = None

    if human_beat_v3:
        tier = 'priority_human_beat_v3'
    elif human_beat_ai:
        tier = 'human_beat_other_ai'
    elif is_human_vs_v3:
        tier = 'human_vs_v3_other'
    elif is_human_vs_ai:
        tier = 'human_vs_other_ai'
    elif len(human_sides) == 2:
        tier = 'human_pvp'
    else:
        tier = 'ai_vs_ai'

    return {
        'is_real_terminal': is_real_terminal,
        'decisive_result': decisive_result,
        'outcome_for_p1': outcome_for_p1,
        'is_human_vs_ai': is_human_vs_ai,
        'is_human_vs_v3': is_human_vs_v3,
        'human_side': human_side,
        'ai_side': ai_side,
        'ai_engine': ai_engine,
        'v3_side': v3_side,
        'human_beat_ai': human_beat_ai,
        'human_beat_v3': human_beat_v3,
        'ai_beat_human': ai_beat_human,
        'human_drew_ai': human_drew_ai,
        'human_won_as_first': bool(human_beat_ai and human_side == 1),
        'human_won_as_second': bool(human_beat_ai and human_side == 2),
        'training_tier': tier,
    }


def make_submission_prefix(flags):
    """Human-readable filename prefix describing matchup, side, and outcome."""
    side_tag = f"p{flags['human_side']}" if flags.get('human_side') in (1, 2) else 'xx'
    eng = flags.get('ai_engine') or 'ai'
    if flags.get('human_beat_v3'):
        return f'win_v3_{side_tag}'
    if flags.get('human_beat_ai'):
        return f'win_{eng}_{side_tag}'
    if flags.get('ai_beat_human'):
        return f'loss_{eng}_{side_tag}'
    if flags.get('human_drew_ai'):
        return f'draw_{eng}_{side_tag}'
    if flags.get('training_tier') == 'human_pvp':
        return 'pvp' if flags.get('is_real_terminal') else 'mid_pvp'
    if flags.get('training_tier') == 'ai_vs_ai':
        return 'aivsai' if flags.get('is_real_terminal') else 'mid_ai'
    return 'mid_game'


def replay_and_verify(paths, expected_board, expected_player, expected_ply, expected_result):
    """Independently replay canonical paths from init_board and return states + trajectory SHA-256."""
    g = rules.Game()
    states = [{
        'ply': 0,
        'player': g.player,
        'board': g.board.copy(),
        'repetitions': g.repetitions.copy(),
        'goal_counts': [
            sum(g.board[i] == 1 for i in rules.GOAL[1]),
            sum(g.board[i] == 2 for i in rules.GOAL[2]),
        ],
    }]
    for step_idx, path in enumerate(paths):
        if not rules.valid_path(g.board, g.player, path):
            raise ValueError(f'棋谱重放校验失败：第 {step_idx + 1} 手非法')
        g.play(path)
        states.append({
            'ply': g.ply,
            'player': g.player,
            'board': g.board.copy(),
            'repetitions': g.repetitions.copy(),
            'goal_counts': [
                sum(g.board[i] == 1 for i in rules.GOAL[1]),
                sum(g.board[i] == 2 for i in rules.GOAL[2]),
            ],
        })
    if (
        g.board != list(expected_board)
        or g.player != expected_player
        or g.ply != expected_ply
        or g.result() != expected_result
    ):
        raise ValueError('棋谱重放终态与当前对局不一致')
    canonical_bytes = json.dumps(paths, separators=(',', ':')).encode('utf-8')
    traj_sha = hashlib.sha256(canonical_bytes).hexdigest()
    return states, traj_sha


class CurveEvaluator:
    """Read-only batched evaluator computing WDL winrate curves and champion v3 value/policy diagnostics.

    Loads its own read-only model copies (never shares or modifies active playing engines).
    Degrades gracefully if WDL or v3 checkpoint files are absent in a stripped environment.
    """

    def __init__(self, wdl_pointer=DEFAULT_WDL_POINTER, registry_path=CHAMPION_REGISTRY_PATH, enabled=True):
        self.wdl_pointer = Path(wdl_pointer) if wdl_pointer is not None else None
        self.registry_path = Path(registry_path) if registry_path is not None else None
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._wdl_fp = None
        self._wdl_model = None
        self._wdl_meta = None
        self._v3_fp = None
        self._v3_model = None
        self._v3_meta = None

    def _ensure_wdl(self):
        if not self.enabled:
            return None, None
        explicit = os.environ.get('CC121_WDL_MODEL')
        meta = {}
        if explicit:
            ckpt = Path(explicit).expanduser().resolve()
            expected_sha = None
            meta = {'source': 'env:CC121_WDL_MODEL', 'role': 'experimental', 'calibrated': False}
        else:
            if self.wdl_pointer is None or not self.wdl_pointer.is_file():
                return None, None
            rec = json.loads(self.wdl_pointer.read_text(encoding='utf-8'))
            ckpt = Path(rec['checkpoint']).expanduser()
            if not ckpt.is_absolute():
                return None, None
            expected_sha = rec.get('sha256')
            meta = {
                'model_version': rec.get('model_version'),
                'role': rec.get('role', 'experimental'),
                'calibrated': bool(rec.get('calibrated', False)),
                'sha256': expected_sha,
            }
        if not ckpt.is_file():
            return None, None
        stat = ckpt.stat()
        fp = (str(ckpt), stat.st_mtime_ns, stat.st_size, expected_sha)
        if self._wdl_fp != fp:
            actual_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            if expected_sha and actual_sha != expected_sha:
                return None, {'error': 'wdl_sha_mismatch'}
            from wdl121 import WDLNet121
            model = WDLNet121.load(ckpt)
            model.eval()
            model.requires_grad_(False)
            meta['sha256'] = actual_sha
            meta['checkpoint_name'] = ckpt.name
            meta['canonical'] = bool(getattr(model, 'canonical', False))
            self._wdl_model = model
            self._wdl_meta = meta
            self._wdl_fp = fp
        return self._wdl_model, dict(self._wdl_meta)

    def _ensure_v3(self):
        if not self.enabled or self.registry_path is None or not self.registry_path.is_file():
            return None, None
        entry = json.loads(self.registry_path.read_text(encoding='utf-8'))
        ckpt = (ROOT / entry['checkpoint']).resolve()
        if not ckpt.is_file():
            return None, None
        expected_sha = entry.get('sha256')
        stat = ckpt.stat()
        fp = (str(ckpt), stat.st_mtime_ns, stat.st_size, expected_sha)
        if self._v3_fp != fp:
            actual_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            if expected_sha and actual_sha != expected_sha:
                return None, {'error': 'v3_sha_mismatch'}
            from az121 import Net121
            model = Net121.load(ckpt)
            model.eval()
            model.requires_grad_(False)
            self._v3_model = model
            self._v3_meta = {
                'version': entry.get('version'),
                'sha256': actual_sha,
                'simulations': entry.get('simulations'),
                'encoding': entry.get('encoding'),
                'policy_temperature': float(entry.get('policy_temperature', 1.0)),
                'canonical': bool(getattr(model, 'canonical', False)),
            }
            self._v3_fp = fp
        return self._v3_model, dict(self._v3_meta)

    def evaluate_trajectory(self, states, paths, step_records, flags):
        """Return (winrate_curve, curve_meta, training_highlights) for plies 0..N."""
        n_moves = len(paths)
        n_states = len(states)

        # Heuristic tip-distance progress curve via native C core when available
        try:
            import ccore121
        except Exception:
            ccore121 = None

        wdl_p1_list = [None] * n_states
        wdl_mover_list = [None] * n_states
        v3_val_mover_list = [None] * n_states
        v3_val_p1_list = [None] * n_states
        played_prior_list = [None] * n_states
        played_rank_list = [None] * n_states
        v3_top1_prior_list = [None] * n_states
        v3_entropy_list = [None] * n_states
        legal_count_list = [None] * n_states

        wdl_meta = None
        v3_meta = None

        if self.enabled and n_states > 0:
            with self._lock:
                try:
                    import torch
                    from az121 import action_id, encode

                    wdl_model, wdl_meta = self._ensure_wdl()
                    if wdl_model is not None:
                        xs = np.stack([
                            encode(st['board'], st['player'], st['ply'], st['repetitions'], canonical=wdl_model.canonical)
                            for st in states
                        ])
                        with torch.inference_mode():
                            probs_arr = wdl_model.predict_wdl(torch.from_numpy(xs)).cpu().numpy()
                        for idx, st in enumerate(states):
                            p_mover = [round(float(v), 5) for v in probs_arr[idx].tolist()]
                            p_p1 = [round(float(v), 5) for v in p1_perspective_probabilities(p_mover, st['player'])]
                            wdl_mover_list[idx] = p_mover
                            wdl_p1_list[idx] = p_p1

                    v3_model, v3_meta = self._ensure_v3()
                    if v3_model is not None:
                        xs_v3 = np.stack([
                            encode(st['board'], st['player'], st['ply'], st['repetitions'], canonical=v3_model.canonical)
                            for st in states
                        ])
                        temp = max(1e-6, float((v3_meta or {}).get('policy_temperature', 1.0)))
                        with torch.inference_mode():
                            logits_t, vals_t = v3_model(torch.from_numpy(xs_v3))
                            vals_np = vals_t.cpu().numpy()
                        for idx, st in enumerate(states):
                            vm = float(vals_np[idx])
                            v3_val_mover_list[idx] = round(vm, 5)
                            v3_val_p1_list[idx] = round(vm if st['player'] == 1 else -vm, 5)
                            if idx < n_moves:
                                legal = rules.get_all_moves(st['board'], st['player'])
                                legal_count_list[idx] = len(legal)
                                if legal:
                                    ids = [action_id(s, p[-1], st['player'], canonical=v3_model.canonical) for s, p in legal]
                                    probs = torch.softmax(logits_t[idx, ids] / temp, dim=0).cpu().numpy()
                                    played_pair = (paths[idx][0], paths[idx][-1])
                                    match_idx = next((j for j, (s, p) in enumerate(legal) if (s, p[-1]) == played_pair), None)
                                    v3_top1_prior_list[idx] = round(float(np.max(probs)), 5)
                                    v3_entropy_list[idx] = round(float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))), 4)
                                    if match_idx is not None:
                                        pr = float(probs[match_idx])
                                        played_prior_list[idx] = round(pr, 5)
                                        played_rank_list[idx] = 1 + int(np.sum(probs > pr + 1e-12))
                except Exception as exc:
                    if wdl_meta is None:
                        wdl_meta = {'error': str(exc)}

        human_side = flags.get('human_side')
        is_real_terminal = bool(flags.get('is_real_terminal'))
        outcome_p1 = flags.get('outcome_for_p1')

        curve = []
        for idx, st in enumerate(states):
            ply = st['ply']
            player = st['player']
            wdl_p1 = wdl_p1_list[idx]
            exp_p1 = round(float(wdl_p1[0] + 0.5 * wdl_p1[1]), 5) if wdl_p1 is not None else None
            v3_p1 = v3_val_p1_list[idx]
            v3_score_p1 = round(0.5 * (v3_p1 + 1.0), 5) if v3_p1 is not None else None

            # Merge live AI search telemetry recorded during the move played from this ply
            step = step_records[idx] if idx < len(step_records) else None
            ai_search = (step or {}).get('ai_search') if isinstance(step, dict) else None
            root_q_p1 = ai_search.get('root_q_p1') if isinstance(ai_search, dict) else None
            c_score_p1 = None
            if isinstance(ai_search, dict) and ai_search.get('score') is not None:
                sc = float(ai_search['score'])
                c_score_p1 = round(sc if player == 1 else -sc, 2)

            heur_p1 = None
            if ccore121 is not None:
                try:
                    heur_p1 = round(float(ccore121.evaluate(st['board'], 1)), 2)
                except Exception:
                    heur_p1 = None

            terminal_exact_p1 = None
            if idx == n_states - 1 and is_real_terminal:
                if outcome_p1 == 1:
                    terminal_exact_p1 = [1.0, 0.0, 0.0]
                elif outcome_p1 == 0:
                    terminal_exact_p1 = [0.0, 1.0, 0.0]
                elif outcome_p1 == -1:
                    terminal_exact_p1 = [0.0, 0.0, 1.0]

            # Convenience human-perspective expected score when 1 human vs 1 AI
            exp_human = None
            v3_score_human = None
            if human_side == 1:
                exp_human = exp_p1
                v3_score_human = v3_score_p1
            elif human_side == 2:
                exp_human = round(1.0 - exp_p1, 5) if exp_p1 is not None else None
                v3_score_human = round(1.0 - v3_score_p1, 5) if v3_score_p1 is not None else None

            point = {
                'ply': ply,
                'player': player,
                'mover_source': step.get('source') if isinstance(step, dict) else None,
                'wdl_p1': wdl_p1,
                'wdl_mover': wdl_mover_list[idx],
                'expected_score_p1': exp_p1,
                'expected_score_human': exp_human,
                'v3_value_p1': v3_p1,
                'v3_value_mover': v3_val_mover_list[idx],
                'v3_score_p1': v3_score_p1,
                'v3_score_human': v3_score_human,
                'v3_root_q_p1': root_q_p1,
                'c_pvs_score_p1': c_score_p1,
                'heuristic_p1': heur_p1,
                'goal_counts': st['goal_counts'],
                'legal_moves_count': legal_count_list[idx],
                'played_move_v3_prior': played_prior_list[idx],
                'played_move_v3_rank': played_rank_list[idx],
                'v3_top1_prior': v3_top1_prior_list[idx],
                'v3_policy_entropy': v3_entropy_list[idx],
                'p1_win_delta': None,
                'human_win_delta': None,
                'terminal_exact_p1': terminal_exact_p1,
            }
            curve.append(point)

        # Compute per-move winrate deltas (prefer WDL expected score, fall back to v3 score if WDL missing)
        def _score_p1(pt):
            if pt['terminal_exact_p1'] is not None:
                return pt['terminal_exact_p1'][0] + 0.5 * pt['terminal_exact_p1'][1]
            if pt['expected_score_p1'] is not None:
                return pt['expected_score_p1']
            return pt['v3_score_p1']

        turning_candidates = []
        human_surprises = []
        for idx in range(n_moves):
            s0 = _score_p1(curve[idx])
            s1 = _score_p1(curve[idx + 1])
            if s0 is not None and s1 is not None:
                dp1 = round(float(s1 - s0), 5)
                curve[idx]['p1_win_delta'] = dp1
                dh = (dp1 if human_side == 1 else (-dp1 if human_side == 2 else None))
                curve[idx]['human_win_delta'] = round(float(dh), 5) if dh is not None else None
                mover_src = curve[idx]['mover_source'] or ''
                turning_candidates.append({
                    'ply': idx,
                    'player': curve[idx]['player'],
                    'mover_source': mover_src,
                    'delta_p1': dp1,
                    'delta_human': curve[idx]['human_win_delta'],
                    'win_before_p1': round(float(s0), 4),
                    'win_after_p1': round(float(s1), 4),
                    'played_move_v3_rank': curve[idx]['played_move_v3_rank'],
                    'played_move_v3_prior': curve[idx]['played_move_v3_prior'],
                })
                if (
                    mover_src == 'human'
                    and curve[idx]['played_move_v3_rank'] is not None
                    and curve[idx]['played_move_v3_rank'] >= 3
                    and dh is not None
                    and dh > 0.01
                ):
                    human_surprises.append(turning_candidates[-1])

        turning_points = sorted(turning_candidates, key=lambda x: abs(x['delta_p1']), reverse=True)[:5]
        human_surprises = sorted(human_surprises, key=lambda x: (x['delta_human'], x['played_move_v3_rank']), reverse=True)[:5]

        # Calibration / blindspot diagnostics (strictly only on real terminal games!)
        wdl_brier = None
        v3_mse = None
        v3_blindspots = []
        if is_real_terminal and n_moves > 0:
            y_vec = [1.0, 0.0, 0.0] if outcome_p1 == 1 else ([0.0, 1.0, 0.0] if outcome_p1 == 0 else [0.0, 0.0, 1.0])
            brier_vals = [
                sum((p - y) ** 2 for p, y in zip(pt['wdl_p1'], y_vec))
                for pt in curve[:-1]
                if pt['wdl_p1'] is not None
            ]
            if brier_vals:
                wdl_brier = round(float(sum(brier_vals) / len(brier_vals)), 5)
            mse_items = []
            for pt in curve[:-1]:
                if pt['v3_value_p1'] is not None:
                    err = float(pt['v3_value_p1'] - outcome_p1)
                    mse_items.append((err * err, pt))
            if mse_items:
                v3_mse = round(float(sum(e for e, _ in mse_items) / len(mse_items)), 5)
                for sq_err, pt in sorted(mse_items, key=lambda pair: pair[0], reverse=True)[:5]:
                    v3_blindspots.append({
                        'ply': pt['ply'],
                        'player': pt['player'],
                        'v3_value_p1': pt['v3_value_p1'],
                        'outcome_for_p1': outcome_p1,
                        'squared_error': round(float(sq_err), 4),
                        'wdl_expected_p1': pt['expected_score_p1'],
                    })

        # Human winrate range / comeback margin
        human_scores = [
            pt['expected_score_human'] if pt['expected_score_human'] is not None else pt['v3_score_human']
            for pt in curve[:-1]
            if (pt['expected_score_human'] is not None or pt['v3_score_human'] is not None)
        ]
        human_min = round(float(min(human_scores)), 4) if human_scores else None
        human_max = round(float(max(human_scores)), 4) if human_scores else None
        comeback_margin = round(float(max(0.0, 0.5 - human_min)), 4) if (flags.get('human_beat_ai') and human_min is not None) else None

        # Opening book / move counts
        book_plies = sum(1 for m in step_records if isinstance(m, dict) and m.get('source') == 'opening_book')
        first_novel_ply = next(
            (int(m['ply']) for m in step_records if isinstance(m, dict) and m.get('source') != 'opening_book'),
            n_moves,
        )
        human_plies = sum(1 for m in step_records if isinstance(m, dict) and m.get('source') == 'human')
        ai_plies = n_moves - human_plies

        curve_meta = {
            'has_wdl_curve': any(pt['wdl_p1'] is not None for pt in curve),
            'has_v3_curve': any(pt['v3_value_p1'] is not None for pt in curve),
            'has_heuristic_curve': any(pt['heuristic_p1'] is not None for pt in curve),
            'wdl_model': wdl_meta,
            'v3_model': v3_meta,
            'wdl_disclaimer': '实验候选 WDL 与 v3 价值头输出为模型估计（未校准），仅作训练诊断与曲线参考，不替代真实终局标签。',
        }
        highlights = {
            'turning_points': turning_points,
            'human_surprise_moves': human_surprises,
            'v3_value_blindspots': v3_blindspots,
            'wdl_brier_p1': wdl_brier,
            'v3_value_mse_p1': v3_mse,
            'human_min_win_prob': human_min,
            'human_max_win_prob': human_max,
            'human_comeback_margin': comeback_margin,
            'book_plies': book_plies,
            'first_novel_ply': first_novel_ply,
            'human_plies': human_plies,
            'ai_plies': ai_plies,
        }
        return curve, curve_meta, highlights


def extract_ai_search_telemetry(engine_id, player, info, chosen_path):
    """Extract compact, history121-safe per-move AI search stats (never uses key 'paths')."""
    if not isinstance(info, dict) or not info:
        return None
    if engine_id == 'v3' and 'root_q' in info:
        rq = float(info['root_q'])
        out = {
            'engine': 'v3',
            'root_q': round(rq, 5),
            'root_q_p1': round(rq if player == 1 else -rq, 5),
            'nodes': int(info.get('nodes') or 0),
            'root_visits': int(info.get('root_visits') or 0),
            'max_depth': int(info.get('max_depth') or 0),
            'mean_depth': round(float(info.get('mean_depth') or 0.0), 2),
            'root_visited_actions': int(info.get('root_visited_actions') or 0),
        }
        c_paths = info.get('paths') or []
        c_visits = info.get('visits') or []
        c_priors = info.get('priors') or []
        c_policy = info.get('policy') or []
        c_q = info.get('child_q') or []
        if len(c_paths) == len(c_visits) == len(c_priors) == len(c_policy) == len(c_q) and c_paths:
            order = sorted(range(len(c_paths)), key=lambda i: (-c_visits[i], -c_priors[i]))
            out['top_moves'] = [
                {
                    'move': list(c_paths[i]),
                    'visits': int(c_visits[i]),
                    'prior': round(float(c_priors[i]), 5),
                    'policy': round(float(c_policy[i]), 5),
                    'q': round(float(c_q[i]), 5),
                }
                for i in order[:5]
            ]
            chosen_pair = (chosen_path[0], chosen_path[-1]) if chosen_path else None
            match = next((i for i, p in enumerate(c_paths) if p and (p[0], p[-1]) == chosen_pair), None)
            if match is not None:
                out['chosen_prior'] = round(float(c_priors[match]), 5)
                out['chosen_policy'] = round(float(c_policy[match]), 5)
                out['chosen_q'] = round(float(c_q[match]), 5)
        return out
    if engine_id in ('c_pvs', 'python'):
        return {
            'engine': engine_id,
            'score': info.get('score'),
            'depth_reached': info.get('depth_reached'),
            'nodes': info.get('nodes'),
            'nodes_pruned': info.get('nodes_pruned'),
            'aborted': bool(info.get('aborted', False)),
        }
    return None
