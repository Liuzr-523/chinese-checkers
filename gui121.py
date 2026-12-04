"""121-cell Chinese Checkers desktop GUI (Warm Wood + Live Right Analysis Drawer + Retina HiDPI)."""
from dataclasses import dataclass, replace
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
import pygame
import rules121 as rules
from engine121 import Search121
import gui_style as skin
from opening121 import BookEngine
from wdl121_display import WDLAnalysis

W, H = 1280, 790
TOPBAR_H = 58
DRAWER_X = 910
DRAWER_W = 356
DRAWER_RECT = pygame.Rect(DRAWER_X, TOPBAR_H + 10, DRAWER_W, H - TOPBAR_H - 20)

ENGINE_LABELS = ('人类', 'Python参考搜索', 'C-PVS 121格', '现役神经网络 v3')
ENGINE_SHORT = ('你', 'Python搜索', 'C-PVS', '现役 v3')

# Exact 12 axial boundary vertices of the 121-cell hexagram star
_STAR_BOUNDARY_AXIAL = (
    (4, -8), (4, -4), (8, -4), (4, 0), (4, 4), (0, 4),
    (-4, 8), (-4, 4), (-8, 4), (-4, 0), (-4, -4), (0, -4),
)


@dataclass(frozen=True)
class BoardLayout:
    cx: float
    cy: float
    sx: float
    sy: float
    hole_r: int
    piece_r: int
    bounds: pygame.Rect
    flip: bool = False


ANALYSIS_LAYOUT = BoardLayout(
    cx=452.0, cy=408.0, sx=46.5, sy=39.2, hole_r=15, piece_r=14,
    bounds=pygame.Rect(8, TOPBAR_H + 6, DRAWER_X - 18, H - TOPBAR_H - 46),
)
QUIET_LAYOUT = BoardLayout(
    cx=640.0, cy=410.0, sx=48.0, sy=39.6, hole_r=16, piece_r=15,
    bounds=pygame.Rect(16, TOPBAR_H + 6, W - 32, H - TOPBAR_H - 46),
)


def active_layout(analysis_open=True, flip=False):
    base = ANALYSIS_LAYOUT if analysis_open else QUIET_LAYOUT
    return replace(base, flip=True) if flip else base


def pos_to_px(pos, layout=None):
    ly = ANALYSIS_LAYOUT if layout is None else layout
    q, r = rules.COORDS[pos]
    if ly.flip:
        q, r = -q, -r
    return round(ly.cx + (q + r / 2.0) * ly.sx), round(ly.cy + r * ly.sy)


def px_to_pos(point, layout=None):
    ly = ANALYSIS_LAYOUT if layout is None else layout
    hit = ly.hole_r + 3
    return next((i for i in range(121) if math.dist(point, pos_to_px(i, ly)) <= hit), None)


def format_visits(n):
    n = int(n)
    if n >= 10000:
        return f"{n / 1000:.0f}K"
    if n >= 1000:
        return f"{n / 1000:.1f}K"
    return str(n)


def topbar_rects():
    return {
        'p1_card': pygame.Rect(16, 8, 194, 42),
        'p2_card': pygame.Rect(234, 8, 194, 42),
        'undo': pygame.Rect(654, 12, 72, 34),
        'settings': pygame.Rect(736, 12, 92, 34),
        'mode_quiet': pygame.Rect(910, 11, 174, 36),
        'mode_analysis': pygame.Rect(1088, 11, 178, 36),
    }


def menu_rects():
    cx = W // 2
    return {
        'panel': pygame.Rect(cx - 290, 74, 580, 642),
        'first': pygame.Rect(cx - 230, 162, 126, 38),
        'second': pygame.Rect(cx - 96, 162, 126, 38),
        'pvp': pygame.Rect(cx + 38, 162, 84, 38),
        'flip': pygame.Rect(cx + 130, 162, 100, 38),
        'p1': pygame.Rect(cx - 230, 214, 460, 56),
        'p2': pygame.Rect(cx - 230, 282, 460, 56),
        'book': pygame.Rect(cx - 230, 352, 460, 42),
        'start': pygame.Rect(cx - 230, 410, 224, 48),
        'resume': pygame.Rect(cx + 6, 410, 224, 48),
        'quit': pygame.Rect(cx - 106, 650, 212, 40),
    }


def apply_seat_preset(ai, preset, bottom_first=False):
    """Switch seat & board orientation so human can stay at the bottom whether playing first or second."""
    if preset == 'first':
        opp = ai[2] if ai[2] else (ai[1] if ai[1] else 3)
        return {1: 0, 2: opp}, True
    if preset == 'second':
        opp = ai[1] if ai[1] else (ai[2] if ai[2] else 3)
        return {1: opp, 2: 0}, False
    if preset == 'pvp':
        return {1: 0, 2: 0}, bool(bottom_first)
    if preset == 'flip':
        return dict(ai), not bool(bottom_first)
    if preset == 'swap':
        return {1: ai[2], 2: ai[1]}, bool(bottom_first)
    return dict(ai), bool(bottom_first)


def can_undo_move(game, ai, animation=None):
    """Whether undo can meaningfully revert at least one move (handles human-second opening reply)."""
    if animation is not None and not ai[animation.player]:
        return True
    if not game.history:
        return False
    # Human vs AI with human playing second (P2): avoid undoing AI's lone opening move before human has played
    if ai[1] and not ai[2] and len(game.history) < 2:
        return False
    return True


def drawer_filter_rects():
    y = DRAWER_RECT.y + 114
    return {
        'all': pygame.Rect(DRAWER_RECT.x + 14, y, 102, 26),
        'selected': pygame.Rect(DRAWER_RECT.x + 124, y, 112, 26),
    }


def candidate_card_rects(count):
    rects = []
    y = DRAWER_RECT.y + 148
    card_h = 98
    gap = 8
    for i in range(count):
        rects.append(pygame.Rect(DRAWER_RECT.x + 14, y + i * (card_h + gap), DRAWER_W - 28, card_h))
    return rects


def _star_plate_polygon(ly):
    poly = []
    for idx, (q, r) in enumerate(_STAR_BOUNDARY_AXIAL):
        px = ly.cx + (q + r / 2.0) * ly.sx
        py = ly.cy + r * ly.sy
        vx, vy = px - ly.cx, py - ly.cy
        d = math.hypot(vx, vy) or 1.0
        pad = ly.hole_r * (2.2 if idx % 2 == 0 else 1.2)
        poly.append((px + vx / d * pad, py + vy / d * pad))
    return poly


def _shared_destinations(candidates):
    by_end = {}
    for c in candidates:
        by_end.setdefault(c['path'][-1], set()).add(c['path'][0])
    return {end for end, starts in by_end.items() if len(starts) >= 2}


def filter_candidates(candidates, selected=None, only_selected=False):
    if only_selected and selected is not None:
        return [c for c in candidates if c['path'][0] == selected]
    return list(candidates)


def candidate_badges(candidates, selected=None, layout=None):
    """以连线对应末点，贪心避让百分比标牌，保留每条候选身份（兼容既有测试接口）。"""
    ly = ANALYSIS_LAYOUT if layout is None else layout
    clamp_rect = pygame.Rect(8, 112, 854, 718) if layout is None else ly.bounds
    badges = []
    offsets = (
        (22, -26), (22, 4), (-110, -26), (-110, 4),
        (22, 34), (-110, 34), (22, -56), (-110, -56),
        (22, 64), (-110, 64),
    )
    for c in candidates:
        if selected is not None and c['path'][0] != selected:
            continue
        point = pos_to_px(c['path'][-1], ly)
        rect = None
        for dx, dy in offsets:
            proposed = pygame.Rect(point[0] + dx, point[1] + dy, 88, 25)
            proposed.clamp_ip(clamp_rect)
            if not any(proposed.inflate(6, 6).colliderect(other['rect']) for other in badges):
                rect = proposed
                break
        if rect is None:
            rect = pygame.Rect(clamp_rect.x + 10, clamp_rect.y + 8 + len(badges) * 30, 88, 25)
        value = c['wdl']
        label = f"{c['rank']} · " + ('未估计' if value is None else percent(value[0], c.get('proven')))
        badges.append(dict(candidate=c, rect=rect, point=point, label=label))
    return badges


def percent(value, proven=False):
    if not proven and value >= .9995:
        return '>99.9%'
    if not proven and value < .0005:
        return '<0.1%'
    return f'{value:.1%}'


def board_candidate_overlays(candidates, layout=None):
    """Build KataGo-style compact on-hole circular markers (zero board obstruction!)."""
    ly = ANALYSIS_LAYOUT if layout is None else layout
    groups = {}
    for c in candidates:
        groups.setdefault(c['path'][-1], []).append(c)

    overlays = []
    r = ly.hole_r + 2
    for end, items in groups.items():
        pt = pos_to_px(end, ly)
        rect = pygame.Rect(pt[0] - r, pt[1] - r, r * 2, r * 2)
        overlays.append(dict(
            kind='cluster' if len(items) > 1 else 'single',
            end=end,
            point=pt,
            rect=rect,
            primary=items[0],
            items=items,
            rows=[(rect, c) for c in items],
        ))
    return overlays


def _draw_origin_tag(screen, pos, text, color, ly, used_rects=None, occupied_rects=None):
    s = skin.surface_scale(screen)
    x, y = pos_to_px(pos, ly)
    tw_log, _ = skin.measure_text(text, 12, bold=True, scale=s)
    tw = int(math.ceil(tw_log)) + 14
    th = 22
    left_xy = (x - tw - ly.piece_r - 7, y - th // 2)
    right_xy = (x + ly.piece_r + 7, y - th // 2)
    top_xy = (x - tw // 2, y - ly.piece_r - th - 7)
    bot_xy = (x - tw // 2, y + ly.piece_r + 7)
    # Prefer expanding outward away from board center to stay clear of interior stones
    candidates_xy = [right_xy, left_xy, top_xy, bot_xy] if x >= ly.cx else [left_xy, right_xy, top_xy, bot_xy]

    used = used_rects or []
    occ = occupied_rects or []
    best_rect = None
    best_score = None
    for idx, (tx, ty) in enumerate(candidates_xy):
        prop = pygame.Rect(int(round(tx)), int(round(ty)), tw, th)
        prop.clamp_ip(ly.bounds)
        tag_hits = sum(1 for u in used if prop.inflate(4, 4).colliderect(u))
        piece_hits = sum(1 for o in occ if prop.inflate(2, 2).colliderect(o))
        score = (tag_hits * 100 + piece_hits * 10, idx)
        if best_score is None or score < best_score:
            best_score = score
            best_rect = prop
            if tag_hits == 0 and piece_hits == 0:
                break
    rect = best_rect
    if used_rects is not None:
        used_rects.append(rect)
    skin.draw_card(screen, rect, color, border=(255, 255, 255), border_width=1, radius=11)
    skin.blit_text(screen, text, 12, (255, 255, 255), rect.center, bold=True, align='center')


def draw_board(
    screen,
    board,
    selected=None,
    paths=(),
    layout=None,
    hover_path=None,
    last_move=None,
    candidate_origins=(),
    focused_candidate=None,
    sibling_candidate=None,
    sibling_candidates=(),
):
    ly = ANALYSIS_LAYOUT if layout is None else layout
    screen.fill(skin.BG)

    # Symmetrical wooden hexagram board plate
    poly = _star_plate_polygon(ly)
    shadow = [(x + 3, y + 5) for x, y in poly]
    skin.draw_polygon(screen, skin.BOARD_SHADOW, shadow)
    skin.draw_polygon(screen, skin.BOARD_PLATE, poly)
    skin.draw_polygon(screen, skin.BOARD_BORDER, poly, width=2)

    # Grid lines
    for s_idx, neighbors in rules.NEIGHBORS.items():
        p1 = pos_to_px(s_idx, ly)
        for dst in neighbors:
            if dst > s_idx:
                skin.draw_line(screen, skin.GRID_LINE, p1, pos_to_px(dst, ly), width=1, aa=True)

    # Holes
    for s_idx in range(121):
        q, r = rules.COORDS[s_idx]
        pt = pos_to_px(s_idx, ly)
        if s_idx in rules.HOME[1]:
            hcol = skin.HOME_P1
        elif s_idx in rules.HOME[2]:
            hcol = skin.HOME_P2
        elif max(abs(q), abs(r), abs(q + r)) > 4:
            hcol = skin.HOME_NEUTRAL
        else:
            hcol = skin.HOLE
        skin.smooth_circle(screen, skin.HOLE_RIM, pt, ly.hole_r + 1)
        skin.smooth_circle(screen, hcol, pt, ly.hole_r - 1)

    # Last move subtle trail
    if last_move and len(last_move) >= 2:
        pts = [pos_to_px(i, ly) for i in last_move]
        skin.draw_lines(screen, (222, 192, 128), pts, width=3)
        skin.draw_ring(screen, skin.GOLD, pts[0], ly.hole_r - 5, width=2)

    # Reachable destinations when user selects a piece
    for path in paths:
        dst_pt = pos_to_px(path[-1], ly)
        skin.draw_ring(screen, skin.GREEN, dst_pt, ly.hole_r + 1, width=2)
        skin.smooth_circle(screen, skin.GREEN, dst_pt, 4)

    # Collect all sibling candidates (support both singular and plural callers)
    siblings = list(sibling_candidates) if sibling_candidates else ([sibling_candidate] if sibling_candidate is not None else [])

    # Draw route segments beneath pieces so jumped stones are never obscured
    for idx, sib in enumerate(siblings):
        spts = [pos_to_px(i, ly) for i in sib['path']]
        off = (4, -2) if idx % 2 == 0 else (-4, 3)
        skin.draw_route_segments(
            screen, spts, skin.VIOLET,
            piece_r=ly.piece_r, width=3, dashed=True, show_numbers=False, offset=off,
        )

    if focused_candidate is not None:
        fpts = [pos_to_px(i, ly) for i in focused_candidate['path']]
        skin.draw_route_segments(
            screen, fpts, skin.GREEN,
            piece_r=ly.piece_r, width=4, dashed=False, show_numbers=True,
        )

    if hover_path is not None and len(hover_path) >= 2:
        hpts = [pos_to_px(i, ly) for i in hover_path]
        skin.draw_route_segments(
            screen, hpts, skin.GOLD,
            piece_r=ly.piece_r, width=4, dashed=False, show_numbers=True,
        )

    # Pieces
    for s_idx, piece in enumerate(board):
        if not piece:
            continue
        pt = pos_to_px(s_idx, ly)
        skin.draw_piece(screen, piece, pt, radius=ly.piece_r)
        if last_move and s_idx == last_move[-1]:
            skin.draw_ring(screen, skin.GOLD, pt, ly.piece_r + 3, width=2)
        if s_idx in candidate_origins and (focused_candidate is None or s_idx != focused_candidate['path'][0]):
            skin.draw_ring(screen, (186, 152, 86), pt, ly.piece_r + 3, width=2)

    if selected is not None:
        skin.draw_ring(screen, skin.GOLD, pos_to_px(selected, ly), ly.piece_r + 4, width=3)

    # Numbered multi-jump stepping dots for hover_path when no candidate overlays are drawn on top
    if hover_path is not None and len(hover_path) > 2:
        skin.draw_route_steps(screen, [pos_to_px(i, ly) for i in hover_path], skin.GOLD)

    occupied_rects = []
    for s_idx, piece in enumerate(board):
        if piece:
            px, py = pos_to_px(s_idx, ly)
            occupied_rects.append(pygame.Rect(px - ly.piece_r, py - ly.piece_r, ly.piece_r * 2, ly.piece_r * 2))

    used_tags = []
    for sib in siblings:
        s0 = sib['path'][0]
        skin.draw_ring(screen, skin.VIOLET, pos_to_px(s0, ly), ly.piece_r + 4, width=3)
        _draw_origin_tag(screen, s0, f"起点 {s0}", skin.VIOLET, ly, used_tags, occupied_rects)

    if focused_candidate is not None:
        f0 = focused_candidate['path'][0]
        skin.draw_ring(screen, skin.GREEN, pos_to_px(f0, ly), ly.piece_r + 4, width=3)
        _draw_origin_tag(screen, f0, f"起点 {f0}", skin.GREEN, ly, used_tags, occupied_rects)


def _draw_single_overlay_marker(screen, ov, shown, is_focus, ly):
    pt = ov['point']
    items = ov['items']
    is_top1 = shown['rank'] == 1
    rad = ly.hole_r + 1

    if is_focus or is_top1:
        rim_col, fill_col, txt_col = skin.GREEN_DK, skin.GREEN, (255, 255, 255)
    else:
        rim_col, fill_col, txt_col = skin.CAND_SUB_RIM, skin.CAND_SUB, skin.TEXT

    skin.smooth_circle(screen, rim_col, pt, rad + 1)
    skin.smooth_circle(screen, fill_col, pt, rad - 1)

    val = shown['wdl']
    if val is None:
        pct_str = '--'
        pct_size = 11
    elif val[0] >= 0.9995 and shown.get('proven'):
        pct_str = '100%'
        pct_size = 10
    else:
        pct_str = percent(val[0], shown.get("proven")).rstrip("%")
        pct_size = 11
    skin.blit_text(screen, pct_str, pct_size, txt_col, (pt[0], pt[1] - 4.5), bold=True, align='center')
    skin.blit_text(screen, f"#{shown['rank']}", 10, txt_col, (pt[0], pt[1] + 7), bold=False, align='center')

    # Tiny shared-destination indicator dot (×2, ×3...) at top-right rim — zero obstruction!
    if len(items) > 1:
        badge_pt = (pt[0] + rad, pt[1] - rad)
        skin.smooth_circle(screen, (255, 255, 255), badge_pt, 8.5)
        skin.smooth_circle(screen, skin.VIOLET, badge_pt, 7.0)
        skin.blit_text(screen, f"×{len(items)}", 9, (255, 255, 255), badge_pt, bold=True, align='center')


def draw_board_overlays(screen, overlays, focused_candidate=None, layout=None, hover_path=None):
    """Draw clean KataGo-style circular markers directly inside empty destination holes."""
    ly = ANALYSIS_LAYOUT if layout is None else layout
    focused_key = tuple(focused_candidate['path']) if focused_candidate else None
    waypoint_cells = set()
    if focused_candidate is not None and len(focused_candidate['path']) > 2:
        waypoint_cells.update(focused_candidate['path'][1:-1])
    if hover_path is not None and len(hover_path) > 2:
        waypoint_cells.update(hover_path[1:-1])

    focused_pair = None
    for ov in overlays:
        items = ov['items']
        shown = next((c for c in items if tuple(c['path']) == focused_key), items[0])
        is_focus = focused_key is not None and tuple(shown['path']) == focused_key
        if is_focus:
            focused_pair = (ov, shown)
            continue
        # When an active route steps through another candidate's endpoint, show a clean ring so the step number never collides with text
        if ov['end'] in waypoint_cells:
            skin.draw_ring(screen, skin.CAND_SUB_RIM, ov['point'], ly.hole_r + 1, width=2)
            continue
        _draw_single_overlay_marker(screen, ov, shown, False, ly)

    # Keep numbered multi-jump waypoints above non-focused markers so they never get covered
    if focused_candidate is not None and len(focused_candidate['path']) > 2:
        skin.draw_route_steps(screen, [pos_to_px(i, ly) for i in focused_candidate['path']], skin.GREEN)
    if hover_path is not None and len(hover_path) > 2:
        skin.draw_route_steps(screen, [pos_to_px(i, ly) for i in hover_path], skin.GOLD)

    # Focused destination marker always stays crisply on top
    if focused_pair is not None:
        _draw_single_overlay_marker(screen, focused_pair[0], focused_pair[1], True, ly)


def draw_topbar(screen, game, ai, use_book, last_source, analysis_open, mouse, result, animating=False, flip=False):
    rects = topbar_rects()
    skin.fill_rect(screen, skin.SURFACE, pygame.Rect(0, 0, W, TOPBAR_H))
    skin.draw_line(screen, skin.BORDER, (0, TOPBAR_H), (W, TOPBAR_H), width=1)

    p1_goal = sum(game.board[i] == 1 for i in rules.GOAL[1])
    p2_goal = sum(game.board[i] == 2 for i in rules.GOAL[2])
    turn_p = game.player if result is None else 0

    for p, key, goal_cnt, accent, soft in (
        (1, 'p1_card', p1_goal, skin.RED, skin.RED_SOFT),
        (2, 'p2_card', p2_goal, skin.CYAN, skin.CYAN_SOFT),
    ):
        r = rects[key]
        active = (turn_p == p)
        skin.draw_card(
            screen, r, soft if active else skin.SURFACE,
            border=accent if active else skin.BORDER,
            border_width=2 if active else 1, radius=10,
        )
        skin.smooth_circle(screen, accent, (r.x + 15, r.centery), 7)
        role = ENGINE_SHORT[ai[p]]
        side_name = '先手·红' if p == 1 else '后手·青'
        tag = f"{side_name}（{role}）"
        skin.blit_text(screen, tag, 14, accent if active else skin.TEXT, (r.x + 28, r.y + 4), bold=True)
        pos_tag = ('下方' if flip else '上方') if p == 1 else ('上方' if flip else '下方')
        if result is not None:
            sub = ('获胜' if result == p else ('和棋' if result == 0 else '落败')) + f" · {pos_tag}"
        else:
            sub = ('轮到行棋' if active else '等待中') + f" · {pos_tag} · {goal_cnt}/10"
        skin.blit_text(screen, sub, 12, skin.TEXT_MUTED, (r.x + 28, r.y + 23))

    skin.blit_text(screen, 'VS', 14, skin.TEXT_LIGHT, (222, TOPBAR_H // 2), bold=True, align='center')

    turn_no = game.ply // 2 + 1
    status_head = f"第 {turn_no} 回合 · 共 {game.ply} 手" if result is None else ('对局结束 · 和棋' if result == 0 else f"对局结束 · P{result} 获胜")
    skin.blit_text(screen, status_head, 14, skin.TEXT, (442, 10), bold=True)
    meta = last_source or f"strict121 · 开局库：{'开' if use_book else '关'}"
    skin.blit_text(screen, meta, 12, skin.TEXT_MUTED, (442, 32))

    undo_ok = animating or can_undo_move(game, ai)
    for key, label, enabled in (('undo', '悔棋', undo_ok), ('settings', '对局设置', True)):
        r = rects[key]
        hov = enabled and r.collidepoint(mouse)
        bg = skin.BTN_HOVER if hov else skin.BTN_BG
        skin.draw_card(screen, r, bg, border=skin.BORDER_STRONG if hov else skin.BORDER, border_width=1, radius=8)
        col = skin.TEXT if enabled else skin.TEXT_LIGHT
        skin.blit_text(screen, label, 14, col, r.center, bold=True, align='center')

    seg_bg = pygame.Rect(rects['mode_quiet'].x - 4, 8, rects['mode_analysis'].right - rects['mode_quiet'].x + 8, 42)
    skin.draw_card(screen, seg_bg, skin.SURFACE_ALT, radius=10)
    for key, label, active in (
        ('mode_quiet', '安静下棋（收起）', not analysis_open),
        ('mode_analysis', 'AI 实时分析', analysis_open),
    ):
        r = rects[key]
        if active:
            skin.draw_card(
                screen, r, skin.SURFACE,
                border=skin.GREEN if key == 'mode_analysis' else skin.BORDER_STRONG,
                border_width=2 if key == 'mode_analysis' else 1, radius=8,
            )
        col = (skin.GREEN_DK if key == 'mode_analysis' else skin.TEXT) if active else skin.TEXT_MUTED
        skin.blit_text(screen, label, 14, col, r.center, bold=True, align='center')


def draw_analysis_drawer(screen, analysis, visible_candidates, total_count, player, only_selected, selected, can_click_play, focused_candidate, mouse):
    s = skin.surface_scale(screen)
    skin.draw_card(screen, DRAWER_RECT, skin.SURFACE, border=skin.BORDER, border_width=1, radius=14)

    x0 = DRAWER_RECT.x + 14
    y0 = DRAWER_RECT.y + 12

    # Header + Uncalibrated Experimental Pill
    skin.blit_text(screen, 'AI 候选分析', 16, skin.TEXT, (x0, y0), bold=True)
    pill = pygame.Rect(x0 + 102, y0 + 1, 122, 22)
    skin.draw_card(screen, pill, skin.GOLD_SOFT, border=skin.GOLD, border_width=1, radius=7)
    skin.blit_text(screen, '最优应对 · 已证' if analysis.text.startswith('规则已证') else '128模拟 · 续弈估计' if analysis.text.startswith('续弈估计') else '实验模型 · 未校准', 12, skin.GOLD_DK, pill.center, align='center')

    # Live pondering telemetry (sim count + v/s speed)
    if analysis.pondering and analysis.simulations > 0:
        pulse = int(time.monotonic() * 3) % 2 == 0
        skin.smooth_circle(screen, skin.GREEN if pulse else skin.CAND_SUB_RIM, (x0 + 5, y0 + 34), 4)
        spd = f"{analysis.speed:.0f} v/s" if analysis.speed > 0 else "计算中"
        sub = f"实时搜索中 · {format_visits(analysis.simulations)} 模拟 · {spd}"
        skin.blit_text(screen, sub, 12, skin.GREEN_DK, (x0 + 14, y0 + 27))
    else:
        sims = format_visits(analysis.simulations) if analysis.simulations else '0'
        sub = f"独立分析模型 · {sims} 模拟 · 不改动现役 v3"
        skin.blit_text(screen, sub, 12, skin.TEXT_MUTED, (x0, y0 + 27))

    # Overall WDL Bar / State Box
    box = pygame.Rect(x0, y0 + 48, DRAWER_W - 28, 46)
    status = analysis.status
    if status == 'ready' and analysis.root_probs is not None:
        p1, dr, p2 = analysis.root_probs
        exact = analysis.text.startswith('规则已证')
        skin.draw_card(screen, box, skin.BG, radius=9)
        skin.blit_text(screen, f"P1 胜 {percent(p1, exact)}", 12, skin.RED_DK, (box.x + 10, box.y + 5))
        skin.blit_text(screen, f"和 {percent(dr, exact)}", 12, skin.TEXT_MUTED, (box.centerx, box.y + 5), align='midtop')
        skin.blit_text(screen, f"P2 胜 {percent(p2, exact)}", 12, skin.CYAN_DK, (box.right - 10, box.y + 5), align='topright')
        bar_x, bar_y, bar_w, bar_h = box.x + 10, box.y + 26, box.w - 20, 11
        boundaries = (0, round(bar_w*p1), round(bar_w*(p1+dr)), bar_w)
        for left,right,color in zip(boundaries,boundaries[1:],(skin.RED,(176,172,164),skin.CYAN)):
            if right>left:
                skin.fill_rect(screen,color,pygame.Rect(bar_x+left,bar_y,right-left,bar_h),radius=3)
    elif status == 'computing':
        skin.draw_card(screen, box, skin.INFO_SOFT, border=skin.INFO, border_width=1, radius=9)
        skin.blit_text(screen, '后台实时搜索启动中…', 13, skin.INFO, (box.x + 12, box.y + 5))
        skin.blit_text(screen, '模拟量与胜率将随搜索持续刷新', 12, skin.TEXT_MUTED, (box.x + 12, box.y + 24))
    elif status == 'missing':
        skin.draw_card(screen, box, skin.GOLD_SOFT, border=skin.GOLD, border_width=1, radius=9)
        skin.blit_text(screen, '未找到独立分析模型', 13, skin.GOLD_DK, (box.x + 12, box.y + 5))
        skin.blit_text(screen, '现役棋手不受影响，可用 CC121_WDL_MODEL 指定', 12, skin.TEXT_MUTED, (box.x + 12, box.y + 24))
    elif status == 'error':
        skin.draw_card(screen, box, skin.DANGER_SOFT, border=skin.DANGER, border_width=1, radius=9)
        skin.blit_text(screen, analysis.text[:30], 13, skin.DANGER, (box.x + 12, box.y + 13))
    elif status == 'terminal':
        skin.draw_card(screen, box, skin.SURFACE_ALT, border=skin.BORDER_STRONG, border_width=1, radius=9)
        if '截断' in analysis.text:
            skin.blit_text(screen, '达到 240 手限步截断', 13, skin.TEXT, (box.x + 12, box.y + 5), bold=True)
            skin.blit_text(screen, '不作真实和棋胜率标签', 12, skin.TEXT_MUTED, (box.x + 12, box.y + 24))
        else:
            skin.blit_text(screen, analysis.text[:32], 13, skin.TEXT, (box.x + 12, box.y + 14), bold=True)
    elif status == 'animating':
        skin.draw_card(screen, box, skin.BG, border=skin.BORDER, border_width=1, radius=9)
        skin.blit_text(screen, '走棋动画中，落子后更新胜率', 13, skin.TEXT_MUTED, (box.x + 12, box.y + 14))
    else:
        skin.draw_card(screen, box, skin.BG, radius=9)
        skin.blit_text(screen, analysis.text[:32], 13, skin.TEXT_MUTED, (box.x + 12, box.y + 14))

    # Filter chips row
    frects = drawer_filter_rects()
    for key, label, active in (
        ('all', f"全部候选 ({total_count})", not only_selected),
        ('selected', '仅看选中棋子', only_selected),
    ):
        r = frects[key]
        bg = skin.TEXT if active else skin.SURFACE_ALT
        fg = (255, 255, 255) if active else skin.TEXT_MUTED
        skin.draw_card(screen, r, bg, radius=7)
        skin.blit_text(screen, label, 12, fg, r.center, align='center')
    skin.blit_text(screen, '必胜优先 · 必败靠后' if any(c.get('proven') for c in analysis.candidates) else '按访问数排序', 12, skin.TEXT_LIGHT, (DRAWER_RECT.right - 14, frects['all'].y + 4), align='topright')

    # Candidate cards
    shared_ends = _shared_destinations(analysis.candidates)
    card_rects = candidate_card_rects(len(visible_candidates))
    max_visits = max((c['visits'] for c in analysis.candidates), default=1) or 1
    focused_key = tuple(focused_candidate['path']) if focused_candidate else None

    if not visible_candidates:
        empty_y = DRAWER_RECT.y + 166
        if only_selected and selected is not None and total_count > 0:
            msg = f"当前选中的棋子 {selected} 不在前 {total_count} 候选中"
        elif status == 'computing':
            msg = '正在实时搜索当前局面的前 5 候选…'
        elif status == 'animating':
            msg = '走棋动画完成后将立刻更新前 5 候选'
        elif status == 'missing':
            msg = '配置独立 WDL 模型后即可查看前 5 候选'
        elif status == 'terminal':
            msg = '对局已结束，无需候选分析'
        else:
            msg = '暂无可展示的候选走法'
        skin.blit_text(screen, msg, 13, skin.TEXT_MUTED, (x0, empty_y))
    else:
        for c, rect in zip(visible_candidates, card_rects):
            is_hover = rect.collidepoint(mouse)
            is_focus = focused_key == tuple(c['path'])
            is_shared = c['path'][-1] in shared_ends
            bg = skin.GREEN_SOFT if (is_hover or is_focus) else skin.BTN_BG
            bd = skin.GREEN if (is_hover or is_focus) else (
                skin.VIOLET if is_shared and focused_candidate and focused_candidate['path'][-1] == c['path'][-1] else skin.BORDER
            )
            skin.draw_card(screen, rect, bg, border=bd, border_width=2 if (is_hover or is_focus) else 1, radius=10)

            rc = skin.GREEN if (is_hover or is_focus) else (skin.VIOLET if is_shared else (146, 140, 130))
            skin.smooth_circle(screen, rc, (rect.x + 20, rect.y + 21), 11)
            skin.blit_text(screen, str(c['rank']), 14, (255, 255, 255), (rect.x + 20, rect.y + 21), bold=True, align='center')

            # Dynamic horizontal flow for move title + hop pill + shared-destination pill
            val = c['wdl']
            wtxt = '未估计' if val is None else percent(val[0], c.get("proven"))
            win_w, _ = skin.measure_text(wtxt, 18, bold=True, scale=s)
            win_left = rect.right - 12 - win_w

            path = c['path']
            hops = len(path) - 1
            title = f"子 {path[0]}→{path[-1]}"
            skin.blit_text(screen, title, 14, skin.TEXT, (rect.x + 38, rect.y + 10), bold=True)
            tw, _ = skin.measure_text(title, 14, bold=True, scale=s)
            cursor_x = rect.x + 38 + int(math.ceil(tw)) + 6

            hop_txt = f"{hops}连跳" if hops >= 2 else '邻步'
            hw, _ = skin.measure_text(hop_txt, 11, scale=s)
            hpill_w = max(36, int(math.ceil(hw)) + 10)
            if cursor_x + hpill_w <= win_left - 4:
                hpill = pygame.Rect(cursor_x, rect.y + 10, hpill_w, 18)
                skin.draw_card(screen, hpill, skin.SURFACE_ALT, radius=5)
                skin.blit_text(screen, hop_txt, 11, skin.TEXT_MUTED, hpill.center, align='center')
                cursor_x += hpill_w + 5

            if is_shared:
                stxt = f"共终点{path[-1]}"
                sw, _ = skin.measure_text(stxt, 11, scale=s)
                spill_w = int(math.ceil(sw)) + 10
                if cursor_x + spill_w > win_left - 4:
                    stxt = '共终点'
                    sw, _ = skin.measure_text(stxt, 11, scale=s)
                    spill_w = int(math.ceil(sw)) + 10
                if cursor_x + spill_w <= win_left - 4:
                    spill = pygame.Rect(cursor_x, rect.y + 10, spill_w, 18)
                    skin.draw_card(screen, spill, skin.GOLD_SOFT, border=skin.GOLD, border_width=1, radius=5)
                    skin.blit_text(screen, stxt, 11, skin.GOLD_DK, spill.center, align='center')

            skin.blit_text(screen, wtxt, 18, skin.GREEN_DK if (is_hover or is_focus) else skin.TEXT, (rect.right - 10, rect.y + 6), bold=True, align='topright')
            vtxt = ("已证 · " if c.get("proven") else "续弈 · " if c.get("reference") else "") + f"访问 {format_visits(c['visits'])}"
            skin.blit_text(screen, vtxt, 12, skin.TEXT_MUTED, (rect.right - 10, rect.y + 29), align='topright')

            wdl_str = '该招尚无有效估值' if val is None else " · ".join(f"{name} {percent(v,c.get('proven'))}" for name,v in zip("胜和负",val))
            skin.blit_text(screen, wdl_str, 12, skin.TEXT_MUTED, (rect.x + 38, rect.y + 34))

            is_partial = bool(c.get('partial'))
            bar_right_pad = 78 if is_partial else 16
            bar_x, bar_y, bar_w = rect.x + 38, rect.y + 54, max(40, rect.w - 38 - bar_right_pad)
            skin.fill_rect(screen, skin.SURFACE_ALT, pygame.Rect(bar_x, bar_y, bar_w, 6), radius=3)
            vw = max(6, int(bar_w * c['visits'] / max_visits))
            skin.fill_rect(screen, rc, pygame.Rect(bar_x, bar_y, vw, 6), radius=3)
            if is_partial:
                ppill = pygame.Rect(rect.right - 68, rect.y + 48, 58, 17)
                skin.draw_card(screen, ppill, skin.GOLD_SOFT, border=skin.GOLD, border_width=1, radius=4)
                skin.blit_text(screen, '部分限步', 11, skin.GOLD_DK, ppill.center, align='center')

            route = '→'.join(map(str, path))
            if len(route) > 34:
                route = route[:33] + '…'
            bottom_txt = ('点击直接落子 · ' + route) if (is_hover and can_click_play) else f"路线：{route}"
            skin.blit_text(screen, bottom_txt, 12, skin.GREEN_DK if (is_hover and can_click_play) else skin.TEXT_MUTED, (rect.x + 38, rect.y + 68))

    # Footer
    fy = DRAWER_RECT.bottom - 30
    skin.draw_line(screen, skin.BORDER, (x0, fy - 6), (DRAWER_RECT.right - 14, fy - 6), width=1)
    dot_col = skin.GREEN if status == 'ready' else (skin.INFO if status == 'computing' else (skin.DANGER if status == 'error' else skin.GOLD))
    skin.smooth_circle(screen, dot_col, (x0 + 6, fy + 8), 4)
    foot = '悬停预览箭头 · 点击卡片直接落子' if can_click_play else f"P{player} 当前方估计胜率 · 过期结果自动丢弃"
    skin.blit_text(screen, foot, 12, skin.TEXT_MUTED, (x0 + 16, fy + 1))

    return list(zip(card_rects, visible_candidates))


def draw_menu(screen, ai, use_book, has_active_game, error, mouse, bottom_first=False):
    screen.fill(skin.BG)
    rects = menu_rects()
    panel = rects['panel']
    skin.draw_card(screen, panel, skin.SURFACE, border=skin.BORDER, border_width=2, radius=18)

    skin.blit_text(screen, '中国跳棋 · 121格标准双人对弈', 24, skin.TEXT, (panel.centerx, panel.y + 24), bold=True, align='midtop')
    skin.blit_text(screen, 'strict121 规则 · 实时独立 WDL 分析 · 现役冠军 v3 不受分析影响', 14, skin.TEXT_MUTED, (panel.centerx, panel.y + 58), align='midtop')

    # Quick seat + bottom-first orientation selector bar
    is_human_first_bottom = (ai[1] == 0 and ai[2] != 0 and bottom_first)
    is_human_second_bottom = (ai[1] != 0 and ai[2] == 0 and not bottom_first)
    is_pvp = (ai[1] == 0 and ai[2] == 0)
    flip_label = '先手在下方' if bottom_first else '先手在上方'
    for key, label, active, accent, soft in (
        ('first', '我先手（在下）', is_human_first_bottom, skin.RED, skin.RED_SOFT),
        ('second', '我后手（在下）', is_human_second_bottom, skin.CYAN, skin.CYAN_SOFT),
        ('pvp', '双人本地', is_pvp, skin.GREEN, skin.GREEN_SOFT),
        ('flip', flip_label, bottom_first, skin.INFO, skin.INFO_SOFT),
    ):
        r = rects[key]
        hov = r.collidepoint(mouse)
        bg = soft if active else (skin.BTN_HOVER if hov else skin.BTN_BG)
        bd = accent if active else (skin.BORDER_STRONG if hov else skin.BORDER)
        skin.draw_card(screen, r, bg, border=bd, border_width=2 if active else 1, radius=10)
        fg = accent if active else skin.TEXT
        skin.blit_text(screen, label, 13, fg, r.center, bold=active or key == 'flip', align='center')

    p1_pos = '下方出发，先行第 1 手' if bottom_first else '上方出发，先行第 1 手'
    p2_pos = '上方出发，享有同轮判和' if bottom_first else '下方出发，享有同轮判和'
    for p, key, accent, soft, desc in (
        (1, 'p1', skin.RED, skin.RED_SOFT, f'先手 · 红方 P1（{p1_pos}）'),
        (2, 'p2', skin.CYAN, skin.CYAN_SOFT, f'后手 · 青方 P2（{p2_pos}）'),
    ):
        r = rects[key]
        hov = r.collidepoint(mouse)
        skin.draw_card(screen, r, soft if hov else skin.BG, border=accent, border_width=2 if hov else 1, radius=12)
        skin.smooth_circle(screen, accent, (r.x + 24, r.centery), 9)
        skin.blit_text(screen, desc, 12, skin.TEXT_MUTED, (r.x + 44, r.y + 8))
        skin.blit_text(screen, ENGINE_LABELS[ai[p]], 16, skin.TEXT, (r.x + 44, r.y + 27), bold=True)
        skin.blit_text(screen, '点击切换', 12, accent, (r.right - 16, r.centery), align='midright')

    br = rects['book']
    hov = br.collidepoint(mouse)
    skin.draw_card(screen, br, skin.BTN_HOVER if hov else skin.BTN_BG, border=skin.BORDER_STRONG if hov else skin.BORDER, border_width=1, radius=10)
    btxt = f"Clysto 开局库：{'开' if use_book else '关'}（点击切换）"
    skin.blit_text(screen, btxt, 14, skin.TEXT, br.center, align='center')

    sr = rects['start']
    if not has_active_game:
        sr = pygame.Rect(rects['p1'].x, sr.y, rects['p1'].w, sr.h)
    skin.draw_card(screen, sr, skin.GREEN_DK if sr.collidepoint(mouse) else skin.GREEN, radius=12)
    skin.blit_text(screen, '开始新对局', 16, (255, 255, 255), sr.center, bold=True, align='center')

    if has_active_game:
        rr = rects['resume']
        skin.draw_card(screen, rr, skin.BTN_HOVER if rr.collidepoint(mouse) else skin.BTN_BG, border=skin.BORDER_STRONG, border_width=1, radius=12)
        skin.blit_text(screen, '返回当前对局', 16, skin.TEXT, rr.center, bold=True, align='center')

    seat_line = '选“我先手/我后手”均保持你在棋盘下方；点“先手在下方/上方”可切换先手方向'
    skin.blit_text(screen, seat_line, 12, skin.TEXT_MUTED, (panel.centerx, panel.y + 404), align='midtop')
    rule_line = '进营后不可退出 · 堵营判胜 · 同轮完成判和 · 三次重复 / 240 手判和'
    skin.blit_text(screen, rule_line, 12, skin.TEXT_MUTED, (panel.centerx, panel.y + 428), align='midtop')
    hint = '提示：开启 AI 分析后搜索量与胜率会实时更新；悬停候选看箭头，点击直接落子'
    skin.blit_text(screen, hint, 12, skin.TEXT_MUTED, (panel.centerx, panel.y + 452), align='midtop')

    if error:
        skin.blit_text(screen, error[:68], 14, skin.DANGER, (panel.centerx, panel.y + 486), align='midtop')

    qr = rects['quit']
    skin.draw_card(screen, qr, skin.BTN_HOVER if qr.collidepoint(mouse) else skin.BTN_BG, border=skin.BORDER, border_width=1, radius=10)
    skin.blit_text(screen, '退出游戏', 14, skin.TEXT_MUTED, qr.center, align='center')


def _draw_board_footer(screen, layout, message, is_error=False):
    s = skin.surface_scale(screen)
    tw, _ = skin.measure_text(message, 12, scale=s)
    # Fit width to text (capped safely left of the bottom star tip in quiet mode)
    is_quiet = layout.bounds.w > DRAWER_X
    max_w = min(layout.bounds.w - 20, int(layout.cx - 46) if is_quiet else 410)
    pill_w = min(max_w, max(220, int(math.ceil(tw)) + 26))
    pill = pygame.Rect(16, H - 36, pill_w, 26)
    bg = skin.DANGER_SOFT if is_error else skin.SURFACE
    bd = skin.DANGER if is_error else skin.BORDER
    skin.draw_card(screen, pill, bg, border=bd, border_width=1, radius=8)
    shown = message
    while len(shown) > 12:
        mw, _ = skin.measure_text(shown, 12, scale=s)
        if mw <= pill_w - 22:
            break
        shown = shown[:-2] + '…'
    skin.blit_text(screen, shown, 12, skin.DANGER if is_error else skin.TEXT_MUTED, (pill.x + 12, pill.centery), align='midleft')


class Animation:
    def __init__(self, board, path, layout=None):
        self.board = board.copy()
        self.path = list(path)
        self.player = board[path[0]]
        self.board[path[0]] = 0
        self.layout = layout
        self.start = time.monotonic()
        self.duration = 0.34 * (len(path) - 1) + 0.24

    def draw(self, screen, elapsed, layout=None):
        ly = layout or self.layout or ANALYSIS_LAYOUT
        alpha = int(210 * min(1.0, elapsed / 0.16, max(0.0, (self.duration - elapsed) / 0.24)))
        layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        points = [pos_to_px(i, ly) for i in self.path]
        skin.draw_lines(layer, (*skin.GOLD, alpha), points, width=5)
        screen.blit(layer, (0, 0))
        progress = min(len(points) - 1, elapsed / 0.34)
        i = min(len(points) - 2, int(progress))
        fraction = progress - i
        fraction = fraction * fraction * (3 - 2 * fraction)
        a, b = points[i], points[i + 1]
        skin.draw_piece(screen, self.player, (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction), radius=ly.piece_r)


def _find_hovered_candidate(mouse, card_items, overlays, selected=None):
    for rect, c in card_items:
        if rect.collidepoint(mouse):
            return c, 'card'
    for ov in overlays:
        if ov['rect'].collidepoint(mouse):
            if selected is not None:
                for c in ov['items']:
                    if c['path'][0] == selected:
                        return c, 'board'
            return ov['primary'], 'board'
    return None, None


def _find_shared_siblings(focused, candidates):
    if focused is None:
        return []
    end = focused['path'][-1]
    start = focused['path'][0]
    seen_starts = {start}
    siblings = []
    for c in candidates:
        if c['path'][-1] == end and c['path'][0] not in seen_starts:
            seen_starts.add(c['path'][0])
            siblings.append(c)
    return siblings


def main():
    skin.clear_caches()
    pygame.init()
    display = skin.HiDPIDisplay(W, H, '中国跳棋 · 121格')
    screen = display.screen
    clock = pygame.time.Clock()
    game = rules.Game()
    ai = {1: 0, 2: 0}
    saved_ai = ai.copy()
    engines = {}
    menu = True
    has_active_game = False
    running = True
    future = None
    animation = None
    selected = None
    paths = []
    last_move = None
    error = ''
    generation = 0
    submitted = 0
    analysis_open = True
    only_selected = False
    use_book = os.environ.get('CC121_OPENING_BOOK', '1') != '0'
    saved_book = use_book
    bottom_first = False
    saved_bottom_first = bottom_first
    last_source = ''

    pool = ThreadPoolExecutor(max_workers=1)
    analysis = WDLAnalysis()
    try:
        while running:
            mouse = pygame.mouse.get_pos()
            ly = active_layout(analysis_open, flip=bottom_first)
            result, reason = game.result()
            can_human_act = (
                not menu
                and future is None
                and animation is None
                and not ai[game.player]
                and result is None
            )

            visible_candidates = filter_candidates(analysis.candidates, selected, only_selected) if analysis_open else []
            card_rects = candidate_card_rects(len(visible_candidates)) if analysis_open else []
            card_items = list(zip(card_rects, visible_candidates))
            overlays = board_candidate_overlays(visible_candidates, ly) if (analysis_open and visible_candidates) else []

            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == getattr(pygame, 'WINDOWCLOSE', -1):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if menu:
                        if has_active_game:
                            ai = saved_ai.copy()
                            use_book = saved_book
                            bottom_first = saved_bottom_first
                            menu = False
                        else:
                            running = False
                    else:
                        saved_ai = ai.copy()
                        saved_book = use_book
                        saved_bottom_first = bottom_first
                        menu = True
                        generation += 1
                        animation = None
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if menu:
                        mrects = menu_rects()
                        if mrects['first'].collidepoint(event.pos):
                            ai, bottom_first = apply_seat_preset(ai, 'first', bottom_first)
                        elif mrects['second'].collidepoint(event.pos):
                            ai, bottom_first = apply_seat_preset(ai, 'second', bottom_first)
                        elif mrects['pvp'].collidepoint(event.pos):
                            ai, bottom_first = apply_seat_preset(ai, 'pvp', bottom_first)
                        elif mrects['flip'].collidepoint(event.pos):
                            ai, bottom_first = apply_seat_preset(ai, 'flip', bottom_first)
                        elif mrects['p1'].collidepoint(event.pos):
                            ai[1] = (ai[1] + 1) % len(ENGINE_LABELS)
                        elif mrects['p2'].collidepoint(event.pos):
                            ai[2] = (ai[2] + 1) % len(ENGINE_LABELS)
                        elif mrects['book'].collidepoint(event.pos):
                            use_book = not use_book
                        elif mrects['quit'].collidepoint(event.pos):
                            running = False
                        elif has_active_game and mrects['resume'].collidepoint(event.pos):
                            ai = saved_ai.copy()
                            use_book = saved_book
                            bottom_first = saved_bottom_first
                            menu = False
                        else:
                            start_rect = mrects['start'] if has_active_game else pygame.Rect(
                                mrects['p1'].x, mrects['start'].y, mrects['p1'].w, mrects['start'].h
                            )
                            if start_rect.collidepoint(event.pos):
                                try:
                                    chosen_engines = {}
                                    for p in (1, 2):
                                        if ai[p] == 1:
                                            chosen_engines[p] = Search121()
                                        elif ai[p] == 2:
                                            from engine_c121 import CSearch121
                                            chosen_engines[p] = CSearch121()
                                        elif ai[p] == 3:
                                            from neural121_registry import load_registered
                                            chosen_engines[p] = load_registered()
                                    if use_book:
                                        chosen_engines = {p: BookEngine(e) for p, e in chosen_engines.items()}
                                    engines = chosen_engines
                                except Exception as exc:
                                    error = str(exc)
                                    continue
                                saved_ai = ai.copy()
                                saved_book = use_book
                                saved_bottom_first = bottom_first
                                game = rules.Game()
                                menu = False
                                has_active_game = True
                                generation += 1
                                animation = None
                                selected = None
                                paths = []
                                last_move = None
                                error = ''
                                last_source = ''
                    else:
                        trects = topbar_rects()
                        frects = drawer_filter_rects()
                        if trects['settings'].collidepoint(event.pos):
                            saved_ai = ai.copy()
                            saved_book = use_book
                            saved_bottom_first = bottom_first
                            menu = True
                            generation += 1
                            animation = None
                        elif trects['undo'].collidepoint(event.pos):
                            if animation is not None and not ai[animation.player]:
                                generation += 1
                                animation = None
                                selected = None
                                paths = []
                                error = ''
                            elif can_undo_move(game, ai):
                                generation += 1
                                animation = None
                                game.undo()
                                last_source = ''
                                last_move = None
                                if any(ai.values()) and not all(ai.values()):
                                    while game.history and ai[game.player]:
                                        game.undo()
                                selected = None
                                paths = []
                                error = ''
                        elif trects['mode_quiet'].collidepoint(event.pos):
                            analysis_open = False
                        elif trects['mode_analysis'].collidepoint(event.pos):
                            analysis_open = True
                        elif analysis_open and frects['all'].collidepoint(event.pos):
                            only_selected = False
                        elif analysis_open and frects['selected'].collidepoint(event.pos):
                            only_selected = True
                        else:
                            # 1) Clicking a right-side candidate card directly executes that exact move!
                            clicked_card = next((c for rect, c in card_items if rect.collidepoint(event.pos)), None) if analysis_open else None
                            if clicked_card is not None:
                                if can_human_act and rules.valid_path(game.board, game.player, clicked_card['path']):
                                    animation = Animation(game.board, clicked_card['path'], ly)
                                    selected = None
                                    paths = []
                                    error = ''
                            elif can_human_act:
                                pos = px_to_pos(event.pos, ly)
                                chosen = next((p for p in paths if p[-1] == pos), None)
                                if chosen:
                                    animation = Animation(game.board, chosen, ly)
                                    selected = None
                                    paths = []
                                    error = ''
                                elif pos is not None and game.board[pos] == game.player:
                                    selected = pos
                                    paths = rules.legal_paths(game.board, pos)
                                elif analysis_open and pos is not None:
                                    # Clicking an unambiguous candidate destination circle on board plays it directly
                                    ov = next((o for o in overlays if o['end'] == pos), None)
                                    if ov is not None and len(ov['items']) == 1 and rules.valid_path(game.board, game.player, ov['primary']['path']):
                                        animation = Animation(game.board, ov['primary']['path'], ly)
                                        selected = None
                                        paths = []
                                        error = ''
                                    else:
                                        selected = None
                                        paths = []
                                else:
                                    selected = None
                                    paths = []

            if future is not None and future.done():
                try:
                    path, info = future.result()
                    if submitted == generation and not menu and path:
                        if not rules.valid_path(game.board, game.player, path):
                            raise ValueError('搜索返回非法走法')
                        animation = Animation(game.board, path, ly)
                        last_source = '上一AI步：开局库' if info.get('book_hit') else '上一AI步：引擎搜索'
                except Exception as exc:
                    if submitted == generation:
                        error = str(exc)
                future = None

            if menu:
                analysis.update(game, generation, paused=True)
                draw_menu(screen, ai, use_book, has_active_game, error, mouse, bottom_first=bottom_first)
            else:
                if animation and time.monotonic() - animation.start >= animation.duration:
                    last_move = list(animation.path)
                    game.play(animation.path)
                    animation = None
                result, reason = game.result()
                if not animation and future is None and result is None and ai[game.player] and not error:
                    submitted = generation
                    future = pool.submit(
                        engines[game.player].think,
                        game.board.copy(), game.player, game.ply, game.repetitions.copy(),
                    )

                analysis.update(game, generation, animation is not None, paused=not analysis_open)
                ly = active_layout(analysis_open, flip=bottom_first)
                visible_candidates = filter_candidates(analysis.candidates, selected, only_selected) if analysis_open else []
                card_rects = candidate_card_rects(len(visible_candidates)) if analysis_open else []
                card_items = list(zip(card_rects, visible_candidates))
                overlays = board_candidate_overlays(visible_candidates, ly) if (analysis_open and visible_candidates) else []

                focused_cand, focus_src = _find_hovered_candidate(mouse, card_items, overlays, selected) if analysis_open else (None, None)
                sibling_cands = _find_shared_siblings(focused_cand, visible_candidates) if focused_cand else []

                hover_path = None
                if selected is not None and paths and focused_cand is None:
                    hpos = px_to_pos(mouse, ly)
                    if hpos is not None:
                        hover_path = next((p for p in paths if p[-1] == hpos), None)

                cand_origins = {c['path'][0] for c in visible_candidates} if analysis_open else ()
                draw_board(
                    screen,
                    animation.board if animation else game.board,
                    selected=selected,
                    paths=paths,
                    layout=ly,
                    hover_path=hover_path,
                    last_move=last_move,
                    candidate_origins=cand_origins,
                    focused_candidate=focused_cand,
                    sibling_candidates=sibling_cands,
                )
                if animation:
                    animation.draw(screen, time.monotonic() - animation.start, layout=ly)
                if analysis_open and overlays and not animation:
                    draw_board_overlays(screen, overlays, focused_candidate=focused_cand, layout=ly, hover_path=hover_path)

                draw_topbar(
                    screen, game, ai, use_book, last_source, analysis_open, mouse, result,
                    animating=(animation is not None and not ai[animation.player]),
                    flip=bottom_first,
                )
                if analysis_open:
                    draw_analysis_drawer(
                        screen, analysis, visible_candidates, len(analysis.candidates),
                        game.player, only_selected, selected, can_human_act, focused_cand, mouse,
                    )

                if error:
                    _draw_board_footer(screen, ly, error, is_error=True)
                elif future is not None:
                    _draw_board_footer(screen, ly, f"P{game.player}（{ENGINE_LABELS[ai[game.player]]}）思考中…")
                elif hover_path is not None:
                    hops = len(hover_path) - 1
                    _draw_board_footer(screen, ly, f"预览路径（{hops}跳）：{' → '.join(map(str, hover_path))} · 点击落子")
                elif focused_cand is not None:
                    hops = len(focused_cand['path']) - 1
                    if can_human_act:
                        if focus_src == 'board' and sibling_cands:
                            act = '共终点 · 请点击右侧对应候选或先选出发棋子'
                        elif focus_src == 'board':
                            act = '点击该落点或右侧卡片直接落子'
                        else:
                            act = '点击右侧该条直接落子'
                    else:
                        act = '当前展示候选路线'
                    _draw_board_footer(screen, ly, f"候选 #{focused_cand['rank']}（{hops}跳）：{' → '.join(map(str, focused_cand['path']))} · {act}")
                elif reason:
                    _draw_board_footer(screen, ly, f"终局原因：{reason}")
                else:
                    tip = '选中己方棋子后，将鼠标移到落点可预览多跳路线' if not analysis_open else '鼠标悬停右侧候选可在盘面查看箭头路线，点击该条直接落子'
                    _draw_board_footer(screen, ly, tip)

            display.present()
            clock.tick(60)
    finally:
        analysis.close()
        pool.shutdown(wait=True, cancel_futures=True)
        skin.clear_caches()
        display.close()
        pygame.quit()


if __name__ == '__main__':
    main()
