"""Shared warm-wood pygame styling, HiDPI display bridge, and crisp drawing helpers for the 121-cell GUI."""
import ctypes
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import pygame

LOGICAL_W = 1280
LOGICAL_H = 790

_REGULAR_FONTS = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]

# Native medium/bold fonts (avoid pygame faux set_bold which smears Chinese glyphs!)
_BOLD_FONTS = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

_font_cache = {}
_font_init_token = 0


def clear_caches():
    """Drop cached pygame Font/Surface objects before or after pygame.quit()."""
    global _font_init_token
    _font_cache.clear()
    _circle_sprite.cache_clear()
    _ring_sprite.cache_clear()
    _font_init_token += 1


def _ensure_font_ready():
    if not pygame.font.get_init():
        _font_cache.clear()
        pygame.font.init()


def _load_font(size, bold=False):
    _ensure_font_ready()
    px = max(8, int(round(size)))
    key = (_font_init_token, px, bool(bold))
    cached = _font_cache.get(key)
    if cached is not None:
        return cached
    candidates = _BOLD_FONTS if bold else _REGULAR_FONTS
    loaded = None
    for p in candidates:
        if os.path.exists(p):
            loaded = pygame.font.Font(p, px)
            break
    if loaded is None:
        loaded = pygame.font.SysFont(None, px, bold=bold)
    _font_cache[key] = loaded
    return loaded


def surface_scale(screen, logical_w=LOGICAL_W):
    """Infer HiDPI pixel scale from the target pygame.Surface width."""
    if screen is None:
        return 1.0
    w = screen.get_width()
    if w <= 0 or logical_w <= 0:
        return 1.0
    ratio = w / float(logical_w)
    return ratio if ratio >= 1.25 else 1.0


def font(size, bold=False, scale=1.0):
    return _load_font(max(8, int(round(size * scale))), bold=bold)


def spt(pt, scale):
    return int(round(pt[0] * scale)), int(round(pt[1] * scale))


def srect(rect, scale):
    if scale == 1.0:
        return pygame.Rect(rect)
    x0 = int(round(rect.x * scale))
    y0 = int(round(rect.y * scale))
    x1 = int(round(rect.right * scale))
    y1 = int(round(rect.bottom * scale))
    return pygame.Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def slen(val, scale, minimum=1):
    return max(minimum, int(round(val * scale)))


def measure_text(text, size, bold=False, scale=1.0):
    """Return logical (width, height) of rendered text."""
    f = font(size, bold=bold, scale=scale)
    w, h = f.size(text)
    return w / scale, h / scale


def blit_text(screen, text, size, color, pos, bold=False, align='topleft'):
    """Render crisp HiDPI text positioned in logical coordinates; returns physical rect."""
    s = surface_scale(screen)
    f = font(size, bold=bold, scale=s)
    surf = f.render(text, True, color)
    px, py = spt(pos, s)
    if align == 'center':
        rect = surf.get_rect(center=(px, py))
    elif align == 'midtop':
        rect = surf.get_rect(midtop=(px, py))
    elif align == 'topright':
        rect = surf.get_rect(topright=(px, py))
    elif align == 'midright':
        rect = surf.get_rect(midright=(px, py))
    elif align == 'midleft':
        rect = surf.get_rect(midleft=(px, py))
    else:
        rect = surf.get_rect(topleft=(px, py))
    screen.blit(surf, rect)
    return rect


R = 16

# Proposal A — Warm Wood & Paper Palette
BG            = (244, 241, 234)
SURFACE       = (252, 250, 246)
SURFACE_ALT   = (236, 231, 221)
BORDER        = (222, 215, 202)
BORDER_STRONG = (196, 188, 174)

BOARD_PLATE   = (236, 229, 214)
BOARD_BORDER  = (204, 193, 173)
BOARD_SHADOW  = (216, 209, 196)
GRID_LINE     = (210, 200, 184)

HOLE          = (226, 219, 205)
HOLE_RIM      = (192, 182, 166)
HOME_P1       = (244, 214, 210)
HOME_P2       = (204, 232, 236)
HOME_NEUTRAL  = (225, 222, 230)

RED           = (204, 72, 68)
RED_DK        = (138, 38, 42)
RED_SOFT      = (252, 236, 234)

CYAN          = (44, 134, 148)
CYAN_DK       = (24, 84, 98)
CYAN_SOFT     = (234, 245, 247)

GREEN         = (28, 148, 104)
GREEN_DK      = (18, 108, 76)
GREEN_SOFT    = (224, 244, 234)

CAND_SUB      = (224, 238, 210)
CAND_SUB_RIM  = (124, 168, 92)

VIOLET        = (108, 92, 212)
VIOLET_SOFT   = (242, 240, 252)

GOLD          = (214, 154, 44)
GOLD_DK       = (152, 96, 12)
GOLD_SOFT     = (254, 240, 206)

INFO          = (42, 122, 168)
INFO_SOFT     = (230, 243, 250)

DANGER        = (188, 56, 48)
DANGER_SOFT   = (253, 234, 232)

TEXT          = (38, 42, 48)
TEXT_MUTED    = (112, 108, 100)
TEXT_LIGHT    = (154, 148, 138)

BTN_BG        = (255, 255, 255)
BTN_HOVER     = (246, 243, 236)
BTN_SEL       = (224, 244, 234)


def piece_colors(player):
    """P1=陶朱红, P2=松石青，固定不变。"""
    if player == 1:
        return RED, RED_DK, (242, 148, 140)
    return CYAN, CYAN_DK, (130, 206, 216)


@lru_cache(maxsize=512)
def _circle_sprite(color, radius):
    scale = 4 if radius <= 48 else 2
    size = 2 * (radius + 2)
    sprite = pygame.Surface((size * scale, size * scale), pygame.SRCALPHA)
    sprite.fill((*color[:3], 0))
    pygame.draw.circle(sprite, color, ((radius + 2) * scale, (radius + 2) * scale), radius * scale)
    return pygame.transform.smoothscale(sprite, (size, size))


@lru_cache(maxsize=256)
def _ring_sprite(color, radius, width):
    scale = 4 if radius <= 48 else 2
    size = 2 * (radius + 2)
    sprite = pygame.Surface((size * scale, size * scale), pygame.SRCALPHA)
    sprite.fill((*color[:3], 0))
    c = (radius + 2) * scale
    pygame.draw.circle(sprite, color, (c, c), radius * scale, max(1, width * scale))
    return pygame.transform.smoothscale(sprite, (size, size))


def smooth_circle(screen, color, center, radius):
    s = surface_scale(screen)
    x, y = int(round(center[0] * s)), int(round(center[1] * s))
    r = max(1, int(round(radius * s)))
    screen.blit(_circle_sprite(tuple(color[:3]), r), (x - r - 2, y - r - 2))


def draw_ring(screen, color, center, radius, width=2):
    s = surface_scale(screen)
    x, y = int(round(center[0] * s)), int(round(center[1] * s))
    r = max(2, int(round(radius * s)))
    w = max(1, int(round(width * s)))
    screen.blit(_ring_sprite(tuple(color[:3]), r, w), (x - r - 2, y - r - 2))


def draw_piece(screen, player, center, radius=R):
    x, y = center[0], center[1]
    r = max(6.0, float(radius))
    color, dark, light = piece_colors(player)
    smooth_circle(screen, (186, 178, 166), (x + 1.0, y + 3.0), r)
    smooth_circle(screen, dark, (x, y), r)
    smooth_circle(screen, color, (x, y - 1.0), max(2.0, r - 1.8))
    glow = tuple(min(255, int(c * 0.78 + 255 * 0.22)) for c in color)
    smooth_circle(screen, glow, (x - max(1.0, r / 6.0), y - max(2.0, r / 4.0)), max(2.0, r * 0.56))
    smooth_circle(screen, light, (x - max(2.0, r / 3.0), y - max(2.0, r * 0.38)), max(2.0, r / 5.0))
    smooth_circle(screen, (255, 255, 255), (x - max(2.0, r * 0.38), y - max(2.5, r * 0.44)), max(1.0, r / 9.0))


def fill_rect(screen, color, rect, radius=0):
    s = surface_scale(screen)
    sr = srect(rect, s)
    rad = int(round(radius * s)) if radius > 0 else 0
    pygame.draw.rect(screen, color, sr, border_radius=rad)


def draw_card(screen, rect, fill, border=None, border_width=1, radius=10):
    s = surface_scale(screen)
    sr = srect(rect, s)
    rad = int(round(radius * s)) if radius > 0 else 0
    pygame.draw.rect(screen, fill, sr, border_radius=rad)
    if border is not None and border_width > 0:
        bw = max(1, int(round(border_width * s)))
        pygame.draw.rect(screen, border, sr, bw, border_radius=rad)


def draw_line(screen, color, p1, p2, width=1, aa=False):
    s = surface_scale(screen)
    a, b = spt(p1, s), spt(p2, s)
    if aa and width <= 1:
        pygame.draw.aaline(screen, color, a, b)
        if s >= 1.75:
            # Subtle 2px anti-aliased grid line on 2x Retina displays
            pygame.draw.aaline(screen, color, (a[0] + 1, a[1]), (b[0] + 1, b[1]))
    else:
        pygame.draw.line(screen, color, a, b, slen(width, s))


def draw_lines(screen, color, points, width=1):
    if len(points) < 2:
        return
    s = surface_scale(screen)
    scaled = [spt(p, s) for p in points]
    pygame.draw.lines(screen, color, False, scaled, slen(width, s))


def draw_polygon(screen, color, points, width=0):
    s = surface_scale(screen)
    scaled = [spt(p, s) for p in points]
    if width <= 0:
        pygame.draw.polygon(screen, color, scaled)
    else:
        pygame.draw.polygon(screen, color, scaled, slen(width, s))


def draw_arrow_segment(screen, p1, p2, color, width=4, arrow_size=10, dashed=False, shorten_start=0, shorten_end=0):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    sx, sy = p1[0] + ux * shorten_start, p1[1] + uy * shorten_start
    ex, ey = p2[0] - ux * shorten_end, p2[1] - uy * shorten_end
    seg_dist = math.hypot(ex - sx, ey - sy)
    if seg_dist < 4:
        return
    if dashed:
        dash_len, gap_len = 8.0, 6.0
        t = 0.0
        while t < seg_dist:
            t2 = min(t + dash_len, seg_dist)
            draw_line(
                screen, color,
                (sx + ux * t, sy + uy * t),
                (sx + ux * t2, sy + uy * t2),
                width=width,
            )
            t += dash_len + gap_len
    else:
        draw_line(screen, color, (sx, sy), (ex, ey), width=width)
    mx, my = sx + ux * (seg_dist * 0.56), sy + uy * (seg_dist * 0.56)
    px, py = -uy, ux
    tip = (mx + ux * arrow_size * 0.65, my + uy * arrow_size * 0.65)
    left = (mx - ux * arrow_size * 0.45 + px * arrow_size * 0.55, my - uy * arrow_size * 0.45 + py * arrow_size * 0.55)
    right = (mx - ux * arrow_size * 0.45 - px * arrow_size * 0.55, my - uy * arrow_size * 0.45 - py * arrow_size * 0.55)
    draw_polygon(screen, color, [tip, left, right])


def draw_route_segments(screen, points, color, piece_r=R, width=4, dashed=False, show_numbers=True, offset=(0, 0)):
    """Draw directional arrow segments of a route (placed beneath pieces so jumped stones stay clear)."""
    if len(points) < 2:
        return
    ox, oy = offset
    shifted = [(p[0] + ox, p[1] + oy) for p in points]
    for idx, (a, b) in enumerate(zip(shifted, shifted[1:])):
        s_pad = piece_r * 0.9 if idx == 0 else (10 if show_numbers else 4)
        e_pad = piece_r * 0.9 if idx == len(shifted) - 2 else (10 if show_numbers else 4)
        draw_arrow_segment(
            screen, a, b, color,
            width=width, arrow_size=10 if not dashed else 8,
            dashed=dashed, shorten_start=s_pad, shorten_end=e_pad,
        )


def draw_route_steps(screen, points, color, offset=(0, 0)):
    """Draw numbered empty-hole stepping stones for multi-jump routes."""
    if len(points) <= 2:
        return
    ox, oy = offset
    for step_idx, pt in enumerate(points[1:-1], 1):
        cx, cy = pt[0] + ox, pt[1] + oy
        smooth_circle(screen, (255, 255, 255), (cx, cy), 10.5)
        smooth_circle(screen, color, (cx, cy), 8.5)
        blit_text(screen, str(step_idx), 12, (255, 255, 255), (cx, cy), bold=True, align='center')


def draw_stepping_route(screen, points, color, step_font=None, piece_r=R, width=4, dashed=False, show_numbers=True, offset=(0, 0)):
    draw_route_segments(screen, points, color, piece_r=piece_r, width=width, dashed=dashed, show_numbers=show_numbers, offset=offset)
    if show_numbers:
        draw_route_steps(screen, points, color, offset=offset)


class HiDPIDisplay:
    """Native macOS Retina 2x SDL2 display bridge with zero-overhead fallback to pygame.display."""

    _SDL_WINDOWPOS_CENTERED = 0x2FFF0000
    _SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
    _SDL_RENDERER_ACCELERATED = 0x00000002
    _SDL_RENDERER_PRESENTVSYNC = 0x00000004
    _SDL_PIXELFORMAT_RGB888 = 0x16161804
    _SDL_TEXTUREACCESS_STREAMING = 1

    def __init__(self, width, height, title):
        self.logical_w = width
        self.logical_h = height
        self.title = title
        self.scale = 1.0
        self._sdl = None
        self._win = None
        self._ren = None
        self._tex = None
        self.screen = None

        if self._try_open_macos_hidpi():
            return
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.scale = 1.0

    def _try_open_macos_hidpi(self):
        if sys.platform != 'darwin':
            return False
        if os.environ.get('SDL_VIDEODRIVER') == 'dummy':
            return False
        if os.environ.get('CC121_HIDPI', '1') == '0':
            return False
        dylib_dir = Path(pygame.__file__).resolve().parent / '.dylibs'
        candidates = sorted(dylib_dir.glob('libSDL2-2*.dylib'))
        if not candidates:
            return False
        try:
            sdl = ctypes.CDLL(str(candidates[0]))
            sdl.SDL_CreateWindow.argtypes = [
                ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
            ]
            sdl.SDL_CreateWindow.restype = ctypes.c_void_p
            sdl.SDL_CreateRenderer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
            sdl.SDL_CreateRenderer.restype = ctypes.c_void_p
            sdl.SDL_GetRendererOutputSize.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            sdl.SDL_CreateTexture.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            sdl.SDL_CreateTexture.restype = ctypes.c_void_p
            sdl.SDL_UpdateTexture.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ]
            sdl.SDL_RenderCopy.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            sdl.SDL_RenderPresent.argtypes = [ctypes.c_void_p]
            sdl.SDL_DestroyTexture.argtypes = [ctypes.c_void_p]
            sdl.SDL_DestroyRenderer.argtypes = [ctypes.c_void_p]
            sdl.SDL_DestroyWindow.argtypes = [ctypes.c_void_p]

            win = sdl.SDL_CreateWindow(
                self.title.encode('utf-8'),
                self._SDL_WINDOWPOS_CENTERED,
                self._SDL_WINDOWPOS_CENTERED,
                self.logical_w,
                self.logical_h,
                self._SDL_WINDOW_ALLOW_HIGHDPI,
            )
            if not win:
                return False
            ren = sdl.SDL_CreateRenderer(
                win, -1, self._SDL_RENDERER_ACCELERATED | self._SDL_RENDERER_PRESENTVSYNC
            )
            if not ren:
                sdl.SDL_DestroyWindow(win)
                return False
            pw, ph = ctypes.c_int(0), ctypes.c_int(0)
            sdl.SDL_GetRendererOutputSize(ren, ctypes.byref(pw), ctypes.byref(ph))
            if pw.value <= self.logical_w or ph.value <= self.logical_h:
                sdl.SDL_DestroyRenderer(ren)
                sdl.SDL_DestroyWindow(win)
                return False
            tex = sdl.SDL_CreateTexture(
                ren,
                self._SDL_PIXELFORMAT_RGB888,
                self._SDL_TEXTUREACCESS_STREAMING,
                pw.value,
                ph.value,
            )
            if not tex:
                sdl.SDL_DestroyRenderer(ren)
                sdl.SDL_DestroyWindow(win)
                return False
            surf = pygame.Surface(
                (pw.value, ph.value),
                depth=32,
                masks=(0x00FF0000, 0x0000FF00, 0x000000FF, 0),
            )
            self._sdl = sdl
            self._win = win
            self._ren = ren
            self._tex = tex
            self.screen = surf
            self.scale = pw.value / float(self.logical_w)
            return True
        except Exception:
            return False

    def present(self):
        if self._sdl is None:
            pygame.display.flip()
            return
        buf = self.screen.get_buffer()
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        self._sdl.SDL_UpdateTexture(self._tex, None, ctypes.c_void_p(ptr), self.screen.get_pitch())
        self._sdl.SDL_RenderCopy(self._ren, self._tex, None, None)
        self._sdl.SDL_RenderPresent(self._ren)
        del buf

    def close(self):
        if self._sdl is not None:
            if self._tex:
                self._sdl.SDL_DestroyTexture(self._tex)
                self._tex = None
            if self._ren:
                self._sdl.SDL_DestroyRenderer(self._ren)
                self._ren = None
            if self._win:
                self._sdl.SDL_DestroyWindow(self._win)
                self._win = None
            self._sdl = None
