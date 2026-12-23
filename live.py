"""会动的东西：仙鹤、驼队、长城、云、雨、落叶、太阳。都直接画在成片尺寸上，颜色是线性值。"""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from arc import *
v3 = lambda *c: np.array(c, np.float32)
class Layer:
    """高倍画布：先画多边形，再缩回成片尺寸叠上去"""
    def __init__(s, W, H, S=4): s.W, s.H, s.S, s.k = W, H, S, W / 1920; s.g = Image.new("RGB", (W * S, H * S)); s.d = ImageDraw.Draw(s.g); s.m = Image.new("L", (W * S, H * S), 0); s.dm = ImageDraw.Draw(s.m)
    def poly(s, P, col): p = [(x * s.S, y * s.S) for x, y in P]; s.d.polygon(p, fill=tuple(int(255 * max(0, min(1, v))) for v in col)); s.dm.polygon(p, fill=255)
    def line(s, P, w, col): p = [(x * s.S, y * s.S) for x, y in P]; s.d.line(p, fill=tuple(int(255 * v) for v in col), width=max(1, int(w * s.S)), joint="curve"); s.dm.line(p, fill=255, width=max(1, int(w * s.S)), joint="curve")
    def dot(s, x, y, rx, ry, col): b = [(x - rx) * s.S, (y - ry) * s.S, (x + rx) * s.S, (y + ry) * s.S]; s.d.ellipse(b, fill=tuple(int(255 * v) for v in col)); s.dm.ellipse(b, fill=255)
    def put(s, im, gain=1.0, a=1.0):
        m = np.asarray(s.m.resize((s.W, s.H), Image.BOX), np.float32)[..., None] / 255; c = np.asarray(s.g.resize((s.W, s.H), Image.BOX), np.float32) / 255; c = np.where(m > 0, c / np.maximum(m, 1e-3), 0); m = m * a; return (im * (1 - m) + c * m * gain).astype(np.float32)
# ---------------------------------------------------------------- 仙鹤
WING = [(12, -3), (17, -20), (16, -42), (8, -62), (-3, -80), (-9, -79), (-16, -66), (-22, -46), (-24, -26), (-20, -8), (-10, -2)]; FEA = [(-3, -80), (-9, -79), (-16, -66), (-22, -46), (-24, -26), (-20, -8), (-12, -8), (-13, -26), (-10, -46), (-5, -64)]
BODY = [(-32, 4), (-20, -4), (-2, -8), (13, -7), (24, -3), (16, 4), (-2, 8), (-20, 7)]; TAIL = [(-36, 5), (-26, -4), (-12, -3), (-16, 5), (-28, 8)]
def crane(L, x, y, s, ph, ang=0.0, flip=1, white=(.92, .90, .86), dark=(.035, .035, .045), red=(.72, .05, .03), shade=.62):
    c, z = math.cos(ang), math.sin(ang); T = lambda P: [(x + (a * c * flip - b * z) * s, y + (a * z * flip + b * c) * s) for a, b in P]; w = .16 + .84 * math.sin(ph); lag = .16 + .84 * math.sin(ph - .55)
    def wing(dx, sc, cw): f = lambda P: [(a * sc + dx + (1 - abs(w)) * 5 * (b / -80), (b * (w * (1 + b / 160) + lag * (-b / 160))) * sc - 2) for a, b in P]; L.poly(T(f(WING)), cw); L.poly(T(f(FEA)), dark)
    wing(8, .92, [v * shade for v in white]); [L.line(T([(-26, 4), (-46, 6), (-66, 8 + t * 3)]), 1.5 * s, dark) for t in (0, 1)]; L.poly(T(BODY), white); L.poly(T(TAIL), dark); t = np.linspace(0, 1, 8); N = [(20 + 36 * u, -3 - 6 * u - 5 * math.sin(u * 3.1)) for u in t]; L.line(T(N), 4.6 * s, white); L.line(T(N[2:]), 3.9 * s, dark); hx, hy = N[-1]; X, Y = T([(hx + 2, hy - .5)])[0]; L.dot(X, Y, 3.7 * s, 3.1 * s, white); L.line(T([(hx + 4, hy - .3), (hx + 16, hy + 1.6)]), 1.5 * s, (.30, .25, .16)); X, Y = T([(hx + 2.4, hy - 3)])[0]; L.dot(X, Y, 2.5 * s, 1.5 * s, red); wing(-2, 1.0, white)
def cranes(im, W, H, t, flock, **k):
    """flock: (起点 x, y, 大小, 相位, 速度)"""
    L = Layer(W, H); f = W / 1920
    for i, (x, y, s, p, v) in enumerate(flock): crane(L, (x + v * t) * f, (y + 7 * math.sin(t * 1.7 + p) - 5 * t) * f, s * f, t * 6.6 + p, -.05 + .03 * math.sin(t * 1.3 + p), 1 if v > 0 else -1, **k)
    return L.put(im)
# ---------------------------------------------------------------- 驼队：腿按步态走
HUMP = [(-46, -30), (-47, -40), (-44, -54), (-34, -61), (-28, -76), (-20, -80), (-13, -70), (-6, -60), (2, -61), (8, -76), (16, -81), (23, -72), (28, -58), (38, -50), (46, -54), (53, -70), (58, -86), (64, -93), (74, -95), (84, -90), (85, -85), (74, -82), (68, -78), (64, -62), (56, -44), (44, -34), (30, -28), (0, -30), (-24, -28), (-38, -24)]
def leg(x, ph, front): a = .34 * math.sin(ph); lift = max(0, math.cos(ph)); kx, ky = x + 17 * math.sin(a), -31 + 17 * math.cos(a) - 1.5 * lift; fx, fy = kx + 15 * math.sin(a - .55 * lift * (1 if front else -.6)), min(0, ky + 15 * math.cos(a * .6) - 3 * lift); return (x, -33), (kx, ky), (fx, fy)
def caravan(im, W, H, prog=0.0, t=0.0):
    L = Layer(W, H); k = W / 1920; R = R0 * k; ink = (.030, .018, .015)
    for i, (kind, s, th) in enumerate((("c", .60, -.262), ("c", .64, -.215), ("c", .58, -.169), ("c", .63, -.123), ("c", .60, -.078), ("m", .62, -.045))):
        a = th + prog; bob = 1.3 * math.sin(t * 7.0 + i * 1.9) * k; bx, by = W / 2 + math.sin(a) * (R - 1), Y0 * H + R - math.cos(a) * (R - 1); c, z = math.cos(a), math.sin(a); T = lambda P, b=0: [(bx + (x * c - y * z) * s * k, by + (x * z + y * c) * s * k + b) for x, y in P]; ph = t * 5.2 + i * 1.3
        if kind == "c":
            for x, q, f in ((-36, 0, 0), (-28, math.pi, 0), (28, math.pi * .5, 1), (36, math.pi * 1.5, 1)): P = T(leg(x, ph + q, f)); L.line(P[:2], 5.2 * s * k, ink); L.line(P[1:], 3.6 * s * k, ink); L.dot(*P[2], 2.6 * s * k, 1.5 * s * k, ink)
            L.poly(T(HUMP, bob), ink); L.poly(T([(-26, -58), (-4, -72), (20, -58), (16, -36), (-22, -36)], bob), (.075, .022, .014))
        else:
            for q in (0, math.pi): u = 9 * math.sin(ph * 1.15 + q); L.line(T([(0, -28), (u * .5, -14), (u, 0)]), 4.0 * s * k, ink)
            L.poly(T([(-8, -24), (-9, -46), (-5, -54), (5, -54), (9, -46), (8, -24)], bob * .5), ink); L.dot(*T([(0, -60)], bob * .5)[0], 4.6 * s * k, 5.2 * s * k, ink); L.line(T([(10, -44), (44, -50)], bob * .5), .9 * k, ink)
    m = np.asarray(L.m.resize((W, H), Image.BOX), np.float32) / 255; g = gaussian_filter(m, 1.5 * k); gy, gx = np.gradient(g); li = np.clip((gx * .8 + gy * .7) * 5 * k, 0, 1)[..., None]; return L.put(im) + li * m[..., None] * v3(.75, .36, .13) * .7
# ---------------------------------------------------------------- 长城：先画进背景，再由树冠盖住墙脚
def greatwall(im, W, H, rot=0.0, hw=21.0):
    L = Layer(W, H); k = W / 1920; R = R0 * k; pt = lambda u, up: ((lambda th, r: (W / 2 + math.sin(th) * r, Y0 * H + R - math.cos(th) * r))((u - TW / 2) / R0 - rot, R + up * k)); poly = lambda P, col: L.poly([pt(*v) for v in P], col)
    lit, mid, drk, dim = np.array((.84, .47, .27)), np.array((.52, .265, .150)), np.array((.17, .085, .070)), np.array((.05, .026, .022)); r = rnd(6)
    for u in np.arange(150, 2560, 4.0):
        c = mid * .22 + lit * .78 * r.uniform(.93, 1.05)
        for a, b, z in ((-26, 4, .50), (4, 10, .72), (10, 15, .88), (15, hw, 1.0)): poly([(u, a), (u + 4.4, a), (u + 4.4, b), (u, b)], c * z)
    for u in np.arange(150, 2560, 11.0): poly([(u, hw - .5), (u + 6.2, hw - .5), (u + 6.2, hw + 6.5), (u, hw + 6.5)], lit * r.uniform(.92, 1.08)); poly([(u + 5.0, hw - .5), (u + 6.2, hw - .5), (u + 6.2, hw + 6.5), (u + 5.0, hw + 6.5)], drk)
    for u, z in ((175, .95), (520, 1.10), (850, .92), (1180, 1.06), (1530, .94), (1850, 1.14), (2190, .92), (2520, 1.05)):
        B, h1 = 62 * z, 60 * z; a, b = u - B / 2, u + B / 2; e = B * .24; poly([(a, -30), (b - e, -30), (b - e, h1), (a + 1.5, h1)], lit * .90); poly([(b - e, -30), (b, -30), (b - 1.5, h1), (b - e, h1)], drk * 1.25)
        for q_ in range(9): v = h1 * (.04 + .105 * q_); poly([(a, v), (b - e, v), (b - e, v + .7), (a, v + .7)], lit * .74)
        poly([(a, -30), (a + B * .10, -30), (a + B * .10, h1), (a + 1.5, h1)], lit * 1.08); poly([(a - 2, h1 - 2), (b - e + 1, h1 - 2), (b - e + 1, h1 + 3), (a - 2, h1 + 3)], lit * 1.12); poly([(b - e + 1, h1 - 2), (b + 2, h1 - 2), (b + 2, h1 + 3), (b - e + 1, h1 + 3)], drk * 1.5)
        for q_ in range(6): v = a - 2 + (B + 4) * q_ / 6; w = (B + 4) / 6 * .60; poly([(v, h1 + 3), (v + w, h1 + 3), (v + w, h1 + 11 * z), (v, h1 + 11 * z)], lit * 1.05 if v < b - e - 2 else drk * 1.6)
        for q_ in range(3): c_ = a + (B - e) * (.20 + .30 * q_); w = 4.0 * z; y = h1 * .44; poly([(c_ - w, y), (c_ + w, y), (c_ + w, y + 11 * z), (c_ + w * .7, y + 14.5 * z), (c_, y + 16 * z), (c_ - w * .7, y + 14.5 * z), (c_ - w, y + 11 * z)], dim); poly([(c_ + w * .55, y), (c_ + w, y), (c_ + w, y + 11 * z), (c_ + w * .6, y + 13 * z)], mid)
        if z > 1.0:                                                                    # 楼橹：一间小殿，灰瓦翘檐
            a2, b2, y = u - B * .30, u + B * .26, h1 + 3; poly([(a2, y), (b2, y), (b2, y + 15 * z), (a2, y + 15 * z)], mid * .9); [poly([(a2 + (b2 - a2) * t, y), (a2 + (b2 - a2) * t + 2.2, y), (a2 + (b2 - a2) * t + 2.2, y + 15 * z), (a2 + (b2 - a2) * t, y + 15 * z)], (.42, .06, .035)) for t in (.02, .32, .64, .94)]
            y += 14 * z; poly([(a2 - 10, y + 2.5), (a2 - 4, y), (b2 + 4, y), (b2 + 10, y + 2.5), (b2 - 1, y + 9 * z), (b2 - 6, y + 14 * z), (a2 + 6, y + 14 * z), (a2 + 1, y + 9 * z)], (.17, .135, .125)); poly([(a2 + 5, y + 13 * z), (b2 - 5, y + 13 * z), (b2 - 4, y + 16 * z), (a2 + 4, y + 16 * z)], (.40, .28, .20))
    return L.put(im, 1.42)
# ---------------------------------------------------------------- 天气
_C = {}
def clouds(im, W, H, seed, y0, y1, col, a, cell=300, sx=5.0, th=.50, shift=0.0):
    k = (W, H, seed, cell, sx)
    if k not in _C: _C[k] = fbm(H, W * 2, cell * W / 1920, seed, 5, sx)
    i = shift * W / 1920; j = int(math.floor(i)); f = i - j; n = _C[k]; n = n[:, j:j + W] * (1 - f) + n[:, j + 1:j + 1 + W] * f; y = np.linspace(0, 1, H)[:, None]; w = (np.clip((n - th) * 3.4, 0, 1) * np.exp(-((y - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2) * a).astype(np.float32); return im * (1 - w[..., None]) + v3(*col) * w[..., None]
def sun(im, W, H, x, y, r, c, a, wide=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); d = np.hypot(xx - x * W, yy - y * H) / W; c = v3(*c); return im + (np.exp(-(d / (r * 17)) ** 2) * wide)[..., None] * v3(.42, .16, .05) * c + (np.exp(-(d / (r * 7)) ** 2) * .34 * wide)[..., None] * v3(.9, .55, .26) * c + np.exp(-(d / r) ** 2)[..., None] * a * c
def rain(im, W, H, t, n=150, seed=5, a=.20):
    r = rnd(seed); m = Image.new("L", (W * 2, H * 2), 0); d = ImageDraw.Draw(m)
    for _ in range(n): z = r.uniform(.5, 1.0); v = 1500 * z; x = r.uniform(-.05, 1.05) * W; y = (r.random() * 1.2 * H + v * t * W / 1920) % (1.2 * H) - .1 * H; l = 46 * z * W / 1920; d.line([(x * 2, y * 2), ((x - l * .10) * 2, (y + l) * 2)], fill=int(255 * z * z), width=max(1, int(2 * z)))
    m = np.asarray(m.resize((W, H), Image.BOX), np.float32)[..., None] / 255 * a; return im * (1 - m) + v3(.86, .92, .90) * m
LEAF = [(0, -10), (2.4, -4.6), (7.6, -6.2), (5.4, -1.2), (9.6, 2.4), (3.6, 3.0), (1.0, 8.0), (.5, 12), (-.5, 12), (-1.0, 8.0), (-3.6, 3.0), (-9.6, 2.4), (-5.4, -1.2), (-7.6, -6.2), (-2.4, -4.6)]
def leaves(im, W, H, t, n=26, seed=9):
    r = rnd(seed); k = W / 1920
    for layer, (s0, s1, bl) in enumerate(((.55, .9, 0), (1.5, 2.6, 2.2))):
        L = Layer(W, H, 2)
        for _ in range(n if layer == 0 else n // 4):
            s, v, p = r.uniform(s0, s1), r.uniform(120, 210) * (1 + layer * .8), r.uniform(0, 6.28); x = (r.random() * 2300 + v * t) % 2300 - 150; y = (r.random() * 900 + v * .42 * t + 26 * math.sin(t * 2.2 + p)) % 900 - 50; a = p + t * r.uniform(-3, 3); q = .35 + .65 * abs(math.cos(t * r.uniform(1.5, 3.5) + p)); c, z = math.cos(a), math.sin(a); col = ((.70, .055, .02), (.86, .22, .025), (.90, .46, .05))[r.integers(3)]; L.poly([((x + (X * q * c - Y * z) * s) * k, (y + (X * q * z + Y * c) * s) * k) for X, Y in LEAF], col)
        if bl:
            m = np.asarray(L.m.resize((W, H), Image.BOX), np.float32) / 255; c = np.asarray(L.g.resize((W, H), Image.BOX), np.float32) / 255; m = gaussian_filter(m, bl * k)[..., None]; c = np.stack([gaussian_filter(c[..., i], bl * k) for i in range(3)], -1); im = im * (1 - m) + c
        else: im = L.put(im)
    return im
