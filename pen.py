"""画纹样的笔：分色、勾线、晕染三层同时画。单位是输出像素，x 沿弧线，y 从边缘往里。"""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from arc import *
q = lambda pts: [(x * Q, y * Q) for x, y in pts]
HH, WW = TH * Q, TW * Q
YY = (np.arange(HH, dtype=np.float32) / Q)[:, None]; XX = (np.arange(WW, dtype=np.float32) / Q)[None]
lerp = lambda a, b, t: a * (1 - t[..., None]) + b * t[..., None]
v3 = lambda *c: np.array(c, np.float32)
def pack(rgb, h, gl, em=None):
    t = dict(r=rgb[..., 0], g=rgb[..., 1], b=rgb[..., 2], h=h, gl=gl)
    if em is not None: t["em"] = em
    return {k: np.ascontiguousarray(v, np.float32) for k, v in t.items()}
def ramp(t, stops):
    t = np.clip(t, 0, 1); o = np.zeros(t.shape + (3,), np.float32); xs = [s[0] for s in stops]
    for k in range(3): o[..., k] = np.interp(t, xs, [s[1][k] for s in stops])
    return o
def bez(p0, p1, p2, p3, n=16): t = np.linspace(0, 1, n)[:, None]; a = [np.array(p, float) for p in (p0, p1, p2, p3)]; return (1 - t) ** 3 * a[0] + 3 * (1 - t) ** 2 * t * a[1] + 3 * (1 - t) * t * t * a[2] + t ** 3 * a[3]
def place(P, x, y, ang, s=1.0, flip=1): c, k = math.cos(ang), math.sin(ang); P = np.asarray(P) * [s * flip, s]; return np.c_[x + P[:, 0] * c - P[:, 1] * k, y + P[:, 0] * k + P[:, 1] * c]
def petal(L, w, tip=.35, n=14): a = bez((0, 0), (w, -L * .12), (w * 1.05, -L * (1 - tip)), (0, -L), n); b = a[::-1] * [-1, 1]; return np.r_[a, b[1:]]
def leaf(L, w, n=12): a = bez((0, 0), (w * .3, -L * .05), (w * 1.5, -L * .45), (0, -L), n); b = bez((0, -L), (-w * .4, -L * .62), (-w * .75, -L * .22), (0, 0), n); return np.r_[a, b[1:]]
class Art:
    """同一套图案同时画四层：分色的底、线、渐变水、编号"""
    def __init__(s): s.id = Image.new("L", (TW * Q, TH * Q), 0); s.ln = canvas(); s.sh = canvas(); s.di, s.dl, s.ds = ImageDraw.Draw(s.id), ImageDraw.Draw(s.ln), ImageDraw.Draw(s.sh)
    def fill(s, P, k, lw=2.0, core=None):
        p = q(P); s.di.polygon(p, fill=k); s.ds.polygon(p, fill=0); s.dl.polygon(p, fill=0); s.dl.line(p + [p[0], p[1]], fill=255, width=max(1, int(lw * Q)), joint="curve")
        if core is not None: s.ds.polygon(q(core), fill=255)
    def line(s, P, w=2.0): s.dl.line(q(P), fill=255, width=max(1, int(w * Q)), joint="curve")
    def dot(s, x, y, r, k=0, lw=1.6): b = q([(x - r, y - r), (x + r, y + r)]); s.di.ellipse(b, fill=k); s.dl.ellipse(b, fill=0, outline=255, width=max(1, int(lw * Q)))
    def lotus(s, x, y, S, ang=0.0, c=(1, 2, 3)):
        def ring(n, sp, L, w, k, y0=0, tip=.35, lw=1.9):
            o = sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2))
            for i in o:
                a = ang + (i - (n - 1) / 2) * sp; P = place(petal(L, w, tip), x, y + y0, a, S); s.fill(P, k, lw, place(petal(L * .55, w * .55, tip), x, y + y0, a, S)); s.line(place([(0, -L * .15), (0, -L * .72)], x, y + y0, a, S), .9)
        for t in (-1, 1): P = place(np.r_[bez((0, 6), (30, 26), (62, 14), (74, -16)), bez((74, -16), (54, -4), (30, 2), (0, -6))[1:]], x, y, ang, S, t); s.fill(P, c[0], 1.9)
        ring(9, .36, 86, 17, c[0]); ring(7, .37, 66, 15, c[1], 0, .4); ring(5, .38, 47, 13, c[0], 0, .4); P = place(np.r_[bez((-24, 4), (-26, -30), (26, -30), (24, 4)), bez((24, 4), (10, 16), (-10, 16), (-24, 4))[1:]], x, y, ang, S); s.fill(P, c[2], 1.9)
        for i, a in ((-11, -8), (0, -12), (11, -8), (-6, 1), (6, 1)): X, Y = place([(i, a)], x, y, ang, S)[0]; s.dot(X, Y, 2.6 * S, 0, 1.2)
    def leafy(s, x, y, ang, S, k=4, flip=1):
        P = place(leaf(58, 17), x, y, ang, S, flip); s.fill(P, k, 1.8, place(leaf(40, 9), x, y, ang, S, flip)); s.line(place(bez((0, 0), (4, -18), (6, -36), (1, -50)), x, y, ang, S, flip), .9)
    def curl(s, x, y, r, ang, flip=1, w=3.0, turns=1.6): t = np.linspace(0, turns * 2 * math.pi, 30); s.line(place(np.c_[(r * (1 - t / t[-1] * .82)) * np.cos(t) - r, (r * (1 - t / t[-1] * .82)) * np.sin(t)], x, y, ang, 1, flip), w)
def vine(A, y0, amp, per, S=1.0, cols=((1, 2, 3),), lw=5.0, phase=0.0, lk=(4,)):
    x = np.linspace(-per, TW + per, 1600); f = lambda t: y0 + amp * np.sin((t - phase) * 2 * math.pi / per); A.line(np.c_[x, f(x)], lw); n = int(TW / (per / 2)) + 4
    for i in range(-2, n):
        X = phase + per / 4 + i * per / 2; up = 1 if i % 2 == 0 else -1; Y = y0 - up * amp * .16; sg = -up
        for t, a, r, z in ((-.30, 1.9, 1.0, 1), (.30, -1.9, 1.0, -1), (-.17, 2.5, .8, 1), (.17, -2.5, .8, -1), (-.40, .6, .85, -1), (.40, -.6, .85, 1)): xx = X + t * per / 2 * 1.06; A.leafy(xx, f(xx), (a if up < 0 else math.pi - a) , S * .95 * r, lk[(i + int(t * 10)) % len(lk)], z)
        for t, z in ((-.46, 1), (.46, -1)): xx = X + t * per / 2; A.curl(xx, f(xx), 15 * S, 0 if up > 0 else math.pi, z, 2.6)
        stem = bez((X, f(X)), (X + 26 * S * sg, f(X) - sg * -18), (X, Y + sg * 30 * S), (X, Y)); A.line(stem, lw * .7); A.lotus(X, Y - sg * 0, S * 1.06, 0 if sg < 0 or True and up < 0 else math.pi, cols[i % len(cols)])
def rings(A, y, ws=(3, 2), gap=8):
    for w in ws: A.line([(0, y), (TW, y)], w); y += gap
    return y
def meander(A, y, h, w=4.0):
    u = h / 5; p = u * 7
    for i in range(int(TW / p) + 2): x = i * p; A.line([(x, y + h), (x, y), (x + 5 * u, y), (x + 5 * u, y + 3.6 * u), (x + 2 * u, y + 3.6 * u), (x + 2 * u, y + 1.9 * u), (x + 3.4 * u, y + 1.9 * u)], w); A.line([(x, y + h), (x + p, y + h)], w)
def panels(A, y, h, w, k=(1, 2, 3)):
    for i in range(int(TW / w) + 2):
        x = i * w; P = np.r_[[(x - w / 2 + 4, y + h)], bez((x - w / 2 + 4, y + h * .45), (x - w / 2 + 4, y + h * .12), (x - w * .16, y + h * .10), (x, y)), bez((x, y), (x + w * .16, y + h * .10), (x + w / 2 - 4, y + h * .12), (x + w / 2 - 4, y + h * .45))[1:], [(x + w / 2 - 4, y + h)]]; A.fill(P, k[i % len(k)], 3.4); P2 = np.array([(x, y + h * .52)]) + (P - [x, y + h * .52]) * .78; A.line(np.r_[P2, P2[:1]], 1.8)
        A.lotus(x, y + h * .62, .92, 0, ((2, 1, 3), (5, 6, 3), (6, 1, 3))[i % 3])
        for t in (-1, 1): A.curl(x + t * w * .24, y + h * .88, 20, 0, t, 2.6)
def layers(A, base, hi, soft=8):
    """编号图转颜色：每块从 base 过渡到 hi"""
    i = np.asarray(A.id); sh = gaussian_filter(tonp(A.sh), soft)[..., None]; b = np.array(base, np.float32); h = np.array(hi, np.float32); c = b[i] * (1 - sh) + h[i] * sh; return np.stack([gaussian_filter(c[..., k], .9) for k in range(3)], -1), gaussian_filter(tonp(A.ln), .8), i
