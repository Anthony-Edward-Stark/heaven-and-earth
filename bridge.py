"""敞肩石拱桥（照赵州桥的形制）：桥面就是那道弧。桥身正面是一张石刻高度图；拱腹、水面、倒影逐条光线算，镜头缓缓横移。"""
import math
import numpy as np
from numba import njit, prange
from PIL import Image
from scipy.ndimage import gaussian_filter
from arc import *
import live
from temple import rail_top
v3 = lambda *c: np.array(c, np.float32); lerp = lambda a, b, t: a * (1 - t[..., None]) + b * t[..., None]
YD = Y0 * 804; CM, RM, RING = 1581.0, 1180.0, 62.0; YW, YC, DD, BW = 742.0, 636.0, 2600.0, 410.0; SM = np.array([(-705, 514, 72), (-541, 437, 46), (541, 437, 46), (705, 514, 72)], np.float64)
@njit(parallel=True, fastmath=True, cache=True)
def relief(col, h, ao, L, Lc, Ac, amb, dif, S):
    """平面上的浮雕打光：法线、沿光方向的落影、遮蔽"""
    H, W = h.shape; o = np.empty_like(col); g = math.sqrt(L[0] ** 2 + L[1] ** 2); dx, dy, z = L[0] / g, L[1] / g, L[2] / g; ST = (1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0)
    for y in prange(H):
        for x in range(W):
            x0, x1, y0, y1 = max(x - 1, 0), min(x + 1, W - 1), max(y - 1, 0), min(y + 1, H - 1); nx = -(h[y, x1] - h[y, x0]) * S / 2; ny = -(h[y1, x] - h[y0, x]) * S / 2; m = 1 / math.sqrt(nx * nx + ny * ny + 1); d = max(0.0, (nx * L[0] + ny * L[1] + L[2]) * m); sh = 1.0
            for s in ST:
                X, Y = int(x + dx * s * S), int(y + dy * s * S)
                if 0 <= X < W and 0 <= Y < H: q = h[Y, X] - h[y, x] - s * z; sh = min(sh, 1 - min(1.0, max(0.0, q / (.5 + .10 * s))))
            up = .5 - .5 * ny * m
            for k in range(3): o[y, x, k] = col[y, x, k] * (amb * ao[y, x] * (.55 + .75 * up) * Ac[k] + dif * d * (.08 + .92 * sh) * Lc[k])
    return o
def front(S=2):
    """桥身正面，两倍尺寸画一次"""
    W, H = 1920 * S, 804 * S; X = (np.arange(W, dtype=np.float32) + .5)[None] / S - 960; Y = (np.arange(H, dtype=np.float32) + .5)[:, None] / S; rho = R0 - np.hypot(X, Y - YD - R0); dm = np.hypot(X, Y - CM); th = np.arctan2(X, CM - Y); r = rnd(4); n1 = fbm(H, W, 330 * S / 2, 3, 6); n2 = fbm(H, W, 34 * S, 5, 5); n3 = fbm(H, W, 5 * S, 7, 2); hs = r.random(65536).astype(np.float32)
    hole = (dm < RM)
    for x, y, a in SM: hole |= (np.hypot(X - x, Y - y) < a) & (dm > RM + RING)
    def blocks(u, v, bw, bh, k, g=1.5):                                                # 一块块石头：缝、倒角、每块高低和深浅不同
        j = np.floor(v / bh); uu = u + (j % 2) * bw * .5 + hs[(j.astype(int) * 7 + k) & 65535] * bw * .3; i = np.floor(uu / bw); fu, fv = uu - i * bw, v - j * bh; e = np.minimum(np.minimum(fu, bw - fu), np.minimum(fv, bh - fv)) + (n3 - .5) * 1.8; idx = (i.astype(np.int64) * 7919 + j.astype(np.int64) * 104729 + k * 31) & 65535; bev = np.clip(e / g, 0, 1); return bev, hs[idx], hs[(idx * 3 + 11) & 65535], np.clip(e / 4.5, 0, 1)
    b0, a0, c0, e0 = blocks(X * 1.0, Y * 1.0 + X * 0, 84, 33, 1); h = e0 * 3.0 + a0 * 2.4; tone_ = c0.copy(); joint = b0.copy()
    m = (dm >= RM) & (dm < RM + RING); b1, a1, c1, e1 = blocks(th * RM, np.full_like(X * Y, .5) * 0 + 20 + 0 * dm, 62, 1e4, 2); rr = dm - RM; ed = np.minimum(rr, RING - rr); h = np.where(m, 8 + e1 * 3.0 + a1 * 1.6 + np.clip(ed / 3, 0, 1) * 2 - 1.6 * np.exp(-((ed - 9) / 1.6) ** 2), h); tone_ = np.where(m, c1, tone_); joint = np.where(m, np.minimum(b1, np.clip(ed / 1.6, 0, 1)), joint)
    m2 = (dm >= RM + RING) & (dm < RM + RING + 13); h = np.where(m2, 11.5, h); tone_ = np.where(m2, .55, tone_); joint = np.where(m2, 1, joint)
    for q, (x, y, a) in enumerate(SM):
        d = np.hypot(X - x, Y - y); t2 = np.arctan2(X - x, y - Y); w = a * .27; mm = (d >= a) & (d < a + w) & (dm > RM + RING + 13); b_, a_, c_, e_ = blocks(t2 * a, 0 * d + 20, a * .30, 1e4, 5 + q); ed = np.minimum(d - a, a + w - d); h = np.where(mm, 6 + e_ * 2.4 + a_ + np.clip(ed / 2.5, 0, 1) * 1.6, h); tone_ = np.where(mm, c_, tone_); joint = np.where(mm, np.minimum(b_, np.clip(ed / 1.4, 0, 1)), joint)
    td = np.arctan2(X, YD + R0 - Y) * R0; c = rho < 30; b3, a3, c3, e3 = blocks(td, 0 * rho + 20, 92, 1e4, 9); prof = np.where(rho < 11, 21 + 2 * np.sin(np.clip(rho / 11, 0, 1) * np.pi), np.where(rho < 19, 15 - (rho - 11) * .5, 9.0)); h = np.where(c, prof + e3 * 1.2, h); tone_ = np.where(c, c3 * .7 + .2, tone_); joint = np.where(c, np.where(rho < 11, np.maximum(b3, .4), b3), joint)
    h = h + n2 * 4.2 + n1 * 3 + n3 * 1.5; pit = np.clip((n2 - .60) * 7, 0, 1) * np.clip((n3 - .4) * 3, 0, 1); h -= pit * 2.2; h = np.where(hole, 0, h).astype(np.float32)
    P = [(0, (.150, .130, .105)), (.35, (.290, .255, .205)), (.7, (.420, .378, .312)), (1, (.560, .512, .430))]; t = np.clip(.08 + .55 * tone_ + .60 * (n1 - .5) + .55 * (n2 - .5) + .2, 0, 1); col = np.stack([np.interp(t, [p[0] for p in P], [p[1][k] for p in P]).astype(np.float32) for k in range(3)], -1) * (.80 + .36 * n3)[..., None]
    col = lerp(col, v3(.032, .028, .022), (1 - joint) * .82); st = fbm(H, W, 190 * S / 2, 12, 5, .10); st = np.clip((st - .47) * 4.2, 0, 1) * np.exp(-np.maximum(rho - 24, 0) / 120) * (rho > 20); col = lerp(col, v3(.040, .036, .030), st * .62); wet = np.clip((Y - 668 + (n2 - .5) * 90) / 60, 0, 1); col = lerp(col, col * v3(.42, .50, .30) + v3(.006, .016, .003), wet * .85); moss = np.clip((n2 * .6 + n1 * .4 - .555) * 12, 0, 1) * np.clip(.30 + wet + np.exp(-((rho - 34) / 16) ** 2) * .8, 0, 1) * (n3 > .36); col = lerp(col, v3(.050, .078, .018) * (.6 + .9 * n3)[..., None], moss * .75)
    d = h[::2, ::2]; up = lambda a: np.asarray(Image.fromarray(a).resize((W, H), Image.BILINEAR)); g1, g2 = up(gaussian_filter(d, 2.2 * S / 2)), up(gaussian_filter(d, 9 * S / 2)); ao = np.clip(1 - .45 * np.clip((g1 - h) / 5, 0, 1) - .40 * np.clip((g2 - h) / 14, 0, 1), 0, 1).astype(np.float32); L = np.array((-.62, -.56, .55)); L /= np.linalg.norm(L)
    o = relief(col.astype(np.float32), h, ao, L, np.array((1.16, .97, .74)), np.array((.66, .80, 1.02)), .34, 1.28, float(S)); return o, hole
def far(W, H):
    """雾里的对岸：天光、几层树影、一座塔，都在焦外"""
    y = (np.arange(H, dtype=np.float32) / H * 804)[:, None]; x = (np.arange(W, dtype=np.float32) / W * 2600 - 1300)[None]; t = np.clip(y / 640, 0, 1)[..., None]; im = v3(.30, .42, .56) * (1 - t) + v3(.98, .88, .74) * t; im = im * np.ones((1, W, 1), np.float32); im += (np.exp(-(((x + 560) / 620) ** 2 + ((y - 470) / 260) ** 2)) * .55)[..., None] * v3(1.0, .72, .42); r = rnd(8)
    for k, (base, amp, col, sd) in enumerate(((622, 70, (.60, .60, .54), 1), (632, 96, (.40, .44, .38), 2), (640, 84, (.22, .27, .20), 3))):
        n = fbm(4, W, 150 - 30 * k, 40 + sd, 5)[0]; b = fbm(H, W, 26, 50 + sd, 4); gap = np.clip((fbm(4, W, 420, 60 + sd, 3)[0] - .36) * 4, 0, 1); top = base - amp * (.25 + 1.3 * n) * (.25 + .75 * gap); a = np.clip((y - top[None] + (b - .5) * 26) / 5, 0, 1) * (y < 641); im = lerp(im, v3(*col) * (.8 + .5 * b)[..., None], a.astype(np.float32) * (.55 + .2 * k))
        if k == 0:                                                                     # 塔
            px_ = 330; m = np.zeros((H, W), np.float32)
            for i in range(9): w = 24 - i * 1.7; y1 = 622 - i * 21; m = np.maximum(m, ((np.abs(x - px_) < w) & (y > y1 - 14) & (y < y1)).astype(np.float32)); m = np.maximum(m, ((np.abs(x - px_) < w + 6 - (y1 - 14 - y) * .0) & (y > y1 - 19) & (y < y1 - 14)).astype(np.float32))
            m = np.maximum(m, ((np.abs(x - px_) < 2.4) & (y > 400) & (y < 440)).astype(np.float32)); im = lerp(im, v3(.42, .43, .42), m * .62)
    im = np.stack([gaussian_filter(im[..., k], 3.4 * H / 804) for k in range(3)], -1); mist = np.exp(-((y - 636) / 34) ** 2); return lerp(im, v3(1.02, .95, .84), np.broadcast_to(mist * .55, im.shape[:2]).astype(np.float32)).astype(np.float32)
@njit(fastmath=True, inline="always")
def _s3(a, x, y, k): H, W = a.shape[0], a.shape[1]; x = min(max(x, 0.0), W - 1.001); y = min(max(y, 0.0), H - 1.001); i = int(x); j = int(y); u = x - i; v = y - j; return (a[j, i, k] * (1 - u) + a[j, i + 1, k] * u) * (1 - v) + (a[j + 1, i, k] * (1 - u) + a[j + 1, i + 1, k] * u) * v
@njit(fastmath=True, inline="always")
def _nz(N, x, y): h, w = N.shape; x = x % (w - 1.001); y = y % (h - 1.001); i = int(x); j = int(y); u = x - i; v = y - j; return (N[j, i] * (1 - u) + N[j, i + 1] * u) * (1 - v) + (N[j + 1, i] * (1 - u) + N[j + 1, i + 1] * u) * v
@njit(fastmath=True)
def _exit(px, py, dx, dy, cx, cy, r):
    """从圆内一点出发，走多深会碰到拱腹"""
    x, y = px - cx, py - cy; a = dx * dx + dy * dy; b = x * dx + y * dy; c = x * x + y * y - r * r
    if a < 1e-12 or c > 0: return 1e9
    return (-b + math.sqrt(max(0.0, b * b - a * c))) / a
@njit(fastmath=True)
def _soffit(N, X, Y, z, cx, cy, r, t, out):
    th = math.atan2(X - cx, cy - Y); u = th * r; rib = z / 41.0; fr = rib - math.floor(rib); st = (u + (math.floor(rib) % 2) * 31) / 62.0; fs = st - math.floor(st); e = min(min(fr, 1 - fr) * 41, min(fs, 1 - fs) * 62); j = min(1.0, e / 2.2); b = _nz(N, math.floor(rib) * 17.3, math.floor(st) * 11.7); n = _nz(N, u * .9, z * .9); low = min(1.0, max(0.0, (Y - 400) / 330)); op = math.exp(-min(z, BW - z) / 110.0)
    w1 = _nz(N, u * .55 + t * 26, z * .8 - t * 17); w2 = _nz(N, u * .60 - t * 22 + 40, z * .7 + t * 19); ca = max(0.0, 1 - abs(w1 - w2) * 9.0) ** 3 * (.25 + .75 * low); li = (.055 + .16 * op + .13 * low) * (.35 + .65 * j) + ca * .34 * (.3 + .7 * low); c = .62 + .5 * b + .5 * (n - .5); out[0] = .40 * c * li * 1.02; out[1] = .37 * c * li * 1.02; out[2] = .30 * c * li * .98
@njit(fastmath=True)
def _trace(F, hole, B, N, ox, oy, oz, dx, dy, cam, t, out):
    """z=0 是桥的正面。返回颜色"""
    z = oz; X, Y = ox, oy
    if z < 0: X = ox + dx * -z; Y = oy + dy * -z; z = 0.0
    if oz <= 0:
        if (X * X + (Y - YD - R0) ** 2) > R0 * R0: k = B.shape[1] / 2600.0; [_put(out, i, _s3(B, (dx * DD + 1300) * k, (dy * DD + YC) * B.shape[0] / 804.0, i)) for i in range(3)]; return
        fx = (X + 960) * F.shape[1] / 1920; fy = Y * F.shape[0] / 804; i = int(min(max(fx, 0), F.shape[1] - 1)); j = int(min(max(fy, 0), F.shape[0] - 1))
        if not hole[j, i]:
            for k in range(3): out[k] = _s3(F, fx - .5, fy - .5, k)
            return
    cx, cy, r = 0.0, CM, RM
    if X * X + (Y - CM) ** 2 > RM * RM:
        for q in range(4):
            if (X - SM[q, 0]) ** 2 + (Y - SM[q, 1]) ** 2 < (SM[q, 2] + 4) ** 2: cx, cy, r = SM[q, 0], SM[q, 1], SM[q, 2]
    s = _exit(X, Y, dx, dy, cx, cy, r)
    if z + s < BW: _soffit(N, X + dx * s, Y + dy * s, z + s, cx, cy, r, t, out); return
    k = B.shape[1] / 2600.0
    for i in range(3): out[i] = _s3(B, (dx * DD + 1300) * k, (dy * DD + YC) * B.shape[0] / 804.0, i)
@njit(fastmath=True, inline="always")
def _put(o, i, v): o[i] = v; return 0
@njit(parallel=True, fastmath=True, cache=True)
def render(F, hole, B, N, W, H, S, cam, t):
    o = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); k = 1920.0 / W; ns = S * S
    for y in prange(H):
        c = np.zeros(3)
        for x in range(W):
            for sy in range(S):
                for sx in range(S):
                    X = (x + (sx + .5) / S) * k - 960; Y = (y + (sy + .5) / S) * k; in_ = (X * X + (Y - YD - R0) ** 2) < R0 * R0; dx = (X - cam) / DD; dy = (Y - YC) / DD
                    if not in_: continue
                    cov[y, x] += 1; wz = 1e9 if dy <= 1e-6 else (YW - Y) / dy; hit = False
                    if Y >= YW: hit = True
                    else:
                        i = int(min(max((X + 960) * F.shape[1] / 1920, 0), F.shape[1] - 1)); j = int(min(max(Y * F.shape[0] / 804, 0), F.shape[0] - 1))
                        if hole[j, i] and X * X + (Y - CM) ** 2 < RM * RM:
                            s = _exit(X, Y, dx, dy, 0.0, CM, RM)
                            if wz < min(s, BW) or (wz < 1e8 and s >= BW): hit = True
                    if hit:                                                            # 水面：波纹打散的倒影，远处更平
                        Xw, Yw = X + dx * wz, YW; dist = DD + wz; f = min(1.0, 2600.0 / dist); a1 = _nz(N, Xw * .55 + t * 14, dist * .16 - t * 26) - .5; a2 = _nz(N, Xw * 1.6 - t * 20, dist * .44 + t * 18) - .5; a3 = _nz(N, Xw * .13 + 9, dist * .04 + t * 5) - .5; rx = (a1 * .018 + a2 * .010) * f; ry = (a1 * .030 + a2 * .020 + a3 * .012) * f; vy = -(dy) + ry * .55
                        if vy > -.0015: vy = -.0015
                        _trace(F, hole, B, N, Xw, Yw, wz, dx + rx, vy, cam, t, c); g = min(1.0, max(0.0, dy / .062)); fr = .30 + .70 * (1 - g) ** 2; sp = max(0.0, a1 + a2 - .38) * 2.0 * f; o[y, x, 0] += c[0] * fr + .020 * (1 - fr) + sp * .55; o[y, x, 1] += c[1] * fr + .042 * (1 - fr) + sp * .48; o[y, x, 2] += c[2] * fr + .034 * (1 - fr) + sp * .36
                    else: _trace(F, hole, B, N, X, Y, 0.0, dx, dy, cam, t, c); o[y, x, 0] += c[0]; o[y, x, 1] += c[1]; o[y, x, 2] += c[2]
            o[y, x] /= ns; cov[y, x] /= ns
    return o, cov
def willow(im, W, H, t):
    """近景垂柳，在焦外轻轻摆"""
    r = rnd(12); k = W / 1920; out = im
    for blur, n, xs, col, sc in ((3.0, 15, (-40, 300), (.085, .150, .030), 1.25), (3.0, 11, (1690, 1960), (.075, .135, .030), 1.2), (1.5, 9, (40, 400), (.17, .27, .055), .95), (1.5, 7, (1610, 1900), (.16, .25, .055), .9)):
        L = live.Layer(W, H, 2)
        for _ in range(n):
            x0 = r.uniform(*xs); ln = r.uniform(170, 400) * sc; p = r.uniform(0, 6.28); lean = r.uniform(-.10, .16); m = 26; Q_ = [(x0 + lean * ln * (i / m) ** 1.5 + 15 * math.sin(t * 1.1 + p + i * .09) * (i / m) ** 1.4 + 5 * math.sin(i * .5 + p), -24 + ln * i / m) for i in range(m + 1)]; L.line([(a * k, b * k) for a, b in Q_], 1.1 * k * sc, [c * .6 for c in col])
            for i in range(2, m + 1):
                for s in (-1, 1):
                    if r.random() < .84: a, b = Q_[i]; l = r.uniform(13, 24) * sc; an = 1.57 + s * r.uniform(.22, .75) + .10 * math.sin(t * 1.5 + p + i * .2); c_, s_ = math.cos(an), math.sin(an); w = 1.9 * sc; f = r.uniform(.72, 1.30); L.poly([((a) * k, b * k), ((a + c_ * l * .4 - s_ * w) * k, (b + s_ * l * .4 + c_ * w) * k), ((a + c_ * l) * k, (b + s_ * l) * k), ((a + c_ * l * .4 + s_ * w) * k, (b + s_ * l * .4 - c_ * w) * k)], [v * f for v in col])
        m_ = np.asarray(L.m.resize((W, H), Image.BOX), np.float32) / 255; c = np.asarray(L.g.resize((W, H), Image.BOX), np.float32) / 255; m_ = gaussian_filter(m_, blur * k)[..., None]; c = np.stack([gaussian_filter(c[..., i], blur * k) for i in range(3)], -1); out = out * (1 - m_) + c * 1.25
    return out.astype(np.float32)
class Scene:
    def __init__(s): s.F, s.hole = front(2); s.B = far(1300 * 2, 804); s.N = fbm(1024, 1024, 26, 3, 5); s.N = ((s.N - s.N.mean()) / s.N.std() * .16 + .5).clip(0, 1).astype(np.float32)
    def frame(s, t, u, rot, W, H):
        cam = -170 + 340 * u; k = W / 2600 * 0; X = ((np.arange(W) + .5) * 1920 / W - 960 - cam + 1300) * s.B.shape[1] / 2600; i = np.clip(X.astype(int), 0, s.B.shape[1] - 2); f = (X - i).astype(np.float32)[None, :, None]; b = s.B if H == s.B.shape[0] else np.stack([np.asarray(Image.fromarray(s.B[..., q]).resize((s.B.shape[1], H), Image.BILINEAR)) for q in range(3)], -1); bg = b[:, i] * (1 - f) + b[:, i + 1] * f
        bg = rail_top(bg, W, H, 0.0, P=108.0, h=44.0, tint=(.345, .305, .245), lit=.92); o, c = render(s.F, s.hole, s.B, s.N, W, H, 2, float(cam), float(t)); im = bg * (1 - c[..., None]) + o; y = ((np.arange(H) + .5) * 804 / H)[:, None]; n = fbm(H, W * 2, 260, 71, 4, 2.6); j = int(120 + 30 * t); m = np.exp(-((y - 668) / 54) ** 2) * np.clip((n[:, j:j + W] - .40) * 3, 0, 1) * .42; im = lerp(im, v3(.98, .90, .78), m.astype(np.float32)); return tone(willow(im, W, H, t), .60)
if __name__ == "__main__":
    import time; t0 = time.time(); s = Scene(); t1 = time.time(); im = s.frame(1.0, .5, 0.0, 1920, 804); t2 = time.time(); im = s.frame(1.0, .35, 0.0, 1920, 804); Image.fromarray(im.astype(np.uint8)).save("/tmp/hk1241/f_bridge.png"); print(round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1))
