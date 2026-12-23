"""渲染器：摄影机在真实地形里走，逐帧算出水墨画面。"""
import math
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, zoom

@njit(fastmath=True, inline="always")
def bi(a, x, y):
    i = int(x); j = int(y); u = x - i; v = y - j
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v

@njit(fastmath=True, inline="always")
def ss(a, b, x):
    t = (x - a) / (b - a); t = 0.0 if t < 0 else (1.0 if t > 1 else t); return t * t * (3 - 2 * t)

@njit(parallel=True, fastmath=True, cache=True)
def march(h, rel, st, sl, li, cv, wa, fogn, m, ox, oy, ex, ny, cz, head, f, W, H, yh, exag, near, far, fogL, mist0, mist1, t, wind, water_gl, ground, sk):
    ink = np.zeros((H, W), np.float32); dep = np.full((H, W), 60.0, np.float32); wat = np.zeros((H, W), np.float32); fogv = np.zeros((H, W), np.float32)
    HH, WW = h.shape; ch, sh = math.cos(head), math.sin(head); fs = fogn.shape[0]
    for c in prange(W):
        a = (c + .5 - W / 2) / f; de = sh + a * ch; dn = ch - a * sh; ymin = H; r = near; pz = 0.0; pr = r; py = 1e9; first = True
        while r < far:
            x = ox + (ex + de * r) / m; y = oy - (ny + dn * r) / m
            if x < 1 or y < 1 or x >= WW - 2 or y >= HH - 2: break
            z = bi(h, x, y) - r * r / 14650000.0; sy = yh - f * (z - cz) * exag / r
            if sy < ymin:
                y1 = max(0, int(math.ceil(sy))); 
                for row in range(ymin - 1, y1 - 1, -1):
                    q = 1.0 if first or py <= sy + 1e-6 or py - sy < 1e-6 else min(1.0, max(0.0, (py - row) / (py - sy))); rr = pr + (r - pr) * q
                    X = ox + (ex + de * rr) / m; Y = oy - (ny + dn * rr) / m
                    if X < 1 or Y < 1 or X >= WW - 2 or Y >= HH - 2: continue
                    e = rr / fogL; d = math.exp(-e); re = bi(rel, X, Y); s1 = bi(st, X, Y); l = bi(li, X, Y); g = bi(sl, X, Y); w = bi(wa, X, Y); gu = bi(cv, X, Y)
                    wx = (X * m + wind * t) / 5200.0 * fs; wy = (Y * m + .35 * wind * t) / 5200.0 * fs; n = bi(fogn, wx % (fs - 1.001), wy % (fs - 1.001)); wx = (X * m * 2.7 - wind * 1.6 * t) / 5200.0 * fs; wy = (Y * m * 2.7) / 5200.0 * fs; n = .65 * n + .35 * bi(fogn, wx % (fs - 1.001), wy % (fs - 1.001))
                    v = ss(mist0 + .34 * (n - .5), mist1 + .5 * (n - .5), re); lod = 1.0 / (1.0 + (rr / 15000.0) ** 2); k = min(1.0, max(0.0, s1 * .46 + .30)) * ss(.10, .58, g) * lod + .18 * (1 - lod)
                    ik = d ** .8 * v * (.56 * re ** 1.35 + .24 * l + .36 * sk * k * (.30 + .70 * re) + .26 * sk * gu * lod); gf = ground * math.exp(-rr / (fogL * 1.5)) * (.75 + .5 * n); ik = max(ik, gf + .25 * max(ik, 0.0)); ik *= 1 - w
                    ink[row, c] = ik; dep[row, c] = math.log(rr); fogv[row, c] = v
                    if w > .02: wat[row, c] = w * (.35 + .65 * math.exp(-rr / water_gl))
                ymin = min(ymin, y1)
                if ymin <= 0: break
            pr = r; py = sy; pz = z; first = False; r += max(2.4, r * .0019)
    return ink, dep, wat, fogv

@njit(parallel=True, fastmath=True, cache=True)
def edges(dep, ink, fogv, fogL, wid):
    H, W = dep.shape; o = np.zeros_like(ink)
    for y in prange(H):
        for x in range(W):
            d = dep[y, x]
            if d > 50: continue
            j = 0.0; R = 1 + (1 if math.exp(d) < 3500 * wid else 0)
            for yy in range(max(0, y - R), min(H, y + R + 1)):
                for xx in range(max(0, x - R), min(W, x + R + 1)):
                    q = min(dep[yy, xx], 12.5) - d
                    if q > j: j = q
            if j > .03:
                dd = math.exp(-math.exp(d) / fogL); e = min(1.0, (j - .03) * 7) * (.06 + .32 * dd) * (.12 + .88 * fogv[y, x])
                if e > o[y, x]: o[y, x] = e
    return o

rng = np.random.default_rng(11)
def _fog(n=512):
    a = np.zeros((n, n), np.float32)
    for s, w in ((64, 1), (28, .6), (12, .32), (5, .14)): b = gaussian_filter(rng.random((n, n)), s, mode="wrap"); a += w * (b - b.mean()) / b.std()
    a = (a - a.min()) / (a.max() - a.min()); return a.astype(np.float32)
FOG = _fog()
_N = gaussian_filter(np.random.default_rng(21).random((512, 512)), 1.6, mode="wrap"); _N = ((_N - _N.min()) / (_N.max() - _N.min())).astype(np.float32)
@njit(parallel=True, fastmath=True, cache=True)
def _texf(N, u, v):
    H, W = u.shape; o = np.empty((H, W), np.float32)
    for y in prange(H):
        for x in range(W): o[y, x] = bi(N, u[y, x] % 510.99, v[y, x] % 510.99)
    return o
def _tex(u, v): u, v = np.broadcast_arrays(u, v); return _texf(_N, np.ascontiguousarray(u, np.float64), np.ascontiguousarray(v, np.float64))
def paper(H, W, seed=4):
    r = np.random.default_rng(seed); a = zoom(r.random((H // 2 + 2, W // 5 + 2)), (2, 5), order=1)[:H, :W]; b = zoom(r.random((H // 90 + 3, W // 90 + 3)), 90, order=3)[:H, :W]; return (.55 * a + .45 * b).astype(np.float32)
_P = {}
def frame(sc, cam, pal, W=1920, H=804, S=2, t=0.0):
    """cam: east north z heading fov horizon exag near far fog mist0 mist1；pal: 纸、近墨、远墨、天、水 的颜色"""
    w, h = W * S, H * S; f = w / 2 / math.tan(math.radians(cam["fov"] / 2))
    ink, dep, wat, fv = march(sc["h"], sc["rel"], sc["st"], sc["sl"], sc["li"], sc["cv"], sc["wa"], FOG, float(sc["m"]), float(sc["ox"]), float(sc["oy"]), cam["e"], cam["n"], cam["z"], math.radians(cam["hd"]), f, w, h, cam["hz"] * h, cam.get("ex", 1.5), cam.get("near", 500), cam.get("far", 24000), cam.get("fog", 8000), cam.get("m0", .06), cam.get("m1", .5), t, cam.get("wind", 60.0), cam.get("wgl", 14000.0), cam.get("gr", .15), cam.get("sk", 1.0))
    ed = edges(dep, ink, fv, cam.get("fog", 8000), S / 2)
    b = lambda a: a.reshape(H, S, W, S).mean((1, 3)); ink, wat = b(ink), b(wat); ink = np.maximum(ink, gaussian_filter(b(ed), .55) * 1.18); sky = b((dep > 50).astype(np.float32)); D = b(np.exp(np.minimum(dep, 10.3)))
    ink = np.clip(.80 * ink + .28 * gaussian_filter(ink, 4), 0, 1) * pal.get("k", 1.0)
    if (H, W) not in _P: _P[H, W] = paper(H, W)
    P = _P[H, W]; yy = np.linspace(0, 1, H)[:, None, None]; c = lambda k: np.array(pal[k], np.float32)
    g = np.clip((yy * 1.0) / max(cam["hz"], .05), 0, 1); base = c("sky") * (1 - g) + c("paper") * g; low = np.clip((yy - cam["hz"]) / (1 - cam["hz"]), 0, 1); base = base * (1 - low) + c("low") * low
    base = base * (.978 + .034 * P)[..., None]; q = np.exp(-D / cam.get("fog", 8000))[..., None]; tone = c("far") * (1 - q) + c("ink") * q
    im = base * (1 - ink[..., None]) + tone * ink[..., None]
    # 江面：天光的倒影加上顺水走的银色细纹
    X = np.arange(W)[None] / W; Y = np.arange(H)[:, None] / H; dy = np.maximum(Y - cam["hz"], .004); u0 = (X - .5) / dy * 1.6 + 40; v0 = 1.0 / dy * 2.2 - t * .22
    fl = _tex(u0 * 9, v0 * 30) * .6 + _tex(u0 * 21 + 90, v0 * 64 - t * 6) * .4; gl = np.exp(-((X - cam.get("sun", .56)) / .30) ** 2); wc = c("water") * (1 - .20 * (1 - gl[..., None])) + (fl[..., None] - .5) * 30 * np.clip(dy * 7, .15, 1)[..., None]
    wg = np.clip(wat * 1.02 + .22 * gaussian_filter(wat, 4), 0, 1)[..., None] * pal.get("wk", .96); im = im * (1 - wg) + wc * wg
    x = np.linspace(-1, 1, W)[None, :, None]; v = 1 - pal.get("vig", .10) * np.clip((x * x * .8 + (2 * yy - 1) ** 2 * .5) - .25, 0, 1); return np.clip(im * v, 0, 255)
