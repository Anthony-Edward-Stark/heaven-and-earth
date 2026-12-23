"""最后一个镜头：弧线变成地球的边缘。先是全国的灯火，太阳从东边升起来，山河显出颜色，江河从源头亮到海。不画任何边界。"""
import json, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates
from arc import R0, Y0, fbm, tone
from dem import tile, px
HERE = Path(__file__).resolve().parent; Z = 6; LO0, LO1, LA0, LA1 = 62.0, 147.0, 8.0, 61.0
def night():
    """NASA 黑色大理石（VIIRS 2012）夜间灯光，取出灯火的亮度"""
    f = HERE / "cache" / "lights7.npz"
    if f.exists(): d = np.load(f); return d["a"], float(d["x0"]), float(d["y0"])
    d = np.load(HERE / "cache" / "night7.npz"); a = d["a"]; r = gaussian_filter(np.clip((a[..., 0].astype(np.float32) - 38) / 217, 0, 1), .7); r = (np.clip(r, 0, 1) * 255).astype(np.uint8); np.savez_compressed(f, a=r, x0=d["x0"], y0=d["y0"]); return r, float(d["x0"]), float(d["y0"])
def mosaic():
    f = HERE / "cache" / "asia6b.npz"
    if f.exists(): d = np.load(f); return d["a"], float(d["x0"]), float(d["y0"])
    (a0, b0), (a1, b1) = px(LA1, LO0, Z), px(LA0, LO1, Z); xs, ys = range(int(a0 // 256), int(a1 // 256) + 1), range(int(b0 // 256), int(b1 // 256) + 1)
    with ThreadPoolExecutor(12) as ex: t = list(ex.map(lambda p: tile(Z, *p), [(x, y) for y in ys for x in xs]))
    a = np.vstack([np.hstack(t[i:i + len(xs)]) for i in range(0, len(t), len(xs))]).astype(np.float32); np.savez(f, a=a, x0=xs[0] * 256, y0=ys[0] * 256); return a, xs[0] * 256, ys[0] * 256
if __name__ == "__main__": a, x, y = mosaic(); print(a.shape, a.min(), a.max(), x, y)
SETS = {   # 干流按从源到海的顺序接起来；支流各自独立
 "黄河": ["Huang"], "长江": ["Tuotuo", "Tongtian", "Jinsha", "Chang Jiang", "Yangtze"], "西江": ["Nanpan", "Hongshui", "Quan", "Xun", "Xi"], "黑龙江": ["Argun’", "Heilong Jiang"], "澜沧江": ["Za", "Lancang"], "怒江": ["Nu"], "雅鲁藏布江": ["Maquan", "Yarlung", "Dihang"],
 "塔里木河": ["Yarkant", "Tarim"], "松花江": ["Songhua"], "辽河": ["Xiliao", "Liao"], "汉江": ["Han"], "赣江": ["Gan"], "湘江": ["Xiang"], "嘉陵江": ["Jialing"], "雅砻江": ["Yalong"], "大渡河": ["Dadu"], "乌江": ["Wu"], "沅江": ["Yuan"], "额尔齐斯河": ["Ertix"], "伊犁河": ["Ile"], "乌苏里江": ["Ussuri"], "郁江": ["You", "Yong", "Yu"]}
def rivers():
    L = {}; T = json.load(open(HERE / "cache" / "rivers.geojson"))["features"]; D = lambda a, b: math.hypot((a[0] - b[0]) * .82, a[1] - b[1]); out = {}
    for f in T:
        g = f["geometry"]; n = f["properties"].get("name")
        if not g or not g["coordinates"]: continue
        for l in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
            if 74 < l[0][0] < 136 and 20 < l[0][1] < 54: L.setdefault(n, []).append([tuple(p[:2]) for p in l])
    for k, names in SETS.items():
        seg = [s for n in names for s in L.get(n, [])]
        if not seg: print("缺", k); continue
        if len(names) > 1 or len(seg) > 1:                                               # 首尾相接拼成最长的一条
            seg.sort(key=lambda s: -len(s)); c = list(seg.pop(0)); go = True
            while go and seg:
                go = False; q = min(((min(D(c[-1], s[0]), D(c[-1], s[-1]), D(c[0], s[0]), D(c[0], s[-1])), i) for i, s in enumerate(seg)))
                if q[0] < 1.0:
                    s = seg.pop(q[1]); o = [D(c[-1], s[0]), D(c[-1], s[-1]), D(c[0], s[-1]), D(c[0], s[0])]; j = o.index(min(o)); c = c + s if j == 0 else c + s[::-1] if j == 1 else s + c if j == 2 else s[::-1] + c; go = True
        else: c = seg[0]
        out[k] = np.array(c, np.float64)
    return out
@njit(fastmath=True, inline="always")
def _s(a, x, y): i = int(x); j = int(y); u = x - i; v = y - j; return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v
@njit(fastmath=True, inline="always")
def _ss(a, b, x): t = (x - a) / (b - a); t = 0.0 if t < 0 else (1.0 if t > 1 else t); return t * t * (3 - 2 * t)
@njit(parallel=True, fastmath=True, cache=True)
def globe(col, gx, gy, val, sea, lit, W, H, R, k, cx, cy, s0, c0, lon0, x0, y0, n, lx, ly, L):
    """屏幕像素 → 经纬度（正射投影）→ 颜色、坡向受光、海面反光、边缘的大气。em 是灯火。L 是太阳方向"""
    im = np.zeros((H, W, 3), np.float32); em = np.zeros((H, W), np.float32); dep = np.zeros((H, W), np.float32); hh, ww = val.shape; lh, lw = lit.shape; hx, hy, hz = L[0], L[1], L[2] + 1; q = 1 / math.sqrt(hx * hx + hy * hy + hz * hz + 1e-9); hx *= q; hy *= q; hz *= q
    for j in prange(H):
        for i in range(W):
            x = (i + .5 - cx) / R; y = (cy - j - .5) / R; r2 = x * x + y * y; dep[j, i] = R * (1 - math.sqrt(r2))
            if r2 >= .9999999: continue
            z = math.sqrt(1 - r2); sl = z * s0 + y * c0; cl = math.sqrt(1 - sl * sl); dl = math.atan2(x, z * c0 - y * s0); gX = ((lon0 + dl) * 180 / math.pi + 180) / 360 * n; gY = (.5 - math.log((1 + sl) / (1 - sl)) / (4 * math.pi)) * n; X = min(max(gX - x0, 0.0), ww - 2.001); Y = min(max(gY - y0, 0.0), hh - 2.001)
            se = _s(sea, X, Y); ga = _s(gx, X, Y) / 430 * (1 - se); gb = _s(gy, X, Y) / 430 * (1 - se); sd, cd = math.sin(dl), math.cos(dl)
            a = x - cd * ga + (-sl * sd) * gb; b = y - (sd * s0) * ga + (cl * c0 + sl * cd * s0) * gb; c = z + (sd * c0) * ga + (cl * s0 - sl * cd * c0) * gb; m = 1 / math.sqrt(a * a + b * b + c * c); w = max(0.0, (a * L[0] + b * L[1] + c * L[2]) * m); w0 = x * L[0] + y * L[1] + z * L[2]; day = _ss(-.10, .16, w0); sp = max(0.0, x * hx + y * hy + z * hz) ** 40 * se * .45 * day
            wm = _ss(.02, .42, w0); sr = 1.10 * (1 - wm) + 1.06 * wm; sg = .50 * (1 - wm) + 1.0 * wm; sb = .20 * (1 - wm) + .92 * wm; li = (.13 + 1.25 * w * (.55 + .45 * max(w0, 0.0)) - .16 * max(0.0, _s(val, X, Y)) * (1 - se)) * day + .16 * w * (1 - wm) * day; f = math.exp(-max(dep[j, i], 0) / (26 * k)) * .72; lim = _ss(-.22, .22, w0); g = .10 + 1.0 * lim
            for c_ in range(3): v = _s(col[..., c_], X, Y); s_ = (sr, sg, sb)[c_]; nb = (.012, .020, .046)[c_]; im[j, i, c_] = (v * li * s_ + (.25 + v) * nb * (1 - .55 * se) * (1 - day) + sp * (.50, .60, .62)[c_] * s_) * (1 - f) + ((.26, .56, .95)[c_] * (1 - .55 * (1 - wm)) + (.62, .26, .06)[c_] * (1 - wm) * lim) * f * g
            u = min(max(gX * 2 - lx, 0.0), lw - 2.001); v2 = min(max(gY * 2 - ly, 0.0), lh - 2.001); em[j, i] = _s(lit, u, v2) / 255.0 * (1 - _ss(-.16, .06, w0)) * min(1.0, .35 + z * 2.2)
    return im, em, dep
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); V = lambda *c: np.array(c, np.float32)
class Land:
    def __init__(s, W=1920, H=804, S=2, lon=104.5, top=57.5):
        s.W, s.H, s.S = W, H, S; s.lon, s.top = lon, top; a, s.x0, s.y0 = mosaic(); s.sea = gaussian_filter((a <= 0).astype(np.float32), .7); h = np.maximum(a, 0); s.h = h; s.riv = rivers(); s.lit, s.lx, s.ly = night()
        la = np.linspace(0, 1, h.shape[0], dtype=np.float32)[:, None]; n = 256 * 2 ** Z; Y = (np.arange(h.shape[0]) + s.y0); s.lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * Y / n)))).astype(np.float32); s.lonx = ((np.arange(h.shape[1]) + s.x0) / n * 360 - 180).astype(np.float32); k = 1 / np.cos(np.radians(s.lat))[:, None].astype(np.float32); f = gaussian_filter(h, .8); gy, gx = np.gradient(f); s.gx, s.gy = gx * k, gy * k; del gx, gy; b = gaussian_filter(h, 9); s.val = np.clip((b - f) / 420, -1, 1).astype(np.float32); s.col = s.paint(h)
    def paint(s, h):
        LA, LO = s.lat[:, None], s.lonx[None]; n = fbm(*h.shape, 260, 3, 5) - .5; n2 = fbm(*h.shape, 40, 9, 4) - .5; d = ((LO - 98.5) * (50.2 - 25.0) - (LA - 25.0) * (127.5 - 98.5)) / math.hypot(29.0, 25.2); wet = sm(-3.5, 5.0, d + n * 5 + n2 * 1.6); wet = np.maximum(wet, sm(-1.8, 1.8, 28.6 - .12 * (LO - 78) - LA + n * 3) * (1 - sm(2200, 3800, h))).astype(np.float32); e = h + n * 500 + n2 * 160      # 干湿以瑷珲—腾冲一线分开
        G = lambda *st: np.stack([np.interp(e, [q[0] for q in st], [q[1][k] for q in st]).astype(np.float32) for k in range(3)], -1)
        w = G((0, (.10, .42, .20)), (180, (.050, .34, .17)), (700, (.018, .245, .16)), (1500, (.010, .19, .22)), (2600, (.016, .13, .33)), (3800, (.06, .14, .40)), (4800, (.34, .42, .62)), (5600, (.90, .93, .98)))
        r = G((0, (.86, .48, .13)), (900, (.84, .42, .10)), (1400, (.74, .30, .070)), (2200, (.56, .185, .060)), (3200, (.36, .13, .13)), (4200, (.20, .14, .36)), (4900, (.34, .36, .60)), (5700, (.92, .94, .98))); r *= (1 - wet[..., None]); w *= wet[..., None]; r += w; c = r; del w
        loess = np.exp(-((LO - 109.5) / 5.5) ** 2 - ((LA - 36.6) / 2.6) ** 2) * .85; c = c * (1 - loess[..., None]) + V(.80, .36, .075) * loess[..., None]; tar = np.exp(-(((LO - 83) / 6.8) ** 2 + ((LA - 39.2) / 2.3) ** 2) ** 1.6) * (1 - sm(1300, 1900, h)); c = c * (1 - tar[..., None] * .9) + V(1.0, .60, .18) * tar[..., None] * .9
        c *= (1 + n2 * .35)[..., None]; q = s.sea[..., None]; sh = gaussian_filter(1 - s.sea, 16)[..., None]; S_ = V(.004, .060, .155) * (1 - np.clip(sh * 1.9, 0, 1)) + V(.030, .30, .36) * np.clip(sh * 1.9, 0, 1); return (c * (1 - q) + S_ * q).astype(np.float32)
    def xy(s, lon, lat, R, cx, cy, s0, c0): a, b = np.radians(lat), np.radians(lon - s.lon); x = np.cos(a) * np.sin(b); y = np.sin(a) * c0 - np.cos(a) * np.cos(b) * s0; z = np.sin(a) * s0 + np.cos(a) * np.cos(b) * c0; return cx + x * R, cy - y * R, z
    def frame(s, prog=0.0, day=0.0, turn=0.0, lights=1.0, stars=1.0):
        """prog 江河走到哪；day 0 夜里 → 1 天亮；turn 地球转过的角度；lights 灯火亮度"""
        W, H, S = s.W * s.S, s.H * s.S, s.S; k = W / 1920; R = R0 * k; cx, cy = W / 2, Y0 * H + R; a0 = math.radians(s.top - 90); s0, c0 = math.sin(a0), math.cos(a0); lon = s.lon; s.lon = lon + turn; n = 256 * 2 ** Z
        A, B = np.array((.55, -.30, -.78)), np.array((.42, .58, .70)); L = A * (1 - day) + B * day; L = L / np.linalg.norm(L); im, em, de = globe(s.col, s.gx, s.gy, s.val, s.sea, s.lit, W, H, R, k, cx, cy, s0, c0, math.radians(s.lon), float(s.x0), float(s.y0), float(n), float(s.lx), float(s.ly), L)
        if lights > 0:
            em = em * lights; e2 = em ** 1.25; im += e2[..., None] * V(1.0, .66, .30) * 1.9; d4 = em.reshape(H // 4, 4, W // 4, 4).mean((1, 3)); g1 = gaussian_filter(d4, 1.2 * k); g2 = gaussian_filter(d4, 5 * k); up = lambda a: np.asarray(Image.fromarray(a).resize((W, H), Image.BICUBIC)); im += (up(g1) * .85 + up(g2) * .55)[..., None] * V(1.0, .50, .15)
        if prog > 0:
            gl = Image.new("L", (W, H), 0); d = ImageDraw.Draw(gl); hd = Image.new("L", (W, H), 0); dh = ImageDraw.Draw(hd)
            for i, (nm, P) in enumerate(s.riv.items()):
                big = i < 7; p = prog if big else (prog - .30) / .70; m = int(len(P) * min(1, max(0, p)))
                if m < 2: continue
                x, y, zz = s.xy(P[:m, 0], P[:m, 1], R, cx, cy, s0, c0); t = np.arange(m) / len(P); r = ((.70 + 1.15 * t) if big else (.42 + .55 * t)) * k * (.55 + .8 * np.minimum(1, zz / .5)); wd = np.maximum(1, np.round(2 * r)).astype(int); wd[zz < .02] = 0; j = 0
                while j < m - 1:
                    e = j + 1
                    while e < m - 1 and wd[e] == wd[j]: e += 1
                    if wd[j]: d.line(list(zip(x[j:e + 1], y[j:e + 1])), fill=255 if big else 200, width=int(wd[j]), joint="curve")
                    j = e
                if p < 1.0: dh.ellipse([x[-1] - 4 * k, y[-1] - 4 * k, x[-1] + 4 * k, y[-1] + 4 * k], fill=255)
            m = np.asarray(gl, np.float32) / 255; b = lambda a, sg: gaussian_filter(a.reshape(H // 4, 4, W // 4, 4).mean((1, 3)), sg * k / 4).astype(np.float32); riv = (m, b(m, 2.4), b(m, 9), b(np.asarray(hd, np.float32) / 255, 5))
        else: z_ = np.zeros((H // 4, W // 4), np.float32); riv = (np.zeros((H, W), np.float32), z_, z_, z_)
        s.lon = lon; X = ((np.arange(W) + .5) / W - .5) * W / R; lw = X * L[0] + np.sqrt(1 - X * X) * L[1]; lim = np.clip((lw + .20) / .42, 0, 1); lim = (lim * lim * (3 - 2 * lim)).astype(np.float32); tw = np.exp(-((lw - .02) / .17) ** 2).astype(np.float32)
        if not hasattr(s, "st"):
            r = np.random.default_rng(4); st = np.zeros((H, W), np.float32)
            for _ in range(420): i, j = int(r.uniform(0, W)), int(r.uniform(0, H * .5)); st[j, i] = r.random() ** 5 * 26
            s.st = gaussian_filter(st, .75 * k)
        return finish(im, de, *riv, s.st * float(stars), lim, tw, float(k), S)
@njit(parallel=True, fastmath=True, cache=True)
def finish(im, de, m, g1, g2, hh, st, lim, tw, k, S):
    """江河、大气、星空合到一起，再缩回成片尺寸"""
    H, W = m.shape; h, w = H // S, W // S; out = np.zeros((h, w, 3), np.float32); q = g1.shape[0] / H; ns = S * S
    for y in prange(h):
        for x in range(w):
            a0 = 0.0; a1 = 0.0; a2 = 0.0
            for sy in range(S):
                for sx in range(S):
                    j = y * S + sy; i = x * S + sx; c = min(1.0, max(0.0, de[j, i] + .5)); r = 0.0; g = 0.0; b = 0.0
                    if c < 1:
                        o = max(-de[j, i], 0.0); d = .13 + .87 * lim[i]; t = tw[i]; h1 = math.exp(-o / (9 * k)); h2 = math.exp(-o / (46 * k)); h3 = math.exp(-o / (190 * k)); s = st[j, i] * max(0.0, 1 - h3 * d * 1.2); r = .0022 + h3 * d * .013 + h2 * d * .042 + h1 * d * .45 + h2 * t * .5225 + h1 * t * 1.2 + h3 * t * .10 + s * .85; g = .0045 + h3 * d * .052 + h2 * d * .162 + h1 * d * .70 + h2 * t * .198 + h1 * t * .72 + h3 * t * .0275 + s * .92; b = .013 + h3 * d * .162 + h2 * d * .442 + h1 * d * .90 + h2 * t * .044 + h1 * t * .312 + h3 * t * .015 + s
                    if c > 0:
                        X = min(max((i + .5) * q - .5, 0.0), g1.shape[1] - 1.001); Y = min(max((j + .5) * q - .5, 0.0), g1.shape[0] - 1.001); A = _s(g1, X, Y); B = _s(g2, X, Y); C = _s(hh, X, Y); v = m[j, i]; f = (1 - .42 * min(1.0, B * 3)) * (1 - v); gg = A * .50 + B * .80 + C * 1.8
                        r = r * (1 - c) + c * (im[j, i, 0] * f + 1.15 * v + gg); g = g * (1 - c) + c * (im[j, i, 1] * f + .80 * v + gg * .54); b = b * (1 - c) + c * (im[j, i, 2] * f + .36 * v + gg * .16)
                    a0 += r; a1 += g; a2 += b
            out[y, x, 0] = a0 / ns; out[y, x, 1] = a1 / ns; out[y, x, 2] = a2 / ns
    return out
if __name__ == "__main__":
    import time; L_ = Land()
    for i, (p, d) in enumerate(((0, 0), (.25, .45), (1.0, 1.0))): t = time.time(); im = L_.frame(p, d); Image.fromarray(tone(im).astype(np.uint8)).save(f"/tmp/hk1241/earth{i}.png"); print(i, round(time.time() - t, 1), "s", flush=True)
