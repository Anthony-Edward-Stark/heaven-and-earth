"""把一片真实地形整理成渲染要用的几张图：高程、相对高度、皴法笔触、水面。"""
import json, math
from pathlib import Path
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, grey_opening, label, maximum_filter, minimum_filter, zoom
from dem import DEM, px

HERE = Path(__file__).resolve().parent

@njit(parallel=True, fastmath=True, cache=True)
def lic(noise, gx, gy, L, step):
    H, W = noise.shape; out = np.empty((H, W), np.float32)
    for i in prange(H):
        for j in range(W):
            s = noise[i, j]; n = 1.0
            for sg in (-1.0, 1.0):
                x, y = float(j), float(i)
                for k in range(L):
                    a = min(max(int(y), 0), H - 1); b = min(max(int(x), 0), W - 1); u, v = gx[a, b], gy[a, b]; m = math.sqrt(u * u + v * v) + 1e-6
                    x += sg * step * u / m; y += sg * step * v / m
                    a = int(y); b = int(x)
                    if a < 0 or b < 0 or a >= H or b >= W: break
                    w = 1.0 - k / L; s += noise[a, b] * w; n += w
            out[i, j] = s / n
    return out

def osm_masks(name, dem, up, shape, only=None, width=70):
    f = HERE / "cache" / f"osm_{name}.json"; m = np.zeros(shape, np.float32); s = np.zeros(shape, np.float32)
    if not f.exists(): return m, s
    d = json.load(open(f))["elements"]; im = Image.new("L", shape[::-1], 0); dr = ImageDraw.Draw(im); si = Image.new("F", shape[::-1], 0.0); ds = ImageDraw.Draw(si)
    P = lambda g: [((px(p["lat"], p["lon"], dem.z)[0] - dem.x00) * up, (px(p["lat"], p["lon"], dem.z)[1] - dem.y00) * up) for p in g if p]
    for e in d:
        t = e.get("tags", {})
        if t.get("natural") == "water" and t.get("water") in ("river", None, "reservoir", "lake"):
            if e["type"] == "way": q = P(e["geometry"]); len(q) > 2 and dr.polygon(q, fill=255)
            else:
                rings = {}
                for r in ("outer", "inner"):
                    seg = [P(x["geometry"]) for x in e.get("members", []) if x.get("role") == r and x.get("geometry")]; done = []
                    while seg:
                        c = seg.pop(0); go = True
                        while go and math.dist(c[0], c[-1]) > 1e-3:
                            go = False
                            for k, o in enumerate(seg):
                                if math.dist(c[-1], o[0]) < 1e-3: c += o[1:]; seg.pop(k); go = True; break
                                if math.dist(c[-1], o[-1]) < 1e-3: c += o[::-1][1:]; seg.pop(k); go = True; break
                        done.append(c)
                    rings[r] = done
                for c in rings["outer"]: len(c) > 2 and dr.polygon(c, fill=255)
                for c in rings["inner"]: len(c) > 2 and dr.polygon(c, fill=0)
    for e in d:
        t = e.get("tags", {})
        if t.get("waterway") == "river" and e["type"] == "way" and (only is None or t.get("name") in only):
            q = P(e["geometry"]); w = max(1, round(width / dem.mpp * up)); dr.line(q, fill=255, width=w, joint="curve")
    return np.asarray(im, np.float32) / 255, s

def build(name, lat, lon, radius, up=3, rivers=None, width=70, seed=1, relkm=3.2, force=False, sea=False, spike=70, z=12, level=None, main=False):
    f = HERE / "cache" / f"scene_{name}.npz"
    if f.exists() and not force: return {k: v for k, v in np.load(f).items()}
    d = DEM(lat, lon, radius, z); cx, cy = px(lat, lon, d.z); r = int(radius * 1000 / d.mpp); a, b = int(d.ox), int(d.oy)
    x0, y0 = max(0, a - r), max(0, b - r); h = d.h[y0:b + r, x0:a + r]; op = gaussian_filter(grey_opening(h, 7 if z == 12 else 13), 1.5); bad = maximum_filter(((h - op) > spike).astype(np.uint8), 3) > 0; h = np.where(bad, op, h); d.x00 = cx - d.ox + x0; d.y00 = cy - d.oy + y0
    h = zoom(gaussian_filter(h, .55), up, order=3).astype(np.float32); m = d.mpp / up; k = int(relkm * 1000 / m / 8) | 1
    h = np.maximum(h, 0.0); s = h[::8, ::8]; lo = zoom(gaussian_filter(minimum_filter(s, k), k / 3), 8, order=1)[:h.shape[0], :h.shape[1]]; hi = zoom(gaussian_filter(maximum_filter(s, k), k / 3), 8, order=1)[:h.shape[0], :h.shape[1]]
    if level: h = np.maximum(h, level)
    pad = lambda q: np.pad(q, ((0, h.shape[0] - q.shape[0]), (0, h.shape[1] - q.shape[1])), mode="edge"); lo, hi = pad(lo), pad(hi)
    w, _ = osm_masks(name, d, up, h.shape, rivers, width)
    if level: w = (h <= level + .5).astype(np.float32)
    elif sea: w = np.maximum(w, (h < .6).astype(np.float32))
    else:   # 河道和地形有几十米的错位：水面取附近最低处，压平；离水面太高的地方不算水
        q = 4; k2 = int(420 / m / q) | 1; lv = zoom(gaussian_filter(minimum_filter(gaussian_filter(h, 2)[::q, ::q], k2), k2 / 2.5), q, order=1); lv = pad(lv[:h.shape[0], :h.shape[1]]); w = gaussian_filter(w, 1.0) * np.clip((55 - (h - lv)) / 25, 0, 1); wb = np.clip(gaussian_filter(np.clip(w * 2.2, 0, 1), 2.2) * 1.5, 0, 1); h = (h * (1 - wb) + np.minimum(h, lv + 1.5) * wb).astype(np.float32)
    if main:   # 只留主河道，去掉鱼塘和小支流
        o = grey_opening(w[::2, ::2], 7); L, _ = label(o > .35); c = np.bincount(L.ravel()); c[0] = 0; q = pad(np.kron((L == c.argmax()).astype(np.float32), np.ones((2, 2), np.float32))[:h.shape[0], :h.shape[1]]); w = w * np.clip(gaussian_filter(q, 5) * 3.2, 0, 1)
    w = gaussian_filter(w, .8).astype(np.float32)
    rel = np.clip((h - lo) / np.maximum(hi - lo, 60), 0, 1).astype(np.float32); gy, gx = np.gradient(gaussian_filter(h, 1.2), m); sl = np.hypot(gx, gy).astype(np.float32)
    rng = np.random.default_rng(seed); n1 = gaussian_filter(rng.random(h.shape, dtype=np.float32), .6); n2 = gaussian_filter(rng.random(h.shape, dtype=np.float32), 1.5); n1 = (n1 - n1.mean()) / n1.std(); n2 = (n2 - n2.mean()) / n2.std()
    st = lic(n1 * .75 + n2 * .55, gx.astype(np.float32), gy.astype(np.float32), 9, 1.0); st = (st - st.mean()) / st.std(); del n1, n2
    # 沟壑：比周围低的地方墨色重一层，脊线留亮。两种尺度叠加
    g1 = gaussian_filter(h, 28 / m); g2 = gaussian_filter(h, 85 / m); cv = np.clip((g2 - g1) / 7.0, -1, 1)
    fy, fx = np.gradient(gaussian_filter(h, .7), m); lt = np.clip(.5 + .95 * (fx * .8 + fy * .35), 0, 1)
    o = dict(h=h, rel=rel, st=st.astype(np.float32), sl=sl, li=lt.astype(np.float32), cv=cv.astype(np.float32), wa=w, ox=np.float64((a - x0) * up), oy=np.float64((b - y0) * up), m=np.float64(m), lo=lo.astype(np.float32))
    np.savez(f, **o); return o
# 片头的远山（云南曲靖）和长卷里的漓江，参数：纬度、经度、半径（公里）
PLACES = dict(src=((25.9052, 103.9170, 17), dict(rivers=("南盘江", "北盘江"), width=60, spike=60, z=13, up=2)), li=((24.92, 110.51, 16), dict(rivers=("漓江",), width=130, spike=170, z=13, up=2)))
def place(name): a, k = PLACES[name]; return build(name, *a, **k)
