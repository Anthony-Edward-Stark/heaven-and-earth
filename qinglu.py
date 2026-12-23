"""青绿山水：真实地形，石青、石绿、赭石设色，泥金勾山脊。"""
import math
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from rend import bi, ss, FOG, _tex, paper, edges
@njit(parallel=True, fastmath=True, cache=True)
def march(h, rel, st, sl, li, cv, wa, fogn, m, ox, oy, ex, ny, cz, head, f, W, H, yh, exag, near, far, t, wind, pano):
    o = np.zeros((H, W, 7), np.float32); dep = np.full((H, W), 60.0, np.float32); HH, WW = h.shape; ch, sh = math.cos(head), math.sin(head); fs = fogn.shape[0]
    for c in prange(W):
        a = (c + .5 - W / 2) / f; de = math.sin(head + a) if pano else sh + a * ch; dn = math.cos(head + a) if pano else ch - a * sh; ymin = H; r = near; pr = r; py = 1e9; first = True
        while r < far:
            x = ox + (ex + de * r) / m; y = oy - (ny + dn * r) / m
            if x < 1 or y < 1 or x >= WW - 2 or y >= HH - 2: break
            z = bi(h, x, y) - r * r / 14650000.0; sy = yh - f * (z - cz) * exag / r
            if sy < ymin:
                y1 = max(0, int(math.ceil(sy)))
                for row in range(ymin - 1, y1 - 1, -1):
                    q = 1.0 if first or py - sy < 1e-6 else min(1.0, max(0.0, (py - row) / (py - sy))); rr = pr + (r - pr) * q; X = ox + (ex + de * rr) / m; Y = oy - (ny + dn * rr) / m
                    if X < 1 or Y < 1 or X >= WW - 2 or Y >= HH - 2: continue
                    wx = (X * m + wind * t) / 5200.0 * fs; wy = (Y * m + .35 * wind * t) / 5200.0 * fs; n = bi(fogn, wx % (fs - 1.001), wy % (fs - 1.001))
                    o[row, c, 0] = bi(rel, X, Y); o[row, c, 1] = bi(li, X, Y); o[row, c, 2] = bi(st, X, Y); o[row, c, 3] = bi(sl, X, Y); o[row, c, 4] = bi(cv, X, Y); o[row, c, 5] = n; dep[row, c] = math.log(rr)
                    w = bi(wa, X, Y)
                    o[row, c, 6] = w
                ymin = min(ymin, y1)
                if ymin <= 0: break
            pr = r; py = sy; first = False; r += max(2.4, r * .0019)
    return o, dep
lin = lambda c: (np.array(c, np.float32) / 255) ** 2.2
def paint(sc, cam, w, h, S=2, t=0.0, pano=False):
    """地形 → 设色。返回线性颜色（h×w）"""
    f = (w / math.radians(cam["fov"])) if pano else w / 2 / math.tan(math.radians(cam["fov"] / 2)); fogL = cam.get("fog", 7200)
    o, dep = march(sc["h"], sc["rel"], sc["st"], sc["sl"], sc["li"], sc["cv"], sc["wa"], FOG, float(sc["m"]), float(sc["ox"]), float(sc["oy"]), float(cam["e"]), float(cam["n"]), float(cam["z"]), math.radians(cam["hd"]), f, w, h, float(cam["hz"] * h), float(cam.get("ex", 1.5)), float(cam.get("near", 300)), float(cam.get("far", 24000)), float(t), float(cam.get("wind", 60.0)), pano)
    re, l, s1, g, gu, n, wat = [o[..., k] for k in range(7)]; wat = np.clip((wat - .12) / .55, 0, 1); land = (dep < 50).astype(np.float32); D = np.exp(np.minimum(dep, 10.4)); q = np.exp(-D / (fogL * 1.45))[..., None]; yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    st = np.clip(s1 * .46 + .30, 0, 1) * np.clip((g - .10) / .48, 0, 1); z = np.clip(re * 1.10 + (n - .5) * .16 + (s1 * .03) + .16 * np.clip(1 - g / .12, 0, 1) * np.clip((n - .38) * 4, 0, 1), 0, 1)
    P = [(0, (188, 128, 62)), (.10, (186, 146, 74)), (.20, (128, 162, 92)), (.36, (34, 146, 108)), (.54, (6, 120, 126)), (.72, (6, 78, 150)), (1, (10, 40, 126))]; c = np.empty((h, w, 3), np.float32); L = np.array([lin(p[1]) for p in P])
    for k in range(3): c[..., k] = np.interp(z, [p[0] for p in P], L[:, k])
    c *= (.62 + .85 * np.clip(1 - l, 0, 1) - .36 * st - .40 * np.clip(gu, 0, 1) + .20 * np.clip(-gu, 0, 1))[..., None]
    gx = np.zeros_like(dep); gx[1:] = np.clip(np.minimum(dep[:-1], 12.6) - dep[1:], 0, 1); gold = np.clip(gaussian_filter(np.clip((gx - .035) * 7, 0, 1), .8 * S / 2) * 1.8, 0, 1) * q[..., 0] ** .45 * np.clip(re * 1.6, .15, 1)
    hi = lin((250, 230, 184)); top = lin(cam.get("top", (178, 150, 104))); hz = cam["hz"]; b = np.clip(yy / max(hz, .05), 0, 1)[..., None]; bg = np.broadcast_to(top * (1 - b) + hi * b, (h, w, 3)); c = c * q + lin((196, 206, 178)) * (1 - q)
    fog = np.clip((.36 + .60 * (n - .5) - re) / .34, 0, 1) * np.clip((D - 700) / 3200, 0, 1); c = c * (1 - fog[..., None] * .80) + lin((248, 236, 206)) * fog[..., None] * .80
    X = np.arange(w, dtype=np.float32)[None] / w; dy = np.maximum(yy - hz, .004); u0 = (X - .5) / dy * 1.6 + 40; v0 = 1 / dy * 2.2 - t * .22; fl = _tex(u0 * 9, v0 * 30) * .6 + _tex(u0 * 21 + 90, v0 * 64 - t * 6) * .4; wc = lin((112, 176, 164)) * q + lin((232, 222, 184)) * (1 - q); wc = wc * (.80 + .55 * fl)[..., None] + np.clip((fl - .60) * 3.2, 0, 1)[..., None] * lin((255, 226, 160)) * .55
    im = c * (1 - wat[..., None]) + wc * wat[..., None]; im = im * land[..., None] + bg * (1 - land[..., None]); return (im * (1 - gold[..., None] * .82) + lin((246, 206, 116)) * gold[..., None] * .82).astype(np.float32)
def scroll(sc, cam):
    """手卷：外缘一道锦边，里面是画心"""
    from pen import HH, WW, Q, TW, TH, YY, XX, pack, fbm, place, petal, layers, rings, Art, q, v3, lerp
    import crafts
    A = Art(); y0 = 74; h = HH - y0 * Q; im = paint(sc, cam, WW, h, 2, 0.0, True); pp = paper(h, WW); im *= (.93 + .12 * pp)[..., None]; m_ = im.mean(-1, keepdims=True); im = np.maximum(m_ + (im - m_) * 1.16, 0)
    A.di.rectangle(q([(0, 0), (TW, y0)]), fill=1); rings(A, 7, (4, 2), 9); rings(A, y0 - 13, (2, 4), 9)
    for i in range(int(TW / 74) + 2):
        x = i * 74; A.fill(place(crafts.RUYI * [.36, .33], x, 39, 0, 1), 2, 1.8); A.fill(place(crafts.RUYI * [.22, .20], x, 38, 0, 1), 3, 1.0); [A.fill(place(petal(11, 5, .3), x + 37, 38, a * math.pi / 2 + .78, 1), 4, .9) for a in range(4)]; A.dot(x + 37, 38, 2.6, 3, .8)
    base = [(0, 0, 0), (.010, .075, .085), (.030, .26, .25), (.52, .62, .42), (.80, .40, .10)]; hi = [(0, 0, 0), (.014, .10, .11), (.06, .36, .33), (.68, .76, .54), (.92, .56, .18)]; c, ln, i = layers(A, base, hi, 5); n = fbm(HH, WW, 5, 3, 2); th = .5 + .5 * np.sin((YY + .35 * XX) * 2 * np.pi / 3.0); c = c * (.78 + .24 * n + .16 * th)[..., None]; c = lerp(c, v3(.98, .64, .20) * (.66 + .5 * th)[..., None], np.clip(ln * 1.3, 0, 1)); out = np.empty((HH, WW, 3), np.float32); k = y0 * Q; out[:k] = c[:k]; out[k:] = im; sh = np.exp(-np.maximum(YY - y0, 0) / 9) * (YY >= y0); out *= (1 - .45 * sh)[..., None]
    hgt = np.where(YY < y0, 6 + ln * 3 + th * .8, 0) + n * .4; return pack(out, gaussian_filter(hgt.astype(np.float32), .8), np.where(YY < y0, .35 + ln * .6, 0).astype(np.float32))
if __name__ == "__main__":
    import sys; from scene import place; from PIL import Image; import arc
    s = place("li")
    for i, (e, n, up, hd, fov, hz) in enumerate(((-1620, 690, 440, 101, 150, .16), (-691, 650, 320, 99, 170, .20), (-1100, 900, 560, 120, 150, .13))):
        g = float(s["h"][int(float(s["oy"]) - n / float(s["m"])), int(float(s["ox"]) + e / float(s["m"]))]); T = scroll(s, dict(e=e, n=n, z=g + up, hd=hd, fov=fov, hz=hz, ex=1.75, near=300, far=15500, fog=7200, top=(214, 178, 112))); im = arc.compose(T, bg=arc.sky(1920, 804, (.020, .012, .006), (.115, .070, .030), (.05, .03, .015), .42), L=(-.45, -.70, .55), Lc=(1, .95, .85), Rc=(1, .8, .5), amb=.52, dif=.62, soft=.3, spec=.5, shin=20, rim=.10, rimp=3.5, env=.05); Image.fromarray(arc.tone(im).astype(np.uint8)).save(f"/tmp/hk1241/scroll{i}.png")
