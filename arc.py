"""同一道弧线：把一张纹样贴到大球面的边缘上，按光照逐像素渲染。每个镜头只换材质，弧线一个像素都不动。"""
import math
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d
Q = 2                  # 纹样图每个输出像素对应的采样数
R0, Y0 = 2300.0, .37   # 弧线半径（1920 宽时的像素）和顶点高度
TW, TH = 2700, 860     # 纹样覆盖的弧长和进深（输出像素）
@njit(fastmath=True, inline="always")
def _bi(a, x, y):
    H, W = a.shape[0], a.shape[1]; x = min(max(x, 0.0), W - 1.001); y = min(max(y, 0.0), H - 1.001); i = int(x); j = int(y); u = x - i; v = y - j
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v
@njit(parallel=True, fastmath=True, cache=True)
def shade(cr, cg, cb, hm, gl, em, ao, mn, W, H, S, rot, L, P, edge):
    """每像素取 S×S 个点。cr..cb 固有色（线性）；hm 高度（像素）；gl 光泽；em 自发光；ao 凹处遮蔽；mn 细微起伏。
    L：光方向、光色、边缘光色、天光色、反射色。P：各项强度。返回颜色（已乘覆盖率）、覆盖率、离边缘的距离"""
    bump, amb, dif, spec, shin, rim, rimp, env, soft, sweep, mic, shd, metal, f0 = P; STEP = (1.6, 3.2, 5.4, 8.5, 13.0, 19.0, 28.0, 41.0)
    out = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); dep = np.zeros((H, W), np.float32); k = W / 1920; R = R0 * k; cx = W / 2; cy = Y0 * H + R; q = Q / k; ns = S * S; aa = 1.0 / S; mh = mn.shape[0]
    m0 = math.sqrt(L[0] ** 2 + L[1] ** 2 + (L[2] + 1) ** 2); hx_, hy_, hz_ = L[0] / m0, L[1] / m0, (L[2] + 1) / m0
    for y in prange(H):
        for x in range(W):
            A0 = 0.0; A1 = 0.0; A2 = 0.0; C = 0.0; D = 0.0
            for sy_ in range(S):
                for sx_ in range(S):
                    dx = x + (sx_ + .5) * aa - cx; dy = y + (sy_ + .5) * aa - cy; r = math.sqrt(dx * dx + dy * dy); th = math.atan2(dx, -dy) + rot; RR = R
                    if edge.shape[0] > 1: RR = R + k * edge[int((th * R0 + TW / 2) * Q) % edge.shape[0]]
                    a = min(1.0, max(0.0, (RR - r) * S + .5))
                    if a <= 0: continue
                    rr = min(r, RR * .99999); nr = rr / RR; nz = math.sqrt(max(0.0, 1 - nr * nr)); de = (RR - rr) / k; vv = de * 1.18 + 85.0 * (1 - math.exp(-de / 55.0)); u = (th * R0 + TW / 2) * Q; v = vv * Q; ex, ey = dx / r, dy / r
                    mi = int(u * .8) % mh; mj = int(v * .8) % mh; hx = (_bi(hm, u + 1.2, v) - _bi(hm, u - 1.2, v)) / 2.4 * bump + mn[mj, mi, 0] * mic; hv = (_bi(hm, u, v + 1.2) - _bi(hm, u, v - 1.2)) / 2.4 * bump + mn[mj, mi, 1] * mic
                    tx, ty = -ey, ex; sx, sy, sz = -ex * nz, -ey * nz, nr; nx = ex * nr - hx * tx - hv * sx; ny = ey * nr - hx * ty - hv * sy; n3 = nz - hv * sz; m = 1 / math.sqrt(nx * nx + ny * ny + n3 * n3); nx *= m; ny *= m; n3 *= m
                    sh = 1.0
                    if shd > 0:                                                       # 沿光的方向在高度图上走几步，被挡住就落影
                        lt = L[0] * tx + L[1] * ty; ls = L[0] * sx + L[1] * sy + L[2] * sz; ln = max(.05, L[0] * ex * nr + L[1] * ey * nr + L[2] * nz); g_ = math.sqrt(lt * lt + ls * ls) + 1e-6; du = lt / g_ * Q; dv = ls / g_ * Q; z = ln / g_; h0 = _bi(hm, u, v) * bump
                        for d in STEP:
                            o = _bi(hm, u + du * d, v + dv * d) * bump - h0 - d * z
                            if o > 0: sh = min(sh, 1 - min(1.0, o / (.35 + .10 * d)))
                        sh = 1 - shd * (1 - sh)
                    oc = _bi(ao, u, v); d = nx * L[0] + ny * L[1] + n3 * L[2]; w = max(0.0, (d + soft) / (1 + soft)) * sh; nh = max(0.0, nx * hx_ + ny * hy_ + n3 * hz_); g = _bi(gl, u, v); fr = f0 + (1 - f0) * (1 - max(0.0, min(1.0, n3))) ** 5; sp = spec * g * nh ** shin * sh; ri = rim * (1 - max(0.0, n3)) ** rimp * oc
                    ry = 2 * n3 * ny; rx = 2 * n3 * nx; e = env * g * oc * (.35 + .65 * min(1.0, fr / max(f0, .04) * .5)) * (math.exp(-((ry + .62) / .11) ** 2) * math.exp(-((rx - sweep) / .44) ** 4) * (.82 + .18 * math.cos((rx - sweep) * 14)) + .30 * math.exp(-((ry + .28) / .05) ** 2) * math.exp(-((rx - sweep * .6 + .2) / .30) ** 2)); e2 = env * g * oc * fr * max(0.0, .55 - .9 * ry) * .9
                    up = .5 - .5 * ny; am = amb * oc * (.55 + .75 * up); E = _bi(em, u, v); c0 = _bi(cr, u, v); c1 = _bi(cg, u, v); c2 = _bi(cb, u, v); q0 = 1 - metal + metal * c0; q1 = 1 - metal + metal * c1; q2 = 1 - metal + metal * c2
                    A0 += a * (c0 * (am * L[9] + dif * w * L[3] + E) + sp * L[3] * q0 + ri * L[6] + (e + e2 * L[12]) * q0); A1 += a * (c1 * (am * L[10] + dif * w * L[4] + E) + sp * L[4] * q1 + ri * L[7] + (e + e2 * L[13]) * q1); A2 += a * (c2 * (am * L[11] + dif * w * L[5] + E) + sp * L[5] * q2 + ri * L[8] + (e + e2 * L[14]) * q2); C += a; D += de
            out[y, x, 0] = A0 / ns; out[y, x, 1] = A1 / ns; out[y, x, 2] = A2 / ns; cov[y, x] = C / ns; dep[y, x] = D / ns
    return out, cov, dep
def canvas(mode="L", bg=0): return Image.new(mode, (TW * Q, TH * Q), bg)
def tonp(im): return np.asarray(im, np.float32) / 255
def rnd(seed): return np.random.default_rng(seed)
def fbm(h, w, cell, seed, oct=4, sx=1.0):
    r = rnd(seed); o = np.zeros((h, w), np.float32); a = 1.0; t = 0
    for i in range(oct):
        c = max(1.6, cell / 2 ** i); g = r.random((int(h / c) + 3, int(w / (c * sx)) + 3)).astype(np.float32); o += a * np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC)); t += a; a *= .5
    return np.clip(o / t, 0, 1)
def soften(T):
    """靠近弧线的地方纹样被压得很密，先沿进深方向收一点，转动时才不闪"""
    n = 300 * Q; w = np.clip(1.15 * np.exp(-np.arange(n, dtype=np.float32) / Q / 120), 0, 1)[:, None]
    for k in ("r", "g", "b", "h", "gl"): a = T[k]; a[:n] = a[:n] * (1 - w) + gaussian_filter1d(a[:n], 1.5, axis=0) * w
    return T
def finish_tex(T, k1=7.0, k2=22.0):
    """备好的纹样再算两样：弧线附近的收细、凹处遮蔽"""
    soften(T); h = T["h"]; d = h[::2, ::2]; up = lambda a: np.asarray(Image.fromarray(a).resize((h.shape[1], h.shape[0]), Image.BILINEAR)); g1, g2 = up(gaussian_filter(d, 2.5 * Q / 2)), up(gaussian_filter(d, 11 * Q / 2)); T["ao"] = (1 - .50 * np.clip((g1 - h) / k1, 0, 1) - .42 * np.clip((g2 - h) / k2, 0, 1)).astype(np.float32); return T
def _micro(n=512):
    r = rnd(77); a = gaussian_filter(r.normal(0, 1, (n, n)), 1.1, mode="wrap") * 2.2 + gaussian_filter(r.normal(0, 1, (n, n)), 3.2, mode="wrap") * 5; a = a / a.std(); return np.stack([(np.roll(a, -1, 1) - np.roll(a, 1, 1)) / 2, (np.roll(a, -1, 0) - np.roll(a, 1, 0)) / 2], -1).astype(np.float32)
MN = _micro(); Z2 = np.zeros((2, 2), np.float32); O2 = np.ones((2, 2), np.float32); E1 = np.zeros(1, np.float32)
_SPI = np.array([(math.sqrt((i + .5) / 56) * math.cos(i * 2.399963), math.sqrt((i + .5) / 56) * math.sin(i * 2.399963)) for i in range(56)], np.float32)
@njit(parallel=True, fastmath=True, cache=True)
def _bokeh(im, r, spi):
    """每个像素按自己的虚焦半径取一圈，亮点会化成光斑"""
    H, W = r.shape; o = im.copy()
    for y in prange(H):
        for x in range(W):
            R = r[y, x]
            if R < .6: continue
            a = 0.0; b = 0.0; c = 0.0; w = 0.0
            for i in range(spi.shape[0]):
                X = min(max(x + spi[i, 0] * R, 0.0), W - 1.001); Y = min(max(y + spi[i, 1] * R, 0.0), H - 1.001); j = int(Y); k = int(X); u = X - k; v = Y - j; q = .25 + min(1.0, r[j, k] / R)
                p0 = (im[j, k, 0] * (1 - u) + im[j, k + 1, 0] * u) * (1 - v) + (im[j + 1, k, 0] * (1 - u) + im[j + 1, k + 1, 0] * u) * v; p1 = (im[j, k, 1] * (1 - u) + im[j, k + 1, 1] * u) * (1 - v) + (im[j + 1, k, 1] * (1 - u) + im[j + 1, k + 1, 1] * u) * v; p2 = (im[j, k, 2] * (1 - u) + im[j, k + 1, 2] * u) * (1 - v) + (im[j + 1, k, 2] * (1 - u) + im[j + 1, k + 1, 2] * u) * v
                a += p0 * q; b += p1 * q; c += p2 * q; w += q
            o[y, x, 0] = a / w; o[y, x, 1] = b / w; o[y, x, 2] = c / w
    return o
def bokeh(im, r): return _bokeh(np.ascontiguousarray(im, np.float32), np.ascontiguousarray(r, np.float32), _SPI)
def ball(T, W=1920, H=804, S=2, rot=0.0, L=(-.45, -.62, .64), Lc=(1, 1, 1), Rc=(1, 1, 1), Ac=(.86, .95, 1.10), Ec=(1, 1, 1), bump=1.0, amb=.25, dif=.9, spec=.6, shin=60, rim=.35, rimp=4.0, env=.25, soft=.25, sweep=.1, mic=.02, shd=.8, metal=0.0, f0=.05, edge=None):
    l = np.array(L, np.float64); l /= np.linalg.norm(l); return shade(T["r"], T["g"], T["b"], T["h"], T["gl"], T.get("em", Z2), T.get("ao", O2), MN, W, H, S, float(rot), np.array([*l, *Lc, *Rc, *Ac, *Ec], np.float64), tuple(map(float, (bump, amb, dif, spec, shin, rim, rimp, env, soft, sweep, mic, shd, metal, f0))), E1 if edge is None else edge.astype(np.float32))
def focus(im, dep, cov, f0=300, f1=560, r=7.0, W=1920):
    """镜头焦点落在弧线附近，画面最下方（离镜头近）虚掉"""
    k = W / 1920; c = np.clip((dep - f0) / (f1 - f0), 0, 1) ** 1.25 * r * k * (cov > .5); return bokeh(im, c)
@njit(parallel=True, fastmath=True, cache=True)
def _lens(im, gl, ex, sat, vig, ca, con):
    """镜头和胶片：四角轻微色散和压暗、光晕、反差、分离色调"""
    H, W = im.shape[0], im.shape[1]; o = np.empty_like(im); gh, gw = gl.shape[0], gl.shape[1]
    for y in prange(H):
        for x in range(W):
            X = (x + .5) / W * 2 - 1; Y = ((y + .5) / H * 2 - 1) * H / W; r2 = X * X + Y * Y; v = 1 - vig * min(1.0, max(0.0, r2 - .10)) ** 1.2; f = ca * r2; gx = min(max((x + .5) / W * gw - .5, 0.0), gw - 1.001); gy = min(max((y + .5) / H * gh - .5, 0.0), gh - 1.001); c = [0.0, 0.0, 0.0]
            for k in range(3): s = 1 + f * (k - 1); sx = min(max((x - W / 2) * s + W / 2, 0.0), W - 1.001); sy = min(max((y - H / 2) * s + H / 2, 0.0), H - 1.001); c[k] = max(0.0, (_bi(im[..., k], sx, sy) + _bi(gl[..., k], gx, gy)) * ex * v)
            m = .30 * c[0] + .52 * c[1] + .18 * c[2]
            for k in range(3):
                q = max(m + (c[k] - m) * sat, 0.0); q = min(1.0, max(0.0, (q * (2.51 * q + .03)) / (q * (2.43 * q + .59) + .14))) ** (1 / 2.2); q = q + con * (q - .5) * (1 - abs(2 * q - 1)) * 1.0; t = (.010, .002, -.012)[k]; o[y, x, k] = min(1.0, max(0.0, q + t * (q - .35))) * 255
    return o
def tone(im, ex=.60, sat=1.04, vig=.20, ca=.0007, con=.10, glow=.10, thr=.95):
    im = np.ascontiguousarray(im, np.float32); H, W = im.shape[:2]; h = im[:H // 4 * 4, :W // 4 * 4].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3)); h = np.clip(h - thr, 0, 6); k = W / 1920; gl = sum(a * np.stack([gaussian_filter(h[..., i], s * k * (1.15 if i == 0 else 1.0)) for i in range(3)], -1) for s, a in ((2.2, .9), (7, .7), (22, .55))) * glow
    return _lens(im, gl.astype(np.float32), float(ex), float(sat), float(vig), float(ca), float(con))
def sky(W, H, top, mid, low, hz=.5):
    y = np.linspace(0, 1, H)[:, None, None]; f = lambda c: np.array(c, np.float32); a = np.clip(y / hz, 0, 1); b = np.clip((y - hz) / (1 - hz), 0, 1); return (((f(top) * (1 - a) + f(mid) * a) * (1 - b) + f(low) * b) * np.ones((H, W, 1), np.float32)).astype(np.float32)
