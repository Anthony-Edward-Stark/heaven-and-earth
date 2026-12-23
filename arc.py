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
def shade(cr, cg, cb, hm, gl, em, W, H, S, rot, L, bump, amb, dif, spec, shin, rim, rimp, env, edge, soft, sweep):
    """cr..cb 颜色（线性）；hm 高度（像素）；gl 光泽；em 自发光。每像素取 S×S 个点。返回颜色（已乘覆盖率）、覆盖率、离边缘的距离"""
    out = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); dep = np.zeros((H, W), np.float32); k = W / 1920; R = R0 * k; cx = W / 2; cy = Y0 * H + R; q = Q / k; ns = S * S; aa = 1.0 / S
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
                    hx = (_bi(hm, u + 1.2, v) - _bi(hm, u - 1.2, v)) / 2.4 * bump; hv = (_bi(hm, u, v + 1.2) - _bi(hm, u, v - 1.2)) / 2.4 * bump
                    tx, ty = -ey, ex; sx, sy, sz = -ex * nz, -ey * nz, nr; nx = ex * nr - hx * tx - hv * sx; ny = ey * nr - hx * ty - hv * sy; n3 = nz - hv * sz; m = 1 / math.sqrt(nx * nx + ny * ny + n3 * n3); nx *= m; ny *= m; n3 *= m
                    d = nx * L[0] + ny * L[1] + n3 * L[2]; w = max(0.0, (d + soft) / (1 + soft)); nh = max(0.0, nx * hx_ + ny * hy_ + n3 * hz_); g = _bi(gl, u, v); sp = spec * g * nh ** shin; ri = rim * (1 - max(0.0, n3)) ** rimp
                    ry = 2 * n3 * ny; rx = 2 * n3 * nx; e = env * g * (math.exp(-((ry + .62) / .10) ** 2) * math.exp(-((rx - sweep) / .42) ** 2) + .35 * math.exp(-((ry + .28) / .05) ** 2) * math.exp(-((rx - sweep * .6 + .2) / .30) ** 2))   # 长窗的反光，随 sweep 移动
                    li = amb + dif * w + _bi(em, u, v); A0 += a * (_bi(cr, u, v) * li + sp * L[3] + ri * L[6] + e); A1 += a * (_bi(cg, u, v) * li + sp * L[4] + ri * L[7] + e); A2 += a * (_bi(cb, u, v) * li + sp * L[5] + ri * L[8] + e); C += a; D += de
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
Z2 = np.zeros((2, 2), np.float32); E1 = np.zeros(1, np.float32)
def ball(T, W=1920, H=804, S=2, rot=0.0, L=(-.45, -.62, .64), Lc=(1, 1, 1), Rc=(1, 1, 1), bump=1.0, amb=.25, dif=.9, spec=.6, shin=60, rim=.35, rimp=4.0, env=.25, soft=.25, sweep=.1, edge=None, dof=(520, 900, 2.6)):
    l = np.array(L, np.float64); l /= np.linalg.norm(l); o, c, d = shade(T["r"], T["g"], T["b"], T["h"], T["gl"], T.get("em", Z2), W, H, S, float(rot), np.array([*l, *Lc, *Rc], np.float64), *map(float, (bump, amb, dif, spec, shin, rim, rimp, env)), E1 if edge is None else edge.astype(np.float32), float(soft), float(sweep))
    f0, f1, sg = dof; y0 = max(0, int(Y0 * H + (f0 - 40) * W / 1920))                    # 画面最下方轻微虚焦
    if sg and y0 < H - 8: p = o[y0:]; m = np.clip((d[y0:] - f0) / (f1 - f0), 0, 1)[..., None] * 2; b1 = np.stack([gaussian_filter(p[..., i], sg * W / 1920) for i in range(3)], -1); p = p * (1 - np.clip(m, 0, 1)) + b1 * np.clip(m, 0, 1); o[y0:] = p
    return o, c[..., None], d
def compose(T, W=1920, H=804, S=2, bg=None, **k): o, c, _ = ball(T, W, H, S, **k); return (bg if bg is not None else 0) * (1 - c) + o
@njit(parallel=True, fastmath=True, cache=True)
def _tone(im, ex):
    o = np.empty_like(im)
    for y in prange(im.shape[0]):
        for x in range(im.shape[1]):
            r = max(im[y, x, 0], 0) * ex; g = max(im[y, x, 1], 0) * ex; b = max(im[y, x, 2], 0) * ex; m = (r + g + b) / 3
            for k, c in ((0, r), (1, g), (2, b)): v = max(m + (c - m) * 1.16, 0.0); o[y, x, k] = min(1.0, max(0.0, (v * (2.51 * v + .03)) / (v * (2.43 * v + .59) + .14))) ** (1 / 2.2) * 255
    return o
def tone(im, ex=.60): return _tone(np.ascontiguousarray(im, np.float32), ex)          # 胶片式高光过渡
def sky(W, H, top, mid, low, hz=.5):
    y = np.linspace(0, 1, H)[:, None, None]; f = lambda c: np.array(c, np.float32); a = np.clip(y / hz, 0, 1); b = np.clip((y - hz) / (1 - hz), 0, 1); return (((f(top) * (1 - a) + f(mid) * a) * (1 - b) + f(low) * b) * np.ones((H, W, 1), np.float32)).astype(np.float32)
