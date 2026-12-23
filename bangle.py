"""翡翠手镯：一段圆环，按真的环面打光。里面的棉絮和飘花分三层深度，转动时有视差；光从背后透过来。"""
import math
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from arc import *
import live
@njit(fastmath=True, inline="always")
def _w(N, x, y): h, w = N.shape; x = x % (w - 1.001); y = min(max(y, 0.0), h - 1.001); i = int(x); j = min(int(y), h - 2); u = x - i; v = y - j; return (N[j, i] * (1 - u) + N[j, i + 1] * u) * (1 - v) + (N[j + 1, i] * (1 - u) + N[j + 1, i + 1] * u) * v
@njit(parallel=True, fastmath=True, cache=True)
def ring(A, B, C, W, H, S, rot, TK, L, sw, back):
    o = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); dep = np.zeros((H, W), np.float32); k = W / 1920.0; R = R0 * k; cx = W / 2; cy = Y0 * H + R; ns = S * S; T = TK * k; m0 = math.sqrt(L[0] ** 2 + L[1] ** 2 + (L[2] + 1) ** 2); hx, hy, hz = L[0] / m0, L[1] / m0, (L[2] + 1) / m0
    for y in prange(H):
        for x in range(W):
            for sy in range(S):
                for sx in range(S):
                    dx = x + (sx + .5) / S - cx; dy = y + (sy + .5) / S - cy; r = math.sqrt(dx * dx + dy * dy); de = R - r
                    if de < 0 or de > T: continue
                    cov[y, x] += 1; dep[y, x] += de / k; w = de / T; th = math.atan2(dx, -dy) + rot; ex, ey = dx / r, dy / r; nr = 1 - 2 * w; nz = math.sqrt(max(0.0, 1 - nr * nr)); nx, ny = ex * nr, ey * nr; thick = nz; u = th * R0
                    # 三层：表面下、中间、深处。视线折射进去后偏一点
                    rx, ry = -nx * .36, -ny * .36; d1, d2, d3 = 18.0, 90.0, 200.0; f = lambda_(thick); a = _w(A, u + rx * d1, w * 420 + ry * d1); b = _w(B, u * 1.0 + rx * d2 * f, w * 420 + ry * d2 * f); c = _w(C, u + rx * d3 * f, w * 420 + ry * d3 * f)
                    cot = min(1.0, max(0.0, (b - .47) * 3.6)); flo = min(1.0, max(0.0, (c - .575) * 7.0)); vein = min(1.0, max(0.0, (a - .60) * 5.0)) * .34
                    g0, g1, g2 = .100, .420, .210; g0 += cot * .33; g1 += cot * .30; g2 += cot * .30; g0 *= 1 - flo * .92; g1 *= 1 - flo * .60; g2 *= 1 - flo * .80; g0 += vein * .20; g1 += vein * .18; g2 += vein * .15
                    ndl = max(0.0, nx * L[0] + ny * L[1] + nz * L[2]); wrap = max(0.0, (nx * L[0] + ny * L[1] + nz * L[2] + .75) / 1.75); tr = math.exp(-thick * 1.15) * back * (.72 + .28 * math.sin(u * .0021 + 1.0)); edge = math.exp(-min(w, 1 - w) * 15)
                    li = .08 + .58 * wrap + tr * 1.25 + edge * .42; nh = max(0.0, nx * hx + ny * hy + nz * hz); fr = .05 + .95 * (1 - nz) ** 5; fr = min(fr, .75); sp = nh ** 420 * 7.0 + nh ** 60 * .16; ry2 = 2 * nz * ny; rx2 = 2 * nz * nx
                    win = math.exp(-((ry2 + .70) / .085) ** 4) * math.exp(-((rx2 - sw) / .62) ** 6) * (1.0 if abs(((rx2 - sw) * 2.2) % 1 - .5) > .045 else .35); strip = math.exp(-((ry2 - .62) / .060) ** 2) * .30; e = win * (.85 + .5 * fr) + strip * .30 + fr * max(0.0, .5 - .8 * ry2) * .35
                    o[y, x, 0] += g0 * li * 1.02 + sp + e * .92; o[y, x, 1] += g1 * li + sp * .98 + e; o[y, x, 2] += g2 * li * .96 + sp * .92 + e * .97
            if cov[y, x] > 0: dep[y, x] /= cov[y, x]
            o[y, x] /= ns; cov[y, x] /= ns
    return o, cov, dep
@njit(fastmath=True, inline="always")
def lambda_(t): return .25 + .75 * t
class Scene:
    def __init__(s): n = lambda c, sd, o, sx=1.0: fbm(430, 5200, c, sd, o, sx); z = lambda a, k: np.clip((a - a.mean()) / a.std() * k + .5, 0, 1).astype(np.float32); s.A = z(n(150, 3, 6, 1.8), .17); s.B = z(n(230, 5, 6, 2.2), .16); s.C = z(n(300, 9, 6, 2.6), .11)
    def frame(s, t, u, rot, W, H):
        bg = live.studio(W, H, t, (.026, .086, .058), dust=26, dcol=(.7, 1.0, .75), seed=4); l = np.array((-.50 + .34 * u, -.72, .50)); l /= np.linalg.norm(l); o, c, d = ring(s.A, s.B, s.C, W, H, 2, float(rot + 1.0), 430.0, l, -.35 + .75 * u, .62 + .34 * u); o = focus(o, d, c, f0=250, f1=470, r=6.0, W=W)
        yy = ((np.arange(H) + .5) / H)[:, None, None]; return tone(bg * (1 - c[..., None]) + o, .62)
if __name__ == "__main__":
    from PIL import Image; s = Scene(); Image.fromarray(s.frame(1.0, .5, 0.0, 1920, 804).astype(np.uint8)).save("/tmp/hk1241/f_jade.png")
