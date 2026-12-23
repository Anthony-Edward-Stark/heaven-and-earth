"""山川：水墨、鸣沙山、长城秋色、梯田日出。"""
import math
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from pen import *
# ---------------------------------------------------------------- 鸣沙山
def dune():
    n = fbm(HH, WW, 520, 3, 4); n2 = fbm(HH, WW, 160, 6, 4); cx = TW / 2 + 40 + 330 * (YY / 760) ** .8 + 60 * np.sin(YY / 150) + (n - .5) * 50; sd = XX - cx; lee = np.clip(sd / 2.5 + .5, 0, 1); d = np.abs(sd); ph = (YY * 1.0 + 26 * np.sin(XX / 190 + 1.3) + (n - .5) * 190 + (n2 - .5) * 36 + np.where(sd < 0, sd * .20, sd * .55)) / np.where(sd < 0, 15.0, 19.0); rp = np.sin(ph * 2 * np.pi); rp = np.sign(rp) * np.abs(rp) ** .8; am = np.clip(d / 90, 0, 1) * (.5 + .9 * n2); h = -np.where(sd < 0, .16 * d, .52 * d) + rp * am * 1.9 * np.where(sd < 0, 1, .75); g = fbm(HH, WW, 3.2, 9, 2)
    c = lerp(np.broadcast_to(v3(.80, .430, .185), (HH, WW, 3)), v3(.60, .270, .120), lee * .75) * (.90 + .16 * g + .16 * (n - .5) + .07 * rp * am)[..., None]; return pack(c, gaussian_filter(h.astype(np.float32), 1.2) + g * .5, (g * .12).astype(np.float32))
# ---------------------------------------------------------------- 梯田日出
def terrace():
    r = rnd(21); A = np.zeros((HH, WW), np.float32)
    for x, y, a, sx, sy in ((420, 560, -190, 330, 300), (980, 700, 210, 300, 330), (1560, 430, -150, 300, 260), (1930, 760, -230, 330, 330), (2360, 480, 170, 300, 280), (1330, 260, 60, 420, 160), (120, 330, 120, 260, 240)): A += a * np.exp(-((XX - x) / sx) ** 2 - ((YY - y) / sy) ** 2)
    n = fbm(HH, WW, 420, 3, 3); A += (n - .5) * 90; h0 = YY + A * np.clip(.18 + YY / 330, 0, 1); h0 = np.maximum(h0 - h0.min() * 0 + 60, 1); t = 27 * np.log1p(h0 / 200); gy, gx = np.gradient(t); gr = np.hypot(gx, gy) * Q + 1e-5; b = np.floor(t).astype(int); f = t - b; ed = f / gr; ed2 = (1 - f) / gr
    ln = r.uniform(200, 470, 512).astype(np.float32)[b % 512]; of = r.random(512).astype(np.float32)[b % 512]; sx = (XX + A * .5) / ln + of; sg = np.floor(sx).astype(int); fx = (sx - sg) * ln; hs = r.random(8192).astype(np.float32); k = hs[(b * 131 + sg * 17) % 8192]; k2 = hs[(b * 57 + sg * 91 + 7) % 8192]
    th = 3.2 + 2.0 * hs[(b * 7) % 8192] + YY / 210; n5 = fbm(HH, WW, 5, 4, 3); n6 = fbm(HH, WW, 40, 6, 4); th = th * (.72 + .60 * n6); wall = np.clip((th - ed) / 1.2 + .5, 0, 1); cross = np.clip((1.8 + YY / 420 - np.minimum(fx, ln - fx)) / 1.0 + .5, 0, 1); bund = np.maximum(wall, cross * .9)
    lum = np.exp(-((XX - 1625) / (170 + YY * .42)) ** 2); p = np.clip(YY / 640 + (k - .5) * .10 + (n - .5) * .10, 0, 1); c = ramp(p, [(0, (1.25, .70, .28)), (.12, (1.05, .50, .26)), (.28, (.70, .30, .30)), (.48, (.330, .185, .330)), (.70, (.115, .125, .310)), (1, (.040, .075, .200))]); c = lerp(c, v3(1.9, 1.18, .58), np.clip(lum * np.exp(-YY / 430) * (.55 + .6 * (k > .35)), 0, 1)); c *= (.90 + .20 * k2 + .10 * (n6 - .5))[..., None]
    plant = np.clip((k2 > .72) * (n6 > .34) * 1.0, 0, 1).astype(np.float32); row_ = .5 + .5 * np.sin((XX * .35 + ed * 2.2) * 1.5); g = lerp(v3(.050, .095, .020) * np.ones((HH, WW, 1), np.float32), v3(.150, .200, .050) * np.ones((HH, WW, 1), np.float32), n5); c = lerp(c, c * .42 + g * .75, plant * (.40 + .45 * row_ * n5)); mud = lerp(v3(.060, .038, .026) * np.ones((HH, WW, 1), np.float32), v3(.110, .125, .040) * np.ones((HH, WW, 1), np.float32), np.clip(n6 * 1.3 + (n5 - .5), 0, 1)) * (.55 + .8 * n5)[..., None]; c = lerp(c, mud, bund)
    ms = np.clip((fbm(HH, WW, 620, 14, 4, 2.2) - .47) * 3.0, 0, 1) * np.exp(-((YY - 190) / 150) ** 2); c = lerp(c, v3(1.10, .74, .60), ms * .42); far_ = np.exp(-YY / 70) * .26 * np.ones((1, WW), np.float32); c = lerp(c, v3(1.12, .78, .54), far_)
    lit = np.exp(-((ed - th * .92) / 1.5) ** 2) * wall; em = (1 - bund) * (.46 + .55 * lum) + ms * .28 + far_ * .4 + lit * 2.0 * (.4 + .8 * lum)
    return pack(np.clip(c, 0, 2.2).astype(np.float32), (bund * (5.5 + 3 * n6) + n5 * bund * 2.5 + gaussian_filter(-A, 8) * .05).astype(np.float32), ((1 - bund) * (1 - plant * .8)).astype(np.float32), em.astype(np.float32)), None
# ---------------------------------------------------------------- 长城秋色
@njit(parallel=True, fastmath=True, cache=True)
def crowns(lay, cs, Q):
    H, W = lay.shape; h = np.zeros((H, W), np.float32); a = np.zeros((H, W), np.float32); b = np.zeros((H, W), np.float32)
    for y in prange(H):
        for x in range(W):
            l = lay[y, x]; c = cs[l] * Q; gx = x / c; gy = y / (c * .86); ix = int(gx); iy = int(gy); best = 0.0
            for j in range(iy - 1, iy + 3):
                for i in range(ix - 1, ix + 2):
                    k = (i * 73856093) ^ (j * 19349663) ^ ((l + 1) * 83492791); k = (k ^ (k >> 13)) * 1274126177 & 0x7fffffff; u = (k & 1023) / 1023.0; v = ((k >> 10) & 1023) / 1023.0; z = ((k >> 20) & 1023) / 1023.0
                    dx = gx - (i + .5 + (u - .5) * .9); dy = gy - (j + .5 + (v - .5) * .9); r = .62 + .36 * z; d = (dx * dx + dy * dy) / (r * r)
                    if d < 1:
                        t = math.sqrt(1 - d) * r + j * .12 * 0 + .10 * z
                        if t > best: best = t; a[y, x] = u; b[y, x] = z
            h[y, x] = best * c / Q
    return h, a, b
def wall():
    x = XX[0]; nz = lambda cell, sd: (fbm(4, WW, cell, sd, 4)[0] - .5) * 2; y1 = 128 + 40 * np.sin(x / 270 + 2.1) + 18 * np.sin(x / 118 + .4) + 34 * nz(160, 1); y2 = 300 + 62 * np.sin(x / 340 + 4.2) + 26 * np.sin(x / 150 + 1) + 44 * nz(200, 2); y3 = 520 + 74 * np.sin(x / 390 + 1.0) + 30 * np.sin(x / 170 + 3) + 50 * nz(240, 3); Y = [np.zeros_like(x), y1, y2, y3, np.full_like(x, 1e4)]
    j = [gaussian_filter((np.random.default_rng(k).random(WW // 9 + 2).repeat(9)[:WW] - .5) * (7 + 4 * k), 2.5) for k in range(5)]; lay = np.zeros((HH, WW), np.int64)
    for k in (1, 2, 3): lay += (YY > (Y[k] + j[k])[None])
    dk = YY - np.choose(lay, [Y[k][None] for k in range(4)]); nx_ = np.choose(lay, [Y[k + 1][None] for k in range(4)]) - YY; CS = np.array([3.6, 5.2, 7.4, 10.5]); wx = XX + 5 * (fbm(HH, WW, 24, 41, 2) - .5); h, a, b = crowns(lay, CS, Q); hc = h / CS.astype(np.float32)[lay]; leaf_ = fbm(HH, WW, 2.6, 23, 2)
    cl = fbm(HH, WW, 210, 7, 5); sp = fbm(HH, WW, 210, 11, 4, .55); rg = 1 - np.abs(sp - .5) * 2; t = np.clip((cl * .80 + a * .20 - .5) * 2.7 + .60 - .16 * (rg > .9), 0, 1); c = ramp(t, [(0, (.018, .060, .040)), (.16, (.040, .105, .040)), (.26, (.30, .20, .030)), (.40, (.88, .40, .040)), (.58, (.84, .175, .022)), (.78, (.66, .050, .020)), (1, (.36, .014, .022))]) * (.70 + .45 * b + .35 * leaf_)[..., None]; c *= (.16 + 1.02 * np.clip(hc, 0, 1) ** 1.2)[..., None]
    big = 52 * (1 - np.exp(-np.maximum(dk, 0) / 52)) + np.abs(sp - .5) * 2 * 150 * np.clip(dk / 90, .10, 1); hz = v3(.98, .58, .42); far = np.array([.20, .10, .03, .0], np.float32)[lay]; m = np.exp(-np.maximum(nx_, 0) / np.array([26, 44, 60, 1e9], np.float32)[lay]) * (lay < 3) * (.25 + .80 * fbm(HH, WW, 300, 13, 3, 2)); fog = 1 - (1 - far) * (1 - np.clip(m, 0, .80)); c = lerp(c, hz, fog)
    crest = np.exp(-np.maximum(dk, 0) / 16) * (lay > 0); c *= (1 + .55 * crest)[..., None]; f0 = gaussian_filter((lay == 0).astype(np.float32), 5) + .35 * gaussian_filter((lay == 1).astype(np.float32), 5); m_ = c.mean(-1, keepdims=True); lo_ = np.stack([gaussian_filter(c[..., i], 9) for i in range(3)], -1); c = c + (lo_ - c) * (.38 * f0)[..., None]; c = c + (m_ * v3(1.0, .86, .84) - c) * (.30 * f0)[..., None]; c = c * (1 - .26 * f0)[..., None]; ed = j[4] * .16
    return pack(np.clip(c, 0, 2), (gaussian_filter(big.astype(np.float32), 4) + (h * 1.5 + leaf_ * 1.4) * (1 - fog)).astype(np.float32), np.zeros((HH, WW), np.float32)), ed.astype(np.float32)
edge_ = lambda x: 0 * x
# ---------------------------------------------------------------- 水墨：远山、皴、点苔、留白
def ridge(x, base, amp, seed, L=360.0):
    r = rnd(seed); y = np.zeros_like(x); f = np.zeros_like(x)
    for k, a in ((1, 1.0), (1.9, .55), (3.7, .30)): p = r.uniform(0, 6.28); w = x / L * k * 2 + p; y += a * (1 - np.abs(np.sin(w + .45 * np.sin(w * .5 + p)))) ** 1.25
    for k, a in ((9, .070), (17, .042), (35, .022), (70, .012)): f += a * (r.random(4096)[(x * k / L).astype(int) % 4096] * 0 + np.sin(x / L * k * 2 + r.uniform(0, 6) + 1.7 * np.sin(x / L * k * .7)))
    return base - amp * (gaussian_filter(y, 15 * Q) * 1.12 + gaussian_filter(f, 1.5 * Q))
def ink():
    x = XX[0]; paper = v3(1.62, 1.53, 1.34); n = fbm(HH, WW, 3.0, 5, 2); fib = fbm(HH, WW, 60, 6, 4, 4.0); cloud = fbm(HH, WW, 420, 8, 4, 2.2); a = np.clip(.46 * np.exp(-YY / 20) + .30 * np.exp(-YY / 74) * (.55 + .9 * cloud), 0, 1) * np.ones((1, WW), np.float32); r = rnd(17)
    a = np.maximum(a, np.clip(2.6 - np.abs(YY - 2.4), 0, 1) * .80)
    for base, amp, sd, d0, w1, L in ((292, 82, 3, .22, 46, 330), (372, 118, 9, .40, 60, 380), (482, 160, 14, .66, 80, 430), (632, 150, 23, .96, 96, 380)):
        y = ridge(x, base, amp, sd, L); d = YY - y[None]; in_ = np.clip(d * Q * .5 + .5, 0, 1); sl = gaussian_filter(np.gradient(y) * Q, 6)[None]; e = np.maximum(d, 0); u = XX * 1.0 + e * np.clip(-sl * .55, -.8, .8); s1 = gaussian_filter(r.random(8192).astype(np.float32), 1.6); s1 = (s1 - s1.mean()) / s1.std(); s2 = gaussian_filter(r.random(8192).astype(np.float32), 5); s2 = (s2 - s2.mean()) / s2.std(); st = s1[(u * 1.5 * Q).astype(int) % 8192] * .5 + s2[(u * 1.2 * Q).astype(int) % 8192] * .5; st = st * (.35 + .9 * fbm(HH, WW, 46, sd + 1, 3, .6)); lit = np.clip(.5 + sl * 1.1, 0, 1)
        k = d0 * (np.exp(-e / w1) * (.52 + .40 * lit) + .42 * np.exp(-e / (w1 * .30)) + .30 * np.exp(-e / 2.6)) * np.clip(1 + st * .40 * np.clip(d0 * 1.4, 0, 1), .30, 1.6) * (.72 + .55 * cloud); a = np.where(in_ > 0, a * (1 - in_) + in_ * np.maximum(k, a * np.exp(-e / 9) * .4), a)
        if d0 > .5:
            m = Image.new("L", (WW, HH), 0); g = ImageDraw.Draw(m)
            for _ in range(1500 if d0 > .8 else 800): X = r.uniform(0, TW); o = abs(r.normal(0, 1)) ** 1.3 * 11; Yy = float(np.interp(X, x, y)) + o - 1.5; z = r.uniform(.9, 2.6) * (1.3 if d0 > .8 else .85); g.ellipse(q([(X - z * 1.25, Yy - z), (X + z * 1.25, Yy + z)]), fill=int(r.uniform(110, 235)))
            a = np.maximum(a, gaussian_filter(tonp(m), 1.0) * d0 * .92)
    a = np.clip(a * (.90 + .22 * n) + gaussian_filter(a, 9) * .10, 0, 1); c = paper * (.955 + .05 * n + .055 * fib)[..., None]; c = c * np.power(10.0, -1.62 * a[..., None] * v3(1.03, 1.0, .97)); return pack(c.astype(np.float32), np.zeros((HH, WW), np.float32), np.zeros((HH, WW), np.float32))
