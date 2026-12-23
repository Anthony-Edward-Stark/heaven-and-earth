"""器物：青花瓷、景泰蓝、玉、故宫檐下、云锦、油纸伞、敦煌藻井、活字。"""
import math
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from pen import *
# ---------------------------------------------------------------- 缠枝莲：青花、景泰蓝共用一套线稿
def scroll():
    A = Art(); y = rings(A, 16, (6, 3), 13); meander(A, 52, 46, 4.6); y = rings(A, 112, (3, 4), 10)
    for i in range(int(TW / 62) + 2): x = i * 62; t = np.linspace(0, 2 * math.pi, 16); A.line(np.c_[np.linspace(x, x + 62, 16), 150 + 14 * np.sin(t)], 3.0); A.curl(x + 24, 144, 10, 0, 1, 2.4); A.curl(x + 54, 158, 10, math.pi, 1, 2.4)
    y = rings(A, 182, (4, 3), 10); vine(A, 338, 62, 640, 1.36, ((1, 2, 3), (5, 6, 3), (2, 6, 3)), 6.0, 60 + 160 - 320, (4, 7)); y = rings(A, 484, (3, 4), 10); panels(A, 506, 330, 236, (8, 9, 8)); return A
def porcelain(A=None):
    A = A or scroll(); i = np.asarray(A.id); ln = gaussian_filter(tonp(A.ln), .9); sh = gaussian_filter(tonp(A.sh), 7); H, W = i.shape; n1 = fbm(H, W, 60, 2, 4); n2 = fbm(H, W, 700, 8, 3); f = np.zeros(10, np.float32); f[[1, 2, 3, 4, 5, 6, 7, 8, 9]] = (.52, .30, .72, .66, .56, .34, .74, .20, .10); wash = gaussian_filter(f[i], 1.4) * (.62 + .75 * sh + .35 * n1); sp = np.clip((n1 - .55) * 5, 0, 1) * ln * .35
    ink = np.clip(1 - (1 - wash) * (1 - ln * (.80 + .3 * n1)), 0, 1) + sp * .3; ink = np.clip(gaussian_filter(ink, .7) * .93 + gaussian_filter(ink, 5) * .10, 0, 1)[..., None]
    white = np.array([.70, .755, .80], np.float32) * (.965 + .07 * n2)[..., None]; lt = np.array([.055, .15, .50], np.float32); dk = np.array([.003, .012, .105], np.float32); c = white * (1 - np.clip(ink * 1.9, 0, 1)) + lt * np.clip(ink * 1.9, 0, 1); c = c * (1 - np.clip(ink * 1.7 - .55, 0, 1)) + dk * np.clip(ink * 1.7 - .55, 0, 1); return pack(c, ((n2 - .5) * 26 + (n1 - .5) * 1.0).astype(np.float32), np.ones((H, W), np.float32))
def cloisonne(A=None):
    A = A or scroll(); i = np.asarray(A.id); ln = tonp(A.ln); H, W = i.shape; g = canvas(); d = ImageDraw.Draw(g); r = rnd(3)                                          # 地子：细小的云头丝
    for yy in range(20, TH, 23):
        for xx in range(0, TW, 26): x = xx + (yy // 23 % 2) * 13 + r.uniform(-2, 2); y = yy + r.uniform(-2, 2); a = r.uniform(0, 6.28); t = np.linspace(0, 4.6, 14); R_ = 6.2 * (1 - t / 7.0); d.line(q(np.c_[x + R_ * np.cos(t + a), y + R_ * np.sin(t + a)]), fill=255, width=int(1.6 * Q))
    near = gaussian_filter(((i > 0) | (ln > .3)).astype(np.float32), 5) < .10; ln = np.maximum(ln, tonp(g) * near); wire = gaussian_filter(ln, .8); sh = gaussian_filter(tonp(A.sh), 8); n1 = fbm(H, W, 18, 2, 3); n2 = fbm(H, W, 500, 8, 3)
    pal = np.array([(.006, .23, .34), (.62, .035, .045), (.86, .74, .62), (.80, .42, .03), (.02, .30, .12), (.78, .22, .34), (.90, .86, .78), (.20, .46, .05), (.010, .055, .34), (.012, .19, .20)], np.float32); hi = np.array([(.02, .42, .50), (.90, .20, .14), (.95, .90, .82), (.95, .70, .12), (.10, .55, .20), (.95, .55, .60), (.98, .96, .92), (.50, .70, .12), (.03, .16, .62), (.03, .36, .34)], np.float32)
    c = pal[i] * (1 - sh[..., None]) + hi[i] * sh[..., None]; c = np.stack([gaussian_filter(c[..., k], 1.0) for k in range(3)], -1); c *= (.80 + .30 * n1 + .14 * n2)[..., None]; w = np.clip(wire * 1.5, 0, 1)[..., None]; c = c * (1 - w) + np.array([.86, .55, .17], np.float32) * w
    return pack(c, (wire * 3.4 + (n2 - .5) * 20).astype(np.float32), (.62 + .38 * w[..., 0]).astype(np.float32))
# ---------------------------------------------------------------- 玉璧：谷纹
def jade():
    m = canvas(); d = ImageDraw.Draw(m); sp = 66; rows = int((566 - 150) / (sp * .866))
    for j in range(rows + 1):
        y = 156 + j * sp * .866
        for i in range(int(TW / sp) + 2):
            x = i * sp + (j % 2) * sp / 2; d.ellipse(q([(x - 15, y - 15), (x + 15, y + 15)]), fill=255); t = np.linspace(0, 1, 9); P = [(x + 15 * math.cos(-.6 + 2.0 * k) * (1 + .8 * k), y + 15 * math.sin(-.6 + 2.0 * k) * (1 + .8 * k)) for k in t]; d.line(q(P), fill=215, width=int(8 * Q), joint="curve")
    p = tonp(m); dome = gaussian_filter(p, 7) * 11; g = np.zeros((HH, 1), np.float32)
    for y, w, a in ((92, 6, -7), (108, 4, -5), (590, 6, -7), (606, 4, -5)): g += a * np.exp(-((YY - y) / w) ** 2)
    for y in (100, 598): g += 3.5 * np.exp(-((YY - y) / 3) ** 2)
    n = fbm(HH, WW, 420, 5, 5); n2 = fbm(HH, WW, 150, 8, 5, 2.2); fl = np.clip((fbm(HH, WW, 34, 9, 3) - .66) * 7, 0, 1); vein = np.exp(-(np.abs(n2 - .5) / .022) ** 2) * np.clip((n - .42) * 4, 0, 1)
    c = ramp(np.clip((n - .26) * 1.7, 0, 1), [(0, (.030, .165, .070)), (.4, (.065, .270, .125)), (.75, (.130, .375, .185)), (1, (.27, .52, .29))]); c = lerp(c, v3(.50, .70, .45), vein * .30); c = lerp(c, v3(.30, .16, .04), fl * .22 * np.clip((n2 - .4) * 3, 0, 1)); c *= (1 + .22 * gaussian_filter(p, 4))[..., None]
    em = .95 * np.exp(-YY / 60) + .20 * np.clip(n - .3, 0, 1) + .16 * gaussian_filter(p, 6); return pack(c, (dome + g + (n - .5) * 10).astype(np.float32), np.ones((HH, WW), np.float32), np.broadcast_to(em, (HH, WW)).astype(np.float32))
# ---------------------------------------------------------------- 云锦：红地彩云
HALF = np.r_[bez((0, -70), (26, -74), (46, -52), (38, -30)), bez((38, -30), (66, -44), (98, -14), (80, 14))[1:], bez((80, 14), (68, 34), (36, 30), (38, 10))[1:], bez((38, 10), (40, 0), (54, 0), (54, 10))[1:], bez((54, 10), (52, 18), (44, 16), (30, 4))[1:], bez((30, 4), (16, 2), (8, 16), (0, 30))[1:]]
RUYI = np.r_[HALF, (HALF * [-1, 1])[::-1][1:]]
def cloud(A, x, y, S, ang, k):
    for s, c, w in ((1.0, k[0], 3.2), (.80, k[1], 1.5), (.58, k[2], 1.3)): A.fill(place(RUYI * s + [0, -6 * (1 - s)], x, y, ang, S), c, w)
    for t in (-1, 1): A.curl(*place([(t * 22, -14)], x, y, ang, S)[0], 13 * S, ang, t, 2.6)
    A.dot(*place([(0, -30)], x, y, ang, S)[0], 6 * S, 9, 1.8)
def tail(A, P, w, k):
    P = np.asarray(P); d = np.gradient(P, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-6)[:, None]; t = np.linspace(0, 1, len(P)); W = (np.sin(np.pi * np.clip(t * .92 + .08, 0, 1)) ** .6 * w)[:, None]
    for s, c, l in ((1, k[0], 3.0), (.55, k[1], 1.3)): A.fill(np.r_[P + n * W * s, (P - n * W * s)[::-1]], c, l)
def seaside(A):
    """海水江崖：平水、立水、山石"""
    five = ((1, 2, 3), (4, 5, 6), (7, 8, 3), (10, 11, 12)); w = 15.0
    A.di.rectangle(q([(0, 492), (TW, TH)]), fill=1); A.ds.rectangle(q([(0, 492), (TW, TH)]), fill=0); A.dl.rectangle(q([(0, 492), (TW, TH)]), fill=0)
    y = np.linspace(492, TH + 20, 60); wav = lambda t: 26 * np.sin((t - 492) / 46.0) + (t - 492) * .55
    for i in range(-20, int(TW / w) + 4):                                              # 立水：五彩斜浪，每组三道晕色
        k = five[(i // 3) % 4][i % 3]; x = i * w; A.fill(np.r_[np.c_[x + wav(y), y], np.c_[x + w + wav(y), y][::-1]], k, 1.1)
    for i in range(-1, int(TW / 744) + 2):                                             # 江崖
        X = i * 744 + 60 + 186 + 372
        for dx, h, wd, k in ((-150, 118, 92, five[1]), (150, 118, 92, five[1]), (-82, 160, 104, five[0]), (82, 160, 104, five[0]), (0, 206, 116, five[2])):
            for z, c in ((1, k[0]), (.74, k[1]), (.46, k[2])): P = np.r_[bez((-wd / 2 * z, 0), (-wd / 2 * z, -h * .5 * z), (-wd * .20 * z, -h * .74 * z), (0, -h * z), 10), bez((0, -h * z), (wd * .20 * z, -h * .74 * z), (wd / 2 * z, -h * .5 * z), (wd / 2 * z, 0), 10)] + [X + dx, 512]; A.fill(P, c, 2.0 if z == 1 else 1.1)
    for r_, y0, off in ((3, 458, 0), (2, 480, 1), (1, 502, 0)):                        # 平水：层层鱼鳞浪
        for i in range(-1, int(TW / 58) + 2):
            x = i * 58 + off * 29; k = five[(i + r_) % 4]
            for z, c in ((1, k[0]), (.72, k[1]), (.44, k[2])): t = np.linspace(math.pi, 2 * math.pi, 14); A.fill(np.r_[np.c_[x + 33 * z * np.cos(t), y0 + 33 * z * np.sin(t)], [(x + 33 * z, y0 + 10), (x - 33 * z, y0 + 10)]], c, 1.5 if z == 1 else .9)
            A.curl(x + 6, y0 - 8, 7, 0, 1, 1.6)
def yunjin():
    A = Art(); y = rings(A, 14, (5, 3), 12); meander(A, 46, 46, 5.0); y = rings(A, 106, (3, 5), 11)
    sets = ((1, 2, 3), (4, 5, 6), (7, 8, 3), (10, 11, 12)); PX, PY = 372, 208
    for j in range(1):
        for i in range(-1, int(TW / PX) + 2):
            x = i * PX + (j % 2) * PX / 2 + 60; y = 216; k = sets[(i * 1 + j * 3) % 4]; k2 = sets[(i + j * 3 + 1) % 4]
            for t in (-1, 1):
                tail(A, bez((x + t * 66, y + 4), (x + t * 118, y + 48), (x + t * 128, y - 52), (x + t * 184, y - 26), 26), 13, k2 if t > 0 else k); tail(A, bez((x + t * 34, y + 20), (x + t * 60, y + 74), (x + t * 112, y + 66), (x + t * 128, y + 34), 22), 9, k)
            tail(A, bez((x, y + 26), (x - 10, y + 62), (x + 26, y + 76), (x + 4, y + 112), 22), 11, k); cloud(A, x, y, 1.12, 0, k)
            X, Y = x + PX / 2, y + 6; [A.fill(place(petal(25, 11, .3), X, Y, a * math.pi / 3, 1), 9, 1.4) for a in range(6)]; A.dot(X, Y, 7, 7 if (i + j) % 2 else 1, 1.6)
    seaside(A)
    base = [(.44, .008, .016), (.012, .045, .26), (.045, .20, .56), (.60, .78, .92), (.006, .13, .075), (.050, .36, .17), (.66, .84, .50), (.40, .018, .13), (.86, .26, .36), (.90, .56, .15), (.46, .16, .012), (.88, .44, .055), (.98, .82, .42)]; hi = [(.60, .014, .022), (.02, .08, .38), (.10, .34, .72), (.86, .94, 1.0), (.012, .20, .11), (.12, .50, .26), (.86, .95, .74), (.58, .04, .20), (.98, .46, .50), (1.0, .74, .28), (.62, .24, .02), (1.0, .60, .11), (1.0, .93, .66)]
    c, ln, i = layers(A, base, hi, 9); n1 = fbm(HH, WW, 5, 3, 2); n2 = fbm(HH, WW, 900, 5, 3); sat = .5 + .5 * np.sin((XX * 1.0 + YY * .45) * 2 * np.pi / 3.4); th = .5 + .5 * np.sin((YY + .35 * XX) * 2 * np.pi / 3.0); gold = np.maximum(np.clip(ln * 1.35, 0, 1), (i == 9) * 1.0)
    c = c * (.80 + .16 * n1 + .16 * np.where(i == 0, sat, th))[..., None]; c = lerp(c, v3(.98, .63, .19) * (.62 + .30 * n1 + .30 * th)[..., None], gold); up = gaussian_filter((i > 0).astype(np.float32) + ln * .4, 1.6)
    return pack(c, (up * 4.5 + np.where(i == 0, sat * .35, th * .9) + (n2 - .5) * 95).astype(np.float32), np.clip(np.where(i == 0, .42, .30) + gold * .6 * (.5 + n1), 0, 1).astype(np.float32))
# ---------------------------------------------------------------- 油纸伞：花枝、水珠、透光
def flower(A, x, y, S, ang, k=(1, 2)):
    for a in range(5): P = place(np.r_[bez((0, 0), (26, -10), (28, -44), (7, -46)), bez((7, -46), (0, -40), (0, -40), (-7, -46))[1:], bez((-7, -46), (-28, -44), (-26, -10), (0, 0))[1:]], x, y, ang + a * 2 * math.pi / 5, S); A.fill(P, k[0], .9, place(petal(34, 13), x, y, ang + a * 2 * math.pi / 5, S))
    A.dot(x, y, 5.5 * S, k[1], .8)
    for a in range(11): b = ang + a * 2 * math.pi / 11; r = 17 + 5 * (a % 3); A.line([(x, y), (x + r * S * math.cos(b), y + r * S * math.sin(b))], .8); A.dot(x + r * S * math.cos(b), y + r * S * math.sin(b), 1.9 * S, 3, .4)
def branch(A, P, w0, w1, k): P = np.asarray(P); d = np.gradient(P, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-6)[:, None]; W = np.linspace(w0, w1, len(P))[:, None]; A.fill(np.r_[P + n * W, (P - n * W)[::-1]], k, .7)
RIB = 90.0
def umbrella():
    r = rnd(31); A = Art()
    for x0, y0, z, f in ((330, 560, 1.15, 1), (1010, 330, 1.15, -1), (1560, 590, 1.2, 1), (2120, 350, 1.15, -1), (2560, 640, 1.1, 1)):
        M = bez((-330, 70), (-150, 40), (40, 70), (330, -120), 40); Bs = [(M, 8.5, 1.2)]
        for t, dx, dy, w in ((.18, 70, -120, 3.4), (.36, 150, -96, 3.6), (.52, 120, 74, 3.2), (.66, 60, -118, 3.0), (.80, 104, 46, 2.4)): c = M[int(t * 39)]; Bs.append((bez(c, (c[0] + dx * .3, c[1] + dy * .15), (c[0] + dx * .6, c[1] + dy * .8), (c[0] + dx, c[1] + dy), 22), w, .7))
        FL = []
        for P, a, b in Bs:
            P = np.c_[x0 + P[:, 0] * f * z, y0 + P[:, 1] * z]; branch(A, P, a, b, 4); L = np.hypot(*(P[-1] - P[0])); n = max(3, int(L / 46))
            for j in range(n): t = (j + .75) / n; x, y = P[int(min(t, 1) * (len(P) - 1))]; FL.append((x + r.uniform(-9, 9), y + r.uniform(-15, 9), t))
        for x, y, t in FL:
            u = r.random()
            if u < .60: flower(A, x, y, r.uniform(.50, .80) * z, r.uniform(0, 6), ((1, 3), (2, 3), (1, 3), (5, 3))[r.integers(4)])
            else: A.dot(x, y, r.uniform(4.5, 8), (2, 5, 5)[r.integers(3)], .8)
    base = [(0, 0, 0), (.98, .80, .80), (.95, .46, .52), (.95, .62, .12), (.080, .032, .022), (.80, .12, .20)]; hi = [(0, 0, 0), (1.0, .95, .93), (1.0, .70, .72), (1.0, .80, .25), (.12, .05, .035), (.95, .30, .35)]; c, ln, i = layers(A, base, hi, 6); m = gaussian_filter((i > 0).astype(np.float32), .8)
    fx = (XX / RIB) - np.floor(XX / RIB); dr = np.minimum(fx, 1 - fx) * RIB; n = fbm(HH, WW, 7, 3, 3); fb = fbm(HH, WW, 26, 8, 3, 7.0); big = fbm(HH, WW, 700, 5, 3)
    paper = ramp(YY / 760 + (big - .5) * .25, [(0, (.86, .115, .135)), (.30, (.92, .175, .185)), (.62, (.96, .33, .30)), (1, (.98, .55, .44))]) * (.88 + .16 * n + .12 * fb)[..., None]; ln2 = np.zeros((HH, 1), np.float32)
    for y, w in ((9, 6), (30, 1.6), (38, 1.6), (150, 1.4)): ln2 = np.maximum(ln2, np.clip(w / 2 + .5 - np.abs(YY - y), 0, 1))
    paper = lerp(paper, v3(.16, .020, .024), np.broadcast_to(ln2 * .85, (HH, WW))); ink = np.clip(ln * .8, 0, 1) * m; c = lerp(paper, lerp(c, v3(.62, .07, .13), ink * np.where(i == 4, 0, .62)), m * .96)
    rib = np.clip((3.6 - dr) / 1.4 + .5, 0, 1) * 1.0; glowr = np.exp(-(dr / 11) ** 2); c *= (1 - .34 * glowr)[..., None]; c = lerp(c, v3(.20, .040, .022), rib * .74); sag = -np.cos(fx * 2 * np.pi)
    dh = np.zeros((HH, WW), np.float32); dm = np.zeros((HH, WW), np.float32)
    for _ in range(1500):                                                              # 水珠
        x, y = r.uniform(0, TW), r.uniform(12, TH); R = (1.6 + 5.6 * r.random() ** 3) * (.6 + y / 900) * Q; X, Y = x * Q, y * Q; x0, x1, y0, y1 = int(max(0, X - R - 1)), int(min(WW, X + R + 2)), int(max(0, Y - R * 1.25 - 1)), int(min(HH, Y + R * 1.25 + 2)); yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.hypot(xx - X, (yy - Y) / 1.2) / R; k = np.sqrt(np.clip(1 - d * d, 0, 1)); dh[y0:y1, x0:x1] = np.maximum(dh[y0:y1, x0:x1], k * R / Q * .85); dm[y0:y1, x0:x1] = np.maximum(dm[y0:y1, x0:x1], np.clip((1 - d) * R, 0, 1))
    c *= (1 + .20 * dm)[..., None]; h = rib * 3.0 - sag * 5.0 + dh + n * .3; em = .22 + .40 * np.exp(-((YY - 330) / 240) ** 2) * (1 - .55 * glowr)
    return pack(np.clip(c, 0, 2), gaussian_filter(h.astype(np.float32), .9), np.clip(.16 + dm * .9, 0, 1).astype(np.float32), em.astype(np.float32)), (-2.2 * np.sin(np.pi * (np.arange(WW) / Q / RIB % 1))).astype(np.float32)
# ---------------------------------------------------------------- 故宫檐下：金瓦、椽头、斗拱、彩画
def eaves():
    A = Art(); P = 64.0; E = lambda x, y, w, h, k, lw=1.8, core=False: A.fill([(x - w / 2, y), (x + w / 2, y), (x + w / 2, y + h), (x - w / 2, y + h)], k, lw, [(x - w * .3, y + h * .2), (x + w * .3, y + h * .2), (x + w * .3, y + h * .8), (x - w * .3, y + h * .8)] if core else None)
    band = lambda y0, y1, k: A.di.rectangle(q([(0, y0), (TW, y1)]), fill=k)
    band(176, 236, 8); band(236, 250, 12); band(250, 300, 0); band(300, 366, 8); band(366, 404, 0); band(404, 566, 3); A.line([(0, 236), (TW, 236)], 2); A.line([(0, 250), (TW, 250)], 2)
    n = int(TW / 50) + 2
    for i in range(n):                                                                 # 飞椽、檐椽
        x = i * 50; A.di.polygon(q([(x - 15, 284), (x + 15, 284), (x + 13, 322), (x - 13, 322)]), fill=7); E(x, 256, 32, 32, 4, 2.4, True); [A.fill(place(petal(12, 5.5, .3), x, 272, a * math.pi / 2, 1), 9, .8) for a in range(4)]
        A.di.polygon(q([(x - 14, 342), (x + 14, 342), (x + 12, 404), (x - 12, 404)]), fill=7); A.dot(x, 340, 18, 5, 2.4); A.dot(x, 340, 12.5, 6, 1.0); A.dot(x, 340, 9.5, 10, .8); A.dot(x, 340, 5, 5, 1.2)
    A.di.rectangle(q([(0, 404), (TW, 428)]), fill=5); A.line([(0, 405), (TW, 405)], 2.6); A.line([(0, 428), (TW, 428)], 2.6)
    for i in range(int(TW / 44) + 1): A.curl(i * 44 + 10, 416, 7, 0, 1, 1.8); A.curl(i * 44 + 32, 416, 7, math.pi, 1, 1.8)
    D = 156
    for i in range(int(TW / D) + 2):                                                   # 斗拱
        x = i * D; k, k2 = ((5, 4), (4, 5))[i % 2]; X = x + D / 2
        A.dot(X, 520, 15, 9, 2); A.dot(X, 520, 9, 12, 1.4); [A.fill(place(petal(44, 11, .2), X + t * 6, 506, t * .42, 1 - abs(t) * .22), 9, 1.2) for t in (-1.6, 1.6, -.8, .8, 0)]
        def arm(y, w, h, k): c = bez((w / 2, y + h * .40), (w / 2, y + h * .8), (w / 2 - 9, y + h), (w / 2 - 24, y + h), 8); Z = np.r_[[(-w / 2, y), (w / 2, y)], c, (c * [-1, 1])[::-1]] + [x, 0]; A.fill(Z, k, 2.6, (Z - [x, y + h / 2]) * [.90, .30] + [x, y + h / 2]); A.line((np.r_[Z, Z[:1]] - [x, y + h / 2]) * [.93, .66] + [x, y + h / 2], .9)
        def blk(X, y, w, h, k): A.fill([(X - w / 2, y), (X + w / 2, y), (X + w / 2, y + h * .5), (X + w * .36, y + h), (X - w * .36, y + h), (X - w / 2, y + h * .5)], k, 2.0, [(X - w * .3, y + h * .2), (X + w * .3, y + h * .2), (X + w * .2, y + h * .7), (X - w * .2, y + h * .7)])
        arm(446, 142, 25, k); [blk(x + t * 62, 430, 27, 17, k2) for t in (-1, 0, 1)]; [blk(x + t * 42, 471, 27, 17, k2) for t in (-1, 1)]; arm(488, 100, 25, k); blk(x, 513, 62, 48, k2)
        A.fill(np.r_[[(x - 11, 440)], [(x + 11, 440)], bez((x + 11, 440), (x + 13, 476), (x + 15, 500), (x, 524), 10), bez((x, 524), (x - 15, 500), (x - 13, 476), (x - 11, 440), 10)], k2, 2.4, [(x - 5, 450), (x + 5, 450), (x + 5, 490), (x - 5, 490)])
    band(566, 588, 4); [A.line([(0, y), (TW, y)], 2.6) for y in (566, 588)]
    for i in range(int(TW / 60) + 1): A.fill(place(RUYI * [.17, .16], i * 60 + 30, 578, 0, 1), 11, 1.0)
    band(588, 860, 5); band(588, 600, 12); A.line([(0, 600), (TW, 600)], 2.4); C = 620
    for i in range(-1, int(TW / C) + 2):                                               # 额枋彩画
        x = i * C + 110; vm = 700; Z = [(x - 236, vm), (x - 206, vm - 34), (x - 222, vm - 60), (x - 190, vm - 84), (x + 190, vm - 84), (x + 222, vm - 60), (x + 206, vm - 34), (x + 236, vm), (x + 206, vm + 34), (x + 222, vm + 60), (x + 190, vm + 84), (x - 190, vm + 84), (x - 222, vm + 60), (x - 206, vm + 34)]; g = i % 2 == 0
        for s_, k_ in ((1.0, 6), (.965, 4 if g else 5)): A.fill((np.array(Z) - [x, vm]) * [s_, s_ - .03 * (s_ < 1)] + [x, vm], k_, 2.6)
        A.lotus(x, vm + 34, .92, 0, (9, 6, 12))
        for t in (-1, 1): A.line(bez((x + t * 62, vm + 30), (x + t * 100, vm + 64), (x + t * 130, vm - 50), (x + t * 178, vm - 8), 20), 4); A.curl(x + t * 178, vm - 8, 20, 0 if t < 0 else math.pi, 1, 3.2); A.curl(x + t * 112, vm + 22, 17, 0 if t > 0 else math.pi, -1, 2.8); [A.leafy(x + t * u, vm + v, a * t, .62, 11 if g else 10, t) for u, v, a in ((92, 22, 2.4), (124, -8, .6), (150, -24, 2.6))]
        X = x + C / 2; [A.dot(X, vm, r_, k_, 2.2) for r_, k_ in ((66, 4), )]
        for R_, m_, w_, k_ in ((62, 12, 17, 6), (46, 10, 15, 10), (32, 8, 12, 12)): [A.fill(place(petal(R_, w_, .55), X, vm, a * 2 * math.pi / m_, 1), k_, 1.5, place(petal(R_ * .7, w_ * .5, .5), X, vm, a * 2 * math.pi / m_, 1)) for a in range(m_)]
        A.dot(X, vm, 10, 9, 2)
    for i in range(int(TW / P) + 2):                                                   # 滴水、瓦当
        x = i * P; Z = np.r_[[(x - 25, 172), (x + 25, 172)], bez((x + 25, 172), (x + 27, 200), (x + 16, 210), (x, 230), 10), bez((x, 230), (x - 16, 210), (x - 27, 200), (x - 25, 172), 10)]; A.fill(Z, 1, 2.0, (Z - [x, 196]) * .6 + [x, 196]); A.curl(x + 1, 198, 7, 0, 1, 1.6); A.curl(x - 1, 198, 7, 0, -1, 1.6)
    for i in range(int(TW / P) + 2): x = (i + .5) * P; A.dot(x, 192, 25, 1, 2.4); A.dot(x, 192, 19, 2, 1.6); A.curl(x + 9, 193, 10, 0, 1, 2.0, 1.3); A.curl(x - 5, 190, 6, math.pi, 1, 1.6, 1.2); A.dot(x, 184, 1.8, 2, .6)
    base = [(.016, .016, .022), (.86, .42, .022), (.98, .58, .070), (.34, .020, .012), (.008, .20, .105), (.010, .055, .36), (.80, .78, .66), (.004, .055, .036), (.070, .010, .010), (.94, .58, .14), (.14, .42, .76), (.20, .58, .30), (.62, .050, .020)]; hi = [(.02, .02, .03), (1.0, .60, .080), (1.0, .72, .18), (.50, .035, .02), (.030, .40, .21), (.035, .17, .66), (.98, .95, .85), (.01, .10, .06), (.10, .014, .012), (1.0, .76, .28), (.36, .66, .92), (.46, .80, .48), (.86, .11, .040)]
    c, ln, i = layers(A, base, hi, 5); n = fbm(HH, WW, 90, 3, 4); g = fbm(HH, WW, 5, 6, 2); r = rnd(2); w = 21.5; L = 88.0; xi = np.floor(XX / P).astype(int); xc = XX - (xi + .5) * P; cyl = np.abs(xc) < w; ar = np.sqrt(np.maximum(1 - (xc / w) ** 2, 0)); T1 = r.random((60, 60)).astype(np.float32); T2 = r.random((60, 60)).astype(np.float32); lip = (YY + 60 - 9 * (1 - ar)) / L; fl = lip - np.floor(lip); yj = np.floor(lip).astype(int); gd = np.abs(np.abs(xc) - P / 2) / (P / 2 - w); y2 = (YY + 20) / 30 - .5 * np.cos(np.clip(gd, 0, 1) * np.pi / 2); f2 = y2 - np.floor(y2); j2 = np.floor(y2).astype(int)
    th = np.where(cyl, ar * 25 + 12 - (1 - fl) * 4, f2 * 5 - 8 * np.cos(np.clip(gd, 0, 1) * np.pi / 2)); k = np.where(cyl, T1[np.clip(yj, 0, 59), xi % 60], T2[np.clip(j2, 0, 59), xi % 60]); tc = ramp(.12 + .60 * k + .35 * (n - .5), [(0, (.68, .235, .008)), (.35, (.88, .37, .012)), (.7, (.97, .50, .028)), (1, (1.0, .62, .080))]); tc = np.where(cyl[..., None], tc, tc * v3(.42, .34, .32)); tc *= (1 - .85 * np.exp(-((np.abs(xc) - w - .5) / 3.2) ** 2))[..., None] * np.where(cyl, 1 - .78 * np.exp(-(fl / .045) ** 2), 1 - .65 * np.exp(-(f2 / .10) ** 2))[..., None]
    up = (YY < 176) & (i == 0) | (YY < 168); c = np.where(up[..., None], tc, c * (.86 + .20 * g)[..., None]); ln = np.where(up, 0, ln); met = np.clip(ln * 1.4, 0, 1) * (YY > 234); c = lerp(c, v3(.96, .62, .20), met * .95); c = lerp(c, v3(.42, .15, .010), np.clip(ln * 1.2, 0, 1) * (YY <= 234) * .85)
    sh = np.where(YY > 233, 1 - .62 * np.exp(-((YY - 236) / 62) ** 2) - .30 * np.exp(-((YY - 372) / 34) ** 2), 1.0); c *= sh[..., None]; rel = gaussian_filter((i > 0).astype(np.float32) * np.isin(i, (3, 7, 8), invert=True), 2.2)
    return pack(c, np.where(up, gaussian_filter(th.astype(np.float32), .9), rel * 7 - ln * 1.6 + (n - .5) * 4).astype(np.float32), np.where(up, np.where(cyl, 1.0, .3), np.where(YY <= 234, .9, .16 + met * .8)).astype(np.float32))
# ---------------------------------------------------------------- 敦煌藻井：连珠、卷草、团花、莲瓣，石青石绿土红，带剥落
def caisson():
    A = Art(); band = lambda y0, y1, k: A.di.rectangle(q([(0, y0), (TW, y1)]), fill=k); L = lambda *ys: [A.line([(0, y), (TW, y)], 2.4) for y in ys]
    def nest(P, ks, zs, c, lw=1.8):
        P = np.asarray(P, float)
        for z, k in zip(zs, ks): A.fill((P - c) * z + c, k, lw if z == 1 else 1.0)
    band(0, 16, 5); band(16, 66, 3); band(66, 78, 6); band(78, 176, 1); band(176, 188, 6); band(188, 276, 6); band(276, 288, 3); band(288, 344, 2); band(344, 356, 6); band(356, TH, 3); L(16, 66, 78, 176, 188, 276, 288, 344, 356)
    for i in range(int(TW / 44) + 2): x = i * 44; A.dot(x, 41, 17, 6, 2.0); A.dot(x, 41, 10, (1, 2, 4)[i % 3], 1.2); A.dot(x, 41, 3.5, 6, .8)
    x = np.linspace(-100, TW + 100, 1600); per = 236; f = lambda t: 127 + 24 * np.sin(t * 2 * math.pi / per); A.line(np.c_[x, f(x)], 5.0)                                                     # 忍冬卷草
    for i in range(-1, int(TW / (per / 2)) + 3):
        X = i * per / 2 + per / 4; up = 1 if i % 2 == 0 else -1; y0 = 127 + up * 3
        for j, (a, l, k) in enumerate(((-1.45, 40, 2), (1.45, 40, 2), (-.95, 46, 7), (.95, 46, 7), (-.45, 44, 4), (.45, 44, 4), (0, 44, 6))): A.fill(place(petal(l, 11, .30), X, y0 + up * 18, a if up > 0 else math.pi - a, 1), k, 1.5, place(petal(l * .6, 5, .3), X, y0 + up * 18, a if up > 0 else math.pi - a, 1))
        A.dot(X, y0 + up * 20, 6, 3, 1.4)
    for i in range(int(TW / 132) + 2):                                                 # 半团花上下相错
        for x, y, s in ((i * 132, 188, 1), (i * 132 + 66, 276, -1)):
            ks = ((1, 8, 6), (2, 7, 6), (4, 9, 6))[(i + (s < 0)) % 3]
            for R_, m, w, k in ((62, 7, 17, ks[0]), (45, 7, 13, ks[1]), (29, 5, 11, ks[2])):
                for j in range(m): a = math.pi * (j + .5) / m - math.pi / 2; A.fill(place(petal(R_, w, .62), x, y, (math.pi - a) if s > 0 else a, 1), k, 1.4)
            A.dot(x, y, 12, 4, 1.6)
    A.di.rectangle(q([(0, 276), (TW, 288)]), fill=3); A.dl.rectangle(q([(0, 279), (TW, 285)]), fill=0); A.di.rectangle(q([(0, 176), (TW, 188)]), fill=6); A.dl.rectangle(q([(0, 179), (TW, 185)]), fill=0); L(176, 188, 276, 288)
    for i in range(int(TW / 64) + 2): x = i * 64; nest([(x - 30, 316), (x, 292), (x + 30, 316), (x, 340)], ((4, 6, 3), (3, 6, 1))[i % 2], (1, .66, .34), (x, 316)); A.dot(x + 32, 299, 4, 6, 1.0); A.dot(x + 32, 333, 4, 6, 1.0)
    W_ = 214.0
    for lay, (y0, h, off, sets) in enumerate(((372, 300, .5, ((2, 7, 10, 6), (5, 3, 4, 9))), (400, 330, 0, ((1, 8, 11, 6), (3, 4, 9, 6))))):                                                   # 大莲瓣：四层晕染
        for i in range(-1, int(TW / W_) + 2):
            X = (i + off) * W_; ks = sets[i % 2]; w = W_ * (.50 if lay else .53); P = np.r_[bez((-w, h), (-w * 1.06, h * .42), (-w * .62, h * .16), (0, 0), 20), bez((0, 0), (w * .62, h * .16), (w * 1.06, h * .42), (w, h), 20)] + [X, y0]
            nest(P, ks, (1, .84, .66, .46), (X, y0 + h * 1.02), 3.0)
            for a in (-.9, -.45, 0, .45, .9): A.fill(place(petal(58 - 14 * abs(a), 13, .35), X, y0 + h * .88, a, 1), (3, 1, 4)[int(abs(a) * 2.3) % 3], 1.4)
            A.dot(X, y0 + h * .88, 9, 6, 1.4)
    base = [(.30, .10, .045), (.030, .135, .32), (.055, .27, .20), (.40, .070, .035), (.62, .30, .075), (.050, .030, .028), (.74, .64, .47), (.17, .46, .34), (.12, .33, .55), (.76, .50, .22), (.38, .62, .48), (.36, .56, .68)]; hi = [(.36, .13, .06), (.06, .22, .46), (.10, .38, .29), (.52, .11, .05), (.74, .40, .12), (.07, .04, .04), (.84, .76, .60), (.27, .57, .44), (.20, .44, .66), (.86, .62, .32), (.50, .72, .58), (.50, .68, .78)]
    c, ln, i = layers(A, base, hi, 10); n1 = fbm(HH, WW, 7, 3, 3); n2 = fbm(HH, WW, 120, 12, 6); n3 = fbm(HH, WW, 520, 21, 4); c = lerp(c, v3(.075, .032, .024), np.clip(ln * 1.1, 0, 1) * .86); c *= (.74 + .34 * n1 + .22 * n3)[..., None]
    fl = np.clip((n2 * .72 + n1 * .28 - .592) * 20, 0, 1); wash = np.clip((n3 * .6 + n2 * .4 - .47) * 3.0, 0, 1) * .30; c = lerp(c, v3(.62, .49, .345) * (.84 + .3 * n1)[..., None], wash); c = lerp(c, v3(.66, .52, .37) * (.80 + .36 * n1)[..., None], fl * .82)
    cr = np.abs(fbm(HH, WW, 150, 31, 5) - .5); ck = np.clip(1 - cr / .0045, 0, 1) * np.clip((n3 - .42) * 6, 0, 1); c *= (1 - .55 * ck)[..., None]
    return pack(c, (gaussian_filter(1 - fl, 1.6) * 3.4 + n1 * .9 - ck * 2.0 + (n3 - .5) * 30).astype(np.float32), np.full((HH, WW), .04, np.float32))
# ---------------------------------------------------------------- 铜活字：千字文，字块起伏如浪
TEXT = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結爲霜金生麗水玉出崑岡劍號巨闕珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字乃服衣裳推位讓國有虞陶唐弔民伐罪周發殷湯坐朝問道垂拱平章愛育黎首臣伏戎羌遐邇壹體率賓歸王鳴鳳在樹白駒食場化被草木賴及萬方"
PT, GL = 78.0, 128
def glyphs():
    f = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", 104, index=3); o = np.zeros((len(TEXT), GL, GL), np.float32)
    for i, ch in enumerate(TEXT): m = Image.new("L", (GL, GL), 0); ImageDraw.Draw(m).text((GL / 2, GL / 2), ch, font=f, fill=255, anchor="mm"); o[i] = gaussian_filter(tonp(m), .9)
    return o, np.stack([gaussian_filter(k, 2.0) for k in o])
@njit(parallel=True, fastmath=True, cache=True)
def _type(G, GB, noise, HH, WW, Q, P, t, r, g, b, h, gl, tilt):
    n = G.shape[0]; S = G.shape[1]
    for y in prange(HH):
        for x in range(WW):
            u = x / Q; v = y / Q - 30.0; i = int(u // P); j0 = int(v // P); fu = u - i * P; top = False; face = 0.0; H_ = 0.0; jj = j0; fv = 0.0; gap = 2.0; side = False
            for j in (j0 + 1, j0):
                a = i * .33 + j * .52 - t * 2.3; w = math.sin(a) * .5 + .5; w2 = math.sin(i * .21 - j * .30 + t * 1.5 + 1.3) * .5 + .5; H_ = 54 * (w ** 1.6 * .72 + w2 ** 2 * .28); s = H_ * tilt; lo = j * P + gap - s; hi = (j + 1) * P - gap - s
                if v >= lo and v < hi: top = True; jj = j; fv = v - lo; break
                if v >= hi and v < (j + 1) * P - gap: side = True; jj = j; fv = (v - hi) / max(s, 1e-3); break
            if v < 0: k = .55 + .45 * math.exp(-((v + 14) / 9) ** 2); r[y, x] = .60 * k; g[y, x] = .345 * k; b[y, x] = .120 * k; h[y, x] = 9 * math.exp(-((v + 14) / 9) ** 2); gl[y, x] = .8; continue
            if fu < gap or fu > P - gap or not (top or side): r[y, x] = .012; g[y, x] = .008; b[y, x] = .006; h[y, x] = -6; gl[y, x] = 0; continue
            nz = noise[y, x]; c = (i * 7 + jj * 11 + (i * jj) % 5) % n; red = ((i * 37 + jj * 53) % 17) == 0
            if side: k = (.26 - .16 * fv) * (.8 + .4 * nz); r[y, x] = .62 * k; g[y, x] = .34 * k; b[y, x] = .125 * k; h[y, x] = -3 * fv; gl[y, x] = .25; continue
            sz = P - 2 * gap; p = (fu - gap) / sz * S; q = fv / sz * S; pi = min(max(int(p), 0), S - 2); qi = min(max(int(q), 0), S - 2); a = p - pi; e = q - qi; m = (G[c, qi, pi] * (1 - a) + G[c, qi, pi + 1] * a) * (1 - e) + (G[c, qi + 1, pi] * (1 - a) + G[c, qi + 1, pi + 1] * a) * e; mb = (GB[c, qi, pi] * (1 - a) + GB[c, qi, pi + 1] * a) * (1 - e) + (GB[c, qi + 1, pi] * (1 - a) + GB[c, qi + 1, pi + 1] * a) * e
            ed = min(min(fu - gap, P - gap - fu), min(fv, sz - fv)); bev = min(1.0, ed / 3.0); li = .34 + .66 * (H_ / 54); bs = li * (.70 + .5 * nz) * (1 - m) * .62 + li * m * 1.25
            if red: r[y, x] = (.34 * (1 - m) + .80 * m) * (li + .15); g[y, x] = (.030 * (1 - m) + .070 * m) * (li + .15); b[y, x] = (.018 * (1 - m) + .030 * m) * (li + .15)
            else: r[y, x] = .66 * bs; g[y, x] = .365 * bs; b[y, x] = .130 * bs
            h[y, x] = bev * 3.0 + mb * 5.0 + nz * .5; gl[y, x] = (.35 + .65 * m) * (.7 + .5 * nz)
class Type:
    def __init__(s): s.G, s.GB = glyphs(); s.n = fbm(HH, WW, 5, 3, 3); s.a = [np.zeros((HH, WW), np.float32) for _ in range(5)]
    def tex(s, t): _type(s.G, s.GB, s.n, HH, WW, Q, PT, t, *s.a, .62); return dict(zip(("r", "g", "b", "h", "gl"), s.a))
