"""天坛祈年殿：按真实比例的旋转体建模（三重蓝瓦檐、鎏金宝顶），立在汉白玉圆台上。圆台随弧线转动，等于镜头绕殿而行。"""
import math
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from arc import *
from pen import *
import live
# 剖面：（部位, 起点半径, 起点高, 终点半径, 终点高, 弯度）。单位米；部位 0 柱墙 1 彩画 2 斗拱 3 椽底 4 瓦头 5 瓦面 6 围脊 7 宝顶
def tier(rw, z0, z1, z2, re, ze, rt, zt, sag): return [(1 if z0 > 1 else 0, rw, z0, rw, z1, 0), (1, rw + .05, z1, rw + .05, z2, 0), (2, rw + .1, z2, rw + 1.9, z2 + 1.05, .12), (3, rw + 1.9, z2 + 1.05, re - .05, ze, 0), (4, re, ze, re + .05, ze + .36, 0), (5, re + .05, ze + .36, rt, zt, sag), (6, rt + .25, zt - .05, rt + .1, zt + .55, 0)]
PROF = tier(12.2, 0, 6.0, 7.3, 17.0, 9.0, 10.5, 13.7, -.55) + tier(10.2, 14.2, 15.0, 16.0, 14.2, 17.6, 8.2, 21.7, -.50) + tier(7.9, 22.2, 22.9, 23.8, 11.8, 25.2, .95, 33.0, -1.15)[:-1] + [(7, .95, 32.9, 1.25, 33.5, 0), (7, 1.25, 33.5, .75, 33.9, 0), (7, .75, 33.9, 1.45, 34.8, .25), (7, 1.45, 34.8, .55, 36.0, .30), (7, .55, 36.0, .02, 36.9, 0)]
EAVE = np.array([(17.0, 9.0), (17.0, 9.0), (14.2, 17.6), (11.8, 25.2), (11.8, 60.0)], np.float64)
@njit(fastmath=True, cache=True)
def _gbuf(P, W, H, s, cx, y0, al, S):
    G = np.zeros((H, W, 6), np.float32); G[..., 0] = -1; Z = np.full((H, W), -1e9, np.float32); ca, sa = math.cos(al), math.sin(al); k = s * S; tierno = 0
    for q in range(P.shape[0]):
        pid, r0, z0, r1, z1, sag = P[q]; L = math.hypot(r1 - r0, z1 - z0) + abs(sag); n = max(3, int(L * k * 2.4)); tierno += 1 if pid == 0 or (pid == 1 and P[q - 1, 0] == 6) else 0
        for i in range(n + 1):
            t = i / n; b = 4 * t * (1 - t) * sag; dx, dz = r1 - r0, z1 - z0; m = math.hypot(dx, dz) + 1e-9; nx, nz = dz / m, -dx / m; r = r0 + dx * t + nx * b * 1.0; z = z0 + dz * t + nz * b; db = 4 * (1 - 2 * t) * sag; tx, tz = dx + nx * db, dz + nz * db; m2 = math.hypot(tx, tz) + 1e-9; nr, nn = tz / m2, -tx / m2; M = max(8, int(abs(r) * k * math.pi * 1.5))
            for j in range(M + 1):
                ph = -1.62 + 3.24 * j / M; X = cx * S + k * r * math.sin(ph); Y = y0 * S - k * (z * ca + r * math.cos(ph) * sa); d = r * math.cos(ph) * ca - z * sa; x = int(X); y = int(Y)
                if 0 <= x < W and 0 <= y < H and d > Z[y, x]:
                    if nr * math.cos(ph) * ca - nn * sa < -.02: continue
                    Z[y, x] = d; G[y, x, 0] = pid; G[y, x, 1] = ph; G[y, x, 2] = t; G[y, x, 3] = z; G[y, x, 4] = r; G[y, x, 5] = tierno * 10 + 0
                    Z[y, x] = d
    return G
@njit(fastmath=True, inline="always")
def _n2(N, x, y): h, w = N.shape; i = int(math.floor(x)) % w; j = int(math.floor(y)) % h; return N[j, i]
@njit(parallel=True, fastmath=True, cache=True)
def _paint(G, P, N, W, H, al, rot, L, Lc, Ac, S, EA):
    o = np.zeros((H // S, W // S, 4), np.float32); ca, sa = math.cos(al), math.sin(al); az = math.atan2(L[0], L[2]); tel = -L[1] / math.sqrt(L[0] ** 2 + L[2] ** 2)
    for y in prange(H // S):
        for x in range(W // S):
            for sy in range(S):
                for sx in range(S):
                    g = G[y * S + sy, x * S + sx]; pid = int(g[0])
                    if pid < 0: continue
                    ph, t, z, r = g[1], g[2], g[3], g[4]; tn = int(g[5] / 10); a = ph + rot; u = a * r                       # u：弧长（米）
                    c0 = 0.0; c1 = 0.0; c2 = 0.0; gls = 0.0; nph = 0.0; nup = 0.0; ao = 1.0; met = 0.0; fo = max(0.0, math.cos(ph)); nz_ = _n2(N, a * 900, z * 60); nz2 = _n2(N, a * 160 + 77, z * 9)
                    # 剖面法线
                    nr = 1.0; nn = 0.0
                    if pid == 5:
                        cnt = (0.0, 132.0, 108.0, 84.0)[tn]; p = a * cnt / (2 * math.pi); f = p - math.floor(p); w = min(1.0, fo * 2.2); d = (f - .5) / .30; tube = abs(d) < 1; j = (1 - t) * (0.0, 9.5, 9.0, 13.0)[tn] / .42; fj = j - math.floor(j); v = .80 + .38 * _n2(N, math.floor(p) * 7.3, math.floor(j) * 5.1) - .18 * nz2
                        if tube: nph = d * .85 * w; c0, c1, c2 = .016 * v, .040 * v, .175 * v; ao = 1 - .5 * abs(d) ** 3 * w; ao *= 1 - .45 * math.exp(-(fj / .10) ** 2) * w
                        else: c0, c1, c2 = .006, .012, .050; ao = 1 - .62 * w
                        gls = 1.0
                        sl = (0.0, .78, .80, .62 + .55 * t)[tn]; nr = math.sin(sl); nn = math.cos(sl)
                    elif pid == 4: p = a * (0.0, 132.0, 108.0, 84.0)[tn] / (2 * math.pi); f = abs(p - math.floor(p) - .5) * 2; dd = (f / .74) ** 2 + ((t - .55) / .45) ** 2; k = 1.0 if dd < 1 else .30; c0, c1, c2 = .030 * k, .075 * k, .26 * k; gls = .6; nr = 1.0; nn = 0.0
                    elif pid == 3: p = a * (0.0, 132.0, 108.0, 84.0)[tn] / (2 * math.pi) * 1.0; f = abs(p - math.floor(p) - .5) * 2; k = 1.0 if f < .56 else .12; q = 1.0 if t > .90 else 0.0; c0, c1, c2 = (.012 * k, .150 * k, .085 * k) if q < .5 else (.55 * k, .34 * k, .08 * k); nr = .12; nn = -.99; ao = .40 + .5 * t
                    elif pid == 2:
                        p = a * (0.0, 72.0, 60.0, 48.0)[tn] / (2 * math.pi); f = p - math.floor(p); b = abs(f - .5) * 2; rw = t * 3; i = int(rw); fr = rw - i; k = b < .30 + .22 * i; cl = (int(math.floor(p)) + i) % 2; edge = abs(b - (.30 + .22 * i)) < .07 or fr < .14
                        if k: c0, c1, c2 = (.012, .060, .30) if cl else (.010, .20, .11)
                        else: c0, c1, c2 = .16, .018, .012
                        if edge and k: c0, c1, c2 = .72, .46, .13; met = .6
                        nr = .80; nn = -.60; ao = (.42 + .42 * (1 - abs(2 * fr - 1))) * (1.0 if k else .5)
                    elif pid == 1:
                        cnt = (0.0, 28.0, 24.0, 20.0)[tn]; p = a * cnt / (2 * math.pi); f = p - math.floor(p); b = t; blue = int(math.floor(p)) % 2 == 0; c0, c1, c2 = (.012, .050, .27) if blue else (.010, .17, .10); X = (f - .5) * 2; Y = (b - .5) * 2; q = X * X * 1.6 + Y * Y * 1.2; sc = math.sin(X * 11 + 3 * math.sin(Y * 5)) * math.cos(Y * 8 + 2 * math.cos(X * 7))
                        if q < .52 and sc > .12: c0, c1, c2 = .78, .50, .14; met = .7
                        if abs(q - .62) < .07 or b < .10 or b > .90 or abs(X) > .94: c0, c1, c2 = .74, .47, .13; met = .6
                        if tn > 1 and .10 < b < .10: c0 = .3
                    elif pid == 0:
                        cnt = 28.0; p = a * cnt / (2 * math.pi); f = (p - math.floor(p) - .5) * 2; col = abs(f) < .24
                        if col: nph = f / .24 * .9; c0, c1, c2 = .36, .030, .020; gls = .35
                        else: lx = abs(((f * 6) % 1) - .5); ly = abs(((z * 2.2) % 1) - .5); la = lx < .16 or ly < .16; c0, c1, c2 = (.30, .040, .022) if la else (.030, .012, .010); ao = .85 if la else .5
                    elif pid == 6: c0, c1, c2 = (.030, .070, .24) if t < .7 else (.70, .44, .12); gls = .6; met = 0.0 if t < .7 else .6
                    else: c0, c1, c2 = 1.0, .66, .22; met = 1.0; gls = 1.0; nn = (P[0, 0] * 0 + (t - .5) * .8); nr = math.sqrt(max(0.0, 1 - nn * nn))
                    # 法线转到画面坐标
                    m = math.sqrt(nr * nr + nn * nn); nr /= m; nn /= m; sp_, cp = math.sin(ph), math.cos(ph); nx = nr * sp_ + nph * cp; nf = nr * cp - nph * sp_; m = 1 / math.sqrt(nx * nx + nf * nf + nn * nn); nx *= m; nf *= m; nu = nn * m; up = nf * sa + nu * ca; vz = nf * ca - nu * sa; ndl = nx * L[0] - up * L[1] + vz * L[2]
                    # 上层屋檐落下来的影子
                    sh = 1.0
                    if pid in (0, 1, 2, 3): re, ze = EA[tn, 0], EA[tn, 1]; dc = max(.12, math.cos(ph - az)); sh = min(1.0, max(0.0, ((ze - (re - r) * tel / dc) - z) / .22 + .5)); sh *= 1.0 if math.cos(ph - az) > .05 else 0.0
                    if pid == 5 and tn < 3: re, ze = EA[tn + 1, 0], EA[tn + 1, 1]; dc = max(.12, math.cos(ph - az)); sh = min(1.0, max(0.0, ((ze - (re - r) * tel / dc) - z) / .30 + .5)) if re > r else 1.0
                    w = max(0.0, ndl) * sh; hx, hy, hz = L[0], -L[1], L[2] + 1; m = 1 / math.sqrt(hx * hx + hy * hy + hz * hz); nh = max(0.0, (nx * hx + up * hy + vz * hz) * m); fr = .05 + .95 * (1 - max(0.0, vz)) ** 5; spc = gls * (nh ** 38 * .9 + nh ** 9 * .10) * sh; ry = 2 * vz * up; sky = max(0.0, ry + .25) * (.35 + .65 * min(1.0, fr * 3)) * gls * .30
                    am = (.34 + .42 * (.5 + .5 * up)) * ao; k = .84 + .30 * nz_; d0 = c0 * k; d1 = c1 * k; d2 = c2 * k; q = 1 - .75 * met
                    a0 = d0 * (w * Lc[0] * 1.45 * q + am * Ac[0]) + spc * Lc[0] * (1 - met + met * c0) + sky * Ac[0] * (1 - met + met * c0 * 2.6) + met * c0 * nh ** 14 * sh * 1.6; a1 = d1 * (w * Lc[1] * 1.45 * q + am * Ac[1]) + spc * Lc[1] * (1 - met + met * c1) + sky * Ac[1] * (1 - met + met * c1 * 2.6) + met * c1 * nh ** 14 * sh * 1.6; a2 = d2 * (w * Lc[2] * 1.45 * q + am * Ac[2]) + spc * Lc[2] * (1 - met + met * c2) + sky * Ac[2] * (1 - met + met * c2 * 2.6) + met * c2 * nh ** 14 * sh * 1.6
                    o[y, x, 0] += a0; o[y, x, 1] += a1; o[y, x, 2] += a2; o[y, x, 3] += 1
            n = S * S
            for c in range(4): o[y, x, c] /= n
    return o
# ---------------------------------------------------------------- 汉白玉圆台：栏板、望柱、须弥座、螭首，一层层往近处放大
def marble():
    h = canvas("L"); d = ImageDraw.Draw(h); dk = canvas("L"); dd = ImageDraw.Draw(dk); R = lambda x0, y0, x1, y1, v, D=d: D.rectangle(q([(x0, y0), (x1, y1)]), fill=int(v)); r = rnd(3)
    def base(y, H_):                                                                   # 须弥座
        for a, b, v in ((0, .10, 235), (.10, .15, 190), (.15, .30, 215), (.30, .38, 165), (.38, .66, 120), (.66, .74, 165), (.74, .88, 205), (.88, 1.0, 235)): R(0, y + a * H_, TW, y + b * H_, v)
        for i in range(int(TW / (H_ * .19)) + 2):                                      # 仰莲、覆莲
            x = i * H_ * .19
            for m, v in ((1, 250), (.62, 214)): d.polygon(q(place(petal(H_ * .15 * m, H_ * .098 * m, .62), x, y + .30 * H_ - H_ * .01 * (1 - m), 0, 1)), fill=v); d.polygon(q(place(petal(H_ * .14 * m, H_ * .098 * m, .62), x + H_ * .095, y + .74 * H_ + H_ * .01 * (1 - m), math.pi, 1)), fill=v - 6)
        for i in range(int(TW / (H_ * .9)) + 2):                                       # 束腰里的卷草
            x = i * H_ * .9; t = np.linspace(0, 2 * math.pi, 40); d.line(q(np.c_[x + t / (2 * math.pi) * H_ * .9, y + (.52 + .085 * np.sin(t)) * H_]), fill=190, width=int(H_ * .035 * Q)); [d.ellipse(q([(x + H_ * a - H_ * .05, y + H_ * b - H_ * .05), (x + H_ * a + H_ * .05, y + H_ * b + H_ * .05)]), fill=196) for a, b in ((.225, .50), (.675, .54))]
    def rail(y, H_, P):                                                                # 栏板、望柱
        R(0, y, TW, y + H_, 40); R(0, y, TW, y + H_, 255, dd)
        R(0, y + H_ * .16, TW, y + H_ * .30, 205); R(0, y + H_ * .52, TW, y + H_ * .94, 170); R(0, y + H_ * .94, TW, y + H_, 215); R(0, y + H_ * .16, TW, y + H_ * .30, 0, dd); R(0, y + H_ * .52, TW, y + H_, 0, dd)
        for i in range(int(TW / P) + 2):
            x = i * P; w = H_ * .20
            for a in (.33, .67): vx = x + P * a; d.polygon(q([(vx - H_ * .10, y + H_ * .30), (vx + H_ * .10, y + H_ * .30), (vx + H_ * .05, y + H_ * .40), (vx + H_ * .11, y + H_ * .52), (vx - H_ * .11, y + H_ * .52), (vx - H_ * .05, y + H_ * .40)]), fill=180); dd.polygon(q([(vx - H_ * .10, y + H_ * .30), (vx + H_ * .10, y + H_ * .30), (vx + H_ * .05, y + H_ * .40), (vx + H_ * .11, y + H_ * .52), (vx - H_ * .11, y + H_ * .52), (vx - H_ * .05, y + H_ * .40)]), fill=0)
            R(x + P * .16, y + H_ * .60, x + P * .84, y + H_ * .86, 140); R(x + P * .19, y + H_ * .635, x + P * .81, y + H_ * .825, 178)
            R(x - w / 2, y + H_ * .06, x + w / 2, y + H_, 235); R(x - w / 2, y + H_ * .06, x + w / 2, y + H_, 0, dd); d.rounded_rectangle(q([(x - w * .55, y - H_ * .22), (x + w * .55, y + H_ * .06)]), radius=int(w * .4 * Q), fill=255); dd.rounded_rectangle(q([(x - w * .55, y - H_ * .22), (x + w * .55, y + H_ * .06)]), radius=int(w * .4 * Q), fill=0)
            t = np.linspace(0, 12, 40); d.line(q(np.c_[x + w * .34 * np.sin(t), y - H_ * .19 + t / 12 * H_ * .22]), fill=205, width=int(1.6 * Q))
    def spout(y, s, P):                                                                # 螭首：探出来的石兽头，只留大形
        for i in range(int(TW / P) + 2):
            x = i * P; d.rounded_rectangle(q([(x - s * .34, y - s * .30), (x + s * .34, y + s * .20)]), radius=int(s * .16 * Q), fill=236); d.polygon(q([(x - s * .30, y - s * .26), (x - s * .44, y - s * .44), (x - s * .16, y - s * .32)]), fill=230); d.polygon(q([(x + s * .30, y - s * .26), (x + s * .44, y - s * .44), (x + s * .16, y - s * .32)]), fill=230); d.rounded_rectangle(q([(x - s * .22, y - s * .06), (x + s * .22, y + s * .44)]), radius=int(s * .13 * Q), fill=255); d.line(q([(x - s * .15, y + s * .28), (x + s * .15, y + s * .28)]), fill=205, width=int(s * .05 * Q))
    P1, P2, P3 = 104, 142, 190
    base(0, 128); spout(24, 30, P1); rail(146, 84, P2); base(230, 178); spout(262, 44, P2); rail(432, 116, P3); base(548, 250); spout(592, 62, P3)
    H = gaussian_filter(np.asarray(h, np.float32) / 255, 1.3); D = gaussian_filter(np.asarray(dk, np.float32) / 255, 1.0); n1 = fbm(HH, WW, 420, 3, 6); n2 = fbm(HH, WW, 26, 5, 4); n3 = fbm(HH, WW, 4, 7, 2); vein = np.exp(-(np.abs(fbm(HH, WW, 260, 9, 5, 1.6) - .5) / .010) ** 2); st = fbm(HH, WW, 240, 11, 4, .10); st = np.clip((st - .50) * 4, 0, 1)
    j = np.zeros((HH, WW), np.float32); S1 = (YY > 108); jx = np.abs((XX + 60) % 236 - 118) < .9; c = ramp(.15 + .55 * n1 + .35 * n2, [(0, (.42, .40, .37)), (.5, (.60, .585, .55)), (1, (.74, .725, .69))]) * (.86 + .24 * n3)[..., None]; c = lerp(c, v3(.34, .34, .35), vein * .30); c = lerp(c, v3(.20, .175, .145), st * .42 * (.4 + .9 * n2)); c *= np.where(jx, .66, 1)[..., None]; c = lerp(c, v3(.030, .028, .030), D * .92); low = 1 - gaussian_filter((H > .5).astype(np.float32), 4); c = lerp(c, v3(.16, .135, .11), low * .30 * n2)
    return pack(c.astype(np.float32), (H * 26 + n2 * 1.6 + n3 * .7 - vein * .4).astype(np.float32), np.full((HH, WW), .10, np.float32))
def rail_top(im, W, H, rot, P=118.0, h=36.0, tint=(.66, .635, .585), lit=1.0):
    """弧线上沿的石栏杆，先画进背景"""
    L = live.Layer(W, H, 4); k = W / 1920; R = R0 * k; pt = lambda u, up: ((lambda th, r: (W / 2 + math.sin(th) * r, Y0 * H + R - math.cos(th) * r))((u - TW / 2) / R0 - rot, R + up * k)); poly = lambda A, c: L.poly([pt(*v) for v in A], [x * lit for x in np.array(tint) * c]); box = lambda u0, u1, a, b, c: poly([(u0, a), (u1, a), (u1, b), (u0, b)], c)
    for i in range(int(TW / P) + 1):
        u = i * P; w = h * .21
        box(u, u + P, -8, h * .06, .92); box(u, u + P, h * .06, h * .46, .78); box(u, u + P, h * .43, h * .46, 1.12); box(u + P * .15, u + P * .85, h * .13, h * .38, .60); box(u + P * .17, u + P * .85, h * .13, h * .355, .84); [box(u + P * (.24 + .13 * j), u + P * (.24 + .13 * j) + h * .10, h * .19, h * .30, .98) for j in range(5)]
        for a in (.32, .68): v = u + P * a; poly([(v - h * .11, h * .46), (v + h * .11, h * .46), (v + h * .05, h * .57), (v + h * .10, h * .68), (v - h * .10, h * .68), (v - h * .05, h * .57)], .90); poly([(v + h * .03, h * .46), (v + h * .11, h * .46), (v + h * .05, h * .57), (v + h * .10, h * .68), (v + h * .03, h * .68)], .52)
        box(u, u + P, h * .68, h * .80, .98); box(u, u + P, h * .775, h * .80, 1.28); box(u, u + P, h * .68, h * .70, .55)
    for i in range(int(TW / P) + 2):
        u = i * P; w = h * .23; box(u - w / 2, u + w / 2, -8, h * .96, 1.02); box(u + w * .22, u + w / 2, -8, h * .96, .50); box(u - w / 2, u - w * .36, -8, h * .96, 1.25); box(u - w * .28, u + w * .12, h * .18, h * .78, .84); t = np.linspace(0, math.pi, 9); poly([(u - w * .52, h * .98)] + [(u - math.cos(a) * w * .54, h * 1.16 + math.sin(a) * h * .15) for a in t] + [(u + w * .52, h * .98)], 1.06); poly([(u + w * .16, h * .98)] + [(u - math.cos(a) * w * .54, h * 1.16 + math.sin(a) * h * .15) for a in t[5:]] + [(u + w * .52, h * .98)], .56); box(u - w * .58, u + w * .58, h * .95, h * 1.0, .82)
        for a in (.06, .14, .22): box(u - w * .42, u + w * .10, h * (1.0 + a), h * (1.0 + a) + h * .025, .78)
    m = np.asarray(L.m.resize((W, H), Image.BOX), np.float32)[..., None] / 255; c = np.asarray(L.g.resize((W, H), Image.BOX), np.float32) / 255; c = np.where(m > 0, c / np.maximum(m, 1e-3), 0); key = (W, H)
    if key not in _RT: _RT[key] = (.66 + .42 * fbm(H, int(W * 1.2), 30 * k, 18, 5) + .30 * (fbm(H, int(W * 1.2), 4 * k, 19, 2) - .5)).astype(np.float32)
    s_ = int(round((rot + .3) * R)) % int(W * .2); return im * (1 - m) + c * _RT[key][:, s_:s_ + W][..., None] * m * 1.5
_RT = {}
class Scene:
    def __init__(s): s.T = finish_tex(marble()); s.N = fbm(512, 512, 40, 3, 6); s.G = {}
    def hall(s, W, H, rot, L, Lc, Ac, S=4):
        if (W, H) not in s.G: k = W / 1920; s.P = np.array(PROF, np.float64); s.G[W, H] = _gbuf(s.P, W // 4 * S, H // 2 * S, 7.95 * k, W / 8, 306 * k, math.radians(8), S)
        G = s.G[W, H]; return _paint(G, s.P, s.N, G.shape[1], G.shape[0], math.radians(8), rot, L, Lc, Ac, S, EAVE)
    def frame(s, t, u, rot, W, H):
        l = np.array((-.74 + .10 * u, -.40, .54)); l /= np.linalg.norm(l); bg = live.skyscape(W, H, t, (.050, .120, .34), (.20, .36, .60), (1.02, .74, .50), (1.55, 1.14, .82), (.40, .42, .54), (1.3, .95, .62), sun=(-.05, .42), glow=.75, amt=.47, high=.28, scl=1.35, wind=.06, seed=67, asp=1.9, haze=.5)
        bg = live.ridgeline(bg, W, H, 33, .485, .035, (.30, .33, .32), .10, 260, 2.5); h = s.hall(W, H, rot * 3.0, l, np.array((1.10, .92, .70)), np.array((.62, .80, 1.10))); x0 = W // 2 - h.shape[1] // 2; a = h[..., 3:]; r = bg[:h.shape[0], x0:x0 + h.shape[1]]; hz = v3(.62, .60, .58); r[:] = r * (1 - a) + (h[..., :3] * .95 + hz * a * .035); bg = rail_top(bg, W, H, rot)
        o, cv, dep = ball(s.T, W, H, 2, rot=rot, L=tuple(l), Lc=(1.18, .97, .74), Ac=(.60, .78, 1.10), amb=.36, dif=1.22, soft=.03, spec=.25, shin=18, rim=.03, env=.03, mic=.05, shd=.92); o = focus(o, dep, cv, f0=230, f1=560, r=7.5, W=W); return tone(bg * (1 - cv[..., None]) + o, .60)
if __name__ == "__main__":
    import time; t0 = time.time(); s = Scene(); t1 = time.time(); im = s.frame(1.0, .5, 0.0, 1920, 804); t2 = time.time(); im = s.frame(1.0, .5, 0.0, 1920, 804); Image.fromarray(im.astype(np.uint8)).save("/tmp/hk1241/f_temple.png"); print(round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1))
