"""配乐：全部由代码合成。D 宫五声，每分钟 120 拍，一小节一个镜头。古筝、断奏弦乐、箫、大鼓、梆子、镲、锣。切点来自 film.py。用法 music.py 输出.wav"""
import sys, wave
import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt
import film
SR = 48000; B = film.BEAT / film.FPS; TL, TOT = film.timeline(); AT = {n: a / film.BEAT for n, a, _ in TL}; DUR = TOT / film.FPS; N = int(DUR * SR); T = np.arange(N) / SR; R = np.random.default_rng(3)
lp = lambda x, f, o=2: sosfilt(butter(o, f, "low", fs=SR, output="sos"), x)
hp = lambda x, f, o=2: sosfilt(butter(o, f, "high", fs=SR, output="sos"), x)
bp = lambda x, a, b, o=2: sosfilt(butter(o, [a, b], "band", fs=SR, output="sos"), x)
hz = lambda m: 440 * 2 ** ((m - 69) / 12); nz = lambda n: R.normal(0, 1, n); tt = lambda d: np.arange(int(d * SR)) / SR
class Bus:
    def __init__(s): s.x = np.zeros((2, N))
    def add(s, x, beat, g=1.0, pan=0.0, off=0.0):
        i = int((beat * B + off) * SR); x = x[-i:] if i < 0 else x; i = max(i, 0); n = min(len(x), N - i)
        if n > 0: s.x[0, i:i + n] += x[:n] * g * np.sqrt((1 - pan) / 2); s.x[1, i:i + n] += x[:n] * g * np.sqrt((1 + pan) / 2)
plk, pad, drm, wnd, fx, low = [Bus() for _ in range(6)]
# ---------------------------------------------------------------- 乐器
_pc = {}
def _pluck(m, d, bright, pos, bend=0.0):
    f = hz(m); n = int(d * SR); P = SR / f - .5; k = int(P); fr = P - k; e = R.uniform(-1, 1, k + 2); e = lfilter([bright], [1, bright - 1], e); q = max(1, int(k * pos)); e = e - np.r_[np.zeros(q), e[:-q]]; x = np.zeros(n); x[:len(e)] = e; r = .5 ** (1 / (f * d * .36)); a = np.zeros(k + 3); a[0] = 1; a[k] = -r * (1 - fr) * .5; a[k + 1] = -r * .5; a[k + 2] = -r * fr * .5; y = lfilter([1], a, x); t = np.arange(n) / SR
    w = np.exp(-t / (.75 if m >= 60 else 1.1)); y = y * w + lp(y, min(3.1 * f, 9000), 2) * (1 - w); w2 = .24 + .76 * np.exp(-t / .055); y = y * w2 + lp(y, min(3.6 * f, 7000), 2) * (1 - w2); y = y - .52 * bp(y, 2700, 4600, 1); c = R.uniform(5, 8) * np.exp(-t / .028) + bend * np.exp(-((t - .30) / .13) ** 2); y = np.interp(np.cumsum(2 ** (c / 1200)) - 1, np.arange(n), y); y *= np.clip(t / (.006 if m < 60 else .003), 0, 1)
    if m < 60: y = y - (y - lp(y, 1500, 1)) * .25
    return y / (np.abs(y).max() + 1e-9) * np.minimum(1, (n - np.arange(n)) / (.5 * SR))
def P(beat, m, g=.5, d=4.5, bright=.40, pan=None, off=0.0, bend=0.0):
    if g < .34 and d < 2.5: d, bright = d * .72, bright * (.62 + g)
    k = (m, round(d, 2), round(bright, 2), R.integers(3), bend)
    if k not in _pc: _pc[k] = _pluck(m, d, bright * .86, R.uniform(.13, .24), bend)
    plk.add(_pc[k], beat, g * R.uniform(.90, 1.0) * (.60 if m < 50 else .78 if m < 60 else 1.0), float(np.clip((m - 66) / 30, -.5, .5)) if pan is None else pan, off + (R.uniform(-.006, .006) if g < .5 else 0))
def trem(b0, b1, m, g=.22, rate=.062):                                                 # 轮指
    t, i = b0 * B, 0; b1 = b1 - .24
    while t < b1 * B - .02: P(0, m, g * .80 * 10 ** (R.uniform(-2.5, 1.5) / 20) * (1 if i % 4 == 0 else (.62, .76, .58)[i % 4 - 1]) * min(1, (b1 * B - t) / .25) * min(1, .45 + i * .06), 1.3, .36 + .10 * R.random(), .22, t + R.uniform(-.009, .009)); t += rate * (1.10 + .12 * np.sin(i * .9) + R.uniform(-.06, .06)); i += 1
def gliss(end, ms, step, g=.34): [P(end, m, g * (.6 + .4 * i / len(ms)), 3.0, .44, None, -step * (len(ms) - i)) for i, m in enumerate(ms)]
def string(m, d, a, r, br):
    t = tt(d); x = np.zeros(len(t))
    for _ in range(7): f = hz(m) * 2 ** (R.normal(0, 4.5) / 1200); v = 1 + .0017 * np.sin(2 * np.pi * (4.6 + R.random()) * t + R.random() * 6) * np.minimum(1, t / 2); x += 2 * ((np.cumsum(f * v) / SR + R.random()) % 1) - 1
    return hp(lp(x / 7, br, 2), 70) * np.minimum(1, t / a) ** 1.5 * np.minimum(1, (d - t) / r) ** 1.3
def chord(b0, b1, ms, g, a=.8, r=.9, br=1000, rise=0.0):
    for j, m in enumerate(ms):
        for z in (-1, 1): x = string(m + z * .05 * R.uniform(.4, 1), (b1 - b0) * B + r * .8, a * R.uniform(.9, 1.5), r, br * R.uniform(.92, 1.08)); x = x * 10 ** (np.linspace(-rise, 0, len(x)) / 20); pad.add(x, b0, g * (.40 if m < 50 else .31), float(np.clip((-.5, .45, -.2, .6, .1, -.6, .3)[j % 7] * .5 + z * (.12 if m < 50 else .42), -.9, .9)), R.uniform(0, .03))
def sub(b0, b1, m, g, a=.5, r=1.0): t = tt((b1 - b0) * B + r * .5); d = t[-1]; low.add((np.sin(2 * np.pi * hz(m) * t) + .28 * np.sin(4 * np.pi * hz(m) * t + .4)) * np.minimum(1, t / a) ** 1.4 * np.minimum(1, (d - t) / r) ** 1.4, b0, g)
def xiao(notes, g=.30, pan=-.18, op=(4200, 4200), sw=(0, 0)):
    """箫：notes 是（起拍、时值、音高），音头有一点滑音和气声"""
    for i, (b, l, m) in enumerate(notes):
        t = tt(l * B + .40); d = t[-1]; fl = lp(nz(len(t)), 3.0, 1); fl = fl / (np.abs(fl).max() + 1e-9); f = hz(m) * 2 ** ((-18 * np.exp(-np.maximum(t - .045, 0) / .07) + 8 * np.sin(2 * np.pi * 4.6 * t + 6 * fl) * np.clip((t - .35) / .5, 0, 1) + 5 * fl) / 1200); ph = 2 * np.pi * np.cumsum(f) / SR; u = np.maximum(t - .045, 0); e = np.minimum(1, u / .12) ** 1.3 * np.minimum(1, (d - t) / .36) ** 1.3 * (.84 + .20 * fl); x = np.sin(ph) + .20 * np.sin(2 * ph + .3) * (.7 + .5 * fl) + .10 * np.sin(3 * ph + 1) + .03 * np.sin(4 * ph + 2)
        ba = np.minimum(1, t / .03) * np.minimum(1, (d - t) / .25); br_ = bp(nz(len(t)), hz(m) * .95, hz(m) * 2.4, 1) * (.16 + .34 * np.exp(-t / .07)) + bp(nz(len(t)), 2200, 6500, 1) * (.035 + .08 * np.exp(-t / .05)); y = x * .78 * e + br_ * ba * (.8 + .4 * fl); wnd.add(lp(y, np.interp(i / max(1, len(notes) - 1), [0, 1], op), 1), b, g * 10 ** (np.interp(i / max(1, len(notes) - 1), [0, 1], sw) / 20), pan, -.045)
HITS = []
def taiko(beat, g=1.0, f1=50, dec=.55, pan=0.0, off=0.0):
    if g >= .4 and f1 < 80: HITS.append((beat * B + off, min(1.0, g)))
    t = tt(dec * 3.2); f = f1 * (1.24 + .40 * np.exp(-t / .030)); f = np.where(t < .09, f - f1 * .24 * t / .09, f1 * (1 + .40 * np.exp(-t / .030))); q_ = np.cumsum(f) / SR * 2 * np.pi; x = np.sin(q_) * np.exp(-t / dec) + .42 * np.sin(1.593 * q_ + .5) * np.exp(-t / (dec * .42)) + .24 * np.sin(2.136 * q_ + 1) * np.exp(-t / (dec * .28)) + .14 * np.sin(2.653 * q_) * np.exp(-t / (dec * .2)) + lp(nz(len(t)), 700) * np.exp(-t / .045) * .8 + bp(nz(len(t)), 800, 1800) * np.exp(-t / .013) * 1.15; drm.add(np.tanh(x * 1.4 * np.clip(t / .002, 0, 1)) * .9, beat, g, pan, off)
def rim(beat, g=.3, pan=.3, off=0.0): t = tt(.16); drm.add((np.sin(2 * np.pi * 830 * t) * np.exp(-t / .030) + .5 * np.sin(2 * np.pi * 1740 * t) * np.exp(-t / .018) + .5 * bp(nz(len(t)), 800, 5000) * np.exp(-t / .008)) * np.clip(t / .001, 0, 1) * .6, beat, g, pan, off)
def shk(beat, g=.1): t = tt(.12); drm.add(hp(nz(len(t)), 6000) * np.exp(-t / .026) * np.clip(t / .004, 0, 1), beat, g, .35)
def gong(beat, g=1.0, f=98.0, d=7.0):
    """锣：低频先到，800–3000 Hz 的金属声约 0.2 秒后散开"""
    t = tt(d); x = np.zeros(len(t))
    for i, r in enumerate((1.0, 1.47, 1.91, 2.36, 2.93, 3.38)): x += np.sin(2 * np.pi * np.cumsum(f * r * (1 + .0117 * np.clip(1 - t / .6, 0, 1) + .0020 * np.sin(2 * np.pi * (.7 + .31 * i) * t + i))) / SR + R.uniform(0, 6.28)) / (1 + .30 * i) * (1 if i in (0, 5) else .70 + .30 * np.exp(-t / .08)) * np.exp(-t / (2.4 * (1.25, .78, 1.05, .62, .88, .5)[i] / (1 + .12 * i)))
    y = np.zeros(len(t))
    for _ in range(46): h = R.uniform(760, 3300); y += np.sin(2 * np.pi * h * t + R.uniform(0, 6.28)) * R.uniform(.3, 1) * (900 / h) ** .7 * (1 + .5 * np.sin(2 * np.pi * R.uniform(.6, 3.5) * t + R.uniform(0, 6))) * (1 - np.exp(-t / R.uniform(.07, .22))) * np.exp(-t / R.uniform(.7, 1.7))
    y = y * np.where(t < .10, 1, np.exp(-(t - .10) / .36)); y = lp(y, 3500, 1) * np.exp(-t / .25) + lp(y, 1200, 2) * (1 - np.exp(-t / .25)); fx.add((x * .32 + y * .080 + bp(nz(len(t)), 900, 2600) * np.exp(-t / .02) * .25) * np.clip(t / .003, 0, 1) * np.minimum(1, (d - t) / 1.5), beat, g)
def bell(beat, m, g=.2, d=4.0, pan=.2):
    t = tt(d); fx.add(sum(a * np.sin(2 * np.pi * hz(m) * r * t + R.uniform(0, 6)) * np.exp(-t / c) for r, a, c in ((1, 1, 2.8), (2, .45, 1.7), (2.76, .32, 1.2), (3.6, .2, .8), (5.4, .15, .5))) * np.clip(t / .0015, 0, 1) * .5, beat, g, pan)
def spic(beat, m, g=.2, d=.17, br=2300, pan=0.0):                                       # 断奏弦乐
    k = ("s", m, round(d, 2), br, R.integers(3))
    if k not in _pc: t = tt(d + .12); x = sum(2 * ((hz(m) * 2 ** (R.normal(0, 6) / 1200) * t + R.random()) % 1) - 1 for _ in range(5)) / 5; x = lp(x, br, 2) + bp(nz(len(t)), 1600, 4200, 1) * np.exp(-t / .03) * .06; _pc[k] = hp(x, 90) * np.minimum(1, t / .024) ** 1.2 * np.exp(-np.maximum(t - d * .5, 0) / (d * .42))
    pad.add(_pc[k], beat, g * R.uniform(.9, 1.0), pan, R.uniform(.004, .013))
def bass(beat, m, g=.4, d=.155): t = tt(d + .1); f = hz(m); x = np.sin(2 * np.pi * f * t) + .45 * np.sin(4 * np.pi * f * t + .3) + .16 * np.sin(6 * np.pi * f * t); low.add(np.tanh(x * 1.3) * np.minimum(1, t / .006) * np.where(t < d, 1, np.exp(-(t - d) / .035)) * np.exp(-t / .30), beat, g)
def cha(beat, g=.3, d=.42, pan=.2):                                                    # 镲
    t = tt(d * 3); x = sum(np.sin(2 * np.pi * f * t + R.uniform(0, 6)) for f in R.uniform(2300, 9200, 26)) / 9 + hp(nz(len(t)), 4200) * .8; drm.add(lp(bp(x, 1700, 9000, 1), 7000, 1) * np.minimum(1, t / .002) * (np.exp(-t / (d * .72)) * .8 + np.exp(-t / .03) * .5) * .52, beat, g, pan)
def luo(beat, g=.3, f=620.0, d=.5): t = tt(d * 2.4); ph = 2 * np.pi * np.cumsum(f * 2 ** (35 / 1200 * (np.minimum(1, t / .12) ** .7 - 1) + .026 * (1 - np.exp(-t / .3)))) / SR; drm.add(sum(a * np.sin(r * ph + c) * np.exp(-t / (d * q)) for r, a, c, q in ((1, 1, 0, .55), (1.52, .62, 1, .34), (2.07, .42, 2, .42), (2.63, .34, .5, .20), (3.41, .26, 1.7, .26), (4.30, .16, .2, .12))) * np.minimum(1, t / .002) * .46 + bp(nz(len(t)), 1200, 3600) * np.exp(-t / .010) * .30, beat, g, -.25)   # 小锣，音往上扬
def strum(beat, ms, g=.5): [P(beat, m, g * (.72 + .28 * i / len(ms)), 2.6, .50, None, .011 * i) for i, m in enumerate(ms)]
def swell(end, l=1.5, g=.12): t = tt(l * B); u = t / t[-1]; fx.add((bp(nz(len(t)), 700, 2400) * (1 - u) + bp(nz(len(t)), 1800, 5200) * u) * u ** 2.4 * np.interp(u, [0, .97, 1], [1, 1, 0]), end - l, g)
X_, x_, g_ = 1.0, .65, .30
DA, DB = ((0, X_), (6, x_), (12, X_)), ((0, X_), (8, X_), (14, x_)); RA, RB = ((4, x_), (10, x_), (15, g_)), ((4, x_), (7, g_), (12, x_))
def bar(b, big=(), rm=(), g=1.0, r=.36, sh=0.0, thick=0.0, low=56):
    """一小节鼓：大鼓卡死在格子上，梆子的轻击略拖一点"""
    for st, v in big: taiko(b + st / 4, v * g, low, .30); (taiko(b + st / 4, v * g * thick, 44, .34), taiko(b + st / 4, v * g * thick * .6, 96, .14)) if thick else None
    for st, v in rm: rim(b + st / 4, v * r, .30, .009 if v < .5 else 0.0)
    if sh: [shk(b + st / 4, sh * (1 if st % 4 == 2 else .45)) for st in range(16)]
# ---------------------------------------------------------------- 谱
D2, E2, Fs2, G2, A2, B2, D3, E3, Fs3, A3, B3, D4, E4, Fs4, A4, B4, D5, E5, Fs5, A5, B5, D6 = 38, 40, 42, 43, 45, 47, 50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86
UP = [D4, E4, Fs4, A4, B4, D5, E5, Fs5, A5, B5, D6]; a0 = AT["ink"]
# 片头：山、雾、几声拨弦、一句箫；最后两拍鼓点领进来
chord(0, a0 + .6, (D2, A2, D3, A3), .44, 3.0, 1.0, 620); chord(4, a0 + .6, (E4, A4), .20, 2.6, 1.0, 900); sub(0, a0, D2, .20, 2.5, .8)
[P(b, m, g, 7.0, .36) for b, m, g in ((2.4, D4, .43), (5.0, A4, .40), (7.0, B4, .32), (9.0, Fs4, .35))]; P(2.4, D3, .30, 8.0, .22); xiao([(6.2, 1.7, A4), (7.9, 1.0, B4), (8.9, 2.6, D5)], .15)
gliss(a0, UP, .038, .34); swell(a0, 2.5, .12); [taiko(a0 - z / 4, v, 70, .24) for z, v in ((6, .22), (4, .30), (3, .36), (2, .46), (1, .56))]
# 主体：八分音符的低音脉冲，3-3-2 重音的古筝，鼓一层层加
CH = [("ink", (B2, Fs3, A3, D4), B2 - 12, (B3, D4, Fs4, B4, A4, Fs4, D4, A4)), ("cloisonne", (G2, D3, A3, B3), G2, (B3, D4, Fs4, B4, D5, B4, Fs4, A4)), ("eaves", (D3, Fs3, A3, E4), D2, (A3, D4, Fs4, A4, D5, A4, Fs4, E4)), ("wall", (A2, E3, A3, E4), A2 - 12, (A3, E4, A4, B4, E5, B4, A4, E4)), ("bridge", (B2, Fs3, B3, D4), B2 - 12, (B3, Fs4, B4, D5, Fs5, D5, B4, Fs4)), ("papercut", (G2, D3, B3, D4), G2, (B3, D4, A4, B4, E5, D5, B4, A4))]
LV = (.62, .70, .92, 1.0, .60, .92); ACC = (0, 3, 6, 8, 11, 14)
for i, (n, ch, bs, arp) in enumerate(CH):
    b = AT[n]; g = LV[i]; chord(b, b + 8, ch, .24 + .12 * g, .3, .5, 900 + 500 * g); nb = 1 if n == "papercut" else 2; calm = n in ("bridge", "papercut"); bs = bs if bs >= 33 else bs + 12
    for a in range(nb):
        for st in range(16):
            m = arp[(st + a * 3) % 8] + (12 if st in (6, 14) and i in (2, 3) else 0); hit = st in ACC
            if n == "papercut" or (calm and (st % 4 if a == 0 else st not in (0, 6, 12))): continue
            P(b + a * 4 + st / 4, m, (.46 if hit else .115) * (.55 + .5 * g) * (.80 if i in (2, 3) and not hit else 1), 1.7 if not calm else 3.4, .40 + .05 * g, None, 0.0 if hit else (.006 if st % 2 else .0) + R.uniform(0, .002))
        for e in (range(0, 8, 2) if calm else range(8)): bass(b + a * 4 + e / 2, bs + (7 if e == 5 and i % 2 else 0), (.50 if e in (0, 3, 6) else .28) * (.55 + .42 * g) * (.84 if i in (2, 3) else 1))
        if i in (2, 3): [spic(b + a * 4 + e / 2, m, (.34 if e in (0, 3, 6) else .15) * g, .17, 1900 + 500 * g, p) for e in range(8) for m, p in ((ch[1], -.4), (ch[2], .1), (ch[3], .45))]
    for z in (0, 4)[:nb]: strum(b + z, [m + 12 for m in ch], (.34 if n in ("cloisonne", "bridge") else .40 + .14 * g))
bar(12, ((0, .72), (12, .34)), ((4, .5), (12, .5)), 1, .24, .06); bar(16, ((0, .80), (6, .34), (12, .50)), ((4, .5), (10, .4)), 1, .26, .07)
bar(20, ((0, .66), (8, .40)), ((4, .5), (12, .5)), 1, .26, .07); bar(24, ((0, .86), (6, .50), (12, .60), (14, .44), (15, .52)), RA, 1, .30, .08)
bar(28, DA, RA, 1.12, .40, .08); bar(32, DB, RB, 1.12, .40, .08); bar(36, DA, RA, 1.18, .42, .09); bar(40, DB[:2], RB, 1.18, .42, .09)
bar(44, ((0, .66),), (), 1); bar(48, ((0, .44),), (), 1)
swell(AT["eaves"], 2, .12); swell(AT["wall"], 2, .12); [cha(AT[n], v, .7) for n, v in (("eaves", .26), ("wall", .32))]; gliss(AT["eaves"], UP[2:], .032, .20); gliss(AT["papercut"], UP[1:9], .040, .26)
# 主旋律：短句，重复，落在重拍上
for b0, l, m in ((20, 1.4, D5), (21.5, .5, E5), (22, 1.9, Fs5), (24, 1.4, E5), (25.5, .5, D5), (26, 1.9, B4), (28, 1.4, A5), (29.5, .5, Fs5), (30, 1.0, E5), (31, 1.0, Fs5), (32, 1.4, A5), (33.5, .5, B5), (34, 1.9, A5), (36, 1.4, B5), (37.5, .5, A5), (38, 1.0, Fs5), (39, 1.0, A5), (40, 1.4, B5), (41.5, .5, D6), (42, 1.9, B5)): P(b0, m, .56, 2.8, .46, .22, 0.0, 22.0 if l > 1.2 else 0.0); P(b0, m - 12, .24, 2.2, .36, -.2); (trem(b0 + .25, b0 + l, m, .15) if l > 1.3 else None)
xiao([(44, 1.4, Fs5), (45.5, .5, E5), (46, 1.8, D5), (48, .9, B4), (49, .9, D5), (50, 1.9, E5)], .24)
# 窗花：过年的锣鼓点独占一小节，最后一镲收住
b = AT["papercut"]; bar(b, ((0, X_), (3, g_), (6, x_), (8, X_), (10, x_)), (), 1.25, .3, 0, .35); [luo(b + st / 4, v) for st, v in ((4, .49), (11, .39))]; [luo(b + st / 4, .24, 655) for st in (5, 7)]; cha(b, .60, .30); cha(b + 3, .80, .16); [taiko(b + st / 4, v, 100, .12, .2) for st, v in ((1, .16), (2, .20), (7, .24), (9, .24))]
# 驼队：脉冲还在，只剩手鼓和驼铃；藻井、活字：低音心跳，活字块一路轻响
b = AT["dune"]; chord(b, b + 4.4, (B2, Fs3, A3, D4), .34, .3, .8, 900); [bass(b + e / 2, B2 - 12, .34 if e in (0, 3, 6) else .16) for e in range(8)]; [taiko(b + st / 4, v, 96, .20, .15) for st, v in ((3, .22), (6, .30), (10, .22), (11, .16), (14, .30))]; taiko(b, .55, 56, .3); taiko(b + 2, .40, 56, .3); [P(b + st / 4, m, g, 3.4, .34) for st, m, g in ((0, B3, .30), (6, Fs4, .22), (11, A4, .20))]; xiao([(b + .1, 1.4, Fs5), (b + 1.5, .5, E5), (b + 2, 1.9, D5)], .24)
def camel(beat, g, f=735.0): t = tt(2.2); fx.add(sum(a * np.sin(2 * np.pi * f * r * t + R.uniform(0, 6)) * np.exp(-t / c) for r, a, c in ((1, 1, .60), (1.48, .62, .42), (2.37, .40, .26))) * np.clip(t / .0012, 0, 1) + bp(nz(len(t)), 2500, 7000) * np.exp(-t / .006) * .4, beat, g, -.15)
camel(b + .5, .30); camel(b + 1.5, .13, 742.0); camel(b + 2.5, .27); camel(b + 3.5, .10, 728.0)
b = AT["caisson"]; chord(b, b + 8.2, (G2, D3, B3, E4), .40, .5, .6, 1050); swell(b, 1.5, .10)
for a in (0, 4): [bass(b + a + e / 2, G2, .36) for e in ((0, 3, 6) if a == 0 else (0, 4))]
bar(b, ((0, .72), (3, .30)), ()); bar(b + 4, ((0, .60), (6, .30)), ()); [P(b + z, m, g, 3.6, .34) for z, m, g in ((0, G2 + 12, .44), (0, D4, .30), (1.5, B4, .28), (3, E5, .30), (4, A4, .34), (5.5, D5, .28), (7, Fs5, .30))]; xiao([(b + .3, 1.6, B4), (b + 2, .9, D5), (b + 3, .9, E5), (b + 4, 1.4, Fs5), (b + 5.5, 2.0, E5)], .20)
b = AT["type"]
def tick(beat, g, f=1900.0, pan=0.0): t = tt(.22); fx.add((np.sin(2 * np.pi * f * t) * np.exp(-t / .040) + .6 * np.sin(2 * np.pi * f * 1.71 * t + 1) * np.exp(-t / .022) + bp(nz(len(t)), 1500, 5200) * np.exp(-t / .004) * .6) * np.minimum(1, t / .0008), beat, g, pan)
for st in range(16): tick(b + st / 4, (.13 if st in ACC else .045) * R.uniform(.85, 1.1), R.choice([1650., 1850., 2100.]), R.uniform(-.5, .5))
# 日出：推；长卷：全开
b = AT["terrace"]; chord(b, b + 4.2, (A2, E3, A3, D4, E4), .62, .6, .3, 1500, 3.0); gliss(b, UP[1:10], .034, .18); [bass(b + e / 2, A2 - 12, .36 + .03 * e) for e in range(8)]; [taiko(b + st / 4, .24 + .035 * st, 62 if st % 4 else 54, .24, (.2, -.2)[st % 2]) for st in (0, 2, 4, 6, 8, 10, 12, 13, 14, 15)]; [shk(b + st / 4, .05 + .005 * st) for st in range(16)]
for st in range(16): P(b + st / 4, (A3, E4, A4, D5, E5, D5, A4, E4)[st % 8] + (12 if st >= 8 else 0), (.42 if st in ACC else .20) + .008 * st, 1.6, .42)
for e in range(8): [spic(b + e / 2, m, .20 + .028 * e, .15, 1900 + 130 * e, p) for m, p in ((E3, -.4), (A3, .1), (D4, .45))]
swell(AT["scroll"], 3, .15); b = AT["scroll"]
for a, ch, hi, bs in ((0, (G2, D3, B3, D4, Fs4), (B4, D5), G2), (4, (A2, E3, A3, E4, A4), (A4, E5, A5), A2)):
    chord(b + a, b + a + 4.1, ch, .94, .08, .3, 1900, 1.0); chord(b + a, b + a + 4.1, hi, .34 if a == 0 else .74, .14, .3, 2600 if a == 0 else 3500, 1.0); cha(b + a, .42, .9); strum(b + a, [m + 12 for m in ch[:4]], .58)
    for e in range(8): bass(b + a + e / 2, bs, .52 if e in (0, 3, 6) else .32); [spic(b + a + e / 2, m, .32 if e in (0, 3, 6) else .15, .18, 2400, p) for m, p in ((ch[1], -.45), (ch[2], 0), (ch[3], .45))]
    for st in ACC: P(b + a + st / 4, ((B3, D4, Fs4, B4, D5, B4, Fs4, D4) if a == 0 else (A3, E4, A4, B4, E5, B4, A4, E4))[st % 8], .32, 1.6, .42)
bar(b, DA, RA, 1.30, .36, .07, .45); bar(b + 4, DB, RB, 1.35, .36, .08, .50)
for z, l, m in ((0, 1.4, D6), (1.5, .5, B5), (2, 1.0, A5), (3, 1.0, B5), (4, 1.4, E5 + 12), (5.5, .5, D6), (6, 1.9, B5)): P(b + z, m, .60, 2.8, .48, .22); P(b + z, m - 12, .34, 2.4, .40, -.2)
# 快切：每半拍一击，然后空一拍
b = AT["flash"]; F = film.BEAT; z = 0; chord(b, b + 3.95, (A2, E3, A3, D4, E4, A4), .86, .15, .06, 2400, 2.0)
bar(b, ((0, X_), (4, X_), (8, X_), (12, X_)), (), 1.32, .3, 0, .50)
for i, (_, k) in enumerate(film.FLASH): cha(b + z / F, .10 + .030 * i, .15); [P(b + z / F, m, .40 + .03 * i, 1.6, .46) for m in ((A4, D5), (B4, E5), (D5, Fs5), (E5, A5), (Fs5, B5), (A5, D6), (B5, D6 + 2), (D6, D6 + 4))[i]]; [spic(b + z / F, m, .28 + .02 * i, .18, 2400 + 150 * i, p) for m, p in ((A3, -.4), (E4, 0), (A4, .4))]; bass(b + z / F, A2 - 12, .48); (taiko(b + z / F, .40, 96, .15, .2) if i % 2 else None); z += k
[rim(b + st / 4, v, .25) for st, v in ((10, .12), (13, .16), (14, .30), (15, .40))]; [taiko(b + 3 + j / 8, .16 + .30 * (j / 8) ** 1.3, 88, .12, (-.25, .25)[j % 2]) for j in range(8)]; t = tt(4 * B); x = nz(len(t)); fx.add(sum(bp(x, f, f * 1.7) * np.exp(-((t / t[-1] - c) / .20) ** 2) for f, c in ((600, .15), (1100, .4), (2000, .65), (3300, .92))) * (t / t[-1]) ** 2.0 * .17 * np.interp(t, [0, t[-1] - .25, t[-1] - .015, t[-1]], [1, 1, .60, 0]), b, .8)
# 一锤落在 CHINA：锣、大鼓、满弦乐；然后灯火、天亮、江河，脉冲慢慢回来
b = AT["earth"]; taiko(b, 1.30, 62, .95); taiko(b, .65, 44, 1.2); gong(b, 1.0); cha(b, .34, 1.6); chord(b, b + 11, (D2, A2, D3, Fs3, A3, D4, Fs4), .74, .06, 3.0, 1250); sub(b, b + 11, D2, .42, .05, 2.5); [P(b, m, g, 7.5, .34) for m, g in ((D3, .40), (D4, .34), (A4, .26), (D5, .28))]
[P(b + z, m, g, 6.5, .34) for z, m, g in ((2, B5, .17), (2.75, A5, .19), (3.75, Fs5, .20), (4.75, E5, .20), (6, D5, .23), (7.25, B4, .20))]
chord(b + 8, b + 18, (B2, Fs3, B3, D4, A4), .58, 2.4, 1.6, 1350); sub(b + 8, b + 18, B2 - 12, .24, 1.5, 1.2); chord(b + 16.5, b + 21.5, (G2, D3, B3, Fs4, A4), .74, 1.4, 1.2, 1800); sub(b + 16.5, b + 21, G2, .30, .8, .8); chord(b + 20.5, b + 31, (D2, A2, Fs3, A3, E4, A4), .56, 1.4, 4.0, 1200); sub(b + 20.5, b + 30.5, D2, .30, .8, 3.2)
xiao([(b + 8.5, 2.2, Fs5), (b + 10.7, 1.0, E5), (b + 11.7, 2.8, D5), (b + 14.6, 1.1, B4), (b + 15.7, 1.0, D5), (b + 16.7, 2.9, E5), (b + 19.7, 1.0, Fs5), (b + 20.7, 4.0, A5)], .20, -.18, (3500, 6000), (0, 2.5))
for a, arp, bs in ((10, (B3, D4, Fs4, B4, A4, Fs4, D4, Fs4), B2), (12, (B3, D4, Fs4, B4, D5, B4, Fs4, A4), B2), (14, (B3, Fs4, B4, D5, Fs5, D5, B4, Fs4), B2), (16.5, (D4, Fs4, B4, D5, Fs5, D5, B4, Fs4), G2), (18.5, (D4, Fs4, A4, D5, Fs5, D5, A4, Fs4), G2)): [P(b + a + e / 4, m, (.24 if e in (0, 3, 6) else .12) * (.42 + a / 32), 2.6, .20 + .008 * a) for e, m in enumerate(arp)]; [bass(b + a + z, bs - 12 if bs > 44 else bs, .16 + a * .009) for z in (0, .75, 1.5)]; taiko(b + a, .16 + .008 * a, 58, .5); taiko(b + a + .75, .08 + .004 * a, 66, .3)
taiko(b + 20.5, .34, 54, 1.0); cha(b + 20.5, .12, 1.4); [P(b + z, m, g, 7.5, .34) for z, m, g in ((20.5, D4, .30), (20.5, D5, .24), (23, A4, .20), (25, B4, .18), (27, D5, .20))]; bell(b + 20.5, D5, .16, 6.0); fx.add(lp(hp(nz(int(3.2 * SR)), 250), 2400) * np.hanning(int(3.2 * SR)) * .06, b + 7.5, .7)
# ---------------------------------------------------------------- 混音
n = int(3.6 * SR); t = np.arange(n) / SR; ir = np.stack([hp(lp(nz(n), 5400, 1), 200) * np.exp(-t * 1.75) * np.minimum(1, t / .015) for _ in range(2)]); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True)); rv = lambda x, w: x * (1 - w * .45) + np.stack([fftconvolve(x[c], ir[c])[:N] for c in range(2)]) * w * .55
duck = np.ones(N)
for h, v in HITS: i0 = int(h * SR); i1 = min(N, i0 + int(.17 * SR)); q_ = np.arange(i1 - i0) / SR; duck[i0:i1] = np.minimum(duck[i0:i1], 1 - .30 * v * np.clip((.17 - q_) / .09, 0, 1)) if i0 >= 0 else 1
low.x = low.x * duck
mix = rv(pad.x, .38) * .50 + rv(plk.x, .40) * .66 + low.x * .64 + rv(drm.x, .20) * .92 + rv(wnd.x, .75) * .80 + rv(fx.x, .5) * .70
c0, c1 = AT["black"] * B, AT["earth"] * B; gate = np.interp(T, [c0 - .01, c0 + .10, c1 - .004, c1], [1, 0, 0, 1]); mix = mix * gate                    # 落锤之前真的安静
mix = np.stack([hp(c, 28) for c in mix]) * np.clip(T / .8, 0, 1) * np.interp(T, [0, DUR - 3.4, DUR - .15, DUR], [1, 1, .01, 0]); pk = np.abs(mix).max(); mix = np.tanh(mix / pk * 2.2); mix = mix / np.abs(mix).max() * .88
with wave.open(sys.argv[1], "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((mix.T * 32767).astype(np.int16).tobytes())
for a, (nm, s, k) in zip(range(99), TL): x = mix[:, int(s / 24 * SR):int((s + k) / 24 * SR)]; print(f"{nm:10s} {s / 24:6.2f}s  {20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9):6.1f} dB  峰值 {np.abs(x).max():.2f}")
