"""配乐：全部由代码合成。D 宫五声，古筝、弦乐、箫、太鼓、锣、编钟。一拍 0.625 秒，切点来自 film.py。用法 music.py 输出.wav"""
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
    w = np.exp(-t / (.75 if m >= 60 else 1.1)); y = y * w + lp(y, min(3.1 * f, 9000), 2) * (1 - w); w2 = .24 + .76 * np.exp(-t / .055); y = y * w2 + lp(y, min(3.6 * f, 7000), 2) * (1 - w2); y = y - .42 * bp(y, 2400, 4600, 1); c = R.uniform(5, 8) * np.exp(-t / .028) + bend * np.exp(-((t - .30) / .13) ** 2); y = np.interp(np.cumsum(2 ** (c / 1200)) - 1, np.arange(n), y); y *= np.clip(t / (.006 if m < 60 else .003), 0, 1)
    if m < 60: y = y - (y - lp(y, 1500, 1)) * .25
    return y / (np.abs(y).max() + 1e-9) * np.minimum(1, (n - np.arange(n)) / (.5 * SR))
def P(beat, m, g=.5, d=4.5, bright=.40, pan=None, off=0.0, bend=0.0):
    k = (m, d, round(bright, 2), R.integers(3), bend)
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
def taiko(beat, g=1.0, f1=50, dec=.55, pan=0.0, off=0.0): t = tt(dec * 3.2); f = f1 * (1.24 + .40 * np.exp(-t / .030)); f = np.where(t < .09, f - f1 * .24 * t / .09, f1 * (1 + .40 * np.exp(-t / .030))); q_ = np.cumsum(f) / SR * 2 * np.pi; x = np.sin(q_) * np.exp(-t / dec) + .42 * np.sin(1.593 * q_ + .5) * np.exp(-t / (dec * .42)) + .24 * np.sin(2.136 * q_ + 1) * np.exp(-t / (dec * .28)) + .14 * np.sin(2.653 * q_) * np.exp(-t / (dec * .2)) + lp(nz(len(t)), 700) * np.exp(-t / .045) * .8 + bp(nz(len(t)), 850, 1700) * np.exp(-t / .011) * .75; drm.add(np.tanh(x * 1.4 * np.clip(t / .002, 0, 1)) * .9, beat, g, pan, off)
def rim(beat, g=.3, pan=.3, off=0.0): t = tt(.16); drm.add((np.sin(2 * np.pi * 830 * t) * np.exp(-t / .030) + .5 * np.sin(2 * np.pi * 1740 * t) * np.exp(-t / .018) + .5 * bp(nz(len(t)), 800, 5000) * np.exp(-t / .008)) * np.clip(t / .001, 0, 1) * .6, beat, g, pan, off)
def shk(beat, g=.1): t = tt(.12); drm.add(hp(nz(len(t)), 6000) * np.exp(-t / .026) * np.clip(t / .004, 0, 1), beat, g, .35)
def gong(beat, g=1.0, f=98.0, d=7.0):
    """锣：低频先到，800–3000 Hz 的金属声约 0.2 秒后散开"""
    t = tt(d); x = np.zeros(len(t))
    for i, r in enumerate((1.0, 1.47, 1.91, 2.36, 2.93, 3.38)): x += np.sin(2 * np.pi * np.cumsum(f * r * (1 + .0117 * np.clip(1 - t / .6, 0, 1) + .0020 * np.sin(2 * np.pi * (.7 + .31 * i) * t + i))) / SR + R.uniform(0, 6.28)) / (1 + .30 * i) * (1 if i in (0, 5) else .70 + .30 * np.exp(-t / .08)) * np.exp(-t / (2.4 * (1.25, .78, 1.05, .62, .88, .5)[i] / (1 + .12 * i)))
    y = np.zeros(len(t))
    for _ in range(46): h = R.uniform(760, 3300); y += np.sin(2 * np.pi * h * t + R.uniform(0, 6.28)) * R.uniform(.3, 1) * (900 / h) ** .7 * (1 + .5 * np.sin(2 * np.pi * R.uniform(.6, 3.5) * t + R.uniform(0, 6))) * (1 - np.exp(-t / R.uniform(.07, .22))) * np.exp(-t / R.uniform(.7, 1.7))
    fx.add((x * .30 + y * .085 + bp(nz(len(t)), 900, 2600) * np.exp(-t / .02) * .25 + bp(nz(len(t)), 2500, 7500) * (1 - np.exp(-t / .12)) * np.exp(-t / .8) * .05) * np.clip(t / .003, 0, 1) * np.minimum(1, (d - t) / 1.5), beat, g)
def bell(beat, m, g=.2, d=4.0, pan=.2):
    t = tt(d); fx.add(sum(a * np.sin(2 * np.pi * hz(m) * r * t + R.uniform(0, 6)) * np.exp(-t / c) for r, a, c in ((1, 1, 2.8), (2, .45, 1.7), (2.76, .32, 1.2), (3.6, .2, .8), (5.4, .15, .5))) * np.clip(t / .0015, 0, 1) * .5, beat, g, pan)
# ---------------------------------------------------------------- 谱
D2, E2, Fs2, G2, A2, B2, D3, E3, Fs3, A3, B3, D4, E4, Fs4, A4, B4, D5, E5, Fs5, A5, B5, D6 = 38, 40, 42, 43, 45, 47, 50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86
UP = [D4, E4, Fs4, A4, B4, D5, E5, Fs5, A5, B5, D6]; a0 = AT["ink"]
# 片头：山、雾、几声拨弦、一句箫
chord(0, a0 + 1, (D2, A2, D3, A3), .44, 3.0, 1.4, 620); chord(3, a0 + 1, (E4, A4), .20, 3.0, 1.2, 900); sub(0, a0, D2, .20, 2.5, 1.2)
[P(b, m, g, 7.0, .36) for b, m, g in ((1.9, D4, .43), (4.0, A4, .40), (5.6, B4, .32), (7.2, Fs4, .35))]; P(1.9, D3, .30, 8.0, .22); xiao([(5.0, 1.4, A4), (6.4, .8, B4), (7.2, 2.1, D5)], .15)
gliss(a0, UP, .042, .36)
# 主体：每两个镜头换一次和声，层层加进来
SEC = [("ink", (B2, Fs3, A3, D4), B2 - 12, (B3, Fs4, A4, D5, E5, D5, A4, Fs4), .62), ("cloisonne", (G2, D3, Fs3, A3, B3), G2 - 0, (D4, A4, B4, E5, Fs5, E5, B4, A4), .74), ("eaves", (Fs2, D3, A3, E4), Fs2, (A3, D4, Fs4, A4, B4, A4, Fs4, D4), .88), ("yunjin", (E2, B2, D3, Fs3, A3), E2, (E4, B4, D5, E5, Fs5, E5, D5, B4), 1.0)]
for i, (n, ch, bs, arp, g) in enumerate(SEC):
    b = AT[n]; chord(b, b + 8, ch, .30 + .07 * i, .5, .7, 820 + 190 * i); sub(b, b + 8, bs if bs < 42 else bs - 12 if bs > 45 else bs, .26 + .04 * i)
    for z in (0, 4): P(b + z, ch[0], .60 * g, 5.0, .26, -.25); P(b + z, ch[0] + 12, .34 * g, 4.0, .30, -.1)
    for j in range(16):
        m = arp[j % 8] if j < 8 or j % 8 != 4 else arp[4] + (5 if arp[4] == E5 else 3); acc = 1.0 if j % 4 == 0 else .68; P(b + j * .5, m, .46 * acc * g, 2.6, .38 + .03 * i)
        if i >= 2 and j % 2: P(b + j * .5 + .25, m, .17 * g, 1.6, .40)
    [taiko(b + z, (.26, .34, .62, .74)[i] * (1 if z == 0 else .85), 54, .5) for z in (0, 4)]
    if i >= 1: [taiko(b + z, .16 + .08 * i, 62, .28) for z in ((2, 6) if i == 1 else (1.5, 2, 3, 5.5, 6, 7))]
    if i >= 2: [shk(b + z + .5, .07 + .02 * i) for z in range(8)]; [rim(b + z, .13 + .04 * i) for z in (2.5, 3.5, 6.5, 7.25)]
for b0, l, m in ((18, 2.9, D5), (21, .9, E5), (22, 2.9, Fs5), (25, .9, E5), (26, 1.9, A5), (28, 1.9, Fs5), (30, 2.4, E5), (32.5, 1.4, Fs5), (34, 1.4, B5), (35.5, 2.4, A5), (38, 1.4, Fs5), (39.5, 1.4, E5), (41, .9, D5)): P(b0, m, .50 if b0 >= 26 else .40, 3.4, .42, .22, 0.0, 22.0 if l > 1.2 else 0.0); trem(b0 + .12, b0 + l, m, .17 if b0 < 26 else .22)
bell(26, D5, .20); bell(30, A4, .15); gliss(26, UP[2:], .036, .26); gliss(34, UP[:9], .036, .28)
# 驼队：鼓收下来，只剩驼铃和箫；藻井、活字：留白，活字块轻轻相碰
b = AT["dune"]; chord(b, b + 8, (B2, Fs3, A3, D4), .40, .8, 1.2, 900); sub(b, b + 8, B2 - 12, .26); [P(b + z, m, g, 5.0, .32) for z, m, g in ((0, B2, .40), (0, B3, .22), (1.5, Fs4, .20), (2.5, A4, .18), (6.5, Fs4, .18), (7.25, B4, .18))]; taiko(b, .36, 58, .5); [taiko(b + z, .16, 66, .28) for z in (2, 2.75)]
def camel(beat, g, f=735.0): t = tt(2.2); fx.add(sum(a * np.sin(2 * np.pi * f * r * t + R.uniform(0, 6)) * np.exp(-t / c) for r, a, c in ((1, 1, .60), (1.48, .62, .42), (2.37, .40, .26))) * np.clip(t / .0012, 0, 1) + bp(nz(len(t)), 2500, 7000) * np.exp(-t / .006) * .4, beat, g, -.15)
camel(b + .55, .20); camel(b + 1.35, .13, 742.0); camel(b + 3.1, .19); camel(b + 4.6, .055, 728.0)
xiao([(b + .2, 1.6, Fs5), (b + 1.8, .7, E5), (b + 2.5, 1.5, D5), (b + 4.1, 1.0, B4), (b + 5.1, .5, D5), (b + 5.6, 2.3, E5)], .22)
b = AT["type"]; chord(b, b + 4.5, (G2, D3, B3, E4), .40, .6, .9, 960); sub(b, b + 4, G2, .24); [P(b + z, m, g, 4.5, .34) for z, m, g in ((0, G2, .46), (0, D4, .34), (1, B4, .28), (2, E5, .30), (3, A4, .26))]; taiko(b, .36, 50, .5)
for z in np.arange(0, 4, .125): 
    if R.random() < .74: rim(b + z, .05 + .10 * R.random() + .05 * (z % 1 == 0), R.uniform(-.6, .6), R.uniform(-.012, .012))
xiao([(b + .3, 1.5, B4), (b + 1.9, .8, D5), (b + 2.7, 1.5, E5)], .17)
# 日出、长卷：全部推上来
b = AT["terrace"]; chord(b, b + 4.3, (A2, E3, A3, D4, E4), .60, 1.2, .5, 1300); sub(b, b + 4, A2 - 12 + 12, .30); gliss(b, UP[1:10], .036, .18); [P(b + j * .5, m, .40 if j % 2 == 0 else .32, 2.4, .44) for j, m in enumerate((A3, E4, A4, D5, E5, A5, E5, D5))]; [P(b + j * .5 + .25, m, .18, 1.6, .42) for j, m in enumerate((E4, A4, D5, E5, A5, E5, D5, A4))]; [taiko(b + z, .42 + .07 * z, 52, .42) for z in range(4)]; [shk(b + z + .5, .12) for z in range(4)]; P(b, D5, .5, 3, .46, .22); trem(b + .12, b + 1.9, D5, .20); P(b + 2, E5, .5, 3, .46, .22); trem(b + 2.12, b + 3.9, E5, .23)
b = AT["scroll"]; chord(b, b + 3.2, (G2, D3, B3, D4, Fs4), .80, .10, .5, 1700, 1.5); chord(b, b + 3.2, (B4, D5, Fs5), .50, .12, .5, 3000, 1.5); chord(b + 3, b + 6.1, (A2, E3, A3, E4, A4), .94, .10, .3, 1900, 1.5); chord(b + 3, b + 6.1, (A4, E5, A5), .60, .12, .3, 3400, 1.5); sub(b, b + 3, G2, .36); sub(b + 3, b + 6, A2, .36); gliss(b, UP, .034, .40); taiko(b, .95, 46, .8); taiko(b + 3, .80, 46, .7)
[taiko(b + z, g, 56, .32) for z, g in ((1, .42), (1.5, .30), (2, .48), (2.5, .36), (4, .50), (4.5, .40), (5, .58), (5.25, .40), (5.5, .52), (5.75, .46))]; [shk(b + z * .5 + .25, .11) for z in range(12)]
for j, m in enumerate((D5, B4, Fs5, D5, A5, Fs5, E5, A4, E5, B5, A5, E5)): 
    if j >= 4: P(b + j * .5, m, .44 if j % 2 == 0 else .34, 2.6, .42); P(b + j * .5 + .25, m - 12, .22, 2.0, .38)
P(b, D5, .46, 3.4, .42, .22, 0.0, 22.0); P(b + 3, B5, .55, 3, .48, .22); trem(b + 3.12, b + 5.9, B5, .27); bell(b, D5, .22)
# 快切：鼓点跟着镜头走，越来越密，然后空一拍
b = AT["flash"]; F = film.BEAT; z = 0; chord(b, b + 2.95, (A2, E3, A3, D4, E4, A4), .86, .2, .08, 2300); sub(b, b + 2.9, A2, .36, .2, .08)
for i, (_, k) in enumerate(film.FLASH): taiko(b + z / F, .62 + .07 * i, 54, .30, (-.15, .15)[i % 2]); [P(b + z / F, m, .40 + .03 * i, 1.8, .48) for m in ((A4, D5), (B4, E5), (D5, Fs5), (E5, A5), (Fs5, B5), (A5, D6), (B5, D6 + 2))[i]]; z += k
[taiko(b + 1 + j / 8, .12 + .30 * (j / 16) ** 1.4, 78, .14, (-.25, .25)[j % 2]) for j in range(16)]; t = tt(3 * B); x = nz(len(t)); fx.add(sum(bp(x, f, f * 1.7) * np.exp(-((t / t[-1] - c) / .20) ** 2) for f, c in ((600, .15), (1100, .4), (2000, .65), (3300, .92))) * (t / t[-1]) ** 2.0 * .17 * np.interp(t, [0, t[-1] - .25, t[-1] - .015, t[-1]], [1, 1, .60, 0]), b, .8)
# 一锤落在 CHINA：锣、大鼓、满弦乐，然后灯火、天亮、江河
b = AT["earth"]; taiko(b, 1.20, 62, .95); taiko(b, .55, 44, 1.2); gong(b, 1.0); chord(b, b + 9, (D2, A2, D3, Fs3, A3, D4, Fs4), .74, .06, 3.0, 1250); sub(b, b + 9, D2, .42, .05, 2.5); [P(b, m, g, 7.5, .34) for m, g in ((D3, .40), (D4, .34), (A4, .26), (D5, .28))]
[P(b + z, m, g, 6.5, .34) for z, m, g in ((1.5, B5, .17), (2.0, A5, .19), (2.75, Fs5, .20), (3.5, E5, .20), (4.5, D5, .23), (5.5, B4, .20))]
chord(b + 6.5, b + 15, (B2, Fs3, B3, D4, A4), .58, 2.6, 1.8, 1350); sub(b + 6.5, b + 15, B2 - 12, .26, 1.5, 1.2); chord(b + 13.5, b + 18.3, (G2, D3, B3, Fs4, A4), .72, 1.6, 1.4, 1700); sub(b + 13.5, b + 18, G2, .32, .8, 1.0); chord(b + 17, b + 26, (D2, A2, Fs3, A3, E4, A4), .56, 1.4, 4.2, 1200); sub(b + 17, b + 25.5, D2, .30, .8, 3.5)
xiao([(b + 7.0, 1.7, Fs5), (b + 8.7, .8, E5), (b + 9.5, 2.3, D5), (b + 12.0, .9, B4), (b + 12.9, .9, D5), (b + 13.8, 2.6, E5), (b + 16.5, .8, Fs5), (b + 17.3, 3.4, A5)], .19, -.18, (3500, 6000), (0, 2.5))
R2 = [(9, B3), (9.5, Fs4), (10, B4), (10.5, D5), (11, Fs5), (11.5, D5), (12, B4), (12.5, A4), (13, B3), (13.5, D4), (14, G2 + 24 - 5), (14, B4), (14.5, D5), (15, Fs5), (15.5, A5), (16, B5), (16.5, A5), (17, D3)]
[P(b + z, m, (.20 + .010 * i) * (.70 if m >= 66 else .85), 4.5, .32) for i, (z, m) in enumerate(R2)]; taiko(b + 9, .16, 50, .9); taiko(b + 14, .22, 50, .9); taiko(b + 17, .24, 46, 1.1)
[P(b + z, m, g, 7.5, .34) for z, m, g in ((17, D4, .30), (17, D5, .22), (19, A4, .20), (20.5, B4, .20), (22, D5, .22))]; bell(b + 17, D5, .16, 6.0); fx.add(lp(hp(nz(int(3.2 * SR)), 250), 2400) * np.hanning(int(3.2 * SR)) * .06, b + 6, .7)
# ---------------------------------------------------------------- 混音
n = int(3.6 * SR); t = np.arange(n) / SR; ir = np.stack([hp(lp(nz(n), 5400, 1), 200) * np.exp(-t * 1.75) * np.minimum(1, t / .015) for _ in range(2)]); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True)); rv = lambda x, w: x * (1 - w * .45) + np.stack([fftconvolve(x[c], ir[c])[:N] for c in range(2)]) * w * .55
mix = rv(pad.x, .45) * .52 + rv(plk.x, .50) * .74 + low.x * .62 + rv(drm.x, .30) * .62 + rv(wnd.x, .75) * .80 + rv(fx.x, .5) * .70
c0, c1 = AT["black"] * B, AT["earth"] * B; gate = np.interp(T, [c0 - .01, c0 + .10, c1 - .004, c1], [1, 0, 0, 1]); mix = mix * gate                    # 落锤之前真的安静
mix = np.stack([hp(c, 28) for c in mix]) * np.clip(T / .8, 0, 1) * np.interp(T, [0, DUR - 3.4, DUR - .15, DUR], [1, 1, .01, 0]); pk = np.abs(mix).max(); mix = np.tanh(mix / pk * 1.9); mix = mix / np.abs(mix).max() * .88
with wave.open(sys.argv[1], "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((mix.T * 32767).astype(np.int16).tobytes())
for a, (nm, s, k) in zip(range(99), TL): x = mix[:, int(s / 24 * SR):int((s + k) / 24 * SR)]; print(f"{nm:10s} {s / 24:6.2f}s  {20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9):6.1f} dB  峰值 {np.abs(x).max():.2f}")
