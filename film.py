"""分镜、灯光、每个镜头里动的东西。一拍 12 帧（0.5 秒，每分钟 120 拍），一个镜头一小节，切点都在拍上；弧线从头到尾不动。"""
import math
import numpy as np
from arc import ball, fbm, finish_tex, focus, rnd, tone
import crafts, lands, live
FPS, BEAT = 24, 12
SEQ = [("open", 12)] + [(n, 4) for n in ("ink", "porcelain", "cloisonne", "jade", "eaves", "temple", "wall", "yunjin", "bridge", "umbrella", "papercut", "dune", "caisson", "type", "terrace")] + [("scroll", 8), ("flash", 4), ("black", 1), ("earth", 31)]
FLASH = [("porcelain", 6), ("cloisonne", 6), ("jade", 6), ("yunjin", 6), ("caisson", 6), ("type", 6), ("papercut", 6), ("scroll", 6)]
INK, IVORY = (35, 46, 52), (246, 240, 226)
# 字：文字、纵向位置、字号、字距、粗细、入点、出点（拍，从所在镜头开头算）、不透明度、颜色
CARDS = dict(open=[("HEAVEN AND EARTH", .25, 80, .20, 400, 2.4, 11.4, .92, INK)], cloisonne=[("HAVE GREAT BEAUTY", .19, 50, .26, 400, .2, 7.8, .95, IVORY)], caisson=[("BUT DO NOT SPEAK OF IT", .19, 50, .26, 400, .2, 7.8, .95, IVORY)],
 earth=[("CHINA", .205, 104, .46, 400, .05, 7.6, .97, IVORY), ("WANG DINGQUAN", .185, 34, .34, 400, 20.0, 30.0, .92, IVORY), ("TERRAIN SRTM   SATELLITE IMAGERY NASA   RIVERS NATURAL EARTH, © OPENSTREETMAP CONTRIBUTORS", .262, 14, .20, 400, 20.8, 30.0, .62, IVORY)])
def timeline():
    t = 0; o = []
    for n, b in SEQ: o.append((n, t, b * BEAT)); t += b * BEAT
    return o, t
LIT = dict(
 ink=dict(L=(-.62, -.60, .50), Lc=(1, .98, .94), Ac=(1, 1, 1), amb=.56, dif=.36, soft=.4, spec=0, rim=0, env=0, mic=.05, shd=.25),
 porcelain=dict(L=(-.42, -.84, .34), Lc=(1.0, .97, .92), Rc=(.55, .75, 1.0), bump=.9, amb=.17, dif=.98, soft=.05, spec=0, rim=.16, rimp=3.0, env=.62, mic=.004, shd=.4, f0=.06),
 cloisonne=dict(L=(-.42, -.84, .34), Lc=(1.0, .94, .84), Rc=(.4, .9, .9), amb=.15, dif=1.02, soft=.05, spec=1.6, shin=40, rim=.10, rimp=3.2, env=.50, mic=.020, shd=.7, f0=.08),
 jade=dict(L=(-.42, -.84, .34), Lc=(1, .99, .92), Rc=(.5, 1.0, .62), amb=.16, dif=.86, soft=.30, spec=1.1, shin=80, rim=.18, rimp=2.6, env=.30, mic=.006, shd=.62, f0=.06),
 eaves=dict(L=(-.62, -.58, .52), Lc=(1.06, .96, .82), Rc=(.6, .75, 1.0), Ac=(.62, .84, 1.18), amb=.30, dif=1.22, soft=.03, spec=1.1, shin=44, rim=.06, rimp=3.0, env=.16, mic=.05, shd=.92),
 wall=dict(L=(-.80, -.42, .40), Lc=(1.15, .86, .58), Ac=(.56, .66, .98), amb=.30, dif=1.42, soft=.02, spec=0, rim=.03, rimp=4, env=0, mic=.04, shd=.9),
 yunjin=dict(L=(-.55, -.66, .50), Lc=(1, .94, .84), Rc=(1, .55, .30), bump=1.0, amb=.18, dif=1.12, soft=.08, spec=.8, shin=16, rim=.05, rimp=3.5, env=.10, mic=.03, shd=.8),
 umbrella=dict(L=(-.40, -.80, .45), Lc=(.96, .98, 1.0), Rc=(1, .75, .70), amb=.34, dif=.50, soft=.4, spec=1.6, shin=70, rim=.05, rimp=3.0, env=.20, mic=.05, shd=.5),
 papercut=dict(L=(-.50, -.70, .52), Lc=(.62, .74, 1.0), Ac=(.50, .66, 1.0), amb=.12, dif=.34, soft=.2, spec=.5, shin=30, rim=.05, rimp=3, env=.16, mic=.05, shd=.8),
 dune=dict(L=(-.84, -.40, .36), Lc=(1.10, .90, .66), Ac=(.50, .68, 1.0), amb=.24, dif=1.36, soft=.02, spec=0, rim=.05, rimp=4, env=0, mic=.10, shd=.9),
 caisson=dict(L=(-.50, -.76, .42), Lc=(1.05, .86, .64), Ac=(.80, .84, 1.0), amb=.15, dif=1.26, soft=.06, spec=0, rim=.02, rimp=4, env=0, mic=.07, shd=.9),
 type=dict(L=(-.62, -.62, .46), Lc=(1.05, .88, .66), Rc=(1, .7, .4), amb=.14, dif=1.30, soft=.0, spec=1.7, shin=24, rim=.06, rimp=3.5, env=.22, mic=.05, shd=.9, metal=.6, f0=.5),
 terrace=dict(L=(.26, -.80, .34), Lc=(1.3, .80, .48), Ac=(.80, .74, 1.10), bump=1.0, amb=.34, dif=.62, soft=.04, spec=.9, shin=60, rim=.02, rimp=3.5, env=.10, mic=.03, shd=.9),
 scroll=dict(L=(-.45, -.70, .55), Lc=(1, .95, .85), Rc=(1, .8, .5), amb=.50, dif=.62, soft=.3, spec=.4, shin=20, rim=.05, rimp=3.5, env=.05, mic=.05, shd=.5))
SPIN = .032   # 弧面转动的速度（弧度/秒），所有镜头同一个方向、同一个速度
FLOCK = [(180, 200, .74, 0.0, 74), (330, 130, .60, 1.7, 72), (470, 226, .52, 3.1, 70), (1290, 118, .78, .8, 76), (1450, 208, .58, 2.4, 72), (1610, 96, .50, 4.0, 70), (1700, 246, .64, 5.2, 74)]
FLOCK2 = [(1180, 196, .74, .4, 66), (1335, 142, .60, 2.2, 64), (1480, 214, .50, 3.9, 62)]
PAPER = (1.36, 1.29, 1.14)
class Shot:
    def __init__(s, name):
        s.n = name; s.e = None
        if name in ("temple", "bridge", "jade"): import importlib; s.M = importlib.import_module(dict(jade="bangle").get(name, name)).Scene(); return
        if name == "type": s.T = crafts.Type(); return
        if name == "scroll":
            from scene import place; import qinglu; sc = place("li"); e, n = -691, 650; g = float(sc["h"][int(float(sc["oy"]) - n / float(sc["m"])), int(float(sc["ox"]) + e / float(sc["m"]))]); s.T = qinglu.scroll(sc, dict(e=e, n=n, z=g + 320, hd=99, fov=170, hz=.20, ex=1.75, near=300, far=15500, fog=7200, top=(214, 178, 112)))
        else:
            t = getattr(crafts, name, None) or getattr(lands, name); t = t(); s.T, s.e = t if isinstance(t, tuple) else (t, None)
        finish_tex(s.T)
    def back(s, i, t, u, rot, W, H):
        """弧线后面的东西"""
        n = s.n; S = lambda *a, **k: live.studio(W, H, t, *a, **k); K = lambda *a, **k: live.skyscape(W, H, t, *a, **k)
        if n == "ink":
            bg = np.ones((H, W, 3), np.float32) * np.array(PAPER, np.float32) * (.955 + .05 * s.fib(W, H))[..., None]; r = 31 * W / 1920; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); q = np.hypot(xx - .285 * W, yy - .205 * H); a = np.clip((r - q) / 1.6 + .5, 0, 1) * (.86 + .14 * fbm(H, W, 40, 3, 5)); bg = bg * (1 - a[..., None]) + np.array((.72, .050, .022), np.float32) * a[..., None]; return live.cranes(bg, W, H, t, FLOCK2, white=(.50, .48, .43), dark=(.024, .026, .032), red=(.70, .06, .03), shade=.72)
        if n == "porcelain": return S((.030, .072, .165), dust=26, dcol=(.55, .75, 1.0), seed=2)
        if n == "cloisonne": return S((.012, .090, .100), dust=26, dcol=(.6, 1.0, .9), seed=3)
        if n == "jade": return S((.018, .080, .048), dust=26, dcol=(.7, 1.0, .7), seed=4)
        if n == "yunjin": return S((.130, .014, .016), dust=26, dcol=(1, .6, .4), seed=5)
        if n == "caisson": return S((.110, .058, .030), pool=(.30 + .4 * u, .34, .34, .34), dust=60, dcol=(1, .74, .42), seed=6)
        if n == "type": return S((.075, .042, .020), dust=46, dcol=(1, .74, .42), seed=7)
        if n == "scroll": return S((.150, .095, .042), dust=26, dcol=(1, .8, .5), seed=8)
        if n == "eaves": return live.cranes(K((.030, .105, .36), (.105, .270, .60), (.42, .60, .78), (1.25, 1.18, 1.06), (.42, .50, .62), sun=(-.15, -.1), glow=.25, amt=.36, high=.34, scl=1.45, wind=.07, seed=14, asp=1.4, haze=.35), W, H, t, FLOCK)
        if n == "wall": bg = K((.060, .120, .30), (.46, .36, .38), (1.25, .66, .34), (1.55, .72, .38), (.30, .22, .28), (1.3, .75, .40), sun=(.03, .44), glow=1.0, amt=.56, high=.26, scl=1.5, wind=.08, seed=23, asp=2.3, haze=.5); return live.greatwall(live.ridgeline(live.ridgeline(bg, W, H, 4, .52, .10, (.62, .40, .34), .10, 700, 1.4), W, H, 9, .60, .10, (.36, .25, .24), .10, 520, 1.2), W, H, rot)
        if n == "umbrella": bg = K((.36, .42, .43), (.46, .53, .52), (.62, .68, .64), (.66, .70, .69), (.36, .41, .42), sun=(.5, -.3), glow=.15, amt=.64, high=.26, scl=1.1, wind=.05, seed=31, asp=2.2, haze=.6); return live.rain(live.ridgeline(bg, W, H, 6, .60, .11, (.34, .41, .40), .08, 640, 3.0), W, H, t, 150, 4, .30)
        if n == "papercut": return live.snow(live.studio(W, H, t, (.030, .055, .120), pool=(.5, .5, .9, .6), floor=.35, dust=0, seed=9), W, H, t, 5)
        if n == "dune": bg = K((.045, .150, .42), (.19, .40, .70), (.92, .72, .50), (1.0, .92, .80), (.60, .58, .60), (1.2, .95, .68), sun=(.245, .27), glow=.50, amt=.22, high=.22, scl=1.9, wind=.05, seed=43, asp=4.5, haze=.6); return live.disc(bg, W, H, .245, .275 - .012 * u, .0125, (1.0, .90, .70), 7.0)
        if n == "terrace": bg = K((.080, .100, .26), (.50, .30, .40), (1.35, .70, .36), (1.5, .74, .48), (.34, .24, .34), (1.4, .80, .42), sun=(.62, .33), glow=1.1, amt=.52, high=.25, scl=1.6, wind=.06, seed=52, asp=3.0, haze=.5); bg = live.disc(bg, W, H, .62, .350 - .050 * u, .0135, (1.0, .78, .48), 8.0); return live.ridgeline(live.ridgeline(bg, W, H, 12, .47, .085, (.62, .36, .36), .12, 760, 1.5), W, H, 15, .56, .10, (.32, .20, .28), .12, 560, 1.2)
    def fib(s, W, H):
        if not hasattr(s, "_f"): s._f = .5 * fbm(H, W, 2.6, 5, 2) + .5 * fbm(H, W, 60, 6, 5, 4.0)
        return s._f
    def frame(s, i, n, W=1920, H=804, S=2):
        """第 i 帧（共 n 帧）→ 0–255 的画面"""
        nm = s.n; t = i / FPS; d = n / FPS; u = i / max(1, n - 1); c = u - .5; rot = SPIN * (t - d / 2) * (1.8 if nm == "umbrella" else 1.0)
        if hasattr(s, "M"): return s.M.frame(t, u, rot, W, H)
        k = dict(LIT[nm]); T = s.T.tex(t * 1.25 + .6) if nm == "type" else s.T; ex = dict(terrace=.56, wall=.58, papercut=.66).get(nm, .60); r = dict(ink=0, scroll=4, wall=6, dune=6, terrace=5, eaves=6).get(nm, 8.5)
        turn = lambda a: (k["L"][0] + a * c, k["L"][1] + .10 * abs(a) * c, k["L"][2])
        if nm == "porcelain": k["sweep"] = -.25 + 1.0 * u; k["L"] = turn(.30)
        elif nm == "cloisonne": k["sweep"] = -.75 + 1.1 * u; k["L"] = turn(.44)
        elif nm == "jade": k["sweep"] = -.5 + 1.0 * u; k["L"] = turn(.44); T = dict(T); T["em"] = T["em"] * (.62 + .55 * u)
        elif nm == "eaves": k["L"] = turn(.34); k["sweep"] = -.6 + .8 * u
        elif nm == "wall": k["L"] = turn(.20)
        elif nm == "yunjin": k["L"] = turn(1.0)
        elif nm == "umbrella": k["sweep"] = -.5 + .8 * u
        elif nm == "caisson": k["L"] = (-.95 + 1.35 * u, -.62, .40)
        elif nm == "type": k["L"] = turn(.80); k["sweep"] = -.6 + 1.0 * u
        elif nm == "scroll": k["L"] = turn(.60); k["amb"] = .46 + .10 * u
        elif nm == "papercut": T = dict(T); T["em"] = T["em"] * (.94 + .06 * math.sin(t * 5.3) * math.sin(t * 3.1))
        o, cv, dep = ball(T, W, H, S, rot=rot, edge=s.e, **k)
        if r: o = focus(o, dep, cv, r=r, W=W)
        im = s.back(i, t, u, rot, W, H) * (1 - cv[..., None]) + o
        if nm == "dune": im = live.caravan(im, W, H, .021 * (t - d / 2) - rot, t)
        if nm == "wall": im = live.leaves(im, W, H, t + .8)
        if nm == "umbrella": im = live.rain(im, W, H, t, 70, 7, .22)
        if nm == "papercut": im = live.snow(im, W, H, t, 8, near=True)
        return tone(im, ex)
