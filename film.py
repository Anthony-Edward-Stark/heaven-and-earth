"""分镜、灯光、每个镜头里动的东西。一拍 15 帧（0.625 秒），所有切点都在拍上；弧线从头到尾不动。"""
import math
import numpy as np
from arc import ball, fbm, rnd, sky, tone
import crafts, lands, live
FPS, BEAT = 24, 15
SEQ = [("open", 10), ("ink", 4), ("porcelain", 4), ("cloisonne", 4), ("jade", 4), ("eaves", 4), ("wall", 4), ("yunjin", 4), ("umbrella", 4), ("dune", 4), ("caisson", 4), ("type", 4), ("terrace", 4), ("scroll", 6), ("flash", 3), ("black", 1), ("earth", 26)]
FLASH = [("porcelain", 8), ("cloisonne", 7), ("jade", 8), ("yunjin", 7), ("caisson", 5), ("type", 5), ("scroll", 5)]
INK, IVORY = (35, 46, 52), (246, 240, 226)
# 字：文字、纵向位置、字号、字距、粗细、入点、出点（拍，从所在镜头开头算）、不透明度、颜色
CARDS = dict(open=[("HEAVEN AND EARTH", .25, 80, .20, 400, 2.0, 9.4, .92, INK)], cloisonne=[("HAVE GREAT BEAUTY", .19, 50, .26, 400, .2, 7.8, .95, IVORY)], caisson=[("BUT DO NOT SPEAK OF IT", .19, 50, .26, 400, .2, 7.8, .95, IVORY)],
 earth=[("CHINA", .205, 104, .46, 400, .05, 6.4, .97, IVORY), ("WANG DINGQUAN", .185, 34, .34, 400, 17.0, 25.2, .92, IVORY), ("TERRAIN SRTM   CITY LIGHTS NASA VIIRS   RIVERS NATURAL EARTH, © OPENSTREETMAP CONTRIBUTORS", .262, 14, .20, 400, 17.6, 25.2, .62, IVORY)])
def timeline():
    t = 0; o = []
    for n, b in SEQ: o.append((n, t, b * BEAT)); t += b * BEAT
    return o, t
PAPER = (1.62, 1.53, 1.34)
SKY = dict(ink=(PAPER, PAPER, PAPER, .5), porcelain=((.004, .010, .030), (.030, .075, .170), (.01, .02, .05), .42), cloisonne=((.002, .018, .022), (.012, .095, .105), (.01, .03, .03), .42), jade=((.002, .012, .008), (.016, .085, .050), (.01, .03, .02), .42), eaves=((.006, .045, .230), (.050, .210, .600), (.10, .24, .50), .42), wall=((.026, .095, .42), (1.10, .50, .27), (1.5, .70, .26), .48), yunjin=((.010, .003, .006), (.120, .012, .018), (.05, .02, .02), .42),
 umbrella=((.10, .20, .17), (.36, .50, .42), (.5, .6, .5), .42), dune=((.010, .075, .40), (.24, .50, .82), (1.0, .72, .46), .44), caisson=((.008, .005, .005), (.070, .036, .022), (.03, .015, .010), .42), type=((.004, .003, .003), (.055, .030, .016), (.02, .012, .008), .42), terrace=((.13, .11, .46), (1.0, .40, .36), (1.1, .66, .26), .42), scroll=((.020, .012, .006), (.115, .070, .030), (.05, .03, .015), .42))
LIT = dict(
 ink=dict(amb=1.0, dif=0, spec=0, rim=0, env=0),
 porcelain=dict(L=(-.42, -.84, .34), Lc=(1.0, .98, .95), Rc=(.55, .75, 1.0), bump=.9, amb=.10, dif=1.05, soft=.05, spec=0, rim=.30, rimp=3.0, env=.42, sweep=.30),
 cloisonne=dict(L=(-.42, -.84, .34), Lc=(1.0, .95, .86), Rc=(.4, .9, .9), amb=.10, dif=1.05, soft=.05, spec=1.5, shin=34, rim=.22, rimp=3.2, env=.45, sweep=-.1),
 jade=dict(L=(-.42, -.84, .34), Lc=(1, 1, .92), Rc=(.5, 1.0, .62), amb=.12, dif=1.0, soft=.25, spec=1.0, shin=70, rim=.26, rimp=2.6, env=.24, sweep=.15),
 eaves=dict(L=(-.50, -.70, .50), Lc=(1, .95, .84), Rc=(.6, .75, 1.0), amb=.22, dif=1.10, soft=.12, spec=1.3, shin=44, rim=.14, rimp=3.0, env=.22, sweep=-.2),
 wall=dict(L=(-.80, -.46, .38), Lc=(1, .84, .64), Rc=(1, .7, .5), amb=.24, dif=1.35, soft=.06, spec=0, shin=10, rim=.05, rimp=4, env=0),
 yunjin=dict(L=(-.45, -.80, .40), Lc=(1, .94, .84), Rc=(1, .55, .30), bump=.8, amb=.16, dif=1.15, soft=.1, spec=.9, shin=18, rim=.12, rimp=3.5, env=.10),
 umbrella=dict(L=(-.40, -.80, .45), Lc=(1, .95, .88), Rc=(1, .75, .70), amb=.22, dif=.62, soft=.3, spec=1.5, shin=60, rim=.12, rimp=3.0, env=.22, sweep=-.1),
 dune=dict(L=(-.80, -.48, .36), Lc=(1, .88, .66), Rc=(1, .8, .55), amb=.22, dif=1.25, soft=.05, spec=0, shin=10, rim=.16, rimp=4, env=0),
 caisson=dict(L=(-.50, -.76, .42), Lc=(1, .90, .74), Rc=(1, .7, .4), amb=.17, dif=1.30, soft=.10, spec=0, rim=.05, rimp=4, env=0),
 type=dict(L=(-.62, -.62, .46), Lc=(1, .88, .68), Rc=(1, .7, .4), amb=.14, dif=1.35, soft=.02, spec=1.5, shin=26, rim=.10, rimp=3.5, env=.10),
 terrace=dict(L=(.35, -.80, .48), Lc=(1, .80, .62), Rc=(1, .6, .5), bump=.6, amb=.42, dif=.62, soft=.3, spec=.5, shin=90, rim=.22, rimp=3.5, env=.28, sweep=.25),
 scroll=dict(L=(-.45, -.70, .55), Lc=(1, .95, .85), Rc=(1, .8, .5), amb=.52, dif=.62, soft=.3, spec=.5, shin=20, rim=.10, rimp=3.5, env=.05))
SPIN = .030   # 弧面转动的速度（弧度/秒），所有镜头同一个方向、同一个速度
FLOCK = [(180, 200, .74, 0.0, 74), (330, 130, .60, 1.7, 72), (470, 226, .52, 3.1, 70), (1290, 118, .78, .8, 76), (1450, 208, .58, 2.4, 72), (1610, 96, .50, 4.0, 70), (1700, 246, .64, 5.2, 74)]
FLOCK2 = [(1180, 196, .74, .4, 66), (1335, 142, .60, 2.2, 64), (1480, 214, .50, 3.9, 62)]
class Shot:
    def __init__(s, name):
        s.n = name; s.e = None
        if name == "type": s.T = crafts.Type()
        elif name == "scroll":
            from scene import place; import qinglu; sc = place("li"); e, n = -691, 650; g = float(sc["h"][int(float(sc["oy"]) - n / float(sc["m"])), int(float(sc["ox"]) + e / float(sc["m"]))]); s.T = qinglu.scroll(sc, dict(e=e, n=n, z=g + 320, hd=99, fov=170, hz=.20, ex=1.75, near=300, far=15500, fog=7200, top=(214, 178, 112)))
        else:
            t = getattr(crafts, name, None) or getattr(lands, name); t = t(); s.T, s.e = t if isinstance(t, tuple) else (t, None)
    def frame(s, i, n, W=1920, H=804, S=2):
        """第 i 帧（共 n 帧）→ 0–255 的画面"""
        nm = s.n; t = i / FPS; d = n / FPS; u = i / max(1, n - 1); c = u - .5; k = dict(LIT[nm]); rot = SPIN * (t - d / 2) * (2.0 if nm == "umbrella" else 1.0); bg = sky(W, H, *SKY[nm]); T = s.T.tex(t + .6) if nm == "type" else s.T; ex = .60
        turn = lambda a: (k["L"][0] + a * c, k["L"][1] + .10 * abs(a) * c, k["L"][2])
        if nm == "ink":
            r = 31 * W / 1920; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); q = np.hypot(xx - .285 * W, yy - .205 * H); a = np.clip((r - q) / 1.6 + .5, 0, 1) * (.90 + .10 * fbm(H, W, 40, 3, 5)); bg = bg * (1 - a[..., None]) + np.array((.80, .050, .022), np.float32) * a[..., None]; bg = live.cranes(bg, W, H, t, FLOCK2, white=(.56, .54, .48), dark=(.026, .028, .034), red=(.75, .06, .03), shade=.72)
        elif nm == "porcelain": k["sweep"] = -.25 + 1.0 * u; k["L"] = turn(.30)
        elif nm == "cloisonne": k["sweep"] = -.75 + 1.1 * u; k["L"] = turn(.44)
        elif nm == "jade": k["sweep"] = -.5 + 1.0 * u; k["L"] = turn(.44); T = dict(T); T["em"] = T["em"] * (.72 + .62 * u)
        elif nm == "eaves": bg = live.clouds(bg, W, H, 12, .02, .36, (.72, .84, .96), .42, 260, 4.0, .53, 150 + 26 * t); bg = live.cranes(bg, W, H, t, FLOCK); k["L"] = turn(.40); k["sweep"] = -.6 + .8 * u
        elif nm == "wall": bg = live.clouds(bg, W, H, 5, .06, .40, (1.35, .52, .30), .66, 300, 5.0, .50, 40 + 34 * t); bg = live.greatwall(bg, W, H, rot); k["L"] = turn(.26)
        elif nm == "yunjin": k["L"] = turn(1.0)
        elif nm == "umbrella": k["sweep"] = -.5 + .8 * u; bg = live.rain(bg, W, H, t, 120, 4, .22)
        elif nm == "dune": bg = live.sun(bg, W, H, .245, .275 - .012 * u, .015, (1.1, .92, .70), 1.8); k["L"] = turn(.10)
        elif nm == "caisson": k["L"] = (-.95 + 1.35 * u, -.62, .40)
        elif nm == "type": k["L"] = turn(.70)
        elif nm == "terrace": bg = bg * (.86 + .22 * u); bg = live.clouds(bg, W, H, 21, .04, .34, (1.5, .62, .50), .50, 280, 5.5, .52, 90 + 24 * t); bg = live.sun(bg, W, H, .62, .345 - .055 * u, .015, (1.25, .92, .66), 2.0); k["L"] = turn(.10)
        elif nm == "scroll": k["L"] = turn(.60); k["amb"] = .46 + .12 * u
        o, cv, dep = ball(T, W, H, S, rot=rot, edge=s.e, **k); im = bg * (1 - cv) + o
        if nm == "dune": im = live.caravan(im, W, H, .021 * (t - d / 2) - rot, t)
        if nm == "wall": im = live.leaves(im, W, H, t + .8)
        if nm == "umbrella": im = live.rain(im, W, H, t, 60, 7, .16)
        return tone(im, ex)
