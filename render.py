"""渲染。shot 名字…：逐镜头存成无损文件；comp：接镜头、上字、加颗粒、合配乐。--half 半尺寸预览"""
import subprocess, sys, time
from pathlib import Path
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
import film, typo
FF = get_ffmpeg_exe(); HALF = "--half" in sys.argv; W, H = (960, 402) if HALF else (1920, 804); D = Path("runs/half" if HALF else "runs/full"); D.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(7)
def writer(f): return subprocess.Popen([FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", str(f)], stdin=subprocess.PIPE)
q8 = lambda im: np.clip(im + rng.random(im.shape[:2], dtype=np.float32)[..., None], 0, 255).astype(np.uint8)      # 抖动取整，天空不出色带
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(min(1.0, max(0.0, x)))
def frames(n, k0=0):
    N = dict(film.SEQ)[n] * film.BEAT
    if n == "open":
        from scene import place; from rend import frame; s = place("src"); cam = lambda u: {**{k: a + (b - a) * (u * u * (3 - 2 * u) * .35 + u * .65) for k, a, b in (("e", 5000, 3900), ("n", 1500, 1190), ("up", 150, 215), ("hd", 254, 255), ("fov", 40, 40), ("hz", .62, .62))}, "ex": 1.9, "near": 500, "far": 16500, "fog": 9500, "m0": .08, "m1": .55, "wind": 70, "gr": .05, "sk": 1.55}
        g = float(s["h"][int(float(s["oy"]) - 1500 / float(s["m"])), int(float(s["ox"]) + 5000 / float(s["m"]))]); pal = dict(paper=(230, 231, 227), sky=(142, 155, 165), low=(236, 236, 231), ink=(20, 26, 34), far=(104, 121, 134), water=(250, 250, 247), k=1.12, vig=.16)
        for i in range(N): c = cam(i / 263); c["z"] = c.pop("up") + g; yield frame(s, c, pal, W, H, 2, t=i / 24)
    elif n == "earth":
        from earth import Land; from arc import tone; L = Land(W, H, 2)
        for i in range(k0, N): t = i / 24; yield tone(L.frame(prog=min(1.0, max(0.0, (t - 5.6) / 6.0)) ** .92, day=ease((t - 3.9) / 4.4), turn=-1.6 + .20 * t, lights=min(1.0, .55 + t * .9), stars=1 - .45 * ease((t - 4) / 5)))
    else:
        s = film.Shot(n)
        for i in range(N): yield s.frame(i, N, W, H, 2)
def shot(n):
    """名字后面加 @90 表示前 90 帧沿用已渲好的，从第 90 帧接着渲（只有 earth 支持）"""
    n, _, k0 = n.partition("@"); k0 = int(k0 or 0); f = D / f"{n}.mkv"; q = D / f"tmp_{n}.mkv";
    if not k0 and "--force" not in sys.argv and (f.exists() or (q.exists() and time.time() - q.stat().st_mtime < 150)): print("跳过", n); return
    p = writer(q); t0 = time.time(); k = 0
    if k0:
        r = Reader(n)
        for _ in range(k0): p.stdin.write(r.next().astype(np.uint8).tobytes()); k += 1
        r.close()
    for im in frames(n, k0) if k0 else frames(n):
        p.stdin.write(q8(im).tobytes()); k += 1
        if k % 60 == 0: print(n, k, round(time.time() - t0), "s", flush=True)
    p.stdin.close(); p.wait(); q.rename(f); print("完成", n, k, "帧", round(time.time() - t0), "s", flush=True)
class Reader:
    def __init__(s, n, skip=0): s.p = subprocess.Popen([FF, "-v", "error", "-i", str(D / f"{n}.mkv"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE); [s.next() for _ in range(skip)]
    def next(s): b = s.p.stdout.read(W * H * 3); return np.frombuffer(b, np.uint8).reshape(H, W, 3).astype(np.float32) if len(b) == W * H * 3 else None
    def close(s): s.p.kill(); s.p.stdout.close(); s.p.wait()
def picture():
    """按时间线逐帧给出画面（没有字）"""
    for n, a, N in film.timeline()[0]:
        if n == "black": yield from (np.zeros((H, W, 3), np.float32) for _ in range(N))
        elif n == "flash":
            for m, k in film.FLASH: r = Reader(m, 22); yield from (r.next() for _ in range(k)); r.close()
        else: r = Reader(n); yield from (r.next() for _ in range(N)); r.close()
def comp(out, wav="runs/music.wav"):
    tl, tot = film.timeline(); at = {n: a for n, a, _ in tl}; k = W / 1920; B = film.BEAT
    p = subprocess.Popen([FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast" if "--fast" in sys.argv else "slow", "-crf", "21" if "--fast" in sys.argv else "16", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for i, im in enumerate(picture()):
        for n, cards in film.CARDS.items():
            for txt, y, sz, tr, wt, b0, b1, op, col in cards:
                t, t0, t1 = i - at[n], b0 * B, b1 * B
                if t0 <= t < t1: big = txt == "CHINA"; fi = 1.0 if big and n == "earth" and t0 < 2 else ease((t - t0) / 17); o = fi * ease((t1 - t) / 20); s = (t - t0) / (t1 - t0); m = typo.line(W, H, txt, W / 2, H * y, sz * k, tr * (1 + (.10 if big else .05) * s), wt); im = typo.put(im, m, col, o * op, blur=0 if big else (1 - min(1, (t - t0) / 16)) * 4 * k)
        im = im * ease(i / 30) if i < 30 else im; im = im * ease((tot - 1 - i) / 34) if i > tot - 36 else im
        g = rng.normal(0, 1.4, (H, W)).astype(np.float32)[..., None]; p.stdin.write(np.clip(im + g + .5, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait(); print("写出", out, tot, "帧", tot / 24, "秒")
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x[0] != "-"]
    if a[0] == "shot": [shot(n) for n in a[1:]]
    if a[0] == "comp": comp(Path(a[1]) if len(a) > 1 else D / "film.mp4")
