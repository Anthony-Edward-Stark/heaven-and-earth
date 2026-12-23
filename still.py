"""出静帧看构图。用法 still.py 名字… [--u=0.5]"""
import sys, time, numpy as np
from PIL import Image
import film
u = float(next((a[4:] for a in sys.argv if a.startswith("--u=")), .5)); D = dict(film.SEQ)
for n in [a for a in sys.argv[1:] if a[0] != "-"]:
    t0 = time.time(); s = film.Shot(n); t1 = time.time(); N = D[n] * film.BEAT; im = s.frame(int(u * (N - 1)), N); t2 = time.time(); im = s.frame(int(u * (N - 1)), N); t3 = time.time(); Image.fromarray(im.astype(np.uint8)).save(f"/tmp/hk1241/f_{n}.png"); print(n, "备纹样", round(t1 - t0, 1), "首帧", round(t2 - t1, 1), "每帧", round(t3 - t2, 2), flush=True)
