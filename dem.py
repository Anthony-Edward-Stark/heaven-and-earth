"""取高程瓦片（AWS Terrain Tiles，terrarium 编码），拼成一块带坐标的高程栅格。"""
import io, math, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from PIL import Image

CACHE = Path(__file__).resolve().parent / "cache"
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

def tile(z, x, y):
    f = CACHE / f"{z}_{x}_{y}.png"
    if not f.exists():
        for k in range(4):
            try:
                f.write_bytes(urllib.request.urlopen(URL.format(z=z, x=x, y=y), timeout=40).read()); break
            except Exception:
                if k == 3: raise
    a = np.asarray(Image.open(f).convert("RGB"), np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768

def px(lat, lon, z):
    n = 256 * 2 ** z; s = math.sin(math.radians(lat))
    return (lon + 180) / 360 * n, (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n

class DEM:
    def __init__(self, lat, lon, radius_km, z=12):
        self.lat, self.lon, self.z = lat, lon, z
        self.mpp = 156543.03392 * math.cos(math.radians(lat)) / 2 ** z
        cx, cy = px(lat, lon, z); r = radius_km * 1000 / self.mpp
        x0, x1, y0, y1 = [int(v // 256) for v in (cx - r, cx + r, cy - r, cy + r)]
        jobs = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        with ThreadPoolExecutor(12) as ex: ts = list(ex.map(lambda t: tile(z, *t), jobs))
        w = x1 - x0 + 1
        self.h = np.vstack([np.hstack(ts[i:i + w]) for i in range(0, len(ts), w)])
        self.ox, self.oy = cx - x0 * 256, cy - y0 * 256
        k = int(3200 / self.mpp) | 1; lo = gaussian_filter(minimum_filter(self.h, k), k / 3); hi = gaussian_filter(maximum_filter(self.h, k), k / 3)
        self.rel = np.clip((self.h - lo) / np.maximum(hi - lo, 60), 0, 1)
        gy, gx = np.gradient(self.h, self.mpp); self.gx, self.gy = gx, -gy  # 东、北方向坡度

    def sample(self, a, east, north):
        x = self.ox + east / self.mpp; y = self.oy - north / self.mpp
        x = np.clip(x, 0, a.shape[1] - 1.001); y = np.clip(y, 0, a.shape[0] - 1.001)
        i, j = x.astype(np.int32), y.astype(np.int32); u, v = x - i, y - j
        return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v
