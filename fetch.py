"""取数据：江河（Natural Earth）、夜间灯光（NASA GIBS，VIIRS City Lights 2012）。高程瓦片在用到时由 dem.py 自动下载。"""
import io, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from dem import px
C = Path(__file__).resolve().parent / "cache"; C.mkdir(exist_ok=True); Z = 7; LO0, LO1, LA0, LA1 = 62.0, 147.0, 8.0, 61.0
GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_CityLights_2012/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpg"
def tile(p):
    for k in range(4):
        try: return np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(GIBS.format(z=Z, x=p[0], y=p[1]), timeout=40).read())).convert("RGB"))
        except Exception:
            if k == 3: raise
if __name__ == "__main__":
    if not (C / "rivers.geojson").exists(): urllib.request.urlretrieve("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_rivers_lake_centerlines.geojson", C / "rivers.geojson")
    if not (C / "night7.npz").exists():
        (a0, b0), (a1, b1) = px(LA1, LO0, Z), px(LA0, LO1, Z); xs, ys = range(int(a0 // 256), int(a1 // 256) + 1), range(int(b0 // 256), int(b1 // 256) + 1)
        with ThreadPoolExecutor(10) as ex: t = list(ex.map(tile, [(x, y) for y in ys for x in xs]))
        np.savez_compressed(C / "night7.npz", a=np.vstack([np.hstack(t[i:i + len(xs)]) for i in range(0, len(t), len(xs))]), x0=xs[0] * 256, y0=ys[0] * 256)
    print("数据齐了")
