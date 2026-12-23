"""取数据：江河（Natural Earth）、夜间灯光和白天真彩色（NASA GIBS：VIIRS City Lights 2012、Blue Marble Next Generation）。高程瓦片在用到时由 dem.py 自动下载。"""
import io, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from dem import px
C = Path(__file__).resolve().parent / "cache"; C.mkdir(exist_ok=True); Z = 7; LO0, LO1, LA0, LA1 = 62.0, 147.0, 8.0, 61.0
GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/{l}/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.{e}"
def tile(p):
    for k in range(4):
        try: return np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(GIBS.format(l=p[2], e=p[3], z=Z, x=p[0], y=p[1]), timeout=40).read())).convert("RGB"))
        except Exception:
            if k == 3: raise
if __name__ == "__main__":
    if not (C / "rivers.geojson").exists(): urllib.request.urlretrieve("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_rivers_lake_centerlines.geojson", C / "rivers.geojson")
    (a0, b0), (a1, b1) = px(LA1, LO0, Z), px(LA0, LO1, Z); xs, ys = range(int(a0 // 256), int(a1 // 256) + 1), range(int(b0 // 256), int(b1 // 256) + 1)
    def mosaic(layer, ext):
        with ThreadPoolExecutor(10) as ex: t = list(ex.map(tile, [(x, y, layer, ext) for y in ys for x in xs]))
        return np.vstack([np.hstack(t[i:i + len(xs)]) for i in range(0, len(t), len(xs))])
    if not (C / "night7.npz").exists(): np.savez_compressed(C / "night7.npz", a=mosaic("VIIRS_CityLights_2012", "jpg"), x0=xs[0] * 256, y0=ys[0] * 256)
    if not (C / "bluemarble7.jpg").exists(): Image.fromarray(mosaic("BlueMarble_NextGeneration", "jpeg")).save(C / "bluemarble7.jpg", quality=94)
    print("数据齐了")
