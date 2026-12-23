# 天地有大美 · Heaven and Earth

一分钟短片，画面和音乐全部用代码生成。同一道弧线从头到尾不动，依次变成水墨、青花瓷、景泰蓝、玉、故宫檐下、长城秋色、云锦、油纸伞、敦煌驼队、敦煌藻井、铜活字、梯田日出和青绿山水长卷，最后变成地球的边缘：全国的灯火亮着，太阳从东边升起，江河从源头一条条亮到海。

字幕取自《庄子·知北游》「天地有大美而不言」：HEAVEN AND EARTH / HAVE GREAT BEAUTY / BUT DO NOT SPEAK OF IT。

![短片截图](stills.jpg)

成片：[heaven-and-earth.mp4](heaven-and-earth.mp4)（1920×804，24 fps，59 秒）

## 怎么做的

- **纹样**（`crafts.py`、`lands.py`）：缠枝莲、回纹、海水江崖、斗拱彩画、藻井莲瓣、千字文字块等都是程序画的，先生成一张平铺的纹样，带颜色、高度和光泽。
- **弧线**（`arc.py`）：把纹样贴到一个半径 2300 像素的球面边缘，逐像素算光照。所有镜头用同一个球、同一个转速，只换材质和灯光。
- **山水**（`scene.py`、`rend.py`、`qinglu.py`）：片头的远山和青绿长卷里的山是真实地形，由高程数据渲染，再按水墨和青绿设色。
- **大地**（`earth.py`）：高程、江河和夜间灯光都是真实数据。画面不表示任何边界。
- **配乐**（`music.py`）：古筝、弦乐、箫、太鼓、锣全部合成，没有采样。一拍 0.625 秒，切镜头都在拍上。
- **分工**：选题、要求和取舍由我来定，镜头设计和代码由 Claude Code 完成，配乐请 Codex 听过一遍再改。

除 NASA 的夜光影像外，没有用照片、视频或图片素材。

## 重新渲染

需要 Python 3.12 以上，思源宋体（Noto Serif CJK）。第一次运行会下载高程瓦片。

```sh
pip install -r requirements.txt
python fetch.py                       # 江河、水面、夜光数据
./run.sh open ink porcelain cloisonne jade eaves wall yunjin umbrella dune caisson type terrace scroll earth
python music.py runs/music.wav
python render.py comp
```

## 数据

- 高程：SRTM 等，经 AWS Terrain Tiles
- 夜间灯光：NASA Earth Observatory / GIBS，VIIRS City Lights 2012
- 江河：Natural Earth；漓江水面：© OpenStreetMap contributors（ODbL）
- 字体：Jost、Noto Serif CJK（SIL OFL）

## English

A one-minute film drawn entirely in code. A single arc never moves. It becomes, in turn, ink-wash mountains, blue-and-white porcelain, cloisonné, jade, the eaves of the Forbidden City, the Great Wall in autumn, silk brocade, an oil-paper umbrella, a camel caravan, a Dunhuang ceiling, bronze movable type, rice terraces at sunrise and a blue-green landscape scroll. Finally it becomes the edge of the Earth, where city lights, sunrise and rivers are drawn from real elevation, night-light and river data. The words come from the *Zhuangzi*: "Heaven and earth have great beauty but do not speak of it." I set the subject, the brief and the edits; Claude Code designed the shots and wrote the code.

## 许可证

代码 MIT。数据按各自来源的许可。
