# 天地有大美 · Heaven and Earth

一支用 AI 做的测试短片，一分钟，画面和音乐全部用代码生成。同一道弧线从头到尾不动，依次变成水墨、青花瓷、景泰蓝、翡翠手镯、故宫檐下、天坛、长城秋色、云锦、石拱古桥、油纸伞、窗花、敦煌驼队、敦煌藻井、铜活字、梯田日出和青绿山水长卷，最后变成地球的边缘：全国的灯火亮着，太阳从东边升起，江河从源头一条条亮到海。

字幕取自《庄子·知北游》「天地有大美而不言」：HEAVEN AND EARTH / HAVE GREAT BEAUTY / BUT DO NOT SPEAK OF IT。

![短片截图](stills.jpg)

成片：[heaven-and-earth.mp4](heaven-and-earth.mp4)（1920×804，24 fps，58 秒）

## 怎么做的

- **弧线**（`arc.py`）：把纹样贴到半径 2300 像素的球面边缘，逐像素打光：沿光的方向在高度图上落影，凹处压暗，釉面和金属有反光，最后加上镜头的虚实、光晕和颗粒。所有镜头同一个球、同一个转速。
- **器物**（`crafts.py`、`bangle.py`）：缠枝莲、海水江崖、斗拱彩画、藻井莲瓣、喜上眉梢的窗花、千字文字块都由程序画出，带颜色、高度和光泽；手镯按真的环面算透光和反光。
- **建筑**（`temple.py`、`bridge.py`）：祈年殿按实际比例做成旋转体，立在汉白玉圆台上；古桥照赵州桥的敞肩拱，拱腹、水面和倒影逐条光线算。
- **山川**（`lands.py`、`qinglu.py`、`scene.py`、`rend.py`）：片头的远山和青绿长卷里的山是真实地形，由高程数据渲染，再按水墨和青绿设色。
- **大地**（`earth.py`）：高程、江河、夜间灯光和白天的颜色都是真实数据。画面不表示任何边界。
- **会动的**（`live.py`）：仙鹤、驼队、雨、雪、落叶和有体积的云。
- **配乐**（`music.py`）：古筝、断奏弦乐、箫、大鼓、梆子、镲、锣全部合成，没有采样。每分钟 120 拍，一小节一个镜头。
- **分工**：选题、要求和取舍由我来定，镜头设计和代码由 Claude Code 完成，配乐由 Codex 试听提意见后修改。

除 NASA 的卫星影像外，没有用照片、视频或图片素材。

## 重新渲染

需要 Python 3.12 以上和思源宋体（Noto Serif CJK）。第一次运行会下载高程瓦片。

```sh
pip install -r requirements.txt
python fetch.py                       # 江河、夜光、真彩色影像
./run.sh open ink porcelain cloisonne jade eaves temple wall yunjin bridge umbrella papercut dune caisson type terrace scroll earth
python music.py runs/music.wav
python render.py comp
```

## 数据

- 高程：SRTM 等，经 AWS Terrain Tiles
- 夜间灯光、白天真彩色：NASA Earth Observatory / GIBS（VIIRS City Lights 2012、Blue Marble Next Generation）
- 江河：Natural Earth；漓江水面：© OpenStreetMap contributors（ODbL）
- 字体：Jost、Noto Serif CJK（SIL OFL）

## English

A one-minute test film made with AI and drawn entirely in code. A single arc never moves. It becomes, in turn, ink-wash mountains, blue-and-white porcelain, cloisonné, a jade bangle, the eaves of the Forbidden City, the Temple of Heaven, the Great Wall in autumn, silk brocade, an old stone arch bridge, an oil-paper umbrella, a paper-cut window, a camel caravan, a Dunhuang ceiling, bronze movable type, rice terraces at sunrise and a blue-green landscape scroll. Finally it becomes the edge of the Earth, where city lights, sunrise and rivers come from real satellite, elevation and river data. The words come from the *Zhuangzi*: "Heaven and earth have great beauty but do not speak of it." I set the subject, the brief and the edits; Claude Code designed the shots and wrote the code.

## 许可证

代码 MIT。数据按各自来源的许可。
