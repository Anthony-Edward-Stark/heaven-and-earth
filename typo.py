"""英文字幕：Jost（开源的几何无衬线），全大写，拉开字距。"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
F=str(Path(__file__).resolve().parent/"fonts"/"Jost.ttf"); _c={}
def font(sz,w):
    k=(sz,w)
    if k not in _c: f=ImageFont.truetype(F,sz); f.set_variation_by_axes([w]); _c[k]=f
    return _c[k]
def line(W,H,txt,cx,cy,size,track,weight=300,S=4):
    """返回 0–1 的字形遮罩；cx、cy 是中心（像素），track 是以字号为单位的字距"""
    f=font(int(round(size*S)),weight); ws=[f.getlength(c) for c in txt]; tot=sum(ws)+track*size*S*(len(txt)-1); h=int(size*S*1.7); w=int(tot+size*S); m=Image.new("L",(w,h),0); d=ImageDraw.Draw(m); x=size*S/2
    for c,a in zip(txt,ws): d.text((x,h/2),c,font=f,fill=255,anchor="lm"); x+=a+track*size*S
    x0=cx-w/S/2; y0=cy-h/S/2; ix,iy=int(np.floor(x0)),int(np.floor(y0)); m=m.transform((w+S,h+S),Image.AFFINE,(1,0,-(x0-ix)*S,0,1,-(y0-iy)*S),Image.BICUBIC); m=m.resize(((w+S)//S,(h+S)//S),Image.BOX); o=np.zeros((H,W),np.float32); a=np.asarray(m,np.float32)/255
    X0,Y0=max(ix,0),max(iy,0); X1,Y1=min(ix+a.shape[1],W),min(iy+a.shape[0],H); o[Y0:Y1,X0:X1]=a[Y0-iy:Y1-iy,X0-ix:X1-ix]; return o
def fade(t,t0,t1,i=.95,o=1.1):
    a=min(1,max(0,(t-t0)/i)); b=min(1,max(0,(t1-t)/o)); s=lambda x:x*x*(3-2*x); return s(a)*s(b)
def put(im,mask,col,op,blur=0):
    if op<=0.001: return im
    if blur>.2: mask=np.asarray(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)),np.float32)/255
    a=(mask*op)[...,None]; return im*(1-a)+np.array(col,np.float32)*a
