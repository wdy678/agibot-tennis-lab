"""Plot observed positions only. Horizontal axis is positive to the robot's left."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json

base=Path(__file__).resolve().parents[2]/"artifacts/table_lift"
get=lambda k: next(base.glob("*_EXP-20261217-"+k+"_*"))
A,B,C=map(get,("TL08","TL08B","TL08C"))
s=2
img=Image.new("RGB",(s*1560,s*1050),"#f4f8fa")
d=ImageDraw.Draw(img)
ink,muted,green,orange,rose,blue="#102b41","#47637a","#00786a","#bd4c13","#ab355a","#30649f"
def label(x,y,t,n=20,color=ink,b=False,anchor="lm"):
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if b else "Regular")+".ttc",s*n,index=2)
    d.text((s*x,s*y),t,fill=color,font=font,anchor=anchor)
def line(x,y,x2,y2,col="#cbd7e1",w=1):
    d.line((s*x,s*y,s*x2,s*y2),col,s*w)
def symbol(x,y,v,r=9):
    x,y,r=x*s,y*s,r*s
    if v=="Y":
        d.ellipse((x-r,y-r,x+r,y+r),fill=green)
    elif v=="V":
        d.polygon([(x,y-r-3),(x+r+3,y),(x,y+r+3),(x-r-3,y)],fill=orange)
    elif v=="K":
        d.line((x-r,y-r,x+r,y+r),rose,4*s)
        d.line((x-r,y+r,x+r,y-r),rose,4*s)
    else:
        d.rectangle((x-r,y-r,x+r,y+r),outline=blue,width=3*s)
def load(r,g,new=False):
    points=json.loads((r/"frozen/config.json").read_text())["positions_mm"]
    return [(points[e["bucket"]],"Y" if e["passed"] else e["failures"][0][0]) for e in
             json.loads((r/"episodes.json").read_text()) if e["arm"]=="B" and e["group"]==g and (not new or e["bucket"]!="smoke")]
def plot(x0,y0,data,title,highlight=False,new=False):
    ww=350
    d.rounded_rectangle((s*x0,s*y0,(x0+ww)*s,(y0+378)*s),radius=12*s,fill="#ffffff",outline="#7bb5b1" if highlight else "#dde6ec",width=s*2)
    label(x0+17,y0+28,title,20,green if highlight else ink,True)
    label(x0+ww-17,y0+28,f"{sum(k=='Y' for _,k in data)} / {len(data)}",21,ink,True,"rm")
    X=lambda y: x0+190-1.44*y
    Y=lambda x: y0+319-1.33*(60+x)
    for p in [-40,0,40,80,120]:
        line(x0+49,Y(p),x0+330,Y(p))
        label(x0+39,Y(p),str((60+p)//10),15,muted,False,"rm")
    for y in (70,0,-70):
        line(X(y),y0+64,X(y),y0+319)
        label(X(y),y0+344,("左 7" if y>0 else "右 7" if y<0 else "0"),16,muted,False,"mm")
    line(x0+49,y0+319,x0+330,y0+319,ink,3)
    for (p,y),v in data:
        symbol(X(y),Y(p),v,7 if new else 9)
    if highlight:
        x,y=X(0),Y(120)
        d.ellipse(((x-16)*s,(y-16)*s,(x+16)*s,(y+16)*s),outline=green,width=2*s)
label(45,50,"站近 1 厘米，多抓到一个开发点",39,ink,True)
label(1515,52,"A3   /   MuJoCo    ·    身体 50 Hz 下发，接收端插值",21,muted,False,"rm")
label(46,106,"纵轴为距近桌边的深度，横轴为相对中心的左右偏移，单位均为厘米。粗线是近桌边，空白处未测。",21,muted)
for x,v,t in [(61,"Y","成功抬起并保持 2 秒"),(375,"V","视觉定位失败"),(637,"K","逆运动学失败"),(903,"W","球静置检查失败")]:
    symbol(x,158,v)
    label(x+22,158,t,20,ink)
label(1510,158,"开发集    /    每站位 19 点",19,muted,True,"rm")
for j,(root,g,title) in enumerate([(A,"G0","原站位"),(B,"G10","前移 1 cm"),(A,"G30","前移 3 cm"),(A,"G60","前移 6 cm")]):
    plot(45+373*j,197,load(root,g),title,g=="G10")
plot(45,610,load(C,"G0",True),"原站位  ·  新点",new=True)
plot(418,610,load(C,"G10",True),"前移 1 cm  ·  新点",new=True)
label(815,646,"换到 12 个新位置，两个站位结果相同",30,ink,True)
label(815,704,"常规位置均为 6/6，远端均为 3/6。",23,green,True)
label(815,746,"3 个失败点均在下探前停止，其中 1 个定位失败，",21,muted)
label(815,778,"2 个未通过逆运动学检查。",21,muted)
line(815,814,1509,814)
label(815,850,"开发集圈出的点距桌边 18 cm。前移 1 cm 后保留了",20,ink)
label(815,882,"原先的 14 个成功点。前移 6 cm 也能抓到该点，",20,ink)
label(815,914,"但同时丢失 3 个近端点。",20,ink)
label(815,965,"前移 1.5 cm 在张手对照时停止，未进行抓取。",18,muted)
label(45,1019,"TL08  /  TL08B  /  TL08C     每点每站位一次，未对连续区域或真机成功率作估计。",17,muted)
img.resize((1560,1050),Image.Resampling.LANCZOS).save(C/"stance_map.png")
