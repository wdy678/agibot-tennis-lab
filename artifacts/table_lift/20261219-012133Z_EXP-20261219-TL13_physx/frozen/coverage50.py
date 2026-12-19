"""Paired 50 Hz results. Only show measured samples and mark all failures."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
import sys

out=Path(sys.argv[1])
eps=json.loads((out/"episodes.json").read_text())
cfg=json.loads((out/"frozen/config.json").read_text())
points=cfg["points_mm"]
s=2
img=Image.new("RGB",(1540*s,935*s),"#f2f6f8")
d=ImageDraw.Draw(img)
ink,gray,teal,red,amber,grid,blue="#102c40","#49687e","#007c68","#be3650","#ba6311","#dce6ed","#2760ba"
def txt(x,y,t,n=20,color=ink,b=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if b else "Regular")+".ttc",s*n,index=2)
    d.text((s*x,s*y),t,font=f,fill=color,anchor=anchor)
def line(x,y,u,v,c=grid,w=1):
    d.line((s*x,s*y,s*u,s*v),c,s*w)
def marker(x,y,reason,new=False):
    X,Y=x*s,y*s
    r=10*s
    if not reason:
        d.ellipse((X-r,Y-r,X+r,Y+r),fill=teal)
    elif reason==["W_rest"]:
        d.polygon([(X,Y-12*s),(X-12*s,Y+10*s),(X+12*s,Y+10*s)],fill=amber)
    elif reason==["K_ik"]:
        d.line((X-r,Y-r,X+r,Y+r),fill=red,width=5*s)
        d.line((X-r,Y+r,X+r,Y-r),fill=red,width=5*s)
    else:
        raise ValueError(str(reason))
    if new:
        r=17*s
        d.ellipse((X-r,Y-r,X+r,Y+r),outline=blue,width=2*s)
txt(49,53,"A3  桌面抓球   /   50 Hz 跨版本复测",39,ink,True)
txt(1490,54,"身体、灵巧手与状态反馈均为 50 Hz   ·   每帧保持 20 ms",21,gray,False,"rm")
txt(50,108,"球心距近桌边的深度与横向偏移，单位为厘米。横向零点位于仿真世界 y = 24 cm，机器人面朝图上方。",21,gray)
for x,r,t in [(64,[],"抓起并保持 2 秒"),(373,["W_rest"],"球静置检查超速"),(690,["K_ik"],"逆运动学未收敛")]:
    marker(x,166,r)
    txt(x+24,167,t,20)
marker(1013,166,[],True)
txt(1040,167,"蓝圈标明 6 个新点",20)
txt(1490,167,"空白处未测",19,gray,False,"rm")
for j,(key,version) in enumerate([("S","源环境   ·   MuJoCo 3.1.6"),("T","目标环境   ·   MuJoCo 3.3.7")]):
    x=46+j*740
    data=[e for e in eps if e["domain"]==key and e["arm"]=="B" and e["bucket"] not in cfg["bias_mm"]]
    assert len(data)==25
    d.rounded_rectangle((s*x,212*s,(x+707)*s,812*s),16*s,"white",grid,2*s)
    txt(x+27,253,version,25,ink,True)
    txt(x+681,253,f"{sum(e['passed'] for e in data)} / 25",29,teal,True,"rm")
    xx=lambda y:x+375-2.65*y
    yy=lambda u:716-2.08*(60+u)
    for dep in [2,6,10,14,18]:
        y=yy(dep*10-60)
        line(x+70,y,x+680,y)
        txt(x+52,y,str(dep),18,gray,False,"rm")
    for side in (100,70,0,-70,-100):
        u=xx(side)
        line(u,313,u,716)
        txt(u,743,("左 " if side>0 else "右 " if side<0 else "")+str(abs(side)//10),17,gray,False,"mm")
    line(x+70,716,x+680,716,ink,3)
    for e in data:
        name=e["bucket"]
        a,h=points[name]
        marker(xx(h),yy(a),e["failures"],name in cfg["new"])
    for i,(names,title) in enumerate([(cfg["old"],"原有点"),(cfg["new"],"新增点")]):
        txt(x+90+i*304,781,f"{title}    {sum(e['passed'] and e['bucket'] in names for e in data)} / {len(names)}",20,ink,True)
both=[{e["bucket"] for e in eps if e["domain"]==k and e["arm"]=="B" and e["passed"] and e["bucket"] not in cfg["bias_mm"]} for k in "ST"]
txt(48,855,f"两端共同通过   {len(both[0]&both[1])} / 25",26,teal,True)
txt(483,857,"初始球位来自模拟动捕，图中不含另外的中心定位偏差测试及张手对照。",20,gray)
txt(48,901,"前移 1 cm，踝关节距近桌边 59.5 cm。每点每环境各一次，结果仅代表这些离散位置。",19,gray)
img.resize((1540,935),Image.Resampling.LANCZOS).save(out/"coverage.png")
