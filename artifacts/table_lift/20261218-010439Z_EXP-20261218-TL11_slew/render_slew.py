"""Read-only replay from physical states. Smooth camera pan in the detail view."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

D = Path(sys.argv[1])
from servo import audit
stem = "T_p12_B"
assert "TL11" in D.name and mj.__version__=="3.3.7"
ep = next(e for e in json.loads((D/"episodes.json").read_text()) if e["key"]==stem)
assert ep["passed"] and audit.sha(D/ep["path"])==ep["sha256"]
with np.load(D/ep["path"]) as a:
    z={k:a[k] for k in ("qpos","ball","clearance","force","phase","flags","wrist")}
m=audit.model(True)
m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
m.vis.global_.offwidth=1600
m.vis.global_.offheight=1000
m.vis.map.znear=.001
m.vis.headlight.ambient[:]=.48
m.vis.headlight.diffuse[:]=.46
m.vis.headlight.specular[:]=.17
m.light_diffuse[:]=.3
d=mj.MjData(m)
opt=mj.MjvOption()
opt.geomgroup[3:]=0
fps=30
fonts={i:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if i>=25 else "Regular")+".ttc",i,index=2) for i in (18,20,23,27,32)}
bg,fg,muted,cyan="#0a1929","#f1f7fe","#adc0d1","#69e9d2"
phases=["对准","下探","三指合拢","试提","试停","抬升","到位","稳定保持","站立","伸手"]
if ep["arm"]=="A":
    phases[2:8]=["张手对照","空提","停留","抬手","到位","空手保持"]
label="全身、手及反馈 50 Hz"


def view(r,point,az,elev,dist):
    c=mj.MjvCamera()
    c.lookat[:],c.azimuth,c.elevation,c.distance=point,az,elev,dist
    r.update_scene(d,camera=c,scene_option=opt)
    r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    return Image.fromarray(r.render())


def frame(i,r):
    d.qpos[:]=z["qpos"][i]
    mj.mj_forward(m,d)
    t=i/4000
    p=z["phase"][i]
    im=Image.new("RGB",(1520,960),bg)
    im.paste(view(r,[.28,0,.83],123,-9,2.31),(0,86))
    u=np.clip((t-.45)/2.8,0.,1.)
    u=u**3*(10-15*u+6*u**2)
    x,y=z["ball"][0,:2]
    point=(1-u)*np.array([.392,.245,.938])+u*np.array([x,y,.868])
    im.paste(view(r,point,104,-6,1.03-.659*u),(764,86))
    draw=ImageDraw.Draw(im)
    def txt(x,y,msg,n=20,c=fg):
        draw.text((x,y),msg,font=fonts[n],fill=c,anchor="lm")
    txt(26,41,"A3    /    远端拾球  ·  限速版",32)
    txt(424,43,"MuJoCo    ·    "+label,20,muted)
    txt(790,41,phases[p],32,cyan)
    txt(1202,43,f"{t:5.2f} s    /    {ep['steps']/4000:.2f} s",23)
    for col,(name,value) in enumerate([
        ("球心抬升",f"{max(0,(z['ball'][i,2]-.78)*1000):.1f} mm"),
        ("五指当前最小净空",f"{z['clearance'][i,:5].min()*1000:.2f} mm"),
        ("累计手桌接触",f"{int(z['flags'][:i+1,2].sum())} 步"),
        ("拇指  /  食指  /  无名指","   ".join(f"{f:.2f}" for f in z["force"][i,[0,1,3]])+"  N")]):
        px=[28,350,790,1110][col]
        txt(px,804,name,20,muted)
        txt(px,848,value,32 if col!=3 else 27,cyan if col==2 else fg)
    draw.rectangle((27,890,1491,894),fill="#314958")
    draw.rectangle((27,890,27+int(1464*i/ep["steps"]),894),fill=cyan)
    txt(28,922,f"球心距近桌边 {(x-.6)*100:.1f} cm     初始踝关节距桌边 59.5 cm",18,muted)
    txt(655,922,"MuJoCo 3.3.7    ·    指令保持 20 ms    ·    模拟动捕",18,muted)
    if ep["hold_start"] and i>=ep["hold_start"]:
        txt(1295,922,f"保持   {(i-ep['hold_start'])/4000:.2f} s",20,cyan)
    return im


with mj.Renderer(m,680,756) as renderer:
    if "--preview" in sys.argv:
        grid=Image.new("RGB",(1140,720))
        for j,i in enumerate([0,6200,20700,ep['steps']]):
            grid.paste(frame(i,renderer).resize((570,360)),(j%2*570,j//2*360))
        grid.save(D/(stem+"_preview.png"))
    else:
        video=D/(stem+"_50hz.mp4")
        assert not video.exists()
        writer=imageio_ffmpeg.write_frames(str(video),(1520,960),fps=fps,codec="libx264",
               pix_fmt_out="yuv420p",output_params=["-crf","16","-movflags","+faststart","-threads","2"])
        writer.send(None)
        try:
            n=round(ep["steps"]*fps/4000)
            for k in range(n+1):
                i=round(k*ep["steps"]/n)
                im=frame(i,renderer)
                writer.send(im.tobytes())
                if k==n:
                    im.save(D/(stem+"_50hz.png"))
        finally:
            writer.close()
        print(video,n+1)
