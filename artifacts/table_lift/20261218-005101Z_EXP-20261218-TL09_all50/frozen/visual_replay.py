"""Render recorded states only. No physics steps, no interpolated ball motion."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

FPS = 30
D = Path(sys.argv[1])
stem = sys.argv[2] if len(sys.argv)>2 else "far_left_B"
ep = next(e for e in json.loads((D/"episodes.json").read_text()) if e["path"]==stem+".npz")
with np.load(D/ep["path"]) as a:
    z = {name:a[name] for name in ("qpos","ball","clearance","force","phase","flags")}
m = mj.MjModel.from_binary_path(str(D/"frozen/model.mjb"))
m.vis.global_.offwidth = 1600
m.vis.global_.offheight = 1100
m.vis.map.znear = .001
m.vis.headlight.ambient[:] = .48
m.vis.headlight.diffuse[:] = .46
m.vis.headlight.specular[:] = .17
m.light_diffuse[:] = .3
d = mj.MjData(m)
opt = mj.MjvOption()
opt.geomgroup[3:] = 0
fontpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
fonts = {i:ImageFont.truetype(fontpath+("Bold" if i>=26 else "Regular")+".ttc",i,index=2)
         for i in (18,20,24,26,30,34)}
ink,bright,pale,teal = "#102131","#f3f8fb","#a7bcc9","#58dfc8"


def view(r, point, az, elev, dist):
    c = mj.MjvCamera()
    c.lookat[:],c.azimuth,c.elevation,c.distance = point,az,elev,dist
    r.update_scene(d,camera=c,scene_option=opt)
    r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    return Image.fromarray(r.render())


def frame(i,r):
    d.qpos[:] = z["qpos"][i]
    mj.mj_forward(m,d)
    assert np.allclose(d.body("pingpong_ball").xpos,z["ball"][i],atol=1e-9,rtol=0)
    im = Image.new("RGB",(1440,896),ink)
    im.paste(view(r,[.30,0,.8],128,-9,2.25),(0,84))
    im.paste(view(r,[.66,.24,.871],103,-4,.365),(724,84))
    thumb=Image.open(D/ep['image']).convert('RGB')
    marker=ImageDraw.Draw(thumb)
    x,y=ep['observation']['uv']
    marker.ellipse((x-50,y-50,x+50,y+50),outline=teal,width=4)
    marker.line((x-11,y,x+11,y),fill=teal,width=4)
    marker.line((x,y-11,x,y+11),fill=teal,width=4)
    im.paste(thumb.resize((208,156)),(1220,502))
    draw = ImageDraw.Draw(im)
    def label(pos,text,size,color=bright):
        draw.text(pos,text,font=fonts[size],fill=color,anchor="lm")
    label((1224,679),f"初始图像   {ep['localization_mm']:.3f} mm",18)
    label((27,39),"A3    /    桌面拾球",30)
    label((345,41),"MuJoCo   ·   图像定位与抓取",20,pale)
    if stem.endswith("_A"):
        phases=["预备","下探","张手等待","空提","暂停","上行","到位","保持"]
    else:
        phases=["预备","下探","三指合拢","试提","暂停","上行","到位","保持"]
    label((762,40),phases[z["phase"][i]],30,teal)
    label((1090,42),f"{i/4000:.2f} s    /    {ep['steps']/4000:.2f} s",24)
    label((28,736),"球心抬升",20,pale)
    label((28,781),f"{max(0,(z['ball'][i,2]-.78)*1000):.1f} mm",34)
    label((338,736),"五指当前最小净空",20,pale)
    label((338,781),f"{z['clearance'][i,:5].min()*1000:.2f} mm",34)
    label((712,736),"累计手桌接触",20,pale)
    label((712,781),f"{int(z['flags'][:i+1,2].sum())} 步",34,teal)
    label((1035,736),"拇指   /   食指   /   无名指",20,pale)
    load = z["force"][i,[0,1,3]]
    label((1035,781),"   ".join(f"{f:.2f}" for f in load)+"  N",26)
    draw.rectangle((29,833,1408,837),fill="#314958")
    draw.rectangle((29,833,29+int(1379*i/ep["steps"]),837),fill=teal)
    label((28,865),"TL02     /     "+stem+"     ·     净空相对桌面白线最高处测量",18,pale)
    if ep["hold_start"] and i>=ep["hold_start"]:
        label((1165,865),f"保持   {(i-ep['hold_start'])/4000:.2f} s",20,teal)
    return im


with mj.Renderer(m,624,716) as renderer:
    video = D/(stem+".mp4")
    assert not video.exists()
    writer = imageio_ffmpeg.write_frames(str(video),(1440,896),fps=FPS,
            codec="libx264",pix_fmt_out="yuv420p",output_params=["-crf","16","-movflags","+faststart","-threads","1"])
    writer.send(None)
    try:
        n = round(ep["steps"]*FPS/4000)
        for k in range(n+1):
            i = round(k*ep["steps"]/n)
            im = frame(i,renderer)
            writer.send(im.tobytes())
            if k==n:
                im.save(D/(stem+".png"))
    finally:
        writer.close()
    print(video,n+1,flush=True)

