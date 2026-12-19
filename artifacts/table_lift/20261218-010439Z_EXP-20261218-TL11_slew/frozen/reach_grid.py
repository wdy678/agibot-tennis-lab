"""One view per trial. No simulation step, just forward kinematics of logged states."""
import sys
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import mujoco as mj
import numpy as np

root=Path(sys.argv[1])
ep={e["bucket"]:e for e in json.loads((root/"episodes.json").read_text()) if e["arm"]=="B"}
layout=["far_left","far","far_right","left","smoke","right","near_left","near","near_right"]
assert all(ep[name]["passed"] for name in layout)
m=mj.MjModel.from_binary_path(str(root/"frozen/model.mjb"))
m.vis.map.znear=.001
m.vis.headlight.ambient[:]=.48
m.vis.headlight.diffuse[:]=.46
m.light_diffuse[:]=.30
d=mj.MjData(m)
cam=mj.MjvCamera()
cam.lookat[:]=[.660,.24,.862]
cam.azimuth=119
cam.elevation=-8
cam.distance=.394
opt=mj.MjvOption()
opt.geomgroup[3:]=0
teal="#73ecdb"
ink="#0e1e2e"
white="#eff8fd"
size=(1344,1056)
fps=24
fonts={n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if n>20 else "Regular")+".ttc",n,index=2) for n in (17,19,21,27,29)}
traces=[]
for name in layout:
    item=ep[name]
    with np.load(root/item["path"]) as f:
        traces.append((item,f["qpos"]))


def image(index,renderer):
    page=Image.new("RGB",size,ink)
    draw=ImageDraw.Draw(page)
    def label(x,y,text,n,c=white):
        draw.text((x,y),text,fill=c,font=fonts[n],anchor="lm")
    initial=index<0
    label(20,36,"A3    /    九个网格球位的"+("图像定位" if initial else "同步抓取"),29)
    label(545,36,"原始相机画面    ·    青色标记为检测球心" if initial else "MuJoCo 逐帧回放    ·    固定观察视角",19)
    label(1108,36,"定位误差" if initial else f"{index/4000:.2f}  s",27,teal)
    for i,(e,q) in enumerate(traces):
        x,y=15+(i%3)*442,75+(i//3)*304
        if initial:
            photo=Image.open(root/e["image"]).convert("RGB")
            u,v=e["observation"]["uv"]
            marks=ImageDraw.Draw(photo)
            marks.ellipse((u-52,v-52,u+52,v+52),outline=teal,width=3)
            marks.line((u-12,v,u+12,v),fill=teal,width=4)
            marks.line((u,v-12,u,v+12),fill=teal,width=4)
            tile=photo.crop((80,85,560,367)).resize((432,254))
            result=f"{e['localization_mm']:.3f} mm"
        else:
            k=min(index,len(q)-1)
            d.qpos[:]=q[k]
            mj.mj_forward(m,d)
            renderer.update_scene(d,camera=cam,scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            tile=Image.fromarray(renderer.render())
            result=f"↑ {max(0,1000*(q[k,56]-.78)):.1f} mm"
        page.paste(tile,(x,y))
        a,b=np.array(e["start_xy_mm"])-[660,240]
        label(x+4,y+274,f"X {a:+g}     Y {b:+g}",19)
        label(x+273,y+274,result,21,teal)
    label(20,1016,"X 为前后偏移，Y 为左右偏移，单位 mm。"+("TL04    从同一站立姿态开始。" if initial else "箭头表示球心抬升高度。较早结束的回合停在末帧。"),19)
    return page


with mj.Renderer(m,254,432) as renderer:
    video=root/"nine_positions.mp4"
    assert not video.exists()
    writer=imageio_ffmpeg.write_frames(str(video),size,fps=fps,codec="libx264",pix_fmt_out="yuv420p",
                    output_params=["-crf","16","-movflags","+faststart","-threads","1"])
    writer.send(None)
    try:
        intro=image(-1,renderer)
        intro.save(root/"sight.png")
        for _ in range(2*fps):
            writer.send(intro.tobytes())
        samples=int(np.ceil(max(len(q)-1 for _,q in traces)*fps/4000))
        for t in range(samples+1):
            im=image(round(t*4000/fps),renderer)
            writer.send(im.tobytes())
            if t in (124,samples):
                im.save(root/("grip.png" if t==124 else "held.png"))
    finally:
        writer.close()

