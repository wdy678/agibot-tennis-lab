"""Visualize states from TL16. Neither plot nor rendering affects acceptance."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from servo import audit

INK, DIM, PAPER, OK, FAIL = "#112e40", "#446174", "#f6f9fc", "#087461", "#b14229"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
FONTS = {}


def label(draw, x, y, msg, size=22, color=INK, bold=False, anchor="lm"):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(FONT+("Bold" if bold else "Regular")+".ttc", size, index=2)
    draw.text((x,y), msg, font=FONTS[key], fill=color, anchor=anchor)


def source(folder):
    def read(key):
        return json.loads((folder/(key+".json")).read_text())
    assert read("review")["episodes_sha"] == audit.sha(folder/"episodes.json")
    eps = {(e["domain"], e["bucket"]): e for e in read("episodes") if e["arm"]=="B"}
    assert len(eps) == 10
    assert all(audit.sha(folder/e["path"]) == e["sha256"] for e in eps.values())
    return eps


def overview(folder, eps):
    im = Image.new("RGB", (1580,1020), PAPER)
    d = ImageDraw.Draw(im)
    def t(*a):
        label(d,*a)
    d.rectangle((0,0,1580,134), fill=INK)
    t(64,48,"A3 桌面抓球    /    同一套 50 Hz 控制器，五个球位",37,"white",True)
    t(64,99,"理想合成定位     ·     踝中心距桌边 59.5 cm     ·     每个位置每端 1 次     ·     成功需抬球约 15 cm 并保持 2 秒",22,"#c5dce8")
    phase = {"hold":"保持时失力","raise":"抬升时失力","probe":"试提时失力"}
    for domain, left, heading in [("S",48,"MuJoCo"),("P",814,"PhysX   /   指尖内接球模型")]:
        rows = [e for (g,k),e in eps.items() if g == domain]
        success = sum(e["safe_pass"] for e in rows)
        d.rounded_rectangle((left,168,left+718,864),22,fill="white",outline="#d7e1eb",width=2)
        t(left+28,216,heading,30,INK,True)
        t(left+684,216,f"{success} / 5",36,OK if success==5 else FAIL,True,"rm")
        t(left+30,269,"距近桌边",18,DIM)
        x0, base = left+396,734
        d.rectangle((left+87,294,left+688,base),fill="#eef5fa")
        for cm in [2,6,10]:
            y = base-cm*36
            t(left+71,y,str(cm)+" cm",18,DIM,False,"rm")
            d.line((left+87,y,left+688,y),fill="#cbdbe7", width=2)
        for dy in [-7,0,7]:
            x = x0+dy*28
            d.line((x,294,x,base),fill="#cbdbe7",width=2)
            t(x,763,(f"{dy:+}" if dy else "0")+" cm",20,DIM,False,"mm")
        d.line((left+87,base,left+688,base),fill=INK,width=4)
        t(x0,818,"相对中心球位的横向偏移",21,DIM,False,"mm")
        for e in rows:
            sx,sy,_=e["observation"]["sim_m"]
            x,y=x0+round(100*(sy-.24))*28,base-round(100*(sx-.60))*36
            passed = e["safe_pass"]
            color = OK if passed else FAIL
            if passed:
                d.ellipse((x-15,y-15,x+15,y+15),fill=color)
                d.line([(x-7,y),(x-2,y+5),(x+8,y-6)], fill="white",width=3)
            else:
                d.polygon([(x-18,y),(x,y-18),(x+18,y),(x,y+18)],fill=color)
                d.line((x-5,y-5,x+5,y+5),fill="white",width=3)
                d.line((x-5,y+5,x+5,y-5),fill="white",width=3)
            t(x,y-39,"保持 2 秒" if passed else phase[e["last_phase"]],21,color,True,"mm")
            t(x,y+37,f"{e['final_lift_mm']/10:.2f} cm",20,INK,False,"mm")
    t(62,912,"点下方为终止帧的球心抬升高度。失力表示离桌后首次全手接触力为零，未观测到后续是否落地。",22,INK)
    t(62,961,"原始 PhysX 网格另测中心 4 档均未通过。图中只标记实测位置，点间区域、真实动捕与真机均未验证。",22,DIM)
    path = folder/"five_points.png"
    if not path.exists():
        im.save(path)
    assert np.array_equal(np.asarray(im), np.asarray(Image.open(path)))


def movie(folder, eps, preview):
    import imageio_ffmpeg
    import mujoco as mj
    m = audit.model(True)
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.vis.global_.offwidth, m.vis.global_.offheight = 1550, 1000
    m.vis.map.znear = .001
    m.vis.headlight.ambient[:] = .48
    m.vis.headlight.diffuse[:] = .46
    m.vis.headlight.specular[:] = .17
    m.light_diffuse[:] = .3
    sim = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    data = []
    for domain in "SP":
        e = eps[domain,"smoke"]
        assert e["safe_pass"]
        with np.load(folder/e["path"]) as z:
            data.append({k:z[k] for k in ("qpos","force","phase")})
    seconds = max(len(z["qpos"])-1 for z in data)/4000
    phases = ["对准","下探","三指合拢","试提","试停","抬升","到位","保持","站立","伸手"]
    accent = "#75e5cf"
    def frame(t, renderer):
        image = Image.new("RGB", (1520,900), INK)
        draw = ImageDraw.Draw(image)
        def txt(x,y,s,n=22,c="white",bold=False,anchor="lm"):
            label(draw,x,y,s,n,c,bold,anchor)
        for p,row in enumerate(data):
            i = min(round(t*4000), len(row["qpos"])-1)
            q = row["qpos"][i]
            sim.qpos[:] = q
            mj.mj_forward(m,sim)
            u = np.clip((t-2.)/2.4,0.,1.)
            u = u**3*(10-15*u+6*u**2)
            cam = mj.MjvCamera()
            cam.lookat[:] = (1-u)*np.array([.28,0.,.83])+u*np.array([.66,.24,.856])
            cam.azimuth,cam.elevation,cam.distance = 123-19*u,-9+3*u,2.31-1.914*u
            renderer.update_scene(sim,camera=cam,scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            left = p*764
            image.paste(Image.fromarray(renderer.render()), (left,86))
            txt(left+25,42,["MuJoCo","PhysX   /   指尖内接球模型"][p],30,"white",True)
            txt(left+723,42,phases[row["phase"][i]],27,accent,True,"rm")
            txt(left+26,722,f"球心抬升   {max(0.,(q[56]-.78)*100):5.2f} cm",26,accent,True)
            f = row["force"][i,[0,1,3]]
            txt(left+26,776,"拇指  /  食指  /  无名指      "+"    ".join(f"{x:.2f}" for x in f)+"  N",22)
        draw.rectangle((24,813,1496,816),fill="#547484")
        draw.rectangle((24,813,24+1472*t/seconds,816),fill=accent)
        txt(24,854,"A3  中心点成功样例    ·    理想合成定位    ·    控制与反馈 50 Hz    ·    两端状态均用 MuJoCo 渲染",21,"#c8e0ea")
        txt(1496,854,f"{t:.2f}  /  {seconds:.2f} s",22,"white",True,"rm")
        return image

    with mj.Renderer(m,598,756) as renderer:
        if preview:
            grid=Image.new("RGB",(760,3*450))
            for j,t in enumerate([0.,5.21,9.3]):
                grid.paste(frame(t,renderer).resize((760,450)),(0,450*j))
            grid.save(folder/"center_preview.png")
            return
        path=folder/"center_side_by_side.mp4"
        assert not path.exists()
        writer=imageio_ffmpeg.write_frames(str(path),(1520,900),fps=30,codec="libx264",
                  pix_fmt_out="yuv420p",macro_block_size=4,output_params=["-crf","17","-movflags","+faststart","-threads","2"])
        writer.send(None)
        try:
            for t in np.linspace(0,seconds,round(seconds*30)+1):
                writer.send(frame(t,renderer).tobytes())
        finally:
            writer.close()
        reader=imageio_ffmpeg.read_frames(str(path),pix_fmt="rgb24")
        meta=next(reader)
        assert meta["size"]==(1520,900) and sum(1 for x in reader)==round(seconds*30)+1
        print(path.name,meta["duration"],meta["fps"])


if __name__=="__main__":
    folder=Path(sys.argv[1])
    eps=source(folder)
    overview(folder,eps)
    movie(folder,eps,"--preview" in sys.argv)
