"""Draw only the measured points. Uses Pillow and Noto CJK Regular / Bold."""
from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

from retain_trace import DEFAULT, check, load

INK, SLATE, TEAL, RED = "#102f43", "#486478", "#006b59", "#b53f23"


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size, index=2)


def plot(folder):
    check(folder)
    rows = load(folder, "episodes.json")
    score = load(folder, "metrics.json")
    pts = load(folder, "frozen/config.json")["points_mm"]
    im = Image.new("RGB", (1520, 920), "#f1f6f9")
    d = ImageDraw.Draw(im)

    def text(x, y, msg, size=21, fill=INK, bold=False, anchor="mm"):
        d.text((x, y), msg, fill=fill, font=font(size, bold), anchor=anchor)

    d.rectangle((0, 0, 1520, 148), INK)
    text(52, 52, "A3 桌面抓球    /    50 Hz 跨引擎验证", 38, "white", True, "lm")
    text(52, 105, "理想合成定位    ·    同一控制器和局部指端球面    ·    每个球位每端 1 次", 22, "#c2d9e7", False, "lm")
    text(1463, 65, f'共同通过   {len(score["matched"])} / 5', 35, "#86ebd3", True, "rm")
    for side, (domain, title) in enumerate([("S", "MuJoCo"), ("P", "PhysX")]):
        left = 42+735*side
        d.rounded_rectangle((left, 174, left+701, 787), 22, "white", "#d5e1e9", 2)
        text(left+32, 218, title, 32, INK, True, "lm")
        text(left+663, 218, f'{len(score["passed"][domain])} / 5', 31, INK, True, "rm")
        base, mid = 670, left+390
        text(left+90, 272, "距近桌边", 18, SLATE, False, "rm")
        d.rectangle((left+103, 275, left+676, base), "#edf4f9")
        for cm in (2, 6, 10):
            y = base-cm*33
            text(left+85, y, f"{cm} cm", 19, SLATE, False, "rm")
            d.line((left+103, y, left+676, y), "#c5d6e1", 2)
        for cm in (-7, 0, 7):
            x = mid+cm*26
            d.line((x, 275, x, base), "#c5d6e1", 2)
            text(x, 697, (f"{cm:+}" if cm else "0")+" cm", 20, SLATE)
        d.line((left+103, base, left+676, base), INK, 4)
        text(mid, 749, "相对中心球位的横向偏移", 21, SLATE)
        for e in rows:
            if e["domain"] != domain or e["profile"] != "raw-"+score["selected"]:
                continue
            k = e["bucket"]
            dx, dy = pts[k]
            x, y = mid+dy*2.6, base-(6+dx/10)*33
            ok = e["safe_pass"]
            color = TEAL if ok else RED
            if ok:
                d.ellipse((x-15, y-15, x+15, y+15), color)
                d.line([(x-8, y), (x-2, y+6), (x+8, y-7)], "white", 3)
                caption = "通过" if k != "smoke" else "中心通过"
            else:
                assert e["failures"] == ["G_sample_early"]
                ms = (e["lift_start"]-e["controller_lift"])*.25
                caption = f"提前 {ms:g} ms"
                d.polygon([(x, y-18), (x+18, y), (x, y+18), (x-18, y)], color)
                for a in (1, -1):
                    d.line((x-5, y-5*a, x+5, y+5*a), "white", 3)
            text(x, y-36, caption, 21, color, True)
            text(x, y+34, f'{e["final_lift_mm"]/10:.2f} cm', 19)
    text(52, 833, "点下方为最终抬升高度。两个红点都保持了 2 秒，但试提指令早于三指连续受力判据允许的时刻，因此计为失败。", 22, INK, False, "lm")
    text(52, 880, "中心球位参与选型，四角共同通过 2 / 4。只展示实测离散位置，点间区域、带噪动捕与真机尚未验证。", 21, SLATE, False, "lm")
    path = folder/"five_points.png"
    if not path.exists():
        im.save(path)
    assert im.tobytes() == Image.open(path).tobytes()


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
