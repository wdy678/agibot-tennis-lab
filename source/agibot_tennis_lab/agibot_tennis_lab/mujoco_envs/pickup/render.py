"""Offscreen 3D video for pickup episodes (auxiliary view, contract §11/§13.6).

The video is a *view*; the success verdict always comes from the per-episode
record and ``pickup.criteria``.  Frames are rendered from the live MuJoCo data
at 50 Hz control rate, with a fixed main camera plus a close-up inset that
tracks the ball.  The overlay reports time, phase, ball height above the table
and per-finger support contact/force.

MUJOCO_GL must be set by the entrypoint *before* importing mujoco (the screen
runner sets ``MUJOCO_GL=egl``).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # optional, only needed when video is written
    import imageio.v2 as imageio
except Exception:  # pragma: no cover
    imageio = None

import mujoco

MAIN_CAMERA = {"azimuth": 238.0, "elevation": 10.0, "distance": 0.82,
               "lookat": (0.65, 0.16, 0.80)}
BALL_HIGHLIGHT_RGBA = (1.0, 0.85, 0.10, 1.0)


def _font(size):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


class EpisodeVideo:
    """Write one MP4; call ``add`` once per control step."""

    def __init__(self, model, path, width=1280, height=720, fps=25, title=""):
        if imageio is None:
            raise RuntimeError("imageio is required for video output")
        self.width, self.height, self.fps = width, height, fps
        self.title = title
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth = MAIN_CAMERA["azimuth"]
        self.cam.elevation = MAIN_CAMERA["elevation"]
        self.cam.distance = MAIN_CAMERA["distance"]
        self.cam.lookat[:] = MAIN_CAMERA["lookat"]
        self.writer = imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=8,
            macro_block_size=None)
        self.writer_path = str(path)
        self.n_frames = 0
        self._last = None
        # Display-only highlight so the 4 cm ball is distinguishable from the
        # red palm cover; geom_rgba has no physical effect and is not evidence.
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "toss_ball")
        self._model = model
        self._ball_gid = gid
        self._ball_rgba_saved = None
        if gid >= 0:
            self._ball_rgba_saved = model.geom_rgba[gid].copy()
            model.geom_rgba[gid] = BALL_HIGHLIGHT_RGBA
        self.title = title + ("  |  ball highlighted yellow (display only)"
                              if gid >= 0 else "")
        self._font = _font(20)
        self._font_small = _font(16)
        self._font_big = _font(30)

    # ── frame assembly ──────────────────────────────────────────────────────

    def _overlay(self, frame, ball_center, phase, time_s, ball_bottom_z,
                 table_z, supports, forces):
        im = frame
        draw = ImageDraw.Draw(im, "RGBA")
        h_mm = (float(ball_bottom_z) - float(table_z)) * 1000.0
        panel = [8, 8, 470, 108]
        draw.rectangle(panel, fill=(0, 0, 0, 150))
        draw.text((16, 12),
                  "t = %5.2f s   phase = %s" % (time_s, phase),
                  font=self._font, fill=(255, 255, 255))
        draw.text((16, 40),
                  "ball bottom above table: %+7.1f mm" % h_mm,
                  font=self._font,
                  fill=(120, 255, 120) if h_mm >= 50.0 else (255, 220, 120))
        def _flag(v):
            return "1" if v else "0"
        draw.text((16, 68),
                  "support  thumb=%s index=%s middle=%s" % (
                      _flag(supports["thumb"]), _flag(supports["index"]),
                      _flag(supports["middle"])),
                  font=self._font_small, fill=(210, 230, 255))
        draw.text((16, 88),
                  "force N  thumb=%.3f index=%.3f middle=%.3f" % (
                      forces["thumb"], forces["index"], forces["middle"]),
                  font=self._font_small, fill=(210, 230, 255))

        # Height gauge 0..100 mm on the left edge (above the title strip).
        x0 = 54
        y0 = self.height - 90
        y1 = self.height - 370
        draw.rectangle([x0 - 18, y1 - 10, x0 + 34, y0 + 8],
                       fill=(0, 0, 0, 140))
        for k in range(0, 101, 25):
            yk = y0 - (y0 - y1) * (k / 100.0)
            draw.line([x0 - 10, yk, x0 + 6, yk], fill=(180, 180, 180))
            draw.text((x0 + 10, yk - 8), "%d" % k, font=self._font_small,
                      fill=(200, 200, 200))
        ym = y0 - (y0 - y1) * min(max(h_mm, 0.0), 100.0) / 100.0
        draw.polygon([(x0 + 2, ym), (x0 - 10, ym - 8), (x0 - 10, ym + 8)],
                     fill=(255, 80, 80))

        # Title strip at the bottom.
        draw.rectangle([8, self.height - 34, 720, self.height - 8],
                       fill=(0, 0, 0, 140))
        draw.text((16, self.height - 32), self.title,
                  font=self._font_small, fill=(235, 235, 235))
        return im

    def add(self, data, *, phase, time_s, ball_bottom_z, table_z,
            ball_center, supports, forces):
        self.renderer.update_scene(data, camera=self.cam)
        frame = Image.fromarray(self.renderer.render().copy())
        frame = self._overlay(frame, ball_center, phase, time_s,
                              ball_bottom_z, table_z, supports, forces)
        self.writer.append_data(np.asarray(frame))
        self._last = frame.copy()
        self.n_frames += 1

    def finish(self, verdict_text, hold_frames=None):
        """Append a frozen end card with the per-episode verdict."""
        if self._last is None:
            return
        n = int(hold_frames if hold_frames is not None else self.fps)
        im = self._last.copy()
        draw = ImageDraw.Draw(im, "RGBA")
        lines = str(verdict_text).split("\n")
        box_h = 46 + 30 * len(lines)
        draw.rectangle([40, 120, self.width - 420, 120 + box_h],
                       fill=(0, 0, 0, 200))
        for i, line in enumerate(lines):
            draw.text((60, 132 + 30 * i), line,
                      font=self._font_big if i == 0 else self._font,
                      fill=(255, 255, 255) if i == 0 else (220, 220, 220))
        arr = np.asarray(im)
        for _ in range(max(n, 1)):
            self.writer.append_data(arr)
            self.n_frames += 1

    def close(self):
        self.writer.close()
        try:
            self.renderer.close()
        except Exception:  # pragma: no cover
            pass
        if self._ball_rgba_saved is not None and self._ball_gid >= 0:
            self._model.geom_rgba[self._ball_gid] = self._ball_rgba_saved
