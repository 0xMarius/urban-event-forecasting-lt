"""Shared building blocks for the term paper video (copied from the robotics video, C:/Users/Marius/dev/math-video/base.py)."""
import re
from pathlib import Path
import numpy as np
from PIL import Image
from manim import *
from manim.camera.camera import Camera
import shots as S
import voice

R = Path(__file__).resolve().parent
GREEN, RED, YEL, BLUE, GREY, TEAL, PURP = "#83C167", "#FF6B7A", "#FFD23F", "#58A6F0", "#8A8F9C", "#4FC3C7", "#B58BD0"
FONT = "Segoe UI"

# ---- draw full-frame 3D images quickly (Manim's own routine does a slow perspective warp)
_orig = Camera.display_image_mobject


def _fast(self, im, pixel_array):
    if not getattr(im, "fullframe", False):
        return _orig(self, im, pixel_array)
    im3 = im.current()
    if im3 is None:
        return
    W, H = self.pixel_width, self.pixel_height
    w, h = int(round(W * im.s)), int(round(H * im.s))
    if im3.size != (w, h):
        im3 = im3.resize((w, h), Image.LANCZOS if im.s < 0.99 or W < 1900 else Image.NEAREST)
    o = im.o.get_value()
    if o < 0.999:
        im3 = im3.copy()
        im3.putalpha(im3.getchannel("A").point(lambda v: int(v * o)))
    x0 = int(round((W - w) / 2 + im.off[0] * W / config.frame_width))
    y0 = int(round((H - h) / 2 - im.off[1] * H / config.frame_height))
    full = Image.new("RGBA", (W, H))
    full.paste(im3, (x0, y0))
    bg = Image.fromarray(pixel_array, mode="RGBA")
    bg.alpha_composite(full)
    pixel_array[:, :] = np.asarray(bg)


Camera.display_image_mobject = _fast


class Shot(ImageMobject):
    """A rendered 3D shot, controlled by t (seconds) and o (opacity). P() turns a world point into a screen point."""
    fullframe = True

    def __init__(self, name, s=1.0, off=(0, 0)):
        super().__init__(np.zeros((4, 4, 4), dtype=np.uint8))
        self.height = config.frame_height
        self.name_, self.s, self.off = name, s, off
        self.t, self.o = ValueTracker(0), ValueTracker(0)
        self.n = S.nframes(name)
        self.cam = S.SHOTS[name][2]
        self._k, self._im = None, None
        self.add_updater(lambda m: m)

    def current(self):
        if self.o.get_value() < 0.004:
            return None
        k = int(np.clip(round(self.t.get_value() * S.FPS), 0, self.n - 1))
        if k != self._k:
            self._im = Image.open(R / f"shots/{self.name_}/{k:04d}.png").convert("RGBA")
            self._k = k
        return self._im

    def P(self, p):
        c = self.cam(self.t.get_value()) if callable(self.cam) else self.cam
        return c.S(p) * self.s + np.array([*self.off, 0])

    def show(self, rt=0.6):
        return self.o.animate(run_time=rt).set_value(1)

    def hide(self, rt=0.5):
        return self.o.animate(run_time=rt).set_value(0)

    def to(self, t, rate=1.0):
        return self.t.animate(run_time=max((t - self.t.get_value()) / rate, 1 / 60), rate_func=linear).set_value(t)


class Swap(VGroup):
    """Shows exactly one of several prepared groups, chosen by index()."""

    def __init__(self, options, index):
        super().__init__()
        self.options, self.index, self.k = options, index, None
        self.add(*options)
        for o in options:  # hidden options wait far outside the frame
            o.shift(UP * 40)
        self.add_updater(Swap.pick)
        self.pick()

    def pick(self):
        k = self.index()
        if k != self.k:
            if self.k is not None:
                self.options[self.k].shift(UP * 40)
            if k is not None:
                self.options[k].shift(DOWN * 40)
            self.k = k


def txt(s, size=28, color=WHITE, bold=False, width=None):
    """Text with *highlight* marks. Built large and scaled down, which keeps letter spacing even."""
    plain, marks, on = "", {}, None
    for ch in s:  # MarkupText wraps long lines by itself, so colour ranges of plain Text instead
        if ch == "*":
            if on is None:
                on = len(plain)
            else:
                marks[f"[{on + 2}:{len(plain) + 2}]"], on = YEL, None
        else:
            plain += ch
    t = Text("Hg" + plain, font=FONT, font_size=96, weight="SEMIBOLD" if bold else "NORMAL", color=color, t2c=marks)
    top, bottom, glyphs = t[0].get_top()[1], t[1].get_bottom()[1], t.submobjects[2:]
    m = VGroup(*glyphs)
    x = m.get_center()[0]
    strut = VMobject(stroke_width=0, stroke_opacity=0, fill_opacity=0).set_points_as_corners([[x, bottom, 0], [x, top, 0]])
    strut.strut = True
    m.add(strut).scale(size / 96).move_to(ORIGIN)
    m.plain = plain  # the text itself, for tests
    if width and m.width > width:
        m.scale(width / m.width)
    return m


def wrap(s, n):
    out, line = [], ""
    for w in s.split():
        if len((line + " " + w).replace("*", "")) > n and line:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    out.append(line)
    # keep highlight marks balanced on every line
    op, res = False, []
    for l in out:
        l2 = ("*" if op else "") + l
        op = l2.count("*") % 2 == 1
        res.append(l2 + ("*" if op else ""))
    return res


def para(s, n, size=28, color=WHITE, align=LEFT, bold=False):
    g = VGroup(*[txt(l, size, color, bold) for l in wrap(s, n)])
    h = size / 96 * 1.0
    for i, l in enumerate(g):  # fixed baselines instead of glyph heights
        l.move_to([0, -i * h * 1.45, 0], aligned_edge=align) if align is not ORIGIN else l.move_to([0, -i * h * 1.45, 0])
    return g


def table(rows, cols, size=25, head=True, gap=0.62, wraps=None, colors=None):
    """rows of strings; cols = x position of each column's left edge."""
    g, y = VGroup(), 0.0
    for r, row in enumerate(rows):
        line, depth = VGroup(), 1
        for c, cell in enumerate(row):
            ls = wrap(cell, wraps[c]) if wraps else [cell]
            depth = max(depth, len(ls))
            for k, l in enumerate(ls):
                col = GREY if head and r == 0 else (colors[c] if colors and colors[c] else WHITE)
                t = txt(l, size * (0.88 if head and r == 0 else 1), col)
                t.move_to([cols[c], y - k * size / 96 * 1.4, 0], aligned_edge=LEFT)
                line.add(t)
        g.add(line)
        y -= gap + (depth - 1) * size / 96 * 1.4
    return g


def box(label, w=2.6, h=0.9, color=BLUE, size=26, n=99):
    r = RoundedRectangle(width=w, height=h, corner_radius=0.12, stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.14)
    t = para(label, n, size, align=ORIGIN).move_to(r)
    return VGroup(r, t)


def arrow(a, b, color=GREY, **k):
    return Arrow(a, b, buff=k.pop("buff", 0.12), stroke_width=4, color=color, max_tip_length_to_length_ratio=0.2, **k)


def poly(pts, color, width=4, opacity=1.0):
    m = VMobject()
    if len(pts) > 1:
        m.set_points_as_corners([np.array([*p, 0]) if len(p) == 2 else p for p in pts])
    return m.set_stroke(color, width, opacity).set_fill(opacity=0)


def halo(m):
    for p in m.family_members_with_points():
        if not getattr(p, "strut", False):
            p.set_stroke(BLACK, 5, 0.85, background=True, family=False)
    return m


class Voiced(Scene):
    """A scene that notes when each sentence is spoken (voice/cues_*.json) and waits for the voice."""

    def setup(self):
        config.disable_caching = True  # reused animations are not written again, so their frames could not be counted
        self.track, self.voice_end = voice.Track(f"{type(self).__name__}_{config.frame_rate:g}"), 0.0
        self.frames, write = 0, self.renderer.file_writer.write_frame

        def counted(pixels, *, repeat=1):  # the voice follows the frames really written
            self.frames += repeat
            write(pixels, repeat=repeat)
        self.renderer.file_writer.write_frame = counted

    def now(self):
        return self.frames / config.frame_rate

    def tear_down(self):
        self.track.save(self.now())

    def speak(self, s):
        self.wait_voice()
        if voice.ON:
            self.voice_end = self.track.add(self.now(), s)

    def wait_voice(self, extra=0.0):
        self.hold(self.voice_end + (voice.TAIL if self.voice_end else 0) + extra - self.now())

    def hold(self, t):
        if t >= 1 / config.frame_rate:
            self.wait(t, frozen_frame=True)


class Topic(Voiced):
    n, title, sub = 0, "", ""

    def construct(self):
        self.cap = None
        self.opening()
        self.body()
        self.clear_all()

    def opening(self):
        num = txt(str(self.n), 120, YEL, True).move_to([0, 1.25, 0])
        tt = txt(self.title, 50, WHITE, True, width=12).move_to([0, -0.35, 0])
        sb = txt(self.sub, 27, GREY, width=12).move_to([0, -1.25, 0])
        self.speak(f"Part {self.n}. {self.title}.")
        self.play(FadeIn(num, shift=DOWN * 0.2), FadeIn(tt, shift=UP * 0.2), run_time=0.7)
        self.play(FadeIn(sb), run_time=0.4)
        self.hold(1.5)
        self.wait_voice()
        head = VGroup(txt(str(self.n), 22, YEL, True), txt(self.title, 22, GREY)).arrange(RIGHT, buff=0.15).to_corner(UL, buff=0.25)
        self.play(ReplacementTransform(num, head[0]), ReplacementTransform(tt, head[1]), FadeOut(sb), run_time=0.7)
        self.remove(head[0], head[1])
        self.add(head)
        self.head = head

    def say(self, s, *anims, t=None, extra=0.0):
        """Change the caption, play animations alongside, then wait until the caption can be read."""
        self.speak(s)
        t0 = self.now()
        n = 76
        k = len(wrap(s, n))
        while len(wrap(s, n - 1)) == k and n > 30:  # balance the lines, so no single word is left over
            n -= 1
        c = para(s, n, 27, align=ORIGIN)
        c.move_to([0, -3.45, 0])
        c.add_to_back(BackgroundRectangle(c, color=BLACK, fill_opacity=0.8, buff=0.12))
        c.set_z_index(50)
        a = [FadeIn(c, run_time=0.35)]
        if self.cap is not None:
            a.append(FadeOut(self.cap, run_time=0.2))
        self.play(*a, *anims)
        self.cap = c
        pace = 0.24 if voice.ON and extra < 1.5 else 0.34  # with a voice, only tables need silent reading time
        need = t if t is not None else 1.3 + pace * len(s.split())
        self.hold(need + extra - (self.now() - t0))
        if t is None:
            self.wait_voice(extra * 0.7)

    def swap(self, old, *new, rt=0.6):
        self.play(*[FadeOut(o) for o in old], *new, run_time=rt)

    def clear_all(self):
        shots = [m for m in self.mobjects if isinstance(m, (Shot, Pic))]
        for m in self.mobjects:
            m.clear_updaters() if not isinstance(m, (Shot, Pic, ValueTracker)) else None
        rest = [m for m in self.mobjects if not isinstance(m, (Shot, Pic, ValueTracker))]
        self.play(*[FadeOut(m) for m in rest], *[s.hide(0.5) for s in shots], run_time=0.5)
        self.hold(0.2)


class Pic(ImageMobject):
    """A full-frame still image with its own opacity; pix > 0 shows it as big pixels."""
    fullframe = True

    def __init__(self, name, s=1.0, off=(0, 0), pix=0):
        super().__init__(np.zeros((4, 4, 4), dtype=np.uint8))
        self.height = config.frame_height
        self.s, self.off, self.o = s, off, ValueTracker(0)
        im = Image.open(R / f"shots/stills/{name}.png").convert("RGBA")
        if pix:
            im = im.resize((pix, pix * 9 // 16), Image.BOX).resize((1920, 1080), Image.NEAREST)
        self._im = im
        self.add_updater(lambda m: m)

    def current(self):
        return self._im if self.o.get_value() >= 0.004 else None

    def P(self, p):
        return S.MAP_CAM.S(p) * self.s + np.array([*self.off, 0])

    show, hide = Shot.show, Shot.hide


def nice_ticks(ymax, n=4):
    """Round tick values (1, 2, 2.5 or 5 times a power of ten), about n of them below ymax."""
    raw = ymax / n
    mag = 10 ** int(np.floor(np.log10(raw)))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [int(step * i) for i in range(1, int(ymax // step) + 1)]


class Plot(VGroup):
    """A light line chart: values over periods, with year ticks. X(i) and Y(v) give screen positions."""

    def __init__(self, labels, ymax, box=(-6.2, -2.3, 6.2, 2.3), every=2, yticks=(), color=GREY):
        super().__init__()
        self.labels, self.ymax, self.box = labels, ymax, box
        x0, y0, x1, y1 = box
        self.add(Line([x0, y0, 0], [x1, y0, 0], color=color, stroke_width=2), Line([x0, y0, 0], [x0, y1, 0], color=color, stroke_width=2))
        years = [(i, l[:4]) for i, l in enumerate(labels) if l.endswith("-01")]
        for k, (i, y) in enumerate(years):
            self.add(Line([self.X(i), y0, 0], [self.X(i), y0 - 0.08, 0], color=color, stroke_width=2))
            if k % every == 0:
                self.add(txt(y, 20, GREY).move_to([self.X(i), y0 - 0.3, 0]))
        for v in yticks:
            self.add(txt(f"{v:,}".replace(",", " "), 20, GREY).move_to([x0 - 0.12, self.Y(v), 0], aligned_edge=RIGHT),
                     Line([x0, self.Y(v), 0], [x1, self.Y(v), 0], color=color, stroke_width=1, stroke_opacity=0.35))

    def X(self, i):
        x0, _, x1, _ = self.box
        return x0 + (x1 - x0) * i / max(len(self.labels) - 1, 1)

    def Y(self, v):
        _, y0, _, y1 = self.box
        return y0 + (y1 - y0) * v / self.ymax

    def P(self, i, v):
        return np.array([self.X(i), self.Y(v), 0])

    def line(self, values, color=BLUE, width=4, start=0):
        return poly([self.P(start + i, v) for i, v in enumerate(values)], color, width)

    def index(self, label):
        return self.labels.index(label)
