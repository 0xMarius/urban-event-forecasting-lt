"""All 3D shots of the term paper video. Every shot is a function of time, shared with the Manim scenes so labels match the models.
Usage: shots.py [--test] name ...      (--test renders three stills into work/)"""
import json
import sys

import numpy as np

import facts
from studio import *  # noqa: F401,F403  (T, Sc, Rz, Cam, R, frame_png, render_shot)

FPS = 60
ss = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
F = facts.Facts.load()
KMAP = json.loads((R / "data/kit_map.json").read_text(encoding="utf-8"))  # m_NN -> shapeName
PART = {v: k for k, v in KMAP.items()}
GEO = {g["name"]: g for g in json.loads((R / "data/ltu_map.json").read_text(encoding="utf-8"))}
TOTALS = F.data("muni_totals")
LAT0, LON0, KM = 55.2, 23.9, 50.0


def xy(lon, lat):
    return ((lon - LON0) * np.cos(np.radians(LAT0)) * 111.32 / KM, (lat - LAT0) * 110.57 / KM)


def mix(a, b, u):
    ca, cb = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) for h in (a, b))
    return "#" + "".join(f"{int(round(v)):02X}" for v in ca + (cb - ca) * float(np.clip(u, 0, 1)))


# ---------------------------------------------------------------- map
def heights(kind):
    """Prism height per municipality: its total to the power 0.4, scaled so the largest is 1.2."""
    v = {n: t[kind] ** 0.4 for n, t in TOTALS.items()}
    top = max(v.values())
    return {n: 1.2 * x / top for n, x in v.items()}


H_NVSC, H_BPC = heights("nvsc"), heights("bpc")


def centre(name, z=None):
    x, y = xy(*GEO[name]["centre"])
    return np.array([x, y, 0.0 if z is None else z])


def ground():
    return [("slab", T(0.4, 0, -0.001) @ Sc(11, 8, 1))]


def land(h, u=1.0, flat=0.05):
    """Municipality prisms at height flat + u * h[name]; colour from dark blue to teal by height."""
    return [(p, Sc(1, 1, flat + u * h[n]), mix("#33557F", "#7FE0E3", u * h[n] / 1.2)) for n, p in PART.items()]


def orbit(az, el=48, dist=10.5, tgt=(0.25, -0.15, 0.35), fov=38):
    a, e = np.radians(az), np.radians(el)
    pos = np.array(tgt) + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return Cam(pos, tgt, fov)


LTMAP_T = 10.0
ltmap_cam = lambda t: orbit(-100 + 25 * ss(t / LTMAP_T))
MAP_CAM = ltmap_cam(LTMAP_T)


def ltmap(t):
    return ground() + land(H_NVSC, ss((t - 0.5) / 3.5))


BPC_T = 4.0


def ltmap_bpc(t):
    u = ss((t - 0.5) / 3.0)
    return ground() + land({n: H_NVSC[n] + (H_BPC[n] - H_NVSC[n]) * u for n in H_NVSC})


# ---------------------------------------------------------------- panel cube
CUBE = (16, 8, 6)  # months (x), municipalities (y), diagnoses (z): a sample of the NVSC panel
CUBE_T, CUBE_S = 8.0, 0.32
cube_cam = Cam((2.2, -6.6, 3.6), (0.2, 0.2, 0.75), 34)
ROW = (CUBE[1] - 1, CUBE[2] - 1)  # the series pulled out: front-top row


def cube_cell(i, j, k):
    nx, ny, nz = CUBE
    return np.array([(i - (nx - 1) / 2) * CUBE_S, ((ny - 1) / 2 - j) * CUBE_S, k * CUBE_S])


def cube(t):
    pull = ss((t - 2.5) / 2.0) * 1.4
    out = []
    for i in range(CUBE[0]):
        for j in range(CUBE[1]):
            for k in range(CUBE[2]):
                p = cube_cell(i, j, k)
                if (j, k) == ROW:
                    out.append(("cell", T(*(p + [0, -pull, 0])) @ Sc(CUBE_S), "#FFD23F" if t > 2.2 else None))
                else:
                    out.append(("cell", T(*p) @ Sc(CUBE_S)))
    return out


# ---------------------------------------------------------------- airspace
ZONES = F.data("notam_zones")
AIR_DAYS, AIR_DT = 60, 0.25
_act = [sum(z["active"][d] for z in ZONES["zones"]) for d in range(len(ZONES["days"]))]
AIR_START = max(range(len(_act) - AIR_DAYS), key=lambda s: sum(_act[s:s + AIR_DAYS]))
AIR_T = AIR_DAYS * AIR_DT
air_cam = orbit(-95, el=58, dist=10.0)


def air_day(t):
    return AIR_START + int(min(max(t, 0) / AIR_DT, AIR_DAYS - 1))


def airspace_state(day):
    return [z["active"][day] for z in ZONES["zones"]]


def airspace(t):
    out = ground() + [(p, Sc(1, 1, 0.05), "#2B4466") for p in PART.values()]
    for z, on in zip(ZONES["zones"], airspace_state(air_day(t))):
        x, y = xy(z["lon"], z["lat"])
        r = z["r_km"] / KM
        out.append(("zone", T(x, y, 0.05) @ Sc(r, r, 0.4 if on else 0.015), "#FF5C6C" if on else "#6A7590", 1 if on else 0))
    return out


# ---------------------------------------------------------------- skyline
SKY_PANELS = list(facts.PANELS)
SKY_METHODS = ["XGBoost", "CatBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer", "TabM", "MLP-PLR",
               "TabPFN", "TabPFN-3.5", "TabPFN-4"]
SKY_SCALE, SKY_CLIP, SKY_DX, SKY_DY = 8.0, 1.6, 0.8, 1.05  # units per 100% skill; bars stop at +-20%; spacing
SKY_T = 10.0
sky_cam = lambda t: orbit(-72 - 30 * ss(t / SKY_T), el=40, dist=12.5, tgt=(0, 0.1, -0.2), fov=40)


def skyline_bars():
    """(panel, method, x, y, height): skill over the best naive baseline; methods without a 5-seed result are left out."""
    out = []
    for r, p in enumerate(SKY_PANELS):
        for c, m in enumerate(SKY_METHODS):
            if m not in F.methods(p):
                continue
            h = float(np.clip(F.skill(p, m, "best-naive") / 100 * SKY_SCALE, -SKY_CLIP, SKY_CLIP))
            out.append((p, m, (c - (len(SKY_METHODS) - 1) / 2) * SKY_DX, (r - (len(SKY_PANELS) - 1) / 2) * SKY_DY, h))  # first panel in front
    return out


BARS = skyline_bars()


def skyline(t):
    out = []
    for p, m, x, y, h in BARS:
        u = ss((t - 0.6 * SKY_PANELS.index(p)) / 1.2)
        hh = max(abs(h) * u, 0.01)
        z0 = 0 if h > 0 else -hh
        col = "#83C167" if h > 0 else ("#A8323F" if h <= -SKY_CLIP else "#FF5C6C")  # dark red: clipped at -20%
        out.append(("bar", T(x, y, z0) @ Sc(0.56, 0.7, hh), col))
    return out


# ---------------------------------------------------------------- registry
SHOTS = {"ltmap": (ltmap, LTMAP_T, ltmap_cam, dict(key=(-4, -6, 9, 9000))),
         "ltmap_bpc": (ltmap_bpc, BPC_T, MAP_CAM, dict(key=(-4, -6, 9, 9000))),
         "cube": (cube, CUBE_T, cube_cam, dict(key=(-3, -6, 7, 5000))),
         "airspace": (airspace, AIR_T, air_cam, dict(key=(-4, -6, 9, 9000))),
         "skyline": (skyline, SKY_T, sky_cam, dict(key=(-5, -8, 10, 12000)))}
nframes = lambda n: int(round(SHOTS[n][1] * FPS))

if __name__ == "__main__":
    args = sys.argv[1:]
    test = "--test" in args
    names = [a for a in args if a != "--test"] or list(SHOTS)
    (R / "work").mkdir(exist_ok=True)
    for n in names:
        f, dur, cam, kw = SHOTS[n]
        c = (lambda i, cam=cam: cam(i / FPS)) if callable(cam) else cam
        if test:
            for k, u in enumerate((0.05, 0.45, 0.97)):
                i = int(u * nframes(n))
                frame_png(f(i / FPS), c(i) if callable(c) else c, R / f"work/test_{n}_{k}.png", **kw)
        else:
            render_shot(n, nframes(n), lambda i, f=f: f(i / FPS), c, **kw)
