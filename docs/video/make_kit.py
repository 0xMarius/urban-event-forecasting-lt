"""Writes tpkit.sculta: the Lithuania map (one prism per municipality, unit height) and the shared parts.

    python docs/video/make_kit.py
    npx -y -p sculta-3d@0.4.6 sculta eval docs/video/tpkit.sculta --scene --out docs/video/tpkit.glb --out docs/video/tpkit.png

World: Z-up, x east, y north, 1 unit = 50 km, centred at 55.2 N 23.9 E (equirectangular).
data/kit_map.json maps each part m_NN to its geoBoundaries shapeName.
"""
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parent
LAT0, LON0, KM = 55.2, 23.9, 50.0

SHARED = '''cell = box(0.9,0.9,0.9,at=(0,0,0.45)) | bevel(all,0.04,2) | mat("cell",color=(0.30,0.36,0.46),roughness=0.55)
bar = box(1,1,1,at=(0,0,0.5)) | bevel(all,0.02,1) | mat("bar",color=(0.40,0.70,0.45),roughness=0.5)
zone = cyl(1,1,64,at=(0,0,0.5)) | mat("zone",color=(0.55,0.62,0.75,0.22),alpha=0.22,roughness=0.4)
slab = box(1,1,0.04,at=(0,0,-0.02)) | mat("slab",color=(0.10,0.11,0.14),roughness=0.9)
pin = cyl(0.035,0.25,24,at=(0,0,0.125)) | add(sphere(0.06),at=(0,0,0.27)) | mat("pin",color=(0.95,0.82,0.25),roughness=0.4)
'''


def xy(lon, lat):
    return ((lon - LON0) * math.cos(math.radians(LAT0)) * 111.32 / KM, (lat - LAT0) * 110.57 / KM)


def area(ring):
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1])) / 2


def ring(points, ccw):
    r = [xy(*p) for p in points]
    if (area(r) > 0) != ccw:
        r.reverse()
    return "[" + ",".join(f"({x:.4f},{y:.4f})" for x, y in r) + "]"


def prism(poly):
    holes = poly["holes"]
    h = f", holes=[{','.join(ring(x, False) for x in holes)}]" if holes else ""
    return f"extrude2d({ring(poly['outer'], True)}, 0, 1{h})"


def main():
    geo = sorted(json.loads((R / "data/ltu_map.json").read_text(encoding="utf-8")), key=lambda g: g["name"])
    lines, kmap = ['units("m")'], {}
    for i, g in enumerate(geo):
        name = f"m_{i:02d}"
        kmap[name] = g["name"]
        parts = [prism(p) for p in g["polygons"]]
        expr = parts[0] + "".join(f" | add({p})" for p in parts[1:])
        lines.append(f'{name} = {expr} | mat("land",color=(0.32,0.40,0.52),roughness=0.6)')
    (R / "tpkit.sculta").write_text("\n".join(lines) + "\n" + SHARED, encoding="utf-8", newline="\n")
    (R / "data/kit_map.json").write_text(json.dumps(kmap, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"wrote tpkit.sculta ({len(geo)} municipalities) and data/kit_map.json")


if __name__ == "__main__":
    main()
