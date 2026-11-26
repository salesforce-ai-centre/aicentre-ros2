"""SVG files to strokes (path geometry only; group transforms are not applied)."""
import numpy as np


def svg_strokes(path, curve_samples=16):
    from svgpathtools import Line, svg2paths
    paths, _ = svg2paths(path)
    strokes = []
    for p in paths:
        for sub in p.continuous_subpaths():
            pts = [sub[0].start]
            for seg in sub:
                n = 1 if isinstance(seg, Line) else curve_samples
                pts += [seg.point(i / n) for i in range(1, n + 1)]
            strokes.append(np.array([[z.real, -z.imag] for z in pts]))  # SVG y points down
    return strokes
