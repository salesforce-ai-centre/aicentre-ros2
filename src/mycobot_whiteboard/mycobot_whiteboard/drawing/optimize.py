"""Stroke post-processing: fit to the board, simplify and order to cut pen-up travel."""
import numpy as np


def bbox(strokes):
    pts = np.concatenate(strokes)
    return pts.min(axis=0), pts.max(axis=0)


def fit(strokes, width, height, margin=0.01, upscale=True):
    """Centre strokes on the board; scale uniformly to fit inside the margins."""
    if not strokes:
        return strokes
    lo, hi = bbox(strokes)
    size = np.maximum(hi - lo, 1e-9)
    k = min((width - 2 * margin) / size[0], (height - 2 * margin) / size[1])
    if not upscale:
        k = min(k, 1.0)
    c = (lo + hi) / 2
    return [(s - c) * k for s in strokes]


def _rdp(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    d = (np.linalg.norm(p - a, axis=1) if n < 1e-12
         else np.abs(ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) / n)
    i = int(np.argmax(d))
    if d[i] <= eps:
        return np.array([a, b])
    return np.vstack([_rdp(p[:i + 1], eps)[:-1], _rdp(p[i:], eps)])


def simplify(strokes, eps=0.0003):
    return [_rdp(np.asarray(s, float), eps) for s in strokes if len(s) >= 2]


def travel_length(strokes, start=(0.0, 0.0)):
    pos, total = np.asarray(start, float), 0.0
    for s in strokes:
        total += np.linalg.norm(s[0] - pos)
        pos = s[-1]
    return total


def order(strokes, start=(0.0, 0.0)):
    """Greedy nearest-neighbour ordering; strokes may be reversed."""
    left, out, pos = list(strokes), [], np.asarray(start, float)
    while left:
        best, flip, bd = 0, False, np.inf
        for i, s in enumerate(left):
            for f, end in ((False, s[0]), (True, s[-1])):
                d = np.linalg.norm(end - pos)
                if d < bd:
                    best, flip, bd = i, f, d
        s = left.pop(best)
        s = s[::-1] if flip else s
        out.append(s)
        pos = s[-1]
    return out
