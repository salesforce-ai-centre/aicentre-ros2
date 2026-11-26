"""Generative patterns. Each returns strokes in arbitrary units (fitted later)."""
import numpy as np


def spirograph(R=5.0, r=3.0, d=5.0, n=900):
    t = np.linspace(0, 2 * np.pi * r / np.gcd(int(R), int(r)), n)
    k = (R - r) / r
    return [np.column_stack([(R - r) * np.cos(t) + d * np.cos(k * t),
                             (R - r) * np.sin(t) - d * np.sin(k * t)])]


def spiral(turns=4, n=600):
    t = np.linspace(0, turns * 2 * np.pi, n)
    return [np.column_stack([t * np.cos(t), t * np.sin(t)])]


def lissajous(a=3, b=2, n=800):
    t = np.linspace(0, 2 * np.pi, n)
    return [np.column_stack([np.sin(a * t + np.pi / 2), np.sin(b * t)])]


def star(points=5, skip=2):
    ang = np.arange(points + 1) * skip * 2 * np.pi / points + np.pi / 2
    return [np.column_stack([np.cos(ang), np.sin(ang)])]


def maze(n=8, seed=0):
    """Recursive-backtracker maze; returns wall segments (one stroke each)."""
    rng = np.random.default_rng(seed)
    seen, walls = {(0, 0)}, set()
    for x in range(n + 1):
        for y in range(n):
            walls.add(((x, y), (x, y + 1)))
            walls.add(((y, x), (y + 1, x)))
    stack = [(0, 0)]
    while stack:
        x, y = stack[-1]
        nxt = [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
               if 0 <= x + dx < n and 0 <= y + dy < n and (x + dx, y + dy) not in seen]
        if not nxt:
            stack.pop()
            continue
        nx, ny = nxt[rng.integers(len(nxt))]
        seen.add((nx, ny))
        if nx != x:   # remove the vertical wall between horizontal neighbours
            walls.discard(((max(x, nx), y), (max(x, nx), y + 1)))
        else:
            walls.discard(((x, max(y, ny)), (x + 1, max(y, ny))))
        stack.append((nx, ny))
    walls.discard(((0, 0), (0, 1)))          # entrance
    walls.discard(((n, n - 1), (n, n)))      # exit
    return [np.array(w, float) for w in walls]


PATTERNS = {'spirograph': spirograph, 'spiral': spiral, 'lissajous': lissajous,
            'star': star, 'maze': maze}
