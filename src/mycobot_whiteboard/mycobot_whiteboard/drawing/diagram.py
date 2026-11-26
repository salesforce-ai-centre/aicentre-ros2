"""Mermaid-style flowchart subset -> strokes.

    graph TD            (or LR)
    A[Start] --> B{Ready?}
    B -->|yes| C(Draw)
    B -->|no| A

Shapes: [box] (rounded) {diamond} ((circle)). Work in units of the text cap height.
"""
import re

import numpy as np

from mycobot_whiteboard.drawing import text

NODE = re.compile(r'\s*([A-Za-z_]\w*)(?:\(\((.+?)\)\)|\[(.+?)\]|\((.+?)\)|\{(.+?)\})?')
EDGE = re.compile(r'\s*-->\s*(?:\|(.+?)\|)?')
CAP, LABEL_CAP, GAP_RANK, GAP_NODE = 1.0, 0.7, 2.6, 1.6


def parse(src):
    """Returns (direction, nodes {id: (label, shape)}, edges [(a, b, label)])."""
    direction, nodes, edges = 'TD', {}, []
    for raw in src.replace('\\n', '\n').replace(';', '\n').splitlines():
        line = raw.strip()
        if not line or line.startswith('%%'):
            continue
        m = re.match(r'(?:graph|flowchart)\s+(TD|TB|LR)', line)
        if m:
            direction = 'LR' if m.group(1) == 'LR' else 'TD'
            continue
        pos, prev, label = 0, None, None
        while pos < len(line):
            if prev is not None:
                e = EDGE.match(line, pos)
                if not e:
                    raise ValueError(f'bad diagram syntax near {line[pos:]!r}')
                label, pos = e.group(1), e.end()
            m = NODE.match(line, pos)
            if not m:
                raise ValueError(f'bad diagram syntax near {line[pos:]!r}')
            nid, circ, box, rnd, dia = m.groups()[:1] + m.groups()[1:]
            shape, lab = (('circle', circ) if circ else ('box', box) if box else
                          ('round', rnd) if rnd else ('diamond', dia) if dia else (None, None))
            if nid not in nodes or shape:
                nodes[nid] = (lab or nodes.get(nid, (nid,))[0], shape or 'box')
            if prev is not None:
                edges.append((prev, nid, label))
            prev, pos = nid, m.end()
    return direction, nodes, edges


def _outline(shape, w, h):
    """Closed polygon (centred) for a node of text size w x h."""
    if shape == 'diamond':
        w, h = w * 1.5, h * 1.7
        return np.array([[-w / 2, 0], [0, -h / 2], [w / 2, 0], [0, h / 2], [-w / 2, 0]])
    if shape == 'circle':
        r = max(w, h) / 2 * 1.15
        a = np.linspace(0, 2 * np.pi, 33)
        return np.column_stack([r * np.cos(a), r * np.sin(a)])
    if shape == 'round':
        r, pts = min(w, h) / 3, []
        for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                           (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
            for a in np.radians(np.linspace(a0, a0 + 90, 6)):
                pts.append([cx + r * np.cos(a), cy + r * np.sin(a)])
        pts.append(pts[0])
        return np.array(pts)
    return np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2],
                     [-w / 2, h / 2], [-w / 2, -h / 2]])


def _exit_point(poly, centre, toward):
    """Where the ray centre->toward leaves the (centred) polygon."""
    d = toward - centre
    best = None
    for a, b in zip(poly[:-1], poly[1:]):
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12:
            continue
        t = ((a[0]) * e[1] - (a[1]) * e[0]) / den
        s = (a[0] * d[1] - a[1] * d[0]) / den
        if t > 0 and -1e-9 <= s <= 1 + 1e-9 and (best is None or t > best):
            best = t
    return centre + d * (best if best is not None else 0.0)


def _ranks(ids, edges):
    """Longest-path ranks ignoring back edges (cycles)."""
    adj = {i: [] for i in ids}
    for a, b, _ in edges:
        adj[a].append(b)
    state, fwd = {}, []

    def dfs(u):
        state[u] = 1
        for v in adj[u]:
            if state.get(v) == 1:
                continue  # back edge
            fwd.append((u, v))
            if v not in state:
                dfs(v)
        state[u] = 2
    indeg = {i: 0 for i in ids}
    for a, b, _ in edges:
        if a != b:
            indeg[b] += 1
    for i in [n for n in ids if indeg[n] == 0] + list(ids):
        if i not in state:
            dfs(i)
    rank = {i: 0 for i in ids}
    for _ in range(len(ids)):
        for u, v in fwd:
            rank[v] = max(rank[v], rank[u] + 1)
    return rank, fwd


def layout(direction, nodes, edges):
    """Returns {id: (cx, cy, polygon)} in text-cap units."""
    ids = list(nodes)
    rank, fwd = _ranks(ids, edges)
    size = {}
    for i, (lab, shape) in nodes.items():
        w, h = text.measure(lab, CAP) + 1.4, CAP + 1.2
        poly = _outline(shape, w, h)
        size[i] = (poly, poly[:, 0].max() * 2, poly[:, 1].max() * 2)
    layers = {}
    for i in ids:
        layers.setdefault(rank[i], []).append(i)
    for _ in range(3):  # barycentre sweeps
        pos = {i: k for L in layers.values() for k, i in enumerate(L)}
        for r in sorted(layers)[1:]:
            def bary(i):
                ps = [pos[u] for u, v in fwd if v == i and rank[u] < r]
                return sum(ps) / len(ps) if ps else pos[i]
            layers[r].sort(key=bary)
            pos.update({i: k for k, i in enumerate(layers[r])})
    td = direction == 'TD'
    out, a = {}, 0.0
    for r in sorted(layers):
        L = layers[r]
        along = [size[i][2] if td else size[i][1] for i in L]
        across = [size[i][1] if td else size[i][2] for i in L]
        total = sum(across) + GAP_NODE * (len(L) - 1)
        c = -total / 2
        for i, ac, ex in zip(L, along, across):
            cc = c + ex / 2
            c += ex + GAP_NODE
            x, y = (cc, -(a + max(along) / 2)) if td else (a + max(along) / 2, -cc)
            out[i] = (x, y, size[i][0])
        a += max(along) + GAP_RANK
    return out


def diagram_strokes(src):
    direction, nodes, edges = parse(src)
    if not nodes:
        return []
    pos = layout(direction, nodes, edges)
    strokes = []
    for i, (lab, _) in nodes.items():
        x, y, poly = pos[i]
        strokes.append(poly + [x, y])
        strokes += text.centered(lab, CAP, x, y)
    for a, b, lab in edges:
        if a == b:
            continue
        (ax, ay, pa), (bx, by, pb) = pos[a], pos[b]
        ca, cb = np.array([ax, ay]), np.array([bx, by])
        p0 = _exit_point(pa, np.zeros(2), cb - ca) + ca
        p1 = _exit_point(pb, np.zeros(2), ca - cb) + cb
        strokes.append(np.array([p0, p1]))
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        for s in (0.45, -0.45):
            rot = np.array([[np.cos(s), -np.sin(s)], [np.sin(s), np.cos(s)]])
            strokes.append(np.array([p1, p1 - 0.8 * (rot @ d)]))
        if lab:
            mid, nrm = (p0 + p1) / 2, np.array([-d[1], d[0]])
            off = nrm * (0.4 + text.measure(lab, LABEL_CAP) / 2 * abs(nrm[0]) + 0.2)
            strokes += text.centered(lab, LABEL_CAP, *(mid + off))
    return strokes
