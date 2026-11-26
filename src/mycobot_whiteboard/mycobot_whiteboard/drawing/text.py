"""Single-stroke text using the Hershey 'futural' font (HersheyFonts package)."""
import numpy as np

_FONT = None
_CAP, _BASE = 0.75, 0.25  # cap height and baseline of the font's unit square


def _font():
    global _FONT
    if _FONT is None:
        from HersheyFonts import HersheyFonts
        f = HersheyFonts()
        f.load_default_font('futural')
        f.normalize_rendering(1.0)
        _FONT = f
    return _FONT


def _raw(s):
    """Polylines (font units, y up, baseline at _BASE) for one line of text."""
    strokes = []
    for a, b in _font().lines_for_text(s):
        if strokes and np.allclose(strokes[-1][-1], a, atol=1e-6):
            strokes[-1].append(b)
        else:
            strokes.append([a, b])
    return [np.array(st) for st in strokes]


def measure(s, height):
    """Ink width (m) of one line of text at the given cap height."""
    raw = _raw(s)
    if not raw:
        return 0.0
    xs = np.concatenate([st[:, 0] for st in raw])
    return float(xs.max() - xs.min()) * height / _CAP


def line_strokes(s, height, x=0.0, baseline=0.0):
    """Strokes with the ink's left edge at `x` and the baseline at `baseline`."""
    raw = _raw(s)
    if not raw:
        return []
    k = height / _CAP
    x0 = min(st[:, 0].min() for st in raw)
    return [np.column_stack([(st[:, 0] - x0) * k + x, (st[:, 1] - _BASE) * k + baseline])
            for st in raw]


def centered(s, height, cx=0.0, cy=0.0):
    """One line centred on (cx, cy) (centre of its cap-height box)."""
    return line_strokes(s, height, cx - measure(s, height) / 2, cy - height / 2)


def text_strokes(s, height, max_width=None, line_spacing=1.7):
    """Word-wrapped text; top-left of the block at (0, 0), lines going down (-v)."""
    lines = []
    for para in s.replace('\\n', '\n').split('\n'):
        cur = ''
        for word in para.split():
            cand = f'{cur} {word}'.strip()
            if max_width and cur and measure(cand, height) > max_width:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        lines.append(cur)
    out = []
    for i, ln in enumerate(lines):
        out += line_strokes(ln, height, 0.0, -height - i * height * line_spacing)
    return out
