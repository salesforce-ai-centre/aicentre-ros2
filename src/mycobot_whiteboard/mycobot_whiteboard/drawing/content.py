"""Content specs ('text:HI', 'diagram:A-->B', 'pattern:spiral', 'svg:/f.svg') -> board strokes."""
import os

from mycobot_whiteboard.drawing import diagram, optimize, patterns, svg, text

MARGIN = 0.01


def make_strokes(spec, board, text_height=0.018):
    kind, _, arg = spec.partition(':')
    if kind == 'text':
        s = text.text_strokes(arg, text_height, board.width - 2 * MARGIN)
        s = optimize.fit(s, board.width, board.height, MARGIN, upscale=False)
    elif kind == 'diagram':
        src = open(arg).read() if arg.endswith('.mmd') and os.path.exists(arg) else arg
        s = optimize.fit(diagram.diagram_strokes(src), board.width, board.height, MARGIN)
    elif kind == 'pattern':
        name, _, rest = arg.partition(',')
        if name not in patterns.PATTERNS:
            raise ValueError(f'unknown pattern {name!r}; choose from {list(patterns.PATTERNS)}')
        s = optimize.fit(patterns.PATTERNS[name](), board.width, board.height, MARGIN)
    elif kind == 'svg':
        s = optimize.fit(svg.svg_strokes(arg), board.width, board.height, MARGIN)
    else:
        raise ValueError(f'unknown content spec {spec!r}')
    return optimize.order(optimize.simplify(s))
