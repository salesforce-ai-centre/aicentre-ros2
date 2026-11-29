import os

import numpy as np
import pytest

from mycobot_whiteboard.drawing import content, diagram, optimize, text
from mycobot_whiteboard.drawing.board import Board
from mycobot_whiteboard.drawing.planner import DrawPlanner
from mycobot_core.kinematics import Arm

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'mycobot_ros2',
                    'mycobot_description', 'urdf', 'mycobot_320_pi_2022',
                    'mycobot_320_pi_2022.urdf')


@pytest.mark.parametrize('name', ['flat', 'upright'])
def test_board_round_trip(name):
    b = Board.preset(name)
    u, v, n = b.to_board(b.to_base(0.03, -0.02, 0.01))
    assert np.allclose([u, v, n], [0.03, -0.02, 0.01])
    assert abs(b.x_axis @ b.normal) < 1e-9 and abs(np.linalg.norm(b.quaternion()) - 1) < 1e-9


def test_text_height_and_strokes():
    s = text.text_strokes('HI', 0.02)
    assert len(s) == 4  # H is 3 strokes, I is 1
    lo, hi = optimize.bbox(s)
    assert hi[1] - lo[1] == pytest.approx(0.02, rel=0.05)


def test_text_wraps():
    one = text.text_strokes('AAA BBB', 0.02)
    two = text.text_strokes('AAA BBB', 0.02, max_width=text.measure('AAA', 0.02) * 1.2)
    assert optimize.bbox(two)[0][1] < optimize.bbox(one)[0][1]


def test_diagram_parse_and_layout():
    d, nodes, edges = diagram.parse('graph LR\nA[Start] --> B{Ok?}\nB -->|no| A\nB --> C((End))')
    assert d == 'LR' and set(nodes) == {'A', 'B', 'C'} and len(edges) == 3
    pos = diagram.layout(d, nodes, edges)
    boxes = [(x, y, p) for x, y, p in pos.values()]
    for i, (x1, y1, p1) in enumerate(boxes):
        for x2, y2, p2 in boxes[i + 1:]:
            gap_x = abs(x1 - x2) - p1[:, 0].max() - p2[:, 0].max()
            gap_y = abs(y1 - y2) - p1[:, 1].max() - p2[:, 1].max()
            assert gap_x > 0 or gap_y > 0
    assert len(diagram.diagram_strokes('A[x] --> B[y]')) > 4


def test_order_reduces_travel():
    rng = np.random.default_rng(1)
    strokes = [rng.random((2, 2)) for _ in range(30)]
    assert optimize.travel_length(optimize.order(strokes)) <= optimize.travel_length(strokes)


@pytest.mark.parametrize('name', ['flat', 'upright'])
def test_planner_stays_on_board(name):
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    b = Board.preset(name)
    arm = Arm(URDF, (0, 0, 0.10), tool_dir=b.tool_dir)
    strokes = content.make_strokes('text:HI', b)
    p = DrawPlanner(arm, b)
    assert p.plan(strokes) == 0
    down = [k for k in p.keys if k[2]]
    assert down
    for _, q, _ in down:
        T = arm.fk(q)
        u, v, n = b.to_board(T[:3, 3])
        assert abs(n) < 1e-3                          # on the surface
        assert np.degrees(np.arccos(np.clip(T[:3, 2] @ b.tool_dir, -1, 1))) < 3
    assert not p.pen_at(0.0) and not p.pen_at(p.duration + 1)


@pytest.mark.parametrize('name', ['flat', 'upright'])
def test_three_point_calibration_recovers_the_board(name):
    b = Board.preset(name)
    w, h = b.width / 2, b.height / 2
    c = Board.from_three_points(b.to_base(-w, -h), b.to_base(w, -h), b.to_base(-w, h))
    assert np.allclose(c.origin, b.origin) and np.allclose(c.normal, b.normal)
    assert np.allclose(c.x_axis, b.x_axis) and c.width == pytest.approx(b.width)


def test_three_point_calibration_rejects_corners_labelled_from_behind():
    b = Board.preset('upright')
    w, h = b.width / 2, b.height / 2
    with pytest.raises(ValueError):
        Board.from_three_points(b.to_base(-w, -h), b.to_base(-w, h), b.to_base(w, -h))


def test_board_from_hardware():
    b = Board.preset('flat')
    w, h = b.width / 2, b.height / 2
    cfg = {'whiteboard': {'p0': b.to_base(-w, -h).tolist(), 'px': b.to_base(w, -h).tolist(),
                          'py': b.to_base(-w, h).tolist(), 'pen_length': 0.12}}
    board, pen = Board.from_hardware(cfg)
    assert pen == 0.12 and np.allclose(board.origin, b.origin)
    with pytest.raises(RuntimeError):
        Board.from_hardware({})


@pytest.mark.parametrize('pen', [0.09, 0.11, 0.12])
def test_calibrated_upright_board_plans_for_realistic_pen_lengths(pen):
    """Rounded calibration coordinates and an off-nominal pen must still start up."""
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    b = Board.preset('upright')
    w, h = b.width / 2, b.height / 2
    r = lambda p: np.round(p, 4)  # noqa: E731  (what hardware.yaml stores)
    cal, _ = Board.from_hardware({'whiteboard': {
        'p0': r(b.to_base(-w, -h)).tolist(), 'px': r(b.to_base(w, -h)).tolist(),
        'py': r(b.to_base(-w, h)).tolist()}})
    p = DrawPlanner(Arm(URDF, (0, 0, pen), tool_dir=cal.tool_dir), cal)
    assert p.plan(content.make_strokes('text:HI', cal)) == 0
