import os

import pytest

from mycobot_xylophone import xylophone_logic as xl

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'mycobot_ros2',
                    'mycobot_description', 'urdf', 'mycobot_320_pi_2022',
                    'mycobot_320_pi_2022.urdf')


@pytest.fixture(scope='module')
def perf():
    if not os.path.exists(URDF):
        pytest.skip('URDF not found')
    return xl.Performer(URDF)


def test_bars():
    assert len(xl.BARS) == 15 and xl.parse_note('C6') == xl.LOWEST


def test_fit_to_range_folds_and_naturalises():
    notes, warns = xl.fit_to_range([(0, 60, 1), (1, 61, 1), (2, 200, 1)])
    assert all(xl.LOWEST <= n <= xl.HIGHEST and n % 12 in xl.NATURALS for _, n, _ in notes)
    assert warns


def test_every_bar_reachable(perf):
    assert set(perf.hover) == set(xl.BARS)


def test_strike_times_and_pose(perf):
    notes, _ = xl.fit_to_range(xl.builtin_song('twinkle'))
    perf.schedule(notes, 90)
    assert len(perf.events) == len(notes)
    t, n = perf.events[3]
    tip = perf.arm.fk(perf.q_at(t))[:3, 3]
    x, y = xl.bar_xy(n)
    assert abs(tip[0] - x) < 2e-3 and abs(tip[1] - y) < 2e-3 and tip[2] < xl.BAR_TOP_Z


def test_speed_check(perf):
    fast = [(i * 0.5, xl.BARS[(i * 7) % 15], 1) for i in range(8)]
    scale, _ = perf.schedule(fast, 240, auto_tempo=True)
    assert scale > 1
    _, warns = perf.schedule(fast, 240, auto_tempo=False)
    assert warns
