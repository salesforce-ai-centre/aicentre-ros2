import numpy as np
import pytest

from mycobot_core.geometry import fit_residual, fit_row, interpolate_row, solve_tool_offset


def _row(n=15):
    first, last = np.array([0.25, 0.2, 0.045]), np.array([0.26, -0.2, 0.045])
    return np.array([first + (last - first) * k / (n - 1) for k in range(n)])


@pytest.mark.parametrize('keys', [(1, 15), (2, 14), (3, 9), (15, 1), (1, 8, 15)])
def test_a_straight_row_is_recovered_from_any_measured_keys(keys):
    pos = _row()
    got = interpolate_row({k: pos[k - 1] for k in keys})
    assert np.allclose(got, pos)


def test_uneven_spacing_is_followed_not_averaged():
    pos = _row()
    pos[7] += (0.0, 0.01, 0.0)  # the middle key is really 1 cm further along
    got = interpolate_row({1: pos[0], 8: pos[7], 15: pos[14]})
    assert np.allclose(got[7], pos[7]) and not np.allclose(got[7], _row()[7])


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        interpolate_row({3: [0, 0, 0]})
    with pytest.raises(ValueError):
        interpolate_row({0: [0, 0, 0], 5: [1, 0, 0]})


def test_a_fitted_line_ignores_one_badly_placed_touch():
    pos = _row()
    touched = {k + 1: pos[k].copy() for k in range(15)}
    touched[8] = touched[8] + (0.0, 0.011, 0.0)  # one touch 11 mm off
    smooth = fit_row(touched, 15, 1)
    assert np.linalg.norm(smooth[7] - pos[7]) < 0.004          # nearly back on the true row
    assert np.linalg.norm(interpolate_row(touched)[7] - pos[7]) > 0.010  # raw keeps the error
    assert fit_residual(touched, 1) == pytest.approx(0.011, abs=0.002)


def test_a_curve_fit_follows_a_bent_row_that_a_line_cannot():
    pos = _row()
    bend = np.array([(k - 7) ** 2 * 0.0002 for k in range(15)])
    pos[:, 0] += bend
    touched = {k + 1: pos[k] for k in range(15)}
    assert fit_residual(touched, 2) < 1e-6 < 0.003 < fit_residual(touched, 1)


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit_row({1: [0, 0, 0], 2: [1, 0, 0]}, 15, 2)


def _rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _touches(tool, point, rots):
    return rots, [point - r @ tool for r in rots]


def test_tool_offset_is_recovered_from_touches_at_different_wrist_angles():
    rng = np.random.default_rng(3)
    rots = [_rot(rng.normal(size=3), rng.uniform(0.3, 0.8)) for _ in range(6)]
    tool, point = np.array([0.03, -0.012, 0.09]), np.array([0.25, 0.05, 0.045])
    t, p, rms, cond = solve_tool_offset(*_touches(tool, point, rots))
    assert np.allclose(t, tool, atol=1e-9) and np.allclose(p, point, atol=1e-9)
    assert rms < 1e-9 and cond < 50


def test_tool_offset_tolerates_millimetre_noise_but_flags_an_unchanged_wrist():
    rng = np.random.default_rng(4)
    rots = [_rot(rng.normal(size=3), rng.uniform(0.3, 0.8)) for _ in range(8)]
    tool, point = np.array([0.03, -0.012, 0.09]), np.array([0.25, 0.05, 0.045])
    rs, ps = _touches(tool, point, rots)
    ps = [q + rng.normal(scale=0.001, size=3) for q in ps]
    t, _, rms, _ = solve_tool_offset(rs, ps)
    assert np.linalg.norm(t - tool) < 0.006 and rms < 0.003
    same = [np.eye(3)] * 6  # wrist never rotated: t and the touch point cannot be separated
    assert solve_tool_offset(*_touches(tool, point, same))[3] > 1e6
    with pytest.raises(ValueError):
        solve_tool_offset(rs[:2], ps[:2])
