import numpy as np
import pytest

from mycobot_core.geometry import interpolate_row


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
