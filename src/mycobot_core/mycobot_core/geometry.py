"""Small geometry helpers shared by the demos and the calibration tools."""
import numpy as np


def interpolate_row(touched, keys=15):
    """Positions (keys x 3) of keys 1..keys from measured ones.

    `touched` maps key number (1-based) to an xyz point. Positions between measured keys are
    linearly interpolated, and beyond the outermost ones extrapolated along the nearest segment,
    so uneven key spacing or a slightly bent row is followed instead of assumed away.
    """
    nums = sorted(int(n) for n in touched)
    if len(nums) < 2:
        raise ValueError('measure at least two keys')
    if nums[0] < 1 or nums[-1] > keys:
        raise ValueError(f'key numbers must be between 1 and {keys}')
    pts = {int(n): np.asarray(p, float) for n, p in touched.items()}
    out = np.zeros((keys, 3))
    for k in range(1, keys + 1):
        if k <= nums[0]:
            a, b = nums[0], nums[1]
        elif k >= nums[-1]:
            a, b = nums[-2], nums[-1]
        else:
            a = max(n for n in nums if n <= k)
            b = min(n for n in nums if n > k)
        out[k - 1] = pts[a] + (pts[b] - pts[a]) * (k - a) / (b - a)
    return out


def fit_row(touched, keys=15, degree=1):
    """Smooth positions (keys x 3) through measured keys: a least-squares line (degree 1) or
    gentle curve (degree 2) in the key number, per coordinate.

    Hand placement of the tool on each key is only good to a few millimetres, so a fit through
    many measured keys is steadier than the raw points. Needs more measured keys than `degree`.
    """
    nums = np.array(sorted(int(n) for n in touched), float)
    if len(nums) <= degree:
        raise ValueError(f'a degree {degree} fit needs at least {degree + 1} measured keys')
    pts = np.array([touched[int(n)] for n in nums], float)
    k = np.arange(1, keys + 1, dtype=float)
    return np.column_stack([np.polyval(np.polyfit(nums, pts[:, c], degree), k)
                            for c in range(3)])


def fit_residual(touched, degree=1):
    """Largest distance (m) from a measured key to the fit through all of them."""
    nums = sorted(int(n) for n in touched)
    fitted = fit_row(touched, max(nums), degree)
    return float(max(np.linalg.norm(fitted[n - 1] - np.asarray(touched[n], float))
                     for n in nums))
