"""Drawing surface: maps 2-D board coordinates (m) into the robot base frame."""
import numpy as np


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Board:
    """Rectangle centred at `origin`; `x_axis` is board-right, `normal` points to the pen side.

    Board +v (up) is cross(normal, x_axis). Coordinates are metres from the centre.
    """

    def __init__(self, origin, x_axis, normal, width, height):
        self.origin = np.asarray(origin, float)
        self.normal = _unit(normal)
        x = np.asarray(x_axis, float)
        self.x_axis = _unit(x - self.normal * (x @ self.normal))
        self.y_axis = np.cross(self.normal, self.x_axis)
        self.width, self.height = float(width), float(height)

    @property
    def tool_dir(self):
        return -self.normal

    def to_base(self, u, v, lift=0.0):
        return self.origin + u * self.x_axis + v * self.y_axis + lift * self.normal

    def to_board(self, p):
        d = np.asarray(p, float) - self.origin
        return d @ self.x_axis, d @ self.y_axis, d @ self.normal

    def corners(self):
        w, h = self.width / 2, self.height / 2
        return [(-w, -h), (w, -h), (w, h), (-w, h), (-w, -h)]

    def quaternion(self):
        """xyzw orientation of the board frame (x right, y up, z normal)."""
        R = np.column_stack([self.x_axis, self.y_axis, self.normal])
        w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if w > 1e-6:
            return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
                    (R[1, 0] - R[0, 1]) / (4 * w), w)
        i = int(np.argmax(np.diag(R)))  # 180-degree rotations
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) / 2
        q = np.zeros(4)
        q[i], q[j], q[k] = s, (R[j, i] + R[i, j]) / (4 * s), (R[k, i] + R[i, k]) / (4 * s)
        q[3] = (R[k, j] - R[j, k]) / (4 * s)
        return tuple(q)

    @classmethod
    def preset(cls, name):
        if name == 'flat':      # on the table, read from the robot's side
            return cls((0.27, 0.0, 0.0), (0, -1, 0), (0, 0, 1), 0.18, 0.12)
        if name == 'upright':   # vertical, facing the robot
            return cls((0.29, 0.0, 0.22), (0, -1, 0), (-1, 0, 0), 0.16, 0.12)
        raise ValueError(f'unknown board preset {name!r}')

    @classmethod
    def from_params(cls, name, origin=None, x_axis=None, normal=None, size=None):
        if name != 'custom':
            return cls.preset(name)
        return cls(origin, x_axis, normal, *size)

    @classmethod
    def from_three_points(cls, p0, px, py):
        """Calibrate from the pen on three corners: bottom-left, bottom-right, top-left.

        Orientation is chosen so the normal points away from the base-frame origin side
        that the pen approaches from (towards the robot for an upright board).
        """
        p0, px, py = (np.asarray(p, float) for p in (p0, px, py))
        x, y = px - p0, py - p0
        n = _unit(np.cross(x, y))
        centre = p0 + (x + y) / 2
        if n @ (-centre) < 0 and abs(n[2]) < 0.5:  # vertical board: face the robot
            n = -n
        elif abs(n[2]) >= 0.5 and n[2] < 0:        # table: face up
            n = -n
        return cls(centre, x, n, np.linalg.norm(x), np.linalg.norm(y))

    def reachable_fraction(self, arm, n=7, lift=0.0):
        """Fraction of an n x n grid on the board that the arm's IK can reach."""
        ok_count, q = 0, np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])
        for iu in range(n):
            for iv in range(n):
                u = (iu / (n - 1) - 0.5) * self.width
                v = (iv / (n - 1) - 0.5) * self.height
                q2, ok = arm.ik(self.to_base(u, v, lift), q, tries=10)
                ok_count += ok
                if ok:
                    q = q2
        return ok_count / n ** 2
