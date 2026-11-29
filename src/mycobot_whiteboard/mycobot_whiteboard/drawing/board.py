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
    def from_hardware(cls, hw=None):
        """Calibrated board (and pen length) from hardware.yaml: (board, pen_length)."""
        from mycobot_core import hardware
        cfg = (hardware.load() if hw is None else hw).get('whiteboard')
        if not cfg:
            raise RuntimeError('no whiteboard calibration; run `ros2 run mycobot_bridge '
                               'calibrate whiteboard` first')
        return cls.from_three_points(cfg['p0'], cfg['px'], cfg['py']), cfg.get('pen_length')

    @classmethod
    def from_three_points(cls, p0, px, py):
        """Board from the pen on three corners: bottom-left, bottom-right, top-left.

        Label the corners as seen from the pen's side, the way you read the board. Looked at
        from that side, right x up points at you, so the normal is toward the pen. If it
        points away, the corners were labelled from behind and the drawing would come out
        mirrored or upside down, so that is an error rather than something to guess at.
        """
        p0, px, py = (np.asarray(p, float) for p in (p0, px, py))
        x, y = px - p0, py - p0
        n = _unit(np.cross(x, y))
        centre = p0 + (x + y) / 2
        toward_pen = n[2] if abs(n[2]) >= 0.5 else n @ (-centre)  # table: up; wall: the robot
        if toward_pen <= 0:
            raise ValueError('board corners look labelled from behind the board; label '
                             'bottom-left, bottom-right, top-left as seen from the pen side')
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
