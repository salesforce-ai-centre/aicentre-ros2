"""ROS-free chess logic: engine, board geometry and arm motion planning."""
import random

import chess
import numpy as np

from mycobot_core.kinematics import Arm

SQUARE = 0.020                  # board square size (m)
BOARD_CENTER = (0.27, 0.0)      # board centre in the `base` frame (m)
HOVER_Z = 0.09                  # tool-tip height while travelling (m)
TOOL_OFFSET = (0.0, 0.0, 0.03)  # suction nozzle length beyond the flange

# piece height (m) and radius (m)
PIECE_DIMS = {
    chess.PAWN: (0.018, 0.006), chess.KNIGHT: (0.025, 0.007),
    chess.BISHOP: (0.028, 0.007), chess.ROOK: (0.023, 0.0075),
    chess.QUEEN: (0.033, 0.0085), chess.KING: (0.038, 0.0085),
}


def square_xy(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return (BOARD_CENTER[0] + (r - 3.5) * SQUARE, BOARD_CENTER[1] + (3.5 - f) * SQUARE)


def graveyard_xy(color, n):
    """Spot beside the board for the n-th captured piece of `color`."""
    side = 1.0 if color == chess.WHITE else -1.0
    col, row = n % 2, n // 2
    return (BOARD_CENTER[0] - 0.07 + row * 0.016, side * (0.115 + col * 0.018))


# ---------------------------------------------------------------- engine
_VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def _evaluate(board):
    score = 0
    for sq, p in board.piece_map().items():
        v = _VALUE[p.piece_type]
        if p.piece_type == chess.PAWN:  # advance pawns, prefer the centre
            v += 5 * (chess.square_rank(sq) if p.color else 7 - chess.square_rank(sq))
        v += 6 - int(abs(3.5 - chess.square_file(sq)) + abs(3.5 - chess.square_rank(sq)))
        score += v if p.color == chess.WHITE else -v
    return score if board.turn == chess.WHITE else -score


def _negamax(board, depth, alpha, beta):
    if board.is_checkmate():
        return -100000 - depth
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return _evaluate(board)
    best = -10 ** 9
    for m in sorted(board.legal_moves, key=board.is_capture, reverse=True):
        board.push(m)
        best = max(best, -_negamax(board, depth - 1, -beta, -alpha))
        board.pop()
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def choose_move(board, depth=2, rng=random):
    scored = []
    for m in board.legal_moves:
        board.push(m)
        scored.append((-_negamax(board, depth - 1, -10 ** 9, 10 ** 9), m))
        board.pop()
    top = max(s for s, _ in scored)
    return rng.choice([m for s, m in scored if s >= top - 5])


# --------------------------------------------------------------- planner
def _smooth(n):
    t = np.linspace(0, 1, n)
    return t * t * (3 - 2 * t)


class Planner:
    """Turns chess moves into streams of joint frames, tracking IK continuity."""

    def __init__(self, urdf_path, speed=0.25, rate=30.0):
        self.arm = Arm(urdf_path, TOOL_OFFSET)
        self.speed, self.rate = speed, rate  # speed in m/s of the tool tip
        self.q = np.array([0.0, -0.8, -1.8, 1.0, 1.57, 0.0])  # facing +x, elbow up
        self.home_xyz = np.array([BOARD_CENTER[0], 0.0, HOVER_Z + 0.03])
        self.q, ok = self.arm.ik(self.home_xyz, self.q)
        if not ok:
            raise RuntimeError('home pose unreachable')
        self.tip = self.home_xyz.copy()

    def _line(self, target):
        """Joint frames moving the tip in a straight line; None if unreachable."""
        target = np.asarray(target, float)
        dist = np.linalg.norm(target - self.tip)
        n = max(2, int(dist / self.speed * self.rate))
        frames, q = [], self.q
        for s in _smooth(n)[1:]:
            q, ok = self.arm._solve(self.tip + (target - self.tip) * s, q, 60)
            if not ok:
                return None
            frames.append(q)
        self.q, self.tip = q, target
        return frames

    def pick_place(self, src_xy, dst_xy, height):
        """Frames list of ('q', q, carrying) / ('attach',) / ('release',) items,
        or None if any part is unreachable (planner state is then restored)."""
        saved = (self.q.copy(), self.tip.copy())
        grasp = height + 0.004
        path = [(('q', False), (*src_xy, HOVER_Z)), (('q', False), (*src_xy, grasp)),
                (('attach',), None), (('q', True), (*src_xy, HOVER_Z)),
                (('q', True), (*dst_xy, HOVER_Z)), (('q', True), (*dst_xy, grasp)),
                (('release',), None), (('q', False), (*dst_xy, HOVER_Z))]
        out = []
        for kind, pos in path:
            if pos is None:
                out.append((kind[0],))
                continue
            fr = self._line(pos)
            if fr is None:
                self.q, self.tip = saved
                return None
            out += [('q', q, kind[1]) for q in fr]
        return out

    def go_home(self):
        fr = self._line(self.home_xyz)
        return [('q', q, False) for q in fr] if fr else []
