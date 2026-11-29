"""Chess-playing myCobot 320 Pi simulation (RViz).

The arm plays chess by picking and placing pieces on a board in front of it.
By default it plays both sides; set `play_as` to `white` or `black` to play
against it by publishing UCI moves (e.g. "e2e4") to `chess/human_move`.
"""
import os
import random

import chess
import rclpy
from ament_index_python import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from mycobot_chess import chess_logic as cl

URDF = 'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf'
WHITE_RGB, BLACK_RGB = (0.93, 0.90, 0.80), (0.12, 0.10, 0.10)
LIGHT_SQ, DARK_SQ = (0.86, 0.75, 0.55), (0.45, 0.30, 0.18)


def _rgba(rgb, a=1.0):
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


class ChessRobot(Node):
    def __init__(self):
        super().__init__('chess_robot')
        self.depth = self.declare_parameter('depth', 2).value
        self.play_as = self.declare_parameter('play_as', 'none').value
        speed = self.declare_parameter('speed', 0.25).value
        seed = self.declare_parameter('seed', -1).value
        self.rng = random.Random(None if seed < 0 else seed)
        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
        self.rate = 30.0
        self.planner = cl.Planner(urdf, speed=speed, rate=self.rate)

        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'chess_markers', 10)
        self.create_subscription(String, 'chess/human_move', self._on_human, 10)
        self.human_queue = []

        self.frames = []        # pending playback items
        self.carrying = None    # piece id currently held by the arm
        self.wait = 0           # idle ticks before next action
        self.status = ''
        self.q = self.planner.q
        self.tip = self.planner.tip.copy()
        self._new_game()
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info('Chess robot ready.')

    # ------------------------------------------------------------ game state
    def _new_game(self):
        self.board = chess.Board()
        self.pieces, self.sq_id, self.grave = {}, {}, {chess.WHITE: 0, chess.BLACK: 0}
        for i, (sq, p) in enumerate(self.board.piece_map().items()):
            self.pieces[i] = {'piece': p, 'xy': cl.square_xy(sq), 'z': 0.0}
            self.sq_id[sq] = i
        self.last_san, self.over = '', False
        self.wait = int(2 * self.rate)
        self.status = 'New game'

    def _ops_for(self, move):
        """Pick-and-place operations (src_xy, dst_xy, id, dst_sq, promo) for a move."""
        b, ops = self.board, []
        if b.is_en_passant(move):
            cap_sq = chess.square(chess.square_file(move.to_square),
                                  chess.square_rank(move.from_square))
        else:
            cap_sq = move.to_square if b.piece_at(move.to_square) else None
        if cap_sq is not None:
            pid = self.sq_id[cap_sq]
            color = self.pieces[pid]['piece'].color
            ops.append((self.pieces[pid]['xy'], cl.graveyard_xy(color, self.grave[color]),
                        pid, None, None))
            self.grave[color] += 1
            del self.sq_id[cap_sq]
        pid = self.sq_id.pop(move.from_square)
        ops.append((cl.square_xy(move.from_square), cl.square_xy(move.to_square), pid,
                    move.to_square, move.promotion))
        if b.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kside = chess.square_file(move.to_square) == 6
            rfrom = chess.square(7 if kside else 0, rank)
            rto = chess.square(5 if kside else 3, rank)
            rid = self.sq_id.pop(rfrom)
            ops.append((cl.square_xy(rfrom), cl.square_xy(rto), rid, rto, None))
        return ops

    def _height(self, pid):
        return cl.PIECE_DIMS[self.pieces[pid]['piece'].piece_type][0]

    def _place(self, pid, xy, sq, promo):
        self.pieces[pid].update(xy=xy, z=0.0)
        if sq is not None:
            self.sq_id[sq] = pid
        if promo:
            self.pieces[pid]['piece'] = chess.Piece(promo, self.pieces[pid]['piece'].color)

    def _start_move(self, move, animate=True):
        self.last_san = self.board.san(move)
        mover = 'White' if self.board.turn == chess.WHITE else 'Black'
        ops = self._ops_for(move)
        self.board.push(move)
        self.status = f'{mover}: {self.last_san}'
        self.get_logger().info(self.status)
        for src, dst, pid, sq, promo in ops:
            frames = self.planner.pick_place(src, dst, self._height(pid)) if animate else None
            if frames is None:
                if animate:
                    self.get_logger().warn(f'unreachable: {self.last_san}, teleporting piece')
                self.frames.append(('release', pid, dst, sq, promo))
                continue
            for f in frames:
                if f[0] == 'attach':
                    self.frames.append(('attach', pid))
                elif f[0] == 'release':
                    self.frames.append(('release', pid, dst, sq, promo))
                else:
                    self.frames.append(f)
        self.wait = int(0.4 * self.rate)

    # ----------------------------------------------------------- game loop
    def _on_human(self, msg):
        self.human_queue.append(msg.data.strip())

    def _human_turn(self):
        return (self.play_as == 'white' and self.board.turn == chess.WHITE) or \
               (self.play_as == 'black' and self.board.turn == chess.BLACK)

    def _next_action(self):
        if self.over:
            self._new_game()
            return
        if self.board.is_game_over():
            self.over = True
            self.status = f'Game over: {self.board.result()}'
            self.get_logger().info(self.status)
            self.wait = int(6 * self.rate)
            return
        if self._human_turn():
            while self.human_queue:
                try:
                    move = self.board.parse_uci(self.human_queue.pop(0))
                except ValueError:
                    self.get_logger().warn('illegal or malformed human move ignored')
                    continue
                self._start_move(move, animate=False)
                return
            self.status = 'Your move: publish UCI to chess/human_move'
            return
        move = cl.choose_move(self.board, self.depth, self.rng)
        self._start_move(move)

    def _tick(self):
        if self.frames:
            f = self.frames.pop(0)
            if f[0] == 'q':
                self.q = f[1]
                self.tip = self.planner.arm.fk(self.q)[:3, 3]
            elif f[0] == 'attach':
                self.carrying = f[1]
            else:
                self._place(*f[1:])
                self.carrying = None
        elif self.wait > 0:
            self.wait -= 1
        else:
            self._next_action()
        if self.carrying is not None:
            p = self.pieces[self.carrying]
            p['xy'], p['z'] = (self.tip[0], self.tip[1]), max(
                0.0, self.tip[2] - self._height(self.carrying) - 0.004)
        self._publish_joints()
        self._publish_markers()

    # ------------------------------------------------------------- output
    def _publish_joints(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.planner.arm.names
        msg.position = [float(v) for v in self.q]
        self.joint_pub.publish(msg)

    def _marker(self, mid, ns, mtype, xyz, scale, rgb, a=1.0):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type = 'base', ns, mid, mtype
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = map(float, scale)
        m.color = _rgba(rgb, a)
        return m

    def _publish_markers(self):
        s, c = cl.SQUARE, cl.BOARD_CENTER
        arr = MarkerArray()
        arr.markers.append(self._marker(0, 'frame', Marker.CUBE, (c[0], c[1], -0.003),
                                        (8 * s + 0.012, 8 * s + 0.012, 0.006), (0.2, 0.13, 0.08)))
        for i, rgb in enumerate((DARK_SQ, LIGHT_SQ)):
            m = self._marker(i, 'squares', Marker.CUBE_LIST, (0, 0, 0), (s, s, 0.002), rgb)
            for sq in chess.SQUARES:
                if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == i:
                    x, y = cl.square_xy(sq)
                    m.points.append(Point(x=x, y=y, z=0.001))
            arr.markers.append(m)
        for pid, p in self.pieces.items():
            h, r = cl.PIECE_DIMS[p['piece'].piece_type]
            white = p['piece'].color == chess.WHITE
            x, y = p['xy']
            kind = Marker.CUBE if p['piece'].piece_type == chess.ROOK else Marker.CYLINDER
            arr.markers.append(self._marker(pid, 'pieces', kind, (x, y, p['z'] + h / 2),
                                            (2 * r, 2 * r, h), WHITE_RGB if white else BLACK_RGB))
            t = self._marker(pid, 'labels', Marker.TEXT_VIEW_FACING, (x, y, p['z'] + h + 0.006),
                             (0, 0, 0.009), BLACK_RGB if white else WHITE_RGB)
            t.color = _rgba((0.9, 0.2, 0.1) if white else (0.3, 0.7, 1.0))
            t.text = p['piece'].symbol().upper()
            arr.markers.append(t)
        arr.markers.append(self._marker(0, 'tip', Marker.SPHERE, self.tip, (0.008,) * 3,
                                        (0.1, 0.9, 0.3), 0.8))
        t = self._marker(0, 'status', Marker.TEXT_VIEW_FACING, (c[0], 0.0, 0.16),
                         (0, 0, 0.02), (1, 1, 1))
        t.text = self.status
        arr.markers.append(t)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = ChessRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
