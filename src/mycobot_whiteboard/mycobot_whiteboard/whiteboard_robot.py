"""Whiteboard-drawing myCobot 320 Pi simulation (RViz).

Draws text, Mermaid-style diagrams, generative patterns or SVG files on a board that is
flat on the table or upright facing the robot. Send new content at any time by
publishing to `whiteboard/command`: `text:...`, `diagram:...`, `pattern:spiral`,
`svg:/path/file.svg` or `clear`.
"""
import os
import time

import rclpy
from ament_index_python import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from mycobot_whiteboard.drawing import content
from mycobot_whiteboard.drawing.board import Board
from mycobot_whiteboard.drawing.planner import DrawPlanner
from mycobot_core import hardware
from mycobot_core.kinematics import Arm

URDF = 'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf'
PEN_LENGTH = 0.10  # marker length beyond the flange (m)
RATE = 50.0


def _rgba(rgb, a=1.0):
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


class WhiteboardRobot(Node):
    def __init__(self):
        super().__init__('whiteboard_robot')
        name = self.declare_parameter('board', 'flat').value
        self.text_height = self.declare_parameter('text_height', 0.018).value
        self.draw_speed = self.declare_parameter('draw_speed', 0.03).value
        self.loop = self.declare_parameter('loop', False).value
        pen_arg = self.declare_parameter('pen_length', -1.0).value  # -1 = calibration/default
        tool = None
        if name == 'calibrated':
            self.board, cal_pen = Board.from_hardware()
            tool = hardware.load().get('whiteboard', {}).get('tool_offset')
            pen = pen_arg if pen_arg > 0 else (cal_pen or PEN_LENGTH)
        else:
            self.board = Board.preset(name)
            pen = pen_arg if pen_arg > 0 else PEN_LENGTH
        # a measured 3-D tool offset wins unless pen_length is given explicitly
        tool = tuple(tool) if tool and pen_arg <= 0 else (0, 0, pen)
        air = self.declare_parameter('air_offset', 0.0).value  # m: draw this far above the board
        self.plan_board = self.board
        if air:
            b = self.board
            self.get_logger().warn(f'AIR TEST: drawing {air * 1000:.0f} mm above the board')
            self.plan_board = Board(b.origin + b.normal * air, b.x_axis, b.normal,
                                    b.width, b.height)
        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
        self.arm = Arm(urdf, tool, tool_dir=self.board.tool_dir)
        self.get_logger().info(
            f'{name} board: {100 * self.board.reachable_fraction(self.arm):.0f}% reachable')

        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'whiteboard_markers', 10)
        self.pen_pub = self.create_publisher(Bool, 'whiteboard/pen', 10)
        self.create_subscription(String, 'whiteboard/command', self._on_command, 10)

        self.planner, self.status = None, ''
        self.ink, self.pen_was_down, self.cleared, self.sent = [], False, True, 0
        self.pending = None
        for key in ('text', 'diagram', 'pattern', 'svg'):
            val = self.declare_parameter(key, '').value
            if val and self.pending is None:
                self.pending = f'{key}:{val}'
        if self.pending is None:
            self.pending = 'text:HELLO ROBOT'
        self.create_timer(1.0 / RATE, self._tick)
        self.create_timer(0.05, self._publish_markers)

    # ------------------------------------------------------------ content
    def _on_command(self, msg):
        if msg.data.strip() == 'clear':
            self._clear()
        else:
            self.pending = msg.data

    def _clear(self):
        self.ink, self.cleared, self.sent = [], True, 0

    def _load(self, spec):
        try:
            strokes = content.make_strokes(spec, self.plan_board, self.text_height)
            planner = DrawPlanner(self.arm, self.plan_board, draw_speed=self.draw_speed)
            skipped = planner.plan(strokes)
        except Exception as e:  # bad spec or file
            self.get_logger().error(f'cannot draw {spec[:40]!r}: {e}')
            return
        if skipped:
            self.get_logger().warn(f'{skipped} strokes unreachable, skipped')
        self.planner, self.spec = planner, spec
        self.get_logger().info(
            f'{len(strokes)} strokes, about {planner.duration:.0f} s: {spec[:40]!r}')
        self._start()

    def _start(self):
        self._clear()
        self.start, self.pen_was_down = time.monotonic() + 1.0, False

    # --------------------------------------------------------------- loop
    def _tick(self):
        if self.pending is not None:
            spec, self.pending = self.pending, None
            self._load(spec)
        if self.planner is None:
            return
        t = time.monotonic() - self.start
        if t > self.planner.duration + 1.5 and self.loop:
            self._start()
            t = 0.0
        t = max(t, 0.0)
        q = self.planner.q_at(t)
        pen = self.planner.pen_at(t)
        tip = self.arm.fk(q)[:3, 3]
        if pen:
            if not self.pen_was_down:
                self.ink.append([])
            self.ink[-1].append(tip)
        self.pen_was_down = pen
        done = min(100, int(100 * t / max(self.planner.duration, 1e-6)))
        self.status = f'{self.spec[:30]}  {done}%'
        self.tip = tip
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.arm.names
        msg.position = [float(v) for v in q]
        self.joint_pub.publish(msg)
        self.pen_pub.publish(Bool(data=bool(pen)))

    # ------------------------------------------------------------ markers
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
        b, arr = self.board, MarkerArray()
        if self.cleared:
            wipe = Marker()
            wipe.header.frame_id, wipe.ns, wipe.action = 'base', 'ink', Marker.DELETEALL
            arr.markers.append(wipe)
            self.cleared = False
        surf = self._marker(0, 'board', Marker.CUBE, b.to_base(0, 0, -0.001),
                            (b.width, b.height, 0.002), (0.97, 0.97, 0.97))
        (surf.pose.orientation.x, surf.pose.orientation.y,
         surf.pose.orientation.z, surf.pose.orientation.w) = b.quaternion()
        arr.markers.append(surf)
        frame = self._marker(0, 'frame', Marker.LINE_STRIP, (0, 0, 0), (0.003, 0, 0),
                             (0.25, 0.25, 0.3))
        frame.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                        for p in (b.to_base(u, v, 0.0005) for u, v in b.corners())]
        arr.markers.append(frame)
        for sid in range(self.sent, len(self.ink)):  # finished strokes are sent once
            m = self._marker(sid, 'ink', Marker.LINE_STRIP, (0, 0, 0), (0.0018, 0, 0),
                             (0.05, 0.1, 0.8))
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                        for p in self.ink[sid]]
            arr.markers.append(m)
        self.sent = len(self.ink) - 1 if self.pen_was_down else len(self.ink)
        if hasattr(self, 'tip'):
            arr.markers.append(self._marker(0, 'tip', Marker.SPHERE, self.tip,
                                            (0.008,) * 3, (0.9, 0.2, 0.2), 0.8))
        t = self._marker(0, 'status', Marker.TEXT_VIEW_FACING, b.to_base(0, b.height / 2 + 0.03),
                         (0, 0, 0.015), (1, 1, 1))
        t.text = self.status or 'loading...'
        arr.markers.append(t)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = WhiteboardRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
