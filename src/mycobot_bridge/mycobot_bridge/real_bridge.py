"""Sends planned joint angles to the arm, with safety, and publishes the real angles back.

Demo nodes publish `joint_states`; run them with `-r joint_states:=arm/command` so this node is
the only one that touches the arm and `joint_states` carries the arm's actual pose for RViz.
Starts in dry_run: no serial port is opened, a fake arm is moved instead.
"""
import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from mycobot_bridge.arm_io import FakeArm, RealArm
from mycobot_bridge.safety import SafetyFilter
from mycobot_core.kinematics import Arm

URDF = 'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf'


class RealBridge(Node):
    def __init__(self):
        super().__init__('real_bridge')
        p = self.declare_parameter
        dry_run = p('dry_run', True).value
        port, baud = p('port', '/dev/ttyAMA0').value, p('baud', 115200).value
        self.rate = p('rate_hz', 10.0).value
        self.speed = min(max(int(p('speed', 25).value), 1), 100)  # pymycobot speed, 1-100
        max_vel = p('max_joint_vel', 0.5).value         # rad/s, deliberately slow
        self.hold_timeout = p('hold_timeout', 0.5).value
        margin = p('limit_margin', 0.05).value

        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
        kin = Arm(urdf)
        self.names = kin.names
        self.filter = SafetyFilter(kin.lower, kin.upper, max_vel, margin)
        self.arm = FakeArm() if dry_run else RealArm(port, baud)
        self.get_logger().info(
            f"{'DRY RUN (fake arm)' if dry_run else f'real arm on {port}'}, "
            f'max {max_vel} rad/s, send {self.rate} Hz, speed {self.speed}')

        self.target, self.last_cmd = None, None
        self.estopped, self.warned, self.faults = False, 0.0, 0
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.create_subscription(JointState, 'arm/command', self._on_command, 10)
        self.create_subscription(Bool, 'arm/estop', self._on_estop, 10)
        self.create_timer(1.0 / self.rate, self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_command(self, msg):
        pos = dict(zip(msg.name, msg.position)) if msg.name else dict(
            zip(self.names, msg.position))
        try:
            target = np.array([pos[n] for n in self.names], float)
        except KeyError:
            return
        if np.all(np.isfinite(target)):
            self.target, self.last_cmd = target, self._now()

    def _set_estop(self, on, reason=''):
        if on and not self.estopped:
            self.estopped = True
            self.filter.estop()
            try:
                self.arm.stop()
            except Exception as e:  # the stop itself failing must not hide the reason
                self.get_logger().error(f'stop command failed: {e}')
            self.get_logger().error(f'E-STOP: motion stopped{": " + reason if reason else ""}')
        elif not on and self.estopped:
            self.estopped, self.faults = False, 0
            self.filter.release()
            self.get_logger().warn('e-stop released; resuming from the arm\'s current pose')

    def _on_estop(self, msg):
        self._set_estop(msg.data, 'requested on arm/estop')

    def _fault(self, what, err):
        """A serial or library error: log it and stop after repeated failures."""
        self.faults += 1
        self.get_logger().error(f'{what} failed ({self.faults}/3): {err}')
        if self.faults >= 3:
            self._set_estop(True, f'{what} kept failing; check the cable, power and port')

    def _read(self):
        try:
            deg = self.arm.get_angles()
        except Exception as e:
            self._fault('reading arm angles', e)
            return None
        return None if deg is None else np.radians(deg)

    def _tick(self):
        actual = self._read()
        if actual is not None:
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name, msg.position = self.names, [float(v) for v in actual]
            self.joint_pub.publish(msg)
        if self.estopped or self.target is None:
            return
        if actual is None:                      # never move blind
            if self._now() - self.warned > 2.0:
                self.warned = self._now()
                self.get_logger().warn('cannot read arm angles; not sending commands')
            return
        if self._now() - self.last_cmd > self.hold_timeout:
            return                              # commands went quiet: hold the pose
        if not self.filter.synced:
            self.filter.sync(actual)
        cmd = self.filter.step(self.target, 1.0 / self.rate)
        try:
            self.arm.send_angles([math.degrees(v) for v in cmd], self.speed)
            self.faults = 0
        except Exception as e:
            self._fault('sending angles', e)

    def shutdown(self):
        try:
            self.arm.stop()
        finally:
            self.arm.close()


def main(args=None):
    rclpy.init(args=args)
    node = RealBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.shutdown()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
