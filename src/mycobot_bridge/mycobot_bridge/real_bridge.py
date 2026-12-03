"""Sends planned joint angles to the arm, with safety, and publishes the real angles back.

Demo nodes publish `joint_states`; run them with `-r joint_states:=arm/command` so this node is
the only one that touches the arm and `joint_states` carries the arm's actual pose for RViz.
Starts in dry_run: no serial port is opened, a fake arm is moved instead.
"""
import math
import os
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from mycobot_bridge.arm_io import FakeArm, RealArm
from mycobot_bridge.safety import LinkStats, SafetyFilter, SpeedMap, auto_speed
from mycobot_core import hardware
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
        read_hz = p('read_hz', 5.0).value              # angle read-back rate (a serial call)
        self.read_every = max(1, round(self.rate / max(read_hz, 0.1)))
        self.max_read_age = p('max_read_age', 1.0).value  # s: stop if the arm goes unread
        self.speed_mode = p('speed_mode', 'fixed').value  # fixed | auto
        self.full_speed = p('full_speed_deg_s', 0.0).value  # deg/s at speed 100 (probe)
        self.speed_map = None
        if self.speed_mode == 'auto':
            table = hardware.load().get('bridge', {}).get('speed_map')
            if table:
                self.speed_map = SpeedMap(table)
                self.get_logger().info('auto speed from the measured speed map: ' + ', '.join(
                    f'{int(k)}->{v:.0f} deg/s' for k, v in sorted(table.items())))
                self.get_logger().info(
                    f'the arm cannot move slower than about {self.speed_map.rates[0]:.0f} deg/s; '
                    'slower parts of a plan are done as short moves and pauses')
            elif self.full_speed <= 0:
                self.get_logger().warn('speed_mode auto needs a speed map (bridge_probe '
                                       '--speed-map --save) or full_speed_deg_s; using the '
                                       'fixed speed')
                self.speed_mode = 'fixed'

        urdf = os.path.join(get_package_share_directory('mycobot_description'), URDF)
        kin = Arm(urdf)
        self.names = kin.names
        # J6 (the wrist spin) can be given a higher cap, e.g. for the xylophone's hammer strike
        j6_vel = p('j6_max_joint_vel', 0.0).value
        caps = [max_vel] * 5 + [j6_vel if j6_vel > 0 else max_vel]
        self.filter = SafetyFilter(kin.lower, kin.upper, caps, margin)
        self.arm = FakeArm() if dry_run else RealArm(port, baud)
        self.get_logger().info(
            f"{'DRY RUN (fake arm)' if dry_run else f'real arm on {port}'}, "
            f'max {max_vel} rad/s (J6 {caps[5]}), send {self.rate} Hz, speed {self.speed}')

        self.target, self.last_cmd = None, None
        self.estopped, self.warned, self.faults = False, 0.0, 0
        self.ticks, self.last_actual, self.last_read = 0, None, None
        self.stats = LinkStats(1.0 / self.rate)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.create_subscription(JointState, 'arm/command', self._on_command, 10)
        self.create_subscription(Bool, 'arm/estop', self._on_estop, 10)
        self.create_timer(1.0 / self.rate, self._tick)
        self.create_timer(5.0, self._log_stats)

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

    def _read_timed(self):
        t0 = time.monotonic()
        actual = self._read()
        self.stats.read_ms.append((time.monotonic() - t0) * 1000)
        return actual

    def _log_stats(self):
        line = self.stats.summary()
        if line and self.target is not None and not self.estopped:
            self.get_logger().info(line)

    def _tick(self):
        now = time.monotonic()
        self.stats.tick(now)
        if self.ticks % self.read_every == 0:
            actual = self._read_timed()
            if actual is not None:
                self.last_actual, self.last_read = actual, now
                msg = JointState()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.name, msg.position = self.names, [float(v) for v in actual]
                self.joint_pub.publish(msg)
        self.ticks += 1
        if self.estopped or self.target is None:
            return
        if self.last_read is None or now - self.last_read > self.max_read_age:
            if self._now() - self.warned > 2.0:     # never move blind
                self.warned = self._now()
                self.get_logger().warn('cannot read arm angles; not sending commands')
            return
        if self._now() - self.last_cmd > self.hold_timeout:
            return                              # commands went quiet: hold the pose
        if not self.filter.synced:              # start, or after an e-stop: use a fresh reading
            fresh = self._read_timed()
            if fresh is None:
                return
            self.filter.sync(fresh)
        prev = self.filter.pos.copy()
        cmd = self.filter.step(self.target, 1.0 / self.rate)
        speed = self.speed
        if self.speed_mode == 'auto':
            step_deg = float(np.max(np.abs(np.degrees(cmd - prev))))
            if self.speed_map is not None:
                need = step_deg * self.rate
                if step_deg > 0.05:
                    self.stats.note_step(need < 0.8 * self.speed_map.rates[0])
                speed = self.speed_map.speed_for(need, cap=self.speed)
            else:
                speed = auto_speed(step_deg, 1.0 / self.rate, self.full_speed, self.speed)
        t0 = time.monotonic()
        try:
            self.arm.send_angles([math.degrees(v) for v in cmd], speed)
            self.faults = 0
        except Exception as e:
            self._fault('sending angles', e)
        self.stats.send_ms.append((time.monotonic() - t0) * 1000)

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
