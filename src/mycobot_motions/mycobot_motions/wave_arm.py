import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

class WaveArmNode(Node):
    def __init__(self):
        super().__init__('wave_arm_node')
        self.pub = self.create_publisher(JointState, 'joint_states', 10)
        self.timer = self.create_timer(0.05, self.publish_wave)  # 20 Hz
        self.t = 0.0
        self.joint_names = [
            'joint2_to_joint1',
            'joint3_to_joint2',
            'joint4_to_joint3',
            'joint5_to_joint4',
            'joint6_to_joint5',
            'joint6output_to_joint6',
        ]

    def publish_wave(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        # Smoothly oscillate joints 1, 2, and 3 in radians
        msg.position = [
            0.6 * math.sin(self.t),
            0.4 * math.sin(self.t * 0.5),
            0.5 * math.cos(self.t),
            0.0,
            0.0,
            0.0,
        ]
        self.pub.publish(msg)
        self.t += 0.05

def main(args=None):
    rclpy.init(args=args)
    node = WaveArmNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
