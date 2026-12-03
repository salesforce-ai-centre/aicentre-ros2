from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    args = [DeclareLaunchArgument('dry_run', default_value='true',
                                  description='true = fake arm, no serial port opened'),
            DeclareLaunchArgument('port', default_value='/dev/ttyAMA0'),
            DeclareLaunchArgument('max_joint_vel', default_value='0.5',
                                  description='rad/s cap on joint speed'),
            DeclareLaunchArgument('j6_max_joint_vel', default_value='0.0',
                                  description='rad/s cap for J6 alone (0 = same as the others)'),
            DeclareLaunchArgument('speed', default_value='25',
                                  description='pymycobot speed 1-100 (the cap in auto mode)'),
            DeclareLaunchArgument('rate_hz', default_value='10.0',
                                  description='how often commands are sent'),
            DeclareLaunchArgument('read_hz', default_value='5.0',
                                  description='how often the arm angles are read back'),
            DeclareLaunchArgument('speed_mode', default_value='fixed',
                                  description='fixed | auto (needs full_speed_deg_s)'),
            DeclareLaunchArgument('full_speed_deg_s', default_value='0.0',
                                  description='deg/s at speed 100, from bridge_probe --speed-map')]
    return LaunchDescription(args + [
        Node(package='mycobot_bridge', executable='real_bridge', output='screen',
             parameters=[{
                 'dry_run': ParameterValue(LaunchConfiguration('dry_run'), value_type=bool),
                 'port': ParameterValue(LaunchConfiguration('port'), value_type=str),
                 'max_joint_vel': ParameterValue(LaunchConfiguration('max_joint_vel'),
                                                 value_type=float),
                 'j6_max_joint_vel': ParameterValue(LaunchConfiguration('j6_max_joint_vel'),
                                                    value_type=float),
                 'speed': ParameterValue(LaunchConfiguration('speed'), value_type=int),
                 'rate_hz': ParameterValue(LaunchConfiguration('rate_hz'), value_type=float),
                 'read_hz': ParameterValue(LaunchConfiguration('read_hz'), value_type=float),
                 'speed_mode': ParameterValue(LaunchConfiguration('speed_mode'),
                                              value_type=str),
                 'full_speed_deg_s': ParameterValue(LaunchConfiguration('full_speed_deg_s'),
                                                    value_type=float)}]),
    ])
