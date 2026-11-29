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
            DeclareLaunchArgument('speed', default_value='25',
                                  description='pymycobot speed 1-100')]
    return LaunchDescription(args + [
        Node(package='mycobot_bridge', executable='real_bridge', output='screen',
             parameters=[{
                 'dry_run': ParameterValue(LaunchConfiguration('dry_run'), value_type=bool),
                 'port': ParameterValue(LaunchConfiguration('port'), value_type=str),
                 'max_joint_vel': ParameterValue(LaunchConfiguration('max_joint_vel'),
                                                 value_type=float),
                 'speed': ParameterValue(LaunchConfiguration('speed'), value_type=int)}]),
    ])
