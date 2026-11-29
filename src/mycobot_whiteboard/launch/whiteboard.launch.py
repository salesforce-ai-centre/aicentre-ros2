import os

from ament_index_python import get_package_share_directory
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration


def generate_launch_description():
    model = os.path.join(get_package_share_directory('mycobot_description'),
                         'urdf/mycobot_320_pi_2022/mycobot_320_pi_2022.urdf')
    share = get_package_share_directory('mycobot_whiteboard')
    rviz = os.path.join(share, 'config/whiteboard.rviz')
    args = [DeclareLaunchArgument('board', default_value='flat',
                                  description='flat | upright | calibrated'),
            DeclareLaunchArgument('text', default_value=''),
            DeclareLaunchArgument('diagram', default_value='',
                                  description='Mermaid-style text (; = newline) or .mmd file'),
            DeclareLaunchArgument('pattern', default_value='',
                                  description='spirograph | spiral | lissajous | star | maze'),
            DeclareLaunchArgument('svg', default_value=''),
            DeclareLaunchArgument('loop', default_value='false')]
    str_args = {k: ParameterValue(LaunchConfiguration(k), value_type=str)
                for k in ('board', 'text', 'diagram', 'pattern', 'svg')}
    return LaunchDescription(args + [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(
                 Command(['xacro ', model]), value_type=str)}]),
        Node(package='mycobot_whiteboard', executable='whiteboard_robot', output='screen',
             parameters=[{**str_args, 'loop': ParameterValue(LaunchConfiguration('loop'),
                                                             value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz]),
    ])
