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
    rviz = os.path.join(get_package_share_directory('mycobot_chess'), 'config/chess.rviz')
    args = [DeclareLaunchArgument('play_as', default_value='none',
                                  description='none | white | black (side the human plays)'),
            DeclareLaunchArgument('depth', default_value='2'),
            DeclareLaunchArgument('speed', default_value='0.25')]
    return LaunchDescription(args + [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(
                 Command(['xacro ', model]), value_type=str)}]),
        Node(package='mycobot_chess', executable='chess_robot', output='screen',
             parameters=[{'play_as': LaunchConfiguration('play_as'),
                          'depth': ParameterValue(LaunchConfiguration('depth'), value_type=int),
                          'speed': ParameterValue(LaunchConfiguration('speed'), value_type=float)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz]),
    ])
