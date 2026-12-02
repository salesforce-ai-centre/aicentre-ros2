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
    rviz = os.path.join(get_package_share_directory('mycobot_xylophone'), 'config/xylophone.rviz')
    args = [DeclareLaunchArgument('song', default_value='twinkle',
                                  description='twinkle | ode_to_joy | mary_lamb | sweep_up | sweep_down | sweep_both | path/to.mid'),
            DeclareLaunchArgument('bpm', default_value='0.0',
                                  description="0 = the song's own tempo (90 for built-ins)"),
            DeclareLaunchArgument('transpose', default_value='0',
                                  description='semitones; non-zero turns auto_key off'),
            DeclareLaunchArgument('auto_key', default_value='true'),
            DeclareLaunchArgument('calibrated', default_value='false',
                                  description='use key positions from hardware.yaml'),
            DeclareLaunchArgument('max_joint_vel', default_value='4.0',
                                  description='rad/s limit when planning (lower for the arm)'),
            DeclareLaunchArgument('track', default_value='-1',
                                  description='MIDI track index, -1 = guess the melody'),
            DeclareLaunchArgument('bow', default_value='true',
                                  description='stand up straight and bow after the song'),
            DeclareLaunchArgument('audio', default_value='true')]
    return LaunchDescription(args + [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(
                 Command(['xacro ', model]), value_type=str)}]),
        Node(package='mycobot_xylophone', executable='xylophone_robot', output='screen',
             parameters=[{'song': LaunchConfiguration('song'),
                          'bpm': ParameterValue(LaunchConfiguration('bpm'), value_type=float),
                          'transpose': ParameterValue(LaunchConfiguration('transpose'),
                                                      value_type=int),
                          'auto_key': ParameterValue(LaunchConfiguration('auto_key'),
                                                     value_type=bool),
                          'calibrated': ParameterValue(LaunchConfiguration('calibrated'),
                                                       value_type=bool),
                          'max_joint_vel': ParameterValue(LaunchConfiguration('max_joint_vel'),
                                                          value_type=float),
                          'bow': ParameterValue(LaunchConfiguration('bow'), value_type=bool),
                          'track': ParameterValue(LaunchConfiguration('track'),
                                                  value_type=int)}]),
        Node(package='mycobot_xylophone', executable='xylophone_audio', output='screen',
             parameters=[{'enabled': ParameterValue(LaunchConfiguration('audio'),
                                                    value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz]),
    ])
