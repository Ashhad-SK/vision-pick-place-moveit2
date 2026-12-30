"""Launch robot_state_publisher, OpenCV perception node, and pick-and-place planner node."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg = get_package_share_directory('vision_pick_place')
    xacro_file = os.path.join(pkg, 'urdf', 'arm_workcell.urdf.xacro')
    workcell_file = os.path.join(pkg, 'config', 'workcell.yaml')
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='vision_pick_place',
            executable='vision_detector_node',
            name='vision_detector_node',
            output='screen',
            parameters=[{'workcell_file': workcell_file}],
        ),
        Node(
            package='vision_pick_place',
            executable='pick_place_node',
            name='pick_place_node',
            output='screen',
            parameters=[{
                'workcell_file': workcell_file,
                'dry_run': ParameterValue(LaunchConfiguration('dry_run'), value_type=bool),
            }],
        ),
    ])
