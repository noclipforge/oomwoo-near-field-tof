# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from oomwoo_near_field.profiles import STACKS, profile_files


def _node(context):
    share = get_package_share_directory('oomwoo_near_field')
    files = [LaunchConfiguration('params_file').perform(context) or os.path.join(share, 'config', 'near_field.yaml')]
    profile = LaunchConfiguration('profile').perform(context)
    try:
        names = profile_files(profile)[1:]          # stacks are defined once, in oomwoo_near_field.profiles
    except KeyError as e:
        raise RuntimeError(e.args[0]) from None
    files += [os.path.join(share, 'config', n) for n in names]
    return [Node(package='oomwoo_near_field', executable='near_field_node',
                 name='near_field_node', output='screen',
                 parameters=files + [{'use_sim_time': LaunchConfiguration('use_sim_time'),
                                      'input_topic': LaunchConfiguration('input_topic').perform(context)}])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('input_topic', default_value='/tof_front/points'),
        DeclareLaunchArgument('profile', default_value='lowcpu', description=' | '.join(STACKS)),
        OpaqueFunction(function=_node),
    ])
