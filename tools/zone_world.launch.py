# Copyright 2026 OOMWOO contributors; Apache-2.0.
"""world.launch.py with a DENSE front ToF (zone sensor mode).  Same arguments as oomwoo_gazebo/launch/world.launch.py
(which is loaded unchanged from the installed package); the only difference is that the expanded robot description gets the tof_front gpu_lidar
sample counts / angle limits of an N x N sub-ray grid per zone (env ZONE_SENSOR n=.. or ZONE_N; default 5).  Run:
    ros2 launch /path/to/tools/zone_world.launch.py headless:=true world:=... x_pose:=.. y_pose:=..
Gazebo's own gaussian noise (5 mm) stays on each sub-ray."""
import importlib.util
import math
import os
import re
import sys

import xacro
from ament_index_python.packages import get_package_share_path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zone_sensor as zs  # noqa: E402


def _patch(urdf, n):
    p = zs.dense_params(n)
    m = re.search(r'<sensor[^>]*name="tof_front".*?</sensor>', urdf, re.S)
    if not m:
        return urdf                                          # enable_tof:=false
    s = m.group(0)
    hz = re.search(r'<horizontal>.*?</horizontal>', s, re.S).group(0)
    vt = re.search(r'<vertical>.*?</vertical>', s, re.S).group(0)

    def sub(block, samples, half):
        b = re.sub(r'<samples>[^<]*</samples>', f'<samples>{samples}</samples>', block)
        b = re.sub(r'<min_angle>[^<]*</min_angle>', f'<min_angle>{-half:.9f}</min_angle>', b)
        return re.sub(r'<max_angle>[^<]*</max_angle>', f'<max_angle>{half:.9f}</max_angle>', b)
    s2 = s.replace(hz, sub(hz, p['h_samples'], p['h_half'])).replace(vt, sub(vt, p['v_samples'], p['v_half']))
    return urdf.replace(s, s2)


def _patch_two(urdf, n, lay):
    """Two-sensor layout: tof_front_joint gets the sensor height / pitch; the stock `tof_front` (thin 16 x 8, unused by the zone path) stays so the
    stock topic / isolation checks keep working; two 8n x 8n boards `tof_r` / `tof_l` (60 x 60 deg, yaw -+, lenses -+sep/2) are added."""
    p = zs.dense_params(n, 'two')
    m = re.search(r'<joint[^>]*name="tof_front_joint".*?</joint>', urdf, re.S)
    if m:
        j = m.group(0)
        o = re.search(r'<origin[^>]*/>', j).group(0)
        x = re.search(r'xyz="([^ "]+)', o).group(1)
        z = lay['h'] / 1000.0 - 0.013                      # base_link z of the sensor: floor is 13 mm below base_link in the sim
        urdf = urdf.replace(j, j.replace(o, f'<origin xyz="{x} 0 {z:.6f}" rpy="0 {math.radians(lay["pitch"]):.9f} 0"/>'))
    m = re.search(r'<gazebo reference="tof_front_link">\s*<sensor[^>]*name="tof_front".*?</sensor>\s*</gazebo>', urdf, re.S)
    if not m:
        return urdf
    blk = m.group(0)
    new = blk
    for name, side in (('tof_r', -1), ('tof_l', 1)):
        s2 = blk
        s2 = s2.replace('name="tof_front"', f'name="{name}"').replace('<topic>tof_front</topic>', f'<topic>{name}</topic>')
        s2 = re.sub(r'<pose relative_to="tof_front_link">[^<]*</pose>',
                    f'<pose relative_to="tof_front_link">0 {side * lay["sep"] / 2:.6f} 0 0 0 {side * math.radians(lay["yaw"]):.9f}</pose>', s2)
        hz = re.search(r'<horizontal>.*?</horizontal>', s2, re.S).group(0)
        vt = re.search(r'<vertical>.*?</vertical>', s2, re.S).group(0)

        def sub(block, samples, half):
            b = re.sub(r'<samples>[^<]*</samples>', f'<samples>{samples}</samples>', block)
            b = re.sub(r'<min_angle>[^<]*</min_angle>', f'<min_angle>{-half:.9f}</min_angle>', b)
            return re.sub(r'<max_angle>[^<]*</max_angle>', f'<max_angle>{half:.9f}</max_angle>', b)
        s2 = s2.replace(hz, sub(hz, p['h_samples'], p['h_half'])).replace(vt, sub(vt, p['v_samples'], p['v_half']))
        new += chr(10) + s2
    return urdf.replace(blk, new)


class _Doc:
    def __init__(self, doc, n, lay=None):
        self.doc, self.n, self.lay = doc, n, lay

    def toxml(self):
        if self.lay:
            return _patch_two(self.doc.toxml(), self.n, self.lay)
        return _patch(self.doc.toxml(), self.n)


def generate_launch_description():
    n = zs.zone_n_from_env() or int(os.environ.get('ZONE_N', '5'))
    lay = zs.layout_from_env()                               # None = merged 16 x 8 (as before); dict = two-sensor layout
    orig = xacro.process_file
    xacro.process_file = lambda *a, **k: _Doc(orig(*a, **k), n, lay)
    path = str(get_package_share_path('oomwoo_gazebo') / 'launch' / 'world.launch.py')
    spec = importlib.util.spec_from_file_location('oomwoo_world_launch', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    if lay:                                                  # the stock bridge config knows only tof_front: bridge the two boards separately
        from launch_ros.actions import Node
        ld.add_action(Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                           arguments=[f'/{t}/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked' for t in ('tof_r', 'tof_l')]))
    return ld
