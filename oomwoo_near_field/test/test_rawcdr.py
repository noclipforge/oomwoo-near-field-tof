# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
import math

import pytest

rclpy_ser = pytest.importorskip('rclpy.serialization')
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

from oomwoo_near_field.rawcdr import parse_imu, parse_odom  # noqa: E402


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


@pytest.mark.parametrize('frame', ['imu_link', 'i', 'a_much_longer_frame_name_for_alignment'])
def test_imu_matches_full_deserialisation(frame):
    m = Imu()
    m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = 1234, 567890123, frame
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = quat(0.02, -0.05, 0.7)
    t, pitch, roll = parse_imu(rclpy_ser.serialize_message(m))
    q = m.orientation
    assert abs(t - (1234 + 567890123e-9)) < 1e-9
    assert abs(pitch - math.asin(2 * (q.w * q.y - q.z * q.x))) < 1e-12
    assert abs(roll - math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))) < 1e-12


@pytest.mark.parametrize('frames', [('odom', 'base_footprint'), ('o', 'b'), ('odom_frame_x', 'base')])
def test_odom_matches_full_deserialisation(frames):
    m = Odometry()
    m.header.stamp.sec, m.header.stamp.nanosec = 77, 4321
    m.header.frame_id, m.child_frame_id = frames
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = 1.25, -3.5, 0.01
    q = quat(0, 0, -2.1)
    (m.pose.pose.orientation.x, m.pose.pose.orientation.y,
     m.pose.pose.orientation.z, m.pose.pose.orientation.w) = q
    t, x, y, yaw = parse_odom(rclpy_ser.serialize_message(m))
    assert (t, x, y) == (77 + 4321e-9, 1.25, -3.5)
    assert abs(yaw - (-2.1)) < 1e-9


def test_fast_cloud_payload_equals_create_cloud():
    import numpy as np
    from sensor_msgs.msg import PointField
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    rng = np.random.default_rng(0)
    arr = rng.normal(size=(17, 4))
    pf = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate('xyzh')]
    ref = point_cloud2.create_cloud(Header(), pf, arr.astype(np.float32).tolist())
    fast = np.ascontiguousarray(arr, dtype='<f4').tobytes()
    assert bytes(ref.data) == fast and ref.point_step == 16 and ref.width == 17
