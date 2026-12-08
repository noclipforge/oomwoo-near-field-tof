# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Minimal CDR readers for high-rate messages (sensor_msgs/Imu, nav_msgs/Odometry).

A raw rclpy subscription hands over the serialized bytes; reading the few doubles we need with
struct is much cheaper than building the full Python message (IMU ~100 Hz, odometry ~50 Hz on
the OOMWOO sim).  Layout: 4-byte encapsulation header (byte 1 = 1 for little endian), then
little-endian CDR where each primitive is aligned to its size relative to the first byte after
the header.  Verified against rclpy.serialization in test_rawcdr.py (needs rclpy; skipped else).
"""
import math
import struct


def _align(off, n):
    return (off + n - 1) // n * n


def _header(raw):
    if raw[1] != 1:
        raise ValueError('big-endian CDR not supported')
    sec, nsec, flen = struct.unpack_from('<iII', raw, 4)
    return sec + nsec * 1e-9, 12 + flen            # offsets are relative to raw[4:]; 12 = 8 + 4


def _quat_to_pr(x, y, z, w):
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return pitch, roll


def parse_imu(raw):
    """-> (stamp_s, pitch_rad, roll_rad) of a serialized sensor_msgs/Imu."""
    t, off = _header(raw)                        # off: relative to payload start, after frame_id chars
    off = _align(off, 8)
    x, y, z, w = struct.unpack_from('<4d', raw, 4 + off)
    return (t,) + _quat_to_pr(x, y, z, w)


def parse_odom(raw):
    """-> (stamp_s, x, y, yaw) of a serialized nav_msgs/Odometry (pose of child_frame in frame)."""
    t, off = _header(raw)
    off = _align(off, 4)
    clen, = struct.unpack_from('<I', raw, 4 + off)
    off = _align(off + 4 + clen, 8)
    px, py, pz, qx, qy, qz, qw = struct.unpack_from('<7d', raw, 4 + off)
    return t, px, py, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
