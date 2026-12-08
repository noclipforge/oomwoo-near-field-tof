# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Sensor adapters: turn a ROS message into an (N,3) float array of points in
the SENSOR frame (non-finite entries = no return).  The core never sees ROS.

To feed a different depth source (real ToF driver, depth camera, ...) add a
function with the same signature and select it in node.py (ADAPTERS)."""
import numpy as np

_NP = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def pointcloud2_xyz(msg) -> np.ndarray:
    """Generic sensor_msgs/PointCloud2 -> (N,3) float64 from fields x,y,z."""
    off = {f.name: f for f in msg.fields}
    for k in ('x', 'y', 'z'):
        if k not in off:
            raise ValueError(f'PointCloud2 has no field {k}')
    end = '>' if msg.is_bigendian else '<'
    dt = np.dtype({'names': ['x', 'y', 'z'],
                   'formats': [end + _NP[off[k].datatype] for k in 'xyz'],
                   'offsets': [off[k].offset for k in 'xyz'],
                   'itemsize': msg.point_step})
    w, hgt = int(msg.width), int(msg.height)
    raw = bytes(msg.data)
    row_step = int(msg.row_step) if getattr(msg, 'row_step', 0) else w * msg.point_step
    if row_step < w * msg.point_step:
        raise ValueError(f'PointCloud2 row_step {row_step} < width*point_step {w * msg.point_step}')
    if len(raw) < (hgt - 1) * row_step + w * msg.point_step:
        raise ValueError('PointCloud2 data shorter than height*row_step')
    rows = [np.frombuffer(raw, dtype=dt, count=w, offset=r * row_step) for r in range(hgt)]   # honours row padding
    a = np.concatenate(rows) if rows else np.zeros(0, dtype=dt)
    return np.column_stack([a['x'], a['y'], a['z']]).astype(np.float64)

ADAPTERS = {'pointcloud2_xyz': pointcloud2_xyz}
