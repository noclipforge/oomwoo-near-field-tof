"""pointcloud2_xyz must honour point_step AND row_step (organized clouds with row padding)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'oomwoo_near_field'))
from oomwoo_near_field.adapters import pointcloud2_xyz  # noqa: E402

F = lambda n, o: SimpleNamespace(name=n, offset=o, datatype=7, count=1)      # 7 = FLOAT32


def cloud(w, h, point_step=16, pad=0):
    row = w * point_step + pad
    buf = bytearray(h * row)
    want = []
    for r in range(h):
        for c in range(w):
            xyz = (r + 0.25, c + 0.5, r * 10 + c)
            want.append(xyz)
            buf[r * row + c * point_step:r * row + c * point_step + 12] = np.array(xyz, '<f4').tobytes()
        buf[r * row + w * point_step:(r + 1) * row] = b'\xff' * pad               # garbage in the padding
    msg = SimpleNamespace(fields=[F('x', 0), F('y', 4), F('z', 8)], is_bigendian=False, point_step=point_step,
                          row_step=row, width=w, height=h, data=bytes(buf))
    return msg, np.array(want)


def test_unpadded_cloud():
    m, want = cloud(4, 3)
    assert np.allclose(pointcloud2_xyz(m), want)


def test_row_padding_is_skipped():
    m, want = cloud(4, 3, pad=8)
    assert np.allclose(pointcloud2_xyz(m), want)            # the old code read padding bytes as points from row 2 on


def test_bad_row_step_or_short_data_rejected():
    m, _ = cloud(4, 3, pad=8)
    m.row_step = 4
    with pytest.raises(ValueError):
        pointcloud2_xyz(m)
    m2, _ = cloud(4, 3, pad=8)
    m2.data = m2.data[:-40]
    with pytest.raises(ValueError):
        pointcloud2_xyz(m2)
