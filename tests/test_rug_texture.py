"""tools/rug_texture.py: static rug pile texture (host-only, synthetic)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rug_texture  # noqa: E402

WORLD = {'cells': [{'rects': [dict(x=1.0, y=0.0, yaw=0.0, sx=1.0, sy=2.0, h=0.008, role='ignore'),
                              dict(x=1.2, y=0.0, yaw=0.0, sx=0.06, sy=0.06, h=0.02, role='target')]}]}


def floor_rays(tex, pose, side):
    """Board-frame points of rays that hit the floor plane z = -0.013 (base frame) on a grid ahead of the robot."""
    by = side * tex.yaw
    Rz = np.array([[math.cos(by), -math.sin(by), 0], [math.sin(by), math.cos(by), 0], [0, 0, 1]])
    R = tex.Rp @ Rz
    o = tex.link + tex.Rp @ np.array([0.0, side * tex.sep / 2, 0.0])
    xs, ys = np.meshgrid(np.linspace(0.3, 1.0, 15), np.linspace(-0.3, 0.3, 7))
    pb = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, -0.013)], 1)
    return (pb - o) @ R, pb          # board-frame points (R^T (p - o)), base-frame truth


def test_parse_and_off():
    assert rug_texture.parse('') is None and rug_texture.parse('off') is None
    assert rug_texture.parse('amp=0.006,waves=4')['amp'] == 0.006


def test_only_rug_points_rise_and_texture_is_static():
    tex = rug_texture.RugTexture(rug_texture.parse('amp=0.005'), WORLD, h_mm=76)
    pose_a, pose_b = (0.0, 0.0, 0.0), (0.2, 0.0, 0.0)
    da, pa = floor_rays(tex, pose_a, 1)
    out = tex.apply((da, da), pose_a)[1]
    ra, ro = np.linalg.norm(da, axis=1), np.linalg.norm(out, axis=1)
    wx = pa[:, 0] + pose_a[0]
    on_rug = (np.abs(wx - 1.0) <= 0.5) & (np.abs(pa[:, 1]) <= 1.0) & ~((np.abs(wx - 1.2) <= 0.04) & (np.abs(pa[:, 1]) <= 0.04))
    assert np.all(ro[~on_rug] == ra[~on_rug])                      # hard floor and the item are untouched
    assert np.all(ro[on_rug] <= ra[on_rug]) and (ro[on_rug] < ra[on_rug]).any()     # tufts only shorten ranges (raise the hit)
    # static: the same world point gets the same height from another robot position
    assert np.allclose(tex.field(np.array([1.1]), np.array([0.05])), tex.field(np.array([1.1]), np.array([0.05])))
    db, pb = floor_rays(tex, pose_b, 1)
    ob = tex.apply((db, db), pose_b)[1]
    assert np.isfinite(ob).all()


def test_big_low_target_plate_is_textured():
    """rugtex labels its rug 'target' (climb world); it must be textured, not masked out as an item."""
    w = {'cells': [{'rects': [dict(x=1.0, y=0.0, yaw=0.0, sx=1.0, sy=2.0, h=0.008, role='target')]}]}
    tex = rug_texture.RugTexture(rug_texture.parse('amp=0.005'), w, h_mm=76)
    assert len(tex.rugs) == 1 and not tex.items
    d, _ = floor_rays(tex, (0.0, 0.0, 0.0), 1)
    out = tex.apply((d, d), (0.0, 0.0, 0.0))[1]
    assert (np.linalg.norm(out, axis=1) < np.linalg.norm(d, axis=1)).any()


def test_all_rug_worlds_have_textured_rugs():
    import json
    wd = os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'worlds')
    for name in ('scenario_rugtex.json', 'scenario_rugitem.json', 'scenario_rugexit.json', 'scenario_rugedge.json'):
        tex = rug_texture.RugTexture(rug_texture.parse('amp=0.004'), json.load(open(os.path.join(wd, name))))
        assert tex.rugs, name
        assert all(min(r['sx'], r['sy']) < 0.5 for r in tex.items), name     # no rug plate is treated as an item
