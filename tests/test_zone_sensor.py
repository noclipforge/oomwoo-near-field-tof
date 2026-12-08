"""Zone sensor: analytic flat floor / step under each aggregation mode; default OFF; configuration."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import zone_sensor as zs  # noqa: E402

H = 0.046        # sensor height above the floor


def dense_rays(n):
    p = zs.dense_params(n)
    az = np.linspace(-p['h_half'], p['h_half'], p['h_samples'])
    el = np.linspace(-p['v_half'], p['v_half'], p['v_samples'])
    A, E = np.meshgrid(az, el)
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3), E.reshape(-1)


def floor_ranges(n, step_x=None, step_h=0.0):
    """analytic: floor z=-H; optionally raised to z=-H+step_h for x >= step_x.  Non-finite = no return (> 4 m or looking up)."""
    d, _ = dense_rays(n)
    r = np.full(len(d), np.inf)
    dn = d[:, 2] < -1e-9
    r[dn] = -H / d[dn, 2]
    if step_x is not None:
        top = -H + step_h
        with np.errstate(all='ignore'):
            t_top = (top) / d[:, 2]                      # range at which the ray reaches the raised floor plane
        on_top = dn & (d[:, 0] * np.where(dn, t_top, 0) >= step_x) & (t_top > 0)
        r = np.where(on_top, np.minimum(r, t_top), r)
        # the vertical riser: a ray that is under the top plane at x = step_x hits the riser face
        with np.errstate(all='ignore'):
            t_ris = step_x / d[:, 0]
        z_ris = d[:, 2] * t_ris
        riser = (d[:, 0] > 1e-9) & (z_ris >= -H) & (z_ris <= top) & (t_ris < r)
        r = np.where(riser, t_ris, r)
    r[r > 4.0] = np.nan
    return r


def zone_sub(n, r):
    return r.reshape(8, n, 16, n).transpose(0, 2, 1, 3).reshape(128, n * n)


@pytest.mark.parametrize('n', [3, 5, 9])
def test_flat_floor_modes_match_analytic(n):
    r = floor_ranges(n)
    sub = zone_sub(n, r)
    _, E = dense_rays(n)
    el = zone_sub(n, E)
    # row 1 (-21.4), middle column: every sub-ray hits the floor; ranges span 0.12-0.2 m (< 600 mm)
    zi = 1 * 16 + 8
    rng = H / np.sin(-el[zi])
    assert np.allclose(zs.aggregate(sub, 'closest')[zi], rng.min())
    assert np.allclose(zs.aggregate(sub, 'mean')[zi], rng.mean())
    w = 1 / rng ** 2
    assert np.allclose(zs.aggregate(sub, 'weighted')[zi], (w * rng).sum() / w.sum())
    assert np.allclose(zs.aggregate(sub, 'merge600')[zi], (w * rng).sum() / w.sum())        # one cluster: merge600 == energy weighted
    assert rng.min() < zs.aggregate(sub, 'weighted')[zi] < rng.mean() < rng.max()
    # grazing row 3 (-4.3 deg): spread of floor ranges far above 600 mm: merge600 only takes the nearest cluster
    zi = 3 * 16 + 8
    m = zs.aggregate(sub, 'merge600')[zi]
    c = zs.aggregate(sub, 'closest')[zi]
    assert c <= m <= c + 0.6 + 1e-9
    assert zs.aggregate(sub, 'mean')[zi] > m                                  # the mean is dragged out to the far floor


def test_step_far_in_zone_moves_the_mean_not_the_closest():
    n = 5
    r = floor_ranges(n, step_x=0.5, step_h=0.02)            # 2 cm riser/top starting 0.5 m ahead
    flat = floor_ranges(n)
    sub, subf = zone_sub(n, r), zone_sub(n, flat)
    zi = 3 * 16 + 8                                         # the -4.3 deg row looks at the floor 0.3 - 2 m ahead
    dc = zs.aggregate(subf, 'closest')[zi] - zs.aggregate(sub, 'closest')[zi]
    dm = zs.aggregate(subf, 'mean')[zi] - zs.aggregate(sub, 'mean')[zi]
    assert dm >= 0
    assert dc == pytest.approx(0.0, abs=1e-9) and dm > 0.05   # the step is beyond the nearest sub-ray: closest unchanged, the zone mean is pulled in


def test_riser_in_front_closest_vs_merge():
    """a vertical riser 0.3 m ahead taller than the sensor: the zone reports the riser under closest, merge600 (riser is the nearest cluster; floor sub-rays beyond 600 mm are a second target)."""
    n = 5
    r = floor_ranges(n, step_x=0.3, step_h=0.2)
    sub = zone_sub(n, r)
    zi = 3 * 16 + 8
    assert zs.aggregate(sub, 'closest')[zi] == pytest.approx(0.3 / math.cos(math.radians(0)), rel=0.02)
    assert zs.aggregate(sub, 'merge600')[zi] < 0.45
    assert zs.aggregate(sub, 'merge600', merge_report='strongest')[zi] < 0.45


def test_no_return_and_const():
    sub = np.full((128, 25), 1.0)
    for mode in zs.MODES:
        assert np.allclose(zs.aggregate(sub, mode), 1.0)
        assert np.isnan(zs.aggregate(np.full((128, 25), np.inf), mode)).all()
    sub2 = sub.copy()
    sub2[0, :20] = np.nan
    assert np.allclose(zs.aggregate(sub2, 'mean')[0], 1.0)


def test_zonesensor_output_format_and_directions():
    n = 5
    d, _ = dense_rays(n)
    r = floor_ranges(n)
    cloud = np.where(np.isfinite(r)[:, None], d * np.where(np.isfinite(r), r, 0)[:, None], np.nan)
    out = zs.ZoneSensor('closest', n=n)(cloud)
    assert out.shape == (128, 3)
    fin = np.isfinite(out).all(axis=1)
    assert fin[:64].all() and not fin[64:].any()                # rows 0-3 look down; rows 4-7 never hit the floor
    ang = np.degrees(np.arctan2(out[:, 1], out[:, 0]))
    assert np.allclose(ang[:16][fin[:16]], np.linspace(-60, 60, 16))
    with pytest.raises(ValueError):
        zs.ZoneSensor('closest', n=4)(cloud)


def test_noise_offset_drift_default_off_and_on():
    n = 3
    d, _ = dense_rays(n)
    r = floor_ranges(n)
    cloud = d * np.where(np.isfinite(r), r, 0)[:, None]
    base = zs.ZoneSensor('mean', n=n)(cloud)
    assert np.array_equal(base, zs.ZoneSensor('mean', n=n, seed=5)(cloud), equal_nan=True)     # all options OFF: deterministic, no RNG effect
    z = zs.ZoneSensor('mean', n=n, offset=0.004, seed=1)
    a, b = z(cloud), z(cloud)
    assert np.allclose(a, b, equal_nan=True)                                                   # fixed pattern
    assert 0.002 < np.nanstd(np.linalg.norm(a, axis=1) - np.linalg.norm(base, axis=1)) < 0.007
    zs2 = zs.ZoneSensor('mean', n=n, drift=0.003, drift_period=10, seed=1)
    x0 = zs2(cloud, 0.0)
    x1 = zs2(cloud, 2.5)
    assert not np.allclose(x0, x1, equal_nan=True)
    zn = zs.ZoneSensor('mean', n=n, sigma=0.002, seed=1)
    assert not np.allclose(zn(cloud), zn(cloud), equal_nan=True)


def test_env_default_off_and_parse():
    assert zs.from_env({}) is None and zs.from_env({'ZONE_SENSOR': 'off'}) is None
    z = zs.from_env({'ZONE_SENSOR': 'mode=merge600,n=7,sigma=0.001,seed=3'})
    assert (z.mode, z.n, z.sigma) == ('merge600', 7, 0.001)
    with pytest.raises(ValueError):
        zs.from_env({'ZONE_SENSOR': 'mode=min'})
    with pytest.raises(ValueError):
        zs.from_env({'ZONE_SENSOR': 'mode=mean,bogus=1'})


def test_dense_params_zone_centres_on_the_old_rays():
    for n in (3, 5, 9):
        p = zs.dense_params(n)
        az = np.degrees(np.linspace(-p['h_half'], p['h_half'], p['h_samples'])).reshape(16, n)
        el = np.degrees(np.linspace(-p['v_half'], p['v_half'], p['v_samples'])).reshape(8, n)
        assert np.allclose(az.mean(1), np.linspace(-60, 60, 16))
        assert np.allclose(el.mean(1), np.linspace(-30, 30, 8))
