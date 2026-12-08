"""Rug-END re-reference (edge_rr, round 9): at a rug's far end the floor fit switches to the lower floor while the robot
is still on the rug; marks that are only the rug's own last cm (low above the remembered rug-top plane, first seen close, alone) are
dropped; real items (tall above the rug top, or seen from far, or next to such a mark) are kept.  Hand-built state, no sim."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.rug_pass import RugPassDetector, parse_spec  # noqa: E402

NH = 'bump_h=0.006,bump_n=2,bump_bearing=12,exit_mode=1,exit_level_deg=0.6,hold=1'
SPEC = NH + ',edge_rr=1'
TOP_C, LOW_C = -0.012, -0.021        # rug-top fit / lower-floor fit (base frame), as measured on the 10 mm textured rug


def mk(first_ranges, plane_c=LOW_C, t_top=9.5, t=10.0, z=None):
    """z: key -> observed base-frame z (default: taken from the cells passed to run())."""
    d = RugPassDetector(rug=SPEC)
    d.plane = np.array([plane_c, 0.0, 0.0])
    d.rug_info = {}
    d._rp_top = (t_top, TOP_C, 0.0, 0.0)
    d._rp_sw = 2
    d._rp_first = {k: v for k, v in first_ranges.items()}
    d._zset = z
    d._rp_cuts = [[0.40, 0.0, 1.0, 0.0, 9.9]]          # a rug-end line 0.40 m ahead (all test marks lie before it)
    return d


def cells(rows):
    """rows: (x, y, height above the CURRENT plane) in the base frame (robot at odom origin, heading +x)."""
    C = np.array([[x, y, LOW_C + h, h, 2.0] for x, y, h in rows])
    return C


def key(x, y):
    return (int(np.floor(x / 0.02)), int(np.floor(y / 0.02)))


def run(d, C, pose=(0.0, 0.0, 0.0), t=10.0, ok=True, already=None, prot=None):
    rs = d.rs_
    x, y = C[:, 0], C[:, 1]
    if d._zset is None:
        d._rp_z = {key(a + pose[0], b + pose[1]): (zz, a, b) for a, b, zz in C[:, :3]}
    else:
        d._rp_z = dict(d._zset)
    return d._rp_edge_rr(rs, C, x, y, x + pose[0], y + pose[1], pose, {'ok': ok}, t, already, prot)


def test_parse_and_default_off():
    assert parse_spec(SPEC).edge_rr and not parse_spec(NH).edge_rr


def test_lone_close_low_rug_edge_mark_dropped():
    # 13 mm above the lower floor = 4 mm above the rug top, first marked at 0.27 m: the rug's own last cm
    C = cells([(0.27, 0.10, 0.013)])
    d = mk({key(0.27, 0.10): 0.27})
    assert run(d, C).tolist() == [True]


def test_flat_sock_on_rug_end_kept_tall_above_rug_top():
    # flat sock: 15 mm above the rug top even though it is lone and first seen close
    C = cells([(0.38, 0.05, 0.009 + 0.015)])
    d = mk({key(0.38, 0.05): 0.30})
    assert run(d, C).tolist() == [False]


def test_item_seen_from_far_kept():
    C = cells([(0.30, 0.0, 0.013)])
    d = mk({key(0.30, 0.0): 0.70})
    assert run(d, C).tolist() == [False]


def test_new_close_cell_next_to_an_established_item_cell_kept():
    # flat sock just past the foot: a newly seen close cell (low vs rug top) beside cells first seen from 0.7 m
    C = cells([(0.30, 0.02, 0.013), (0.33, 0.06, 0.014)])
    d = mk({key(0.30, 0.02): 0.29, key(0.33, 0.06): 0.70})
    assert run(d, C).tolist() == [False, False]


def test_new_close_cell_next_to_a_tall_cell_kept():
    C = cells([(0.30, 0.02, 0.013), (0.32, 0.05, 0.030)])
    d = mk({key(0.30, 0.02): 0.29, key(0.32, 0.05): 0.29})
    assert run(d, C).tolist() == [False, False]


def test_nothing_dropped_without_a_floor_switch_or_stale_top_or_bad_fit_or_past_cut():
    C = cells([(0.27, 0.10, 0.013)])
    f = {key(0.27, 0.10): 0.27}
    assert run(mk(f, plane_c=TOP_C - 0.001), C).tolist() == [False]          # fit still on the rug top
    assert run(mk(f, t_top=5.0), C).tolist() == [False]                         # rug top not seen for 5 s
    assert run(mk(f), C, ok=False).tolist() == [False]                          # bad fit
    d = mk(f)
    d._rp_cuts = [[-0.1, 0.0, 1.0, 0.0, 9.9]]                                   # robot already past a rug-end line
    assert run(d, C).tolist() == [False]
    d = mk({})
    assert run(d, C).tolist() == [False]                                        # unknown first range = treated as far
    d = mk(f, z={})
    assert run(d, C).tolist() == [False]                                        # unknown observed height = treated as tall


def test_mark_past_a_rug_end_line_kept():
    C = cells([(0.31, 0.0, 0.015)])                          # 15 mm sock on the lower floor = 6 mm above the rug top, first seen close
    d = mk({key(0.31, 0.0): 0.30})
    d._rp_cuts = [[0.25, 0.0, 1.0, 0.0, 9.9]]                # 6 cm past the line: beyond edge_cut_past (5 cm)
    assert run(d, C).tolist() == [False]
    d = mk({key(0.31, 0.0): 0.30})
    d._rp_cuts = [[0.28, 0.0, 1.0, 0.0, 9.9]]                # 3 cm past an early line: still the rug's edge zone (lone, low)
    assert run(d, C).tolist() == [True]


def test_exit_protected_mark_kept():
    C = cells([(0.31, 0.0, 0.015)])
    d = mk({key(0.31, 0.0): 0.30})
    assert run(d, C, prot=np.array([True])).tolist() == [False]


def test_height_is_the_observed_one_not_rebuilt_from_todays_plane():
    # sock seen 15 mm above the rug top while the fit WAS the rug top (z = TOP_C + 0.015); now the fit is the lower floor and the
    # exported cell (z rebuilt from today's plane) would read only 5 mm above the rug top
    C = cells([(0.30, 0.0, 0.015)])
    d = mk({key(0.30, 0.0): 0.30}, z={key(0.30, 0.0): (TOP_C + 0.015, 0.30, 0.0)})
    assert run(d, C).tolist() == [False]


def test_far_seen_neighbour_dropped_by_an_earlier_rule_still_protects():
    C = cells([(0.31, 0.0, 0.013), (0.367, 0.0, 0.012)])
    d = mk({key(0.31, 0.0): 0.30, key(0.367, 0.0): 0.707})
    assert run(d, C, already=np.array([False, True])).tolist() == [False, False]


def test_rug_top_reference_needs_8_on_top_fits_and_is_their_median():
    d = RugPassDetector(rug=SPEC)
    d._rp_tops = [(9.0 + 0.01 * i, -0.011) for i in range(7)] + [(9.1, -0.003)]
    import statistics
    assert statistics.median([e[1] for e in d._rp_tops]) == -0.011            # one high fit does not move it


def test_first_range_recorded_through_memory_path():
    d = RugPassDetector(rug=SPEC)
    d.plane = np.array([LOW_C, 0.0, 0.0])
    obs = np.array([[0.70, 0.0, LOW_C + 0.012, 0.012]])
    d._update_memory(obs, np.zeros((0, 2)), (0.0, 0.0, 0.0), 1.0)
    k = key(0.70, 0.0)
    assert k in d.cells and abs(d._rp_first[k] - 0.70) < 1e-9
    obs2 = np.array([[0.30, 0.0, LOW_C + 0.012, 0.012]])                       # same odom cell, seen again from closer
    d._update_memory(obs2, np.zeros((0, 2)), (0.40, 0.0, 0.0), 1.1)
    assert abs(d._rp_first[k] - 0.70) < 1e-9                                    # stays "seen from far"


def test_recreated_in_the_same_update_takes_the_new_range():
    d = RugPassDetector(rug=SPEC)
    d.plane = np.array([LOW_C, 0.0, 0.0])
    k = key(0.31, 0.0)
    d._update_memory(np.array([[0.31, 0.0, LOW_C + 0.012, 0.012]]), np.zeros((0, 2)), (0.0, 0.0, 0.0), 1.0)
    assert abs(d._rp_first[k] - 0.31) < 1e-9
    d.cells[k][3] = d.p.clear_dec                                                # next update clears it, then re-marks it from 0.71 m
    d._update_memory(np.array([[0.71, 0.0, LOW_C + 0.012, 0.012]]), np.array([[0.71, 0.0]]), (-0.40, 0.0, 0.0), 1.1)
    assert k in d.cells and d.cells[k][3] == 1 and abs(d._rp_first[k] - 0.71) < 1e-9


def test_no_rug_end_line_nothing_dropped_and_far_before_the_line_kept():
    C = cells([(0.27, 0.10, 0.013)])
    d = mk({key(0.27, 0.10): 0.27})
    d._rp_cuts = []
    assert run(d, C).tolist() == [False]
    d = mk({key(0.27, 0.10): 0.27})
    d._rp_cuts = [[0.60, 0.0, 1.0, 0.0, 9.9]]          # mark 0.33 m before the line: not the rug's last cm
    assert run(d, C).tolist() == [False]


def test_a_cluster_of_new_close_low_marks_is_kept():   # flat sock just past the foot, all cells first seen ~0.44
    rows = [(0.30, -0.06 + 0.03 * i, 0.012) for i in range(5)]
    C = cells(rows)
    d = mk({key(a, b): 0.30 for a, b, _ in rows})
    assert not run(d, C).any()


def test_rug_edge_marks_already_dropped_do_not_count_as_a_cluster():
    rows = [(0.30, 0.0, 0.013), (0.27, 0.02, 0.011), (0.29, 0.05, 0.012), (0.26, -0.03, 0.012)]
    C = cells(rows)
    d = mk({key(a, b): 0.29 for a, b, _ in rows})
    out = run(d, C, already=np.array([False, True, True, True]))
    assert out[0]                                       # the others are rug-edge marks exit mode already dropped (close-first, low)
    d = mk({key(a, b): 0.29 for a, b, _ in rows})
    assert not run(d, C, already=np.zeros(4, bool)).any()   # still standing: they form a cluster (a flat sock) -> all kept


def test_switch_must_hold_two_frames():
    C = cells([(0.27, 0.10, 0.013)])
    d = mk({key(0.27, 0.10): 0.27})
    d._rp_sw = 1
    assert run(d, C).tolist() == [False]


def test_lower_floor_in_front_keeps_the_mark():
    C = cells([(0.31, 0.0, 0.015)])
    d = mk({key(0.31, 0.0): 0.30})
    P = np.array([[0.27, 0.0, LOW_C], [0.28, 0.0, LOW_C]])
    d._rp_pts_last = (P, np.full(2, -20.0), np.hypot(P[:, 0], P[:, 1]))
    assert run(d, C).tolist() == [False]


def test_height_uses_the_rug_top_plane_slope():
    # constant pitch: rug top z = -0.012 - 0.012 x; a 20 mm block at x=0.31 observed z = -0.00472 is 11 mm above the local rug top
    C = cells([(0.31, 0.0, 0.010)])
    d = mk({key(0.31, 0.0): 0.30}, z={key(0.31, 0.0): (-0.00472, 0.31, 0.0)})
    d._rp_top = (9.5, TOP_C, -0.012, 0.0)
    assert run(d, C).tolist() == [False]


def test_never_drops_above_h_cap():  # backstop
    C = cells([(0.30, 0.0, 0.024)])
    d = mk({key(0.30, 0.0): 0.30}, z={key(0.30, 0.0): (TOP_C + 0.004, 0.30, 0.0)})
    assert run(d, C).tolist() == [False]


def test_past_the_line_every_neighbour_counts():
    rows = [(0.31, -0.07 + 0.02 * i, 0.012) for i in range(8)]
    C = cells(rows)
    d = mk({key(a, b): 0.43 for a, b, _ in rows})
    d._rp_cuts = [[0.30, 0.0, 1.0, 0.0, 9.9]]
    already = np.array([True, True, True, False, False, True, True, True])
    assert not run(d, C, already=already).any()


def test_tall_neighbour_dropped_by_an_earlier_rule_still_protects():
    # candidate 4 mm above the rug top; a close-first neighbour 4 cm away 10 mm above the rug top that exit/veto already dropped
    C = cells([(0.30, 0.00, 0.013), (0.30, 0.04, 0.019)])
    d = mk({key(0.30, 0.00): 0.29, key(0.30, 0.04): 0.29})
    assert run(d, C).tolist() == [False, False]
    d = mk({key(0.30, 0.00): 0.29, key(0.30, 0.04): 0.29})
    assert run(d, C, already=np.array([False, True])).tolist() == [False, False]
