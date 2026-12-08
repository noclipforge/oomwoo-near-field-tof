# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ROS 2 node wrapping core.NearFieldDetector.  Never publishes cmd_vel."""
import collections
import dataclasses
import json
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from nav_msgs.msg import Odometry

from . import rawcdr
from .adapters import ADAPTERS
from .core import NearFieldDetector, Params
from .cord_stage import CordStage, parse_spec as parse_cord_spec
from .nodeutil import StreamGuard, build_diag
from .profiles import core_params_hash

NS = '/oomwoo/near_field'


def _quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _tf_to_T(ts):
    T = np.eye(4)
    T[:3, :3] = _quat_to_R(ts.transform.rotation)
    t = ts.transform.translation
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class NearFieldNode(Node):
    def __init__(self):
        super().__init__('near_field_node')
        self.declare_parameter('input_topic', '/tof_front/points')
        self.declare_parameter('adapter', 'pointcloud2_xyz')
        self.declare_parameter('imu_topic', '/imu')   # '' disables the IMU attitude input
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('publish_markers', True)
        # --- resource knobs (defaults = the early baseline behaviour)
        self.declare_parameter('publish_on_demand', False)  # build/publish clouds+markers only if subscribed
        self.declare_parameter('fast_cloud', False)         # PointCloud2 from numpy bytes, not create_cloud()
        self.declare_parameter('imu_raw', False)            # read /imu from raw CDR bytes (no Python msg)
        self.declare_parameter('pose_source', 'tf')         # 'tf' (tf2 buffer) | 'odom' (raw /odom, interpolated)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('tf_spin_thread', False)     # own thread for the tf2 listener
        self.declare_parameter('tf_wait_s', 0.05)           # max wait for the TF at the cloud stamp
        self.declare_parameter('aux_rate_hz', 0.0)          # max rate of floor cloud + markers (0 = every frame)
        self.declare_parameter('zone_model', '')            # '' / thin = thin-ray floor model; closest|mean|weighted|merge600[,n=5]: zone_model.py
        defaults = Params()
        for f in dataclasses.fields(Params):
            v = getattr(defaults, f.name)
            self.declare_parameter(f.name, list(v) if isinstance(v, tuple) else v)
        self.params = Params.from_dict({f.name: self.get_parameter(f.name).value
                                        for f in dataclasses.fields(Params)})
        _ov = os.environ.get('OOMWOO_PARAMS', '')          # exploration: JSON overrides of Params fields on top of the profile (e.g. {"max_range":1.5}); '' = none
        if _ov:
            self.params = Params.from_dict({**{f.name: getattr(self.params, f.name) for f in dataclasses.fields(Params)}, **json.loads(_ov)})
        self.base = self.get_parameter('base_frame').value
        self.odom = self.get_parameter('odom_frame').value
        self.adapter = ADAPTERS[self.get_parameter('adapter').value]
        self.markers_on = self.get_parameter('publish_markers').value
        self.on_demand = self.get_parameter('publish_on_demand').value
        self.fast_cloud = self.get_parameter('fast_cloud').value
        self.aux_period = 1.0 / self.get_parameter('aux_rate_hz').value if self.get_parameter('aux_rate_hz').value > 0 else 0.0
        self._last_aux = -1e9
        self._pf_cache = {}

        self.det = None            # created when the sensor mount TF is known
        self.tf_wait = self.get_parameter('tf_wait_s').value
        self.tfbuf = Buffer()
        self.tfl = TransformListener(self.tfbuf, self, spin_thread=self.get_parameter('tf_spin_thread').value)
        self.n_no_odom = 0
        self.guard = StreamGuard()
        self.params_hash = core_params_hash(self.params)
        self._imu_age = None
        self._imu_used = False
        self.imu_buf = collections.deque(maxlen=300)   # (t, pitch, roll)
        imu_topic = self.get_parameter('imu_topic').value
        if imu_topic:
            if self.get_parameter('imu_raw').value:
                self.create_subscription(Imu, imu_topic, self._on_imu_raw, qos_profile_sensor_data, raw=True)
            else:
                self.create_subscription(Imu, imu_topic, self._on_imu, qos_profile_sensor_data)
        self.pose_odom = self.get_parameter('pose_source').value == 'odom'
        self.tfl_active = True
        self.odom_buf = collections.deque(maxlen=200)   # (t, x, y, yaw)
        if self.pose_odom:
            self.create_subscription(Odometry, self.get_parameter('odom_topic').value,
                                     self._on_odom_raw, qos_profile_sensor_data, raw=True)

        qos = qos_profile_sensor_data
        self.pub_obs = self.create_publisher(PointCloud2, f'{NS}/obstacle_points', qos)
        self.pub_floor = self.create_publisher(PointCloud2, f'{NS}/floor_points', qos)
        self.pub_mark = self.create_publisher(MarkerArray, f'{NS}/markers', qos)
        self.pub_sum = self.create_publisher(String, f'{NS}/summary', qos)
        # opt-in soft 'suspect_cord' stage (env OOMWOO_CORD_SEARCH, default OFF).  Not a Params field: hashes unchanged.
        self.cord_spec = parse_cord_spec(os.environ.get('OOMWOO_CORD_SEARCH', ''))
        self.stage = None
        self._soft = None
        self.pub_cord = self.create_publisher(String, f'{NS}/suspect_cord', qos) if self.cord_spec else None
        self.create_service(Empty, f'{NS}/reset', self._on_reset)
        self.create_subscription(PointCloud2, self.get_parameter('input_topic').value,
                                 self._on_cloud, qos)
        self.get_logger().info(f'near_field_node up; input={self.get_parameter("input_topic").value} '
                               f'core_params_sha256={self.params_hash[:16]} imu_topic={imu_topic!r}')

    def _on_imu(self, m: Imu):
        q = m.orientation
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        self.imu_buf.append((Time.from_msg(m.header.stamp).nanoseconds * 1e-9, pitch, roll))

    def _on_imu_raw(self, raw):
        self.imu_buf.append(rawcdr.parse_imu(raw))

    def _on_odom_raw(self, raw):
        self.odom_buf.append(rawcdr.parse_odom(raw))

    def _pose_from_odom(self, t):
        b = self.odom_buf
        if not b:
            return None
        if t >= b[-1][0]:
            return (b[-1][1], b[-1][2], b[-1][3]) if t - b[-1][0] < 0.2 else None
        for i in range(len(b) - 1, 0, -1):
            if b[i - 1][0] <= t:
                t0, x0, y0, a0 = b[i - 1]
                t1, x1, y1, a1 = b[i]
                u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
                return (x0 + u * (x1 - x0), y0 + u * (y1 - y0), a0 + u * da)
        return None

    def _attitude(self, t):
        self._imu_age = None
        if not self.imu_buf:
            return None
        best = min(self.imu_buf, key=lambda r: abs(r[0] - t))
        self._imu_age = t - best[0]              # signed: > 0 = the sample is older than the cloud
        return (best[1], best[2]) if abs(best[0] - t) < 0.1 else None

    _mount_T = None
    _in_pose = None
    _in_att = None
    _in_npts = 0

    def _on_reset(self, req, resp):
        if self.det:
            self.det.reset()
        if self.stage:
            self.stage.reset()
        return resp

    def _pose(self, stamp):
        for when, tmo in ((stamp, self.tf_wait), (Time(), 0.0)):
            try:
                ts = self.tfbuf.lookup_transform(self.odom, self.base, when,
                                                 timeout=Duration(seconds=tmo))
                T = _tf_to_T(ts)
                yaw = math.atan2(T[1, 0], T[0, 0])
                return (float(T[0, 3]), float(T[1, 3]), yaw)
            except Exception:
                continue
        return None

    def _on_cloud(self, msg: PointCloud2):
        if self.det is None:
            try:
                ts = self.tfbuf.lookup_transform(self.base, msg.header.frame_id, Time())
            except Exception as e:  # noqa
                self.get_logger().warn(f'waiting for TF {self.base}<-{msg.header.frame_id}: {e}',
                                       throttle_duration_sec=5.0)
                return
            self._mount_T = [float(x) for x in np.asarray(_tf_to_T(ts)).reshape(-1)]      # exact base<-sensor (summary['inputs'])
            zm = self.get_parameter('zone_model').value or os.environ.get('OOMWOO_ZONE_MODEL', '')
            rf = os.environ.get('OOMWOO_ROBUST_FLOOR', '')          # opt-in robust floor / attitude self-calibration (robust_floor.py); default OFF
            sp = os.environ.get('OOMWOO_STEP_PASS', '')            # opt-in climbable-step pass (step_pass.py); default OFF
            rp = os.environ.get('OOMWOO_RUG_PASS', '')             # opt-in rug-first pass (rug_pass.py); default OFF
            self.opt_in = {'robust_floor': rf, 'step_pass': sp, 'rug_pass': rp}     # logged in every summary: opt-in runs must be distinguishable from stock
            kw = {}
            if rf.strip().lower() not in ('', '0', 'off', 'none'):
                from .robust_floor import RobustFloorDetector
                cls, kw = RobustFloorDetector, {'robust': rf}
            else:
                cls = NearFieldDetector
            if sp.strip().lower() not in ('', '0', 'off', 'none', 'false'):
                from .step_pass import make_step_class
                cls, kw = make_step_class(cls), {**kw, 'step': sp}
            if rp.strip().lower() not in ('', '0', 'off', 'none', 'false'):
                from .rug_pass import make_rug_class
                cls, kw = make_rug_class(cls), {**kw, 'rug': rp}
            self.det = cls(self.params, _tf_to_T(ts), zone_model=zm, **kw)
            self.guard.latch(msg.header.frame_id)
            self.get_logger().info('sensor mount (base<-sensor) xyz=%s' % np.round(_tf_to_T(ts)[:3, 3], 4))
        stamp = Time.from_msg(msg.header.stamp)
        status = self.guard.check(msg.header.frame_id, stamp.nanoseconds * 1e-9)
        if status == 'bad_frame':
            self.get_logger().warn(f'dropping cloud of frame {msg.header.frame_id!r}: the sensor mount was latched for '
                                   f'{self.guard.frame_id!r} (single sensor only)', throttle_duration_sec=5.0)
            return
        if status == 'time_back':
            self.get_logger().warn('time went backwards: resetting detector, IMU and odom buffers')
            self.det.reset()
            if self.stage:
                self.stage.reset()
            self.imu_buf.clear()
            self.odom_buf.clear()
            self._last_aux = -1e9
        pts = self.adapter(msg)
        pose = None
        if self.params.use_memory:
            if self.pose_odom:
                pose = self._pose_from_odom(stamp.nanoseconds * 1e-9)
                if pose is not None and self.tfl_active:      # odom works: drop the busy /tf subscription
                    self.tfl_active = False
                    try:
                        self.tfl.unregister()
                    except Exception:
                        pass
            if pose is None and self.tfl_active:              # no odom yet (or pose_source: tf)
                pose = self._pose(stamp)
        if pose is None and self.params.use_memory:
            self.n_no_odom += 1
            self.get_logger().warn('no odom->base TF: running without memory',
                                   throttle_duration_sec=5.0)
        t = stamp.nanoseconds * 1e-9
        att = self._attitude(t)
        self._in_pose, self._in_att, self._in_npts = pose, att, int(len(pts))      # exact detector inputs (summary['inputs'])
        self._imu_used = att is not None and self.params.use_attitude
        res = self.det.process(pts, pose, t, att)
        self._soft = None
        if self.cord_spec:
            if self.stage is None:
                self.stage = CordStage(self.det, self.cord_spec)
            self._soft = self.stage.update(pts, pose, t, fit_ok=bool(res.floor.get('ok')))
            if self._soft.get('hit') is not None:
                self.pub_cord.publish(String(data=json.dumps({'stamp': t, 'soft': True, **self._soft['hit'], 'score_thr': self._soft['threshold']})))
        self._publish(msg.header.stamp, t, res, memory_active=pose is not None and self.params.use_memory)

    # ----------------------------------------------------------------- output
    def _cloud(self, stamp, arr, fields):
        from std_msgs.msg import Header
        h = Header(stamp=stamp, frame_id=self.base)
        if self.fast_cloud:
            pf = self._pf_cache.get(tuple(fields))
            if pf is None:
                pf = self._pf_cache[tuple(fields)] = [
                    PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(fields)]
            a = np.ascontiguousarray(arr, dtype='<f4').reshape(-1, len(fields))
            return PointCloud2(header=h, height=1, width=len(a), fields=pf, is_bigendian=False,
                               point_step=4 * len(fields), row_step=4 * len(fields) * len(a),
                               data=a.tobytes(), is_dense=True)
        pf = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(fields)]
        return point_cloud2.create_cloud(h, pf, arr.astype(np.float32).tolist())

    def _publish(self, stamp, t, res, memory_active=False):
        c = res.cells
        od = self.on_demand
        if not od or self.pub_obs.get_subscription_count() > 0:
            self.pub_obs.publish(self._cloud(stamp, c[:, :4] if len(c) else np.zeros((0, 4)),
                                             ['x', 'y', 'z', 'height']))
        aux = t - self._last_aux >= self.aux_period
        if aux:
            self._last_aux = t
        fp = res.floor_pts
        if aux and (not od or self.pub_floor.get_subscription_count() > 0):
            self.pub_floor.publish(self._cloud(stamp, fp if len(fp) else np.zeros((0, 3)),
                                               ['x', 'y', 'z']))
        f = res.floor
        summary = {
            'stamp': t, 'frame_id': self.base, 'object_type': 'unknown',
            # what the core was given besides the cloud: selected pose (None = no memory) and attitude (None = cloud fit).
            # Output-neutral bookkeeping for exact offline replay; nothing here feeds back into the detector.
            'inputs': {'pose': None if self._in_pose is None else [float(x) for x in self._in_pose],
                       'att': None if self._in_att is None else [float(x) for x in self._in_att], 'n_pts': self._in_npts,
                       'mount': self._mount_T},
            'obstacle': res.nearest is not None,
            'n_cells': int(len(c)), 'n_live_points': int(len(res.obstacle_live)),
            'nearest': res.nearest, 'health': res.health,
            'floor': {'ok': bool(f.get('ok')), 'height_m': f.get('height'),
                      'pitch_deg': f.get('pitch_deg'), 'roll_deg': f.get('roll_deg'),
                      'n_fit': f.get('n_fit'), 'rms_m': f.get('rms'),
                      'source': f.get('source', 'fit'), 'unstable': bool(f.get('unstable', False))},
            'diag': build_diag(self.det, self.guard, self._imu_age, self._imu_used, memory_active, self.params_hash),
        }
        oi = getattr(self, 'opt_in', None)
        if oi and any(v.strip() for v in oi.values()):
            summary['opt_in'] = dict(oi)
            ri = getattr(self.det, 'rug_info', None)
            if ri is not None:
                summary['rug_pass'] = dict(ri)
            si = getattr(self.det, 'step_info', None)
            if si is not None:
                summary['step_pass'] = {k: (v if not isinstance(v, float) or v == v else None) for k, v in si.items()}
        if self._soft is not None:
            summary['cord_search'] = self._soft            # SOFT output (suspect_cord); the hard fields above are unchanged unless stop=1
            sn = self._soft.get('soft_nearest')
            if sn is not None and (res.nearest is None or sn['clearance_m'] < res.nearest['clearance_m']):
                summary['nearest'], summary['obstacle'] = sn, True      # stop=1 only: the latched soft hit enters the hard gate (flagged soft)
        self.pub_sum.publish(String(data=json.dumps(summary)))
        if self.markers_on and aux and (not od or self.pub_mark.get_subscription_count() > 0):
            self.pub_mark.publish(self._markers(stamp, c, res.nearest))

    def _markers(self, stamp, c, nearest):
        ma = MarkerArray()
        m = Marker()
        m.header.stamp, m.header.frame_id = stamp, self.base
        m.ns, m.id, m.type = 'obstacle_cells', 0, Marker.SPHERE_LIST
        m.action = Marker.ADD
        m.scale.x = m.scale.y = m.scale.z = 0.02
        m.color = ColorRGBA(r=1.0, g=0.2, b=0.1, a=0.9)
        m.lifetime = Duration(seconds=0.5).to_msg()
        m.pose.orientation.w = 1.0
        for row in c:
            m.points.append(Point(x=float(row[0]), y=float(row[1]), z=float(row[2])))
        ma.markers.append(m)
        t = Marker()
        t.header = m.header
        t.ns, t.id, t.type = 'nearest', 1, Marker.TEXT_VIEW_FACING
        t.pose.orientation.w = 1.0
        t.scale.z = 0.04
        t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        t.lifetime = Duration(seconds=0.5).to_msg()
        if nearest:
            t.action = Marker.ADD
            t.pose.position.x, t.pose.position.y, t.pose.position.z = nearest['x'], nearest['y'], 0.10
            t.text = f"{nearest['clearance_m']*100:.0f} cm @ {nearest['bearing_deg']:.0f} deg, h~{nearest['est_height_m']*1000:.0f} mm"
        else:
            t.action = Marker.DELETE
        ma.markers.append(t)
        return ma


def main(args=None):
    rclpy.init(args=args)
    node = NearFieldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
