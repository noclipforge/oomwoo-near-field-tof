# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ROS-free helpers of the node (unit-testable without rclpy): input-stream guard and summary diagnostics.

Nothing here changes a detection result: the guard only drops clouds of a foreign frame and resets the detector
when the clock jumps back; the diagnostics only read detector state."""
import math
from typing import Optional


class StreamGuard:
    """Latches the frame_id of the first accepted cloud (the sensor mount is derived from it) and watches the stamps.

    check(frame_id, t) -> 'ok' | 'bad_frame' | 'time_back'
      bad_frame : the cloud comes from another frame than the mount that was latched: it would be transformed with
                  the wrong mount and would mix jump/far-floor state of two sensors -> drop it (counted, not processed).
      time_back : the stamp is more than ``back_s`` older than the last accepted one (sim restart, bag loop, clock
                  reset): hold timers / TTLs / odom+IMU buffers would be stale -> caller resets everything; the new
                  stamp becomes the reference.
    """

    def __init__(self, back_s: float = 0.05):
        self.back_s = back_s
        self.frame_id: Optional[str] = None
        self.last_t: Optional[float] = None
        self.n_ok = 0
        self.n_bad_frame = 0
        self.n_time_back = 0

    def latch(self, frame_id: str):
        self.frame_id = frame_id

    def check(self, frame_id: str, t: float) -> str:
        if self.frame_id is not None and frame_id != self.frame_id:
            self.n_bad_frame += 1
            return 'bad_frame'
        status = 'ok'
        if self.last_t is not None and t < self.last_t - self.back_s:
            self.n_time_back += 1
            status = 'time_back'
        self.last_t = t
        self.n_ok += 1
        return status


def build_diag(det, guard: StreamGuard, imu_age_s: Optional[float], imu_used: bool, memory_active: bool,
               core_params_sha256: Optional[str] = None) -> dict:
    """Extra summary fields (published under summary['diag']); all read-only views of detector state."""
    return {
        'floor_rough_mm': round(1000.0 * det.rough_sigma(), 3),
        'thr_raise_mm': round(1000.0 * det.thr_raise(), 3),
        'slope_off_deg': [round(v, 3) for v in det.slope_off_deg()],      # learned floor slope minus IMU-level assumption
        'imu_age_s': None if imu_age_s is None else round(float(imu_age_s), 4),
        'imu_used': bool(imu_used),
        'memory_active': bool(memory_active),
        'n_frames': guard.n_ok,
        'n_dropped_frame_id': guard.n_bad_frame,
        'n_time_resets': guard.n_time_back,
        'core_params_sha256': core_params_sha256,      # hash of the Params this node runs (profiles.core_params_hash)
    }
