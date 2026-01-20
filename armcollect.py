#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import threading
from collections import deque
from typing import Optional, Tuple

import numpy as np
import rospy

from piper_msgs.msg import PiperEulerPose, PiperStatusMsg
from sensor_msgs.msg import JointState


def _ensure_dir_for_file(file_path: str):
    d = os.path.dirname(file_path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def _create_resizable_dataset(g, name, tail_shape, dtype, chunk0=1024):
    """Create resizable dataset shaped (N, *tail_shape) with maxshape None on N."""
    return g.create_dataset(
        name,
        shape=(0,) + tuple(tail_shape),
        maxshape=(None,) + tuple(tail_shape),
        chunks=(chunk0,) + tuple(tail_shape),
        dtype=dtype,
    )


def _append_row(dset, row: np.ndarray):
    n = dset.shape[0]
    dset.resize((n + 1,) + dset.shape[1:])
    dset[n] = row


def _append_scalar(dset, value):
    n = dset.shape[0]
    dset.resize((n + 1,))
    dset[n] = value


def _wrap_delta_deg(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Wrap per-axis degree delta into [-180, 180)."""
    d = cur - prev
    d = (d + 180.0) % 360.0 - 180.0
    return d


def _wrap_delta_rad(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Wrap per-axis radian delta into [-pi, pi)."""
    d = cur - prev
    d = (d + np.pi) % (2.0 * np.pi) - np.pi
    return d


class AutoEpisodeRecorder:
    """
    Auto detect movement based on pose deltas and write episodes to HDF5.

    This version is aligned with piper_ctrl_node publishing:
      - PiperEulerPose: x/y/z in meters (m), roll/pitch/yaw in radians (rad)
      - JointState: typically 7 dims (6 joints + gripper), in SI units (rad, rad/s, effort)
    """

    def __init__(self):
        # ---------------- Topics (use relative by default for namespace-friendly usage) ----------------
        # If you pass "/left/..." absolute names, it also works.
        self.pose_topic = rospy.get_param("~pose_topic", "end_pose_euler")
        self.status_topic = rospy.get_param("~status_topic", "arm_status")
        self.joint_topic = rospy.get_param("~joint_topic", "joint_states_single")

        # ---------------- Output ----------------
        default_dir = rospy.get_param("~output_dir", "/root/catkin_ws/recordings")
        default_name = time.strftime("episodes_%Y%m%d_%H%M%S.h5", time.localtime())
        self.out_path = rospy.get_param("~output", os.path.join(default_dir, default_name))
        _ensure_dir_for_file(self.out_path)

        # ---------------- Units & movement detection ----------------
        # Aligned with piper_ctrl_node:
        #   xyz: meters, angles: radians
        self.xyz_unit = rospy.get_param("~xyz_unit", "m")  # "m" (recommended) or "mm" if YOU publish mm yourself
        if self.xyz_unit not in ["m", "mm"]:
            rospy.logwarn("Invalid xyz_unit=%s, fallback to 'm'", self.xyz_unit)
            self.xyz_unit = "m"

        self.angles_in_degrees = bool(rospy.get_param("~angles_in_degrees", False))  # False => rad
        # thresholds are per frame (pose message)
        # if xyz_unit == m: pos_eps typical 0.001~0.01 (1~10mm)
        # if xyz_unit == mm: pos_eps typical 0.3~2.0 (mm)
        self.pos_eps = float(rospy.get_param("~pos_eps", 0.002 if self.xyz_unit == "m" else 1.0))
        # if rad: ang_eps typical 0.003~0.02 rad (0.17~1.15deg)
        # if deg: ang_eps typical 0.2~1.0 deg
        self.ang_eps = float(rospy.get_param("~ang_eps", 0.01 if not self.angles_in_degrees else 0.2))

        self.k_start = int(rospy.get_param("~k_start", 5))              # consecutive moving frames to start
        self.stop_hold_sec = float(rospy.get_param("~stop_hold_sec", 0.8))
        self.min_episode_sec = float(rospy.get_param("~min_episode_sec", 0.4))
        self.max_episode_sec = float(rospy.get_param("~max_episode_sec", 120.0))

        # status gating
        self.require_status_ok = bool(rospy.get_param("~require_status_ok", True))
        self.comm_flag_true_means_error = bool(rospy.get_param("~comm_flag_true_means_error", True))

        # record joints aligned with each pose frame
        self.joint_dim = int(rospy.get_param("~joint_dim", 7))  # default 7 to include gripper
        self.joint_dim = max(1, self.joint_dim)

        # ---------------- Runtime state ----------------
        self._latest_status: Optional[PiperStatusMsg] = None
        self._latest_joint: Optional[JointState] = None

        self._prev_pose: Optional[np.ndarray] = None

        self._moving_count = 0
        self._state = "IDLE"  # IDLE | RECORDING
        self._episode_start_wall = None
        self._episode_start_ros_t = None
        self._last_moving_wall = None

        self._ep_idx = 0
        self._ep_group = None
        self._d_ts = None
        self._d_pose = None
        self._d_status = None
        self._d_flags = None
        self._d_t_joint = None
        self._d_q = None
        self._d_qd = None
        self._d_tau = None

        # ---------------- HDF5 ----------------
        import h5py
        self._h5_lock = threading.Lock()
        self._h5 = h5py.File(self.out_path, "w")
        self._h5.attrs["schema_version"] = "piper_auto_episode_v4_pose_status_joint_aligned"
        self._h5.attrs["created_unix"] = int(time.time())
        self._h5.attrs["pose_topic"] = str(self.pose_topic)
        self._h5.attrs["status_topic"] = str(self.status_topic)
        self._h5.attrs["joint_topic"] = str(self.joint_topic)
        self._h5.attrs["xyz_unit"] = str(self.xyz_unit)
        self._h5.attrs["angles_unit"] = "deg" if self.angles_in_degrees else "rad"
        self._h5.attrs["joint_dim"] = int(self.joint_dim)
        self._h5.attrs["pos_eps"] = float(self.pos_eps)
        self._h5.attrs["ang_eps"] = float(self.ang_eps)
        self._h5.attrs["k_start"] = int(self.k_start)
        self._h5.attrs["stop_hold_sec"] = float(self.stop_hold_sec)
        self._h5.attrs["require_status_ok"] = bool(self.require_status_ok)
        self._h5.attrs["comm_flag_true_means_error"] = bool(self.comm_flag_true_means_error)

        with self._h5_lock:
            self._h5.require_group("episodes")

        # queue (callback -> queue, spin -> flush)
        self._queue = deque()
        self.flush_rate_hz = float(rospy.get_param("~flush_rate_hz", 50.0))

        # Optional: protect memory usage
        self.max_queue_len = int(rospy.get_param("~max_queue_len", 20000))  # ~20000 frames buffer
        self.max_queue_len = max(100, self.max_queue_len)

        rospy.loginfo("[auto_episode_recorder] output=%s", self.out_path)
        rospy.loginfo("[auto_episode_recorder] pose=%s status=%s joint=%s", self.pose_topic, self.status_topic, self.joint_topic)
        rospy.loginfo("[auto_episode_recorder] xyz_unit=%s angles_unit=%s pos_eps=%s ang_eps=%s k_start=%s stop_hold_sec=%s joint_dim=%s",
                      self.xyz_unit, ("deg" if self.angles_in_degrees else "rad"),
                      self.pos_eps, self.ang_eps, self.k_start, self.stop_hold_sec, self.joint_dim)

        # Subscribers
        rospy.Subscriber(self.status_topic, PiperStatusMsg, self._cb_status, queue_size=50)
        rospy.Subscriber(self.joint_topic, JointState, self._cb_joint, queue_size=200)
        rospy.Subscriber(self.pose_topic, PiperEulerPose, self._cb_pose, queue_size=200)

        rospy.on_shutdown(self._on_shutdown)

    # ---------------- Callbacks ----------------
    def _cb_status(self, msg: PiperStatusMsg):
        self._latest_status = msg

    def _cb_joint(self, msg: JointState):
        self._latest_joint = msg

    # ---------------- Status checks ----------------
    def _comm_ok(self, s: PiperStatusMsg) -> bool:
        vals = [
            bool(s.communication_status_joint_1),
            bool(s.communication_status_joint_2),
            bool(s.communication_status_joint_3),
            bool(s.communication_status_joint_4),
            bool(s.communication_status_joint_5),
            bool(s.communication_status_joint_6),
        ]
        if self.comm_flag_true_means_error:
            return all([not v for v in vals])  # True means error
        else:
            return all(vals)  # True means ok

    def _status_ok(self, s: Optional[PiperStatusMsg]) -> bool:
        if s is None:
            return not self.require_status_ok

        if int(s.arm_status) != 0:
            return False
        if not self._comm_ok(s):
            return False

        any_limit = any([
            bool(s.joint_1_angle_limit),
            bool(s.joint_2_angle_limit),
            bool(s.joint_3_angle_limit),
            bool(s.joint_4_angle_limit),
            bool(s.joint_5_angle_limit),
            bool(s.joint_6_angle_limit),
        ])
        if any_limit:
            return False

        if int(s.err_code) != 0:
            return False

        return True

    def _status_fail_reason(self, s: Optional[PiperStatusMsg]) -> str:
        if s is None:
            return "no_status"
        if int(s.err_code) != 0:
            return f"err_code_{int(s.err_code)}"
        if int(s.arm_status) != 0:
            return f"arm_status_{int(s.arm_status)}"
        if not self._comm_ok(s):
            return "comm_error"
        any_limit = any([
            bool(s.joint_1_angle_limit),
            bool(s.joint_2_angle_limit),
            bool(s.joint_3_angle_limit),
            bool(s.joint_4_angle_limit),
            bool(s.joint_5_angle_limit),
            bool(s.joint_6_angle_limit),
        ])
        if any_limit:
            return "angle_limit"
        return "unknown"

    # ---------------- Episode IO ----------------
    def _start_episode(self, ros_t: rospy.Time):
        if self._ep_group is not None:
            return

        with self._h5_lock:
            ep_name = f"{self._ep_idx:06d}"
            ep = self._h5["episodes"].create_group(ep_name)
            ep.attrs["start_ros_sec"] = float(ros_t.to_sec())
            ep.attrs["start_wall_unix"] = float(time.time())
            ep.attrs["result"] = "running"
            ep.attrs["fail_reason"] = ""

            obs = ep.create_group("obs")
            obs.create_dataset("timestamp", shape=(0,), maxshape=(None,), chunks=(1024,), dtype="f8")
            _create_resizable_dataset(obs, "pose6", (6,), "f4")      # x,y,z,r,p,y (unit via file attrs)
            _create_resizable_dataset(obs, "status7", (7,), "i4")    # ctrl_mode, arm_status, mode_feedback, teach_status, motion_status, trajectory_num, err_code
            _create_resizable_dataset(obs, "flags12", (12,), "u1")   # 6 angle_limit + 6 comm_ok

            obs.create_dataset("t_joint", shape=(0,), maxshape=(None,), chunks=(1024,), dtype="f8")
            _create_resizable_dataset(obs, "q", (self.joint_dim,), "f4")
            _create_resizable_dataset(obs, "qd", (self.joint_dim,), "f4")
            _create_resizable_dataset(obs, "tau", (self.joint_dim,), "f4")

            j = self._latest_joint
            if j is not None and getattr(j, "name", None):
                try:
                    obs.attrs["joint_names"] = np.array(j.name, dtype="S")
                except Exception:
                    pass

            self._ep_group = ep
            self._d_ts = obs["timestamp"]
            self._d_pose = obs["pose6"]
            self._d_status = obs["status7"]
            self._d_flags = obs["flags12"]
            self._d_t_joint = obs["t_joint"]
            self._d_q = obs["q"]
            self._d_qd = obs["qd"]
            self._d_tau = obs["tau"]

        self._episode_start_wall = time.time()
        self._episode_start_ros_t = ros_t
        self._last_moving_wall = time.time()

        rospy.loginfo("[auto_episode_recorder] START episode=%s", self._ep_group.name.split("/")[-1])

    def _end_episode(self, ros_t: rospy.Time, result: str, fail_reason: str = ""):
        if self._ep_group is None:
            return

        self._flush_queue()

        with self._h5_lock:
            dur = time.time() - float(self._episode_start_wall or time.time())
            ep_name = self._ep_group.name.split("/")[-1]

            self._ep_group.attrs["end_ros_sec"] = float(ros_t.to_sec())
            self._ep_group.attrs["end_wall_unix"] = float(time.time())
            self._ep_group.attrs["duration_sec"] = float(dur)
            self._ep_group.attrs["result"] = str(result)
            self._ep_group.attrs["fail_reason"] = str(fail_reason)

            keep = True
            if result == "success" and dur < self.min_episode_sec:
                keep = False

            if not keep:
                rospy.logwarn("[auto_episode_recorder] DISCARD short episode=%s dur=%.3fs", ep_name, dur)
                del self._h5["episodes"][ep_name]
            else:
                frames = int(self._d_ts.shape[0]) if self._d_ts is not None else -1
                rospy.loginfo("[auto_episode_recorder] END episode=%s result=%s dur=%.3fs frames=%s reason=%s",
                              ep_name, result, dur, frames, fail_reason)
                self._h5.flush()

        # reset
        self._ep_group = None
        self._d_ts = self._d_pose = self._d_status = self._d_flags = None
        self._d_t_joint = self._d_q = self._d_qd = self._d_tau = None
        self._episode_start_wall = None
        self._episode_start_ros_t = None
        self._last_moving_wall = None
        self._ep_idx += 1
        self._moving_count = 0

    # ---------------- Joint packing ----------------
    def _pack_joint_fixed_dim(self, j: Optional[JointState]) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return (t_joint_sec, q, qd, tau) fixed length joint_dim. Missing -> NaN, t=-1."""
        t_joint_sec = -1.0
        q = np.full((self.joint_dim,), np.nan, dtype=np.float32)
        qd = np.full((self.joint_dim,), np.nan, dtype=np.float32)
        tau = np.full((self.joint_dim,), np.nan, dtype=np.float32)

        if j is None:
            return t_joint_sec, q, qd, tau

        jt = j.header.stamp
        if jt and jt.to_nsec() != 0:
            t_joint_sec = float(jt.to_sec())
        else:
            t_joint_sec = float(rospy.Time.now().to_sec())

        if j.position and len(j.position) > 0:
            n = min(len(j.position), self.joint_dim)
            q[:n] = np.asarray(j.position[:n], dtype=np.float32)

            if j.velocity and len(j.velocity) >= n:
                qd[:n] = np.asarray(j.velocity[:n], dtype=np.float32)

            if j.effort and len(j.effort) >= n:
                tau[:n] = np.asarray(j.effort[:n], dtype=np.float32)

        return float(t_joint_sec), q, qd, tau

    # ---------------- Queue & flush ----------------
    def _enqueue_frame(self, t_pose_sec: float, pose6: np.ndarray, s: Optional[PiperStatusMsg], j: Optional[JointState]):
        if s is None:
            status7 = np.array([-1, -1, -1, -1, -1, -1, -1], dtype=np.int32)
            flags12 = np.zeros((12,), dtype=np.uint8)
        else:
            status7 = np.array([
                int(s.ctrl_mode),
                int(s.arm_status),
                int(s.mode_feedback),
                int(s.teach_status),
                int(s.motion_status),
                int(s.trajectory_num),
                int(s.err_code),
            ], dtype=np.int32)

            limits = np.array([
                int(bool(s.joint_1_angle_limit)),
                int(bool(s.joint_2_angle_limit)),
                int(bool(s.joint_3_angle_limit)),
                int(bool(s.joint_4_angle_limit)),
                int(bool(s.joint_5_angle_limit)),
                int(bool(s.joint_6_angle_limit)),
            ], dtype=np.uint8)

            if self.comm_flag_true_means_error:
                comm_ok = np.array([
                    int(not bool(s.communication_status_joint_1)),
                    int(not bool(s.communication_status_joint_2)),
                    int(not bool(s.communication_status_joint_3)),
                    int(not bool(s.communication_status_joint_4)),
                    int(not bool(s.communication_status_joint_5)),
                    int(not bool(s.communication_status_joint_6)),
                ], dtype=np.uint8)
            else:
                comm_ok = np.array([
                    int(bool(s.communication_status_joint_1)),
                    int(bool(s.communication_status_joint_2)),
                    int(bool(s.communication_status_joint_3)),
                    int(bool(s.communication_status_joint_4)),
                    int(bool(s.communication_status_joint_5)),
                    int(bool(s.communication_status_joint_6)),
                ], dtype=np.uint8)

            flags12 = np.concatenate([limits, comm_ok], axis=0)

        t_joint_sec, q, qd, tau = self._pack_joint_fixed_dim(j)

        # prevent unbounded growth
        if len(self._queue) >= self.max_queue_len:
            # drop the oldest frame to keep "latest" aligned
            self._queue.popleft()
            rospy.logwarn_throttle(2.0, "[auto_episode_recorder] queue overflow, dropping oldest frame")

        self._queue.append((
            float(t_pose_sec),
            pose6.astype(np.float32),
            status7,
            flags12,
            float(t_joint_sec),
            q,
            qd,
            tau,
        ))

    def _flush_queue(self):
        if self._ep_group is None:
            self._queue.clear()
            return

        with self._h5_lock:
            while self._queue:
                t_pose_sec, pose6, status7, flags12, t_joint_sec, q, qd, tau = self._queue.popleft()
                _append_scalar(self._d_ts, t_pose_sec)
                _append_row(self._d_pose, pose6)
                _append_row(self._d_status, status7)
                _append_row(self._d_flags, flags12)
                _append_scalar(self._d_t_joint, t_joint_sec)
                _append_row(self._d_q, q)
                _append_row(self._d_qd, qd)
                _append_row(self._d_tau, tau)

    # ---------------- Pose callback & state machine ----------------
    def _cb_pose(self, msg: PiperEulerPose):
        ros_t = msg.header.stamp if (msg.header.stamp and msg.header.stamp.to_nsec() != 0) else rospy.Time.now()
        wall_now = time.time()

        # pose6: x,y,z,r,p,y
        pose = np.array([msg.x, msg.y, msg.z, msg.roll, msg.pitch, msg.yaw], dtype=np.float64)

        # If user says xyz_unit=mm but upstream publishes meters, user should NOT set xyz_unit=mm.
        # If upstream really publishes mm, they can set xyz_unit=mm and keep eps in mm.
        moving = False
        if self._prev_pose is not None:
            dp = np.linalg.norm(pose[:3] - self._prev_pose[:3])  # unit depends on xyz_unit (m or mm)

            if self.angles_in_degrees:
                d_ang = _wrap_delta_deg(pose[3:], self._prev_pose[3:])
            else:
                d_ang = _wrap_delta_rad(pose[3:], self._prev_pose[3:])
            da = np.linalg.norm(d_ang)

            moving = (dp > self.pos_eps) or (da > self.ang_eps)

        self._prev_pose = pose

        s = self._latest_status
        j = self._latest_joint

        # fail-fast if abnormal while recording
        if self._state == "RECORDING":
            if self.require_status_ok and not self._status_ok(s):
                self._end_episode(ros_t, result="fail", fail_reason=self._status_fail_reason(s))
                self._state = "IDLE"
                return

        # state transitions
        if self._state == "IDLE":
            if moving and self._status_ok(s):
                self._moving_count += 1
                if self._moving_count >= self.k_start:
                    self._start_episode(ros_t)
                    self._state = "RECORDING"
                    self._enqueue_frame(float(ros_t.to_sec()), pose, s, j)
            else:
                self._moving_count = 0

        elif self._state == "RECORDING":
            self._enqueue_frame(float(ros_t.to_sec()), pose, s, j)

            if moving:
                self._last_moving_wall = wall_now

            # max duration guard
            if self._episode_start_wall is not None:
                if (wall_now - self._episode_start_wall) > self.max_episode_sec:
                    self._end_episode(ros_t, result="fail", fail_reason="timeout")
                    self._state = "IDLE"
                    return

            # stop condition: still for stop_hold_sec
            if self._last_moving_wall is not None and (wall_now - self._last_moving_wall) >= self.stop_hold_sec:
                self._end_episode(ros_t, result="success", fail_reason="")
                self._state = "IDLE"
                return

    def spin(self):
        r = rospy.Rate(self.flush_rate_hz)
        while not rospy.is_shutdown():
            self._flush_queue()
            r.sleep()

    def _on_shutdown(self):
        try:
            self._flush_queue()
        except Exception:
            pass

        try:
            if self._ep_group is not None:
                self._end_episode(rospy.Time.now(), result="manual_stop", fail_reason="node_shutdown")
        except Exception:
            pass

        try:
            with self._h5_lock:
                self._h5.flush()
                self._h5.close()
        except Exception:
            pass

        rospy.loginfo("[auto_episode_recorder] shutdown, saved: %s", self.out_path)


if __name__ == "__main__":
    rospy.init_node("auto_episode_recorder", anonymous=False)
    node = AutoEpisodeRecorder()
    node.spin()
