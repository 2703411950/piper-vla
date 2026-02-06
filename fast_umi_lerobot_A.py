#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import json
import threading
import queue
from dataclasses import dataclass
from collections import deque
from typing import Any, Dict, Deque, Optional, Tuple, List

import numpy as np
import rospy
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge

# 写图片：优先 cv2，没装则 PIL
try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

try:
    from PIL import Image as PILImage  # type: ignore
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

import pyarrow as pa
import pyarrow.parquet as pq


JOINT_ORDER = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


# ----------------------------
# time utils
# ----------------------------
# ros里header.stamp 分为二部分 stamp.secs整数秒 stamp.nsecs纳秒
def ros_time_to_float(stamp) -> float:
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9

def get_msg_time(msg) -> float:
    if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
        t = msg.header.stamp
        if t is not None and (t.secs != 0 or t.nsecs != 0):
            return ros_time_to_float(t)
    return time.time()


# ----------------------------
# JointState -> vec7 (固定顺序)
# ----------------------------
def jointstate_to_vec7(msg: JointState, order=JOINT_ORDER) -> np.ndarray:
    name_to_idx = {n: i for i, n in enumerate(msg.name)}
    out = np.zeros((len(order),), dtype=np.float32)
    for j, n in enumerate(order):
        idx = name_to_idx.get(n, None)
        if idx is not None and idx < len(msg.position):
            out[j] = float(msg.position[idx])
    return out


# ----------------------------
# RingBuffer
# ----------------------------
class MultiStreamRingBuffer:
    def __init__(self, maxlen: int = 4096):
        self.maxlen = int(maxlen)
        self._lock = threading.RLock()
        self._bufs: Dict[str, Deque[Tuple[float, Any]]] = {}

    def push(self, key: str, t: float, payload: Any):
        with self._lock:
            if key not in self._bufs:
                self._bufs[key] = deque(maxlen=self.maxlen)
            self._bufs[key].append((t, payload))

    def latest(self, key: str) -> Optional[Tuple[float, Any]]:
        with self._lock:
            dq = self._bufs.get(key)
            if not dq:
                return None
            return dq[-1]

    def get_nearest(self, key: str, t_target: float) -> Optional[Tuple[float, Any]]:
        with self._lock:
            dq = self._bufs.get(key)
            if not dq:
                return None
            best = None
            best_dt = 1e18
            for (t, payload) in dq:
                dt = abs(t - t_target)
                if dt < best_dt:
                    best_dt = dt
                    best = (t, payload)
            return best

    def snapshot_lengths(self) -> Dict[str, int]:
        with self._lock:
            return {k: len(v) for k, v in self._bufs.items()}


# ----------------------------
# StreamWorker
# ----------------------------
@dataclass
class StreamConfig:
    key: str
    topic: str
    msg_type: Any
    queue_size: int = 200
    sub_queue_size: int = 10
    kind: str = "rgb"   # "rgb" / "dep" / "joint"

class StreamWorker:
    def __init__(self, cfg: StreamConfig, rb: MultiStreamRingBuffer, bridge: CvBridge):
        self.cfg = cfg
        self.rb = rb
        self.bridge = bridge

        self.q: "queue.Queue[Any]" = queue.Queue(maxsize=cfg.queue_size)
        self._stop = threading.Event()
        self._drop = 0
        self._push = 0

        self._sub = rospy.Subscriber(
            cfg.topic, cfg.msg_type, callback=self._cb, queue_size=cfg.sub_queue_size
        )

        self._th = threading.Thread(
            target=self._run, name=f"StreamWorker[{cfg.key}]", daemon=True
        )
        self._th.start()

    def _cb(self, msg):
        try:
            self.q.put_nowait(msg)
        except queue.Full:
            self._drop += 1

    def _transform(self, msg) -> Any:
        if self.cfg.kind == "joint":
            return jointstate_to_vec7(msg)

        if self.cfg.kind == "dep":
            arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if arr.dtype != np.uint16:
                arr = arr.astype(np.uint16, copy=False)
            if arr.ndim != 2:
                arr = np.squeeze(arr)
            return arr

        # rgb
        arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8, copy=False)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        return arr

    def _run(self):
        while (not self._stop.is_set()) and (not rospy.is_shutdown()):
            try:
                msg = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            t = get_msg_time(msg)
            payload = self._transform(msg)
            self.rb.push(self.cfg.key, t, payload)
            self._push += 1

    def close(self):
        self._stop.set()

    def stats(self) -> Dict[str, int]:
        return {"push": self._push, "drop": self._drop, "qsize": self.q.qsize()}


# ----------------------------
# image save
# ----------------------------
def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_rgb_jpg(path: str, img: np.ndarray, jpg_quality: int = 90):
    _ensure_dir(os.path.dirname(path))
    if _HAS_CV2:
        cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
        return
    if not _HAS_PIL:
        raise RuntimeError("Need cv2 or PIL to save images.")
    PILImage.fromarray(img).save(path, format="JPEG", quality=int(jpg_quality), optimize=True)

def save_depth_png16(path: str, dep: np.ndarray):
    _ensure_dir(os.path.dirname(path))
    dep16 = dep.astype(np.uint16, copy=False)
    if _HAS_CV2:
        cv2.imwrite(path, dep16)
        return
    if not _HAS_PIL:
        raise RuntimeError("Need cv2 or PIL to save depth.")
    PILImage.fromarray(dep16, mode="I;16").save(path, format="PNG")


# ----------------------------
# Master selector (fallback)
# ----------------------------
class MasterSelector:
    """
    优先级：top -> left -> right
    若当前 master 超过 stall_sec 没更新，则切换到下一个有数据的
    """
    def __init__(self, rb: MultiStreamRingBuffer, candidates: List[str], stall_sec: float = 0.5):
        self.rb = rb
        self.candidates = candidates
        self.stall_sec = float(stall_sec)

        self._lock = threading.Lock()
        self._master = candidates[0]
        self._last_master_t = None  # type: Optional[float]

    def pick_initial(self) -> str:
        # 等任意候选有一帧
        while not rospy.is_shutdown():
            for k in self.candidates:
                v = self.rb.latest(k)
                if v is not None:
                    with self._lock:
                        self._master = k
                        self._last_master_t = v[0]
                    return k
            time.sleep(0.05)
        return self.candidates[0]

    def current(self) -> str:
        with self._lock:
            return self._master

    def maybe_switch(self) -> str:
        """
        在 step loop 里调用：如果 master 没更新，尝试切换
        """
        with self._lock:
            cur = self._master
            last_t = self._last_master_t

        cur_latest = self.rb.latest(cur)
        if cur_latest is not None:
            cur_t = cur_latest[0]
            # 更新记录
            if (last_t is None) or (cur_t > last_t):
                with self._lock:
                    self._last_master_t = cur_t
                return cur

            # 没更新：看是否 stall
            if last_t is not None and (time.time() - last_t) < self.stall_sec:
                return cur

        # stall 或 cur 无数据：找下一个有数据的
        for k in self.candidates:
            v = self.rb.latest(k)
            if v is not None:
                with self._lock:
                    self._master = k
                    self._last_master_t = v[0]
                rospy.logwarn(f"[MasterSelector] switch master -> {k}")
                return k

        return cur


# ----------------------------
# StepBuilder (master fallback)
# ----------------------------
class StepBuilder:
    def __init__(
        self,
        rb: MultiStreamRingBuffer,
        step_queue: "queue.Queue[Dict[str, Any]]",
        master_selector: MasterSelector,
        stream_keys: List[str],
        step_hz: float,
        max_dt: float,
        require_all: bool = True,
    ):
        self.rb = rb
        self.step_queue = step_queue
        self.ms = master_selector
        self.stream_keys = list(stream_keys)
        self.step_hz = float(step_hz)
        self.max_dt = float(max_dt)
        self.require_all = bool(require_all)

        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, name="StepBuilder", daemon=True)
        self._th.start()

        self._step_idx = 0
        self._emit = 0
        self._skip = 0
        self._master_used = ""

    def _run(self):
        dt = 1.0 / self.step_hz

        master = self.ms.pick_initial()
        self._master_used = master
        rospy.loginfo(f"[StepBuilder] initial master = {master}")

        # 用 master 最新时间当起点
        t0, _ = self.rb.latest(master)
        t_step = t0

        while (not self._stop.is_set()) and (not rospy.is_shutdown()):
            master = self.ms.maybe_switch()
            self._master_used = master

            step = {"step_idx": int(self._step_idx), "timestamp": float(t_step), "master": master}
            ok = True

            for key in self.stream_keys:
                near = self.rb.get_nearest(key, t_step)
                if near is None:
                    step[key] = None
                    ok = False
                    continue
                t_obs, payload = near
                if abs(t_obs - t_step) > self.max_dt:
                    step[key] = None
                    ok = False
                else:
                    step[key] = payload

            if (not self.require_all) or ok:
                self.step_queue.put(step)
                self._emit += 1
            else:
                self._skip += 1

            self._step_idx += 1
            t_step += dt
            time.sleep(dt * 0.25)

    def close(self):
        self._stop.set()

    def stats(self) -> Dict[str, Any]:
        return {"emit": self._emit, "skip": self._skip, "step_idx": self._step_idx, "master": self._master_used}


# ----------------------------
# Parquet Writer (LeRobot practical)
# ----------------------------
class LeRobotParquetWriterA:
    """
    out_root/
      meta/info.json
      data/episode_0001.parquet
      images/episode_0001/cam_top_rgb/000000.jpg ...
    """
    def __init__(
        self,
        out_root: str,
        episode: str,
        step_queue: "queue.Queue[Dict[str, Any]]",
        jpg_quality: int = 90,
        batch_rows: int = 64,
        flush_every_sec: float = 2.0,
    ):
        self.out_root = os.path.expanduser(out_root)
        self.episode = episode
        self.step_queue = step_queue
        self.jpg_quality = int(jpg_quality)
        self.batch_rows = int(batch_rows)
        self.flush_every_sec = float(flush_every_sec)

        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, name="ParquetWriter", daemon=True)

        self._n = 0
        self._pq_writer = None  # type: Optional[pq.ParquetWriter]
        self._last_flush = time.time()

        self._th.start()

    def _ensure_layout(self):
        _ensure_dir(os.path.join(self.out_root, "meta"))
        _ensure_dir(os.path.join(self.out_root, "data"))
        _ensure_dir(os.path.join(self.out_root, "images", self.episode))

        # meta/info.json（最小）
        info_path = os.path.join(self.out_root, "meta", "info.json")
        if not os.path.exists(info_path):
            info = {
                "format": "lerobot_parquet_images_v1",
                "state_dim": 14,
                "joint_order": JOINT_ORDER,
                "cameras": ["cam_top", "cam_left", "cam_right"],
                "has_depth": True,
            }
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

        # parquet schema
        self._schema = pa.schema([
            ("episode", pa.string()),
            ("step", pa.int32()),
            ("timestamp", pa.float64()),
            ("master", pa.string()),
            ("observation.state", pa.list_(pa.float32())),
            ("observation.images.cam_top_rgb", pa.string()),
            ("observation.images.cam_left_rgb", pa.string()),
            ("observation.images.cam_right_rgb", pa.string()),
            ("observation.images.cam_top_depth", pa.string()),
            ("observation.images.cam_left_depth", pa.string()),
            ("observation.images.cam_right_depth", pa.string()),
        ])

        out_parquet = os.path.join(self.out_root, "data", f"{self.episode}.parquet")
        self._pq_writer = pq.ParquetWriter(out_parquet, self._schema, compression="zstd")

        rospy.loginfo(f"[Writer] parquet: {out_parquet}")
        rospy.loginfo(f"[Writer] images root: {os.path.join(self.out_root, 'images', self.episode)}")

    def _img_path_rel(self, cam_dir: str, fname: str) -> str:
        # parquet 里存相对 out_root 的路径，便于搬运
        return os.path.join("images", self.episode, cam_dir, fname).replace("\\", "/")

    def _save_step_images(self, step_idx: int, step: Dict[str, Any]) -> Dict[str, str]:
        # 保存图像并返回路径字符串（缺帧则 ""）
        def save_rgb(key: str, cam_dir: str) -> str:
            img = step.get(key)
            if img is None:
                return ""
            fname = f"{step_idx:06d}.jpg"
            abs_path = os.path.join(self.out_root, "images", self.episode, cam_dir, fname)
            save_rgb_jpg(abs_path, img, jpg_quality=self.jpg_quality)
            return self._img_path_rel(cam_dir, fname)

        def save_dep(key: str, cam_dir: str) -> str:
            dep = step.get(key)
            if dep is None:
                return ""
            fname = f"{step_idx:06d}.png"
            abs_path = os.path.join(self.out_root, "images", self.episode, cam_dir, fname)
            save_depth_png16(abs_path, dep)
            return self._img_path_rel(cam_dir, fname)

        paths = {}
        paths["cam_top_rgb"]   = save_rgb("cam_top_rgb",   "cam_top_rgb")
        paths["cam_left_rgb"]  = save_rgb("cam_left_rgb",  "cam_left_rgb")
        paths["cam_right_rgb"] = save_rgb("cam_right_rgb", "cam_right_rgb")

        paths["cam_top_depth"]   = save_dep("cam_top_dep",   "cam_top_depth")
        paths["cam_left_depth"]  = save_dep("cam_left_dep",  "cam_left_depth")
        paths["cam_right_depth"] = save_dep("cam_right_dep", "cam_right_depth")
        return paths

    def _run(self):
        self._ensure_layout()

        batch = {
            "episode": [],
            "step": [],
            "timestamp": [],
            "master": [],
            "observation.state": [],
            "observation.images.cam_top_rgb": [],
            "observation.images.cam_left_rgb": [],
            "observation.images.cam_right_rgb": [],
            "observation.images.cam_top_depth": [],
            "observation.images.cam_left_depth": [],
            "observation.images.cam_right_depth": [],
        }

        while (not self._stop.is_set()) and (not rospy.is_shutdown()):
            try:
                step = self.step_queue.get(timeout=0.5)
            except queue.Empty:
                # 定时 flush
                if self._pq_writer and (time.time() - self._last_flush) > self.flush_every_sec:
                    self._pq_writer.close()
                    self._ensure_layout()  # 重新打开（简单粗暴保证落盘）
                    self._last_flush = time.time()
                continue

            step_idx = int(step["step_idx"])
            ts = float(step["timestamp"])
            master = str(step.get("master", ""))

            # state 14维：left7 + right7，缺则 NaN
            left_q = step.get("left_joint")
            right_q = step.get("right_joint")
            if left_q is None:
                left_q = np.full((7,), np.nan, np.float32)
            if right_q is None:
                right_q = np.full((7,), np.nan, np.float32)
            state14 = np.concatenate([left_q, right_q], axis=0).astype(np.float32)

            paths = self._save_step_images(step_idx, step)

            batch["episode"].append(self.episode)
            batch["step"].append(step_idx)
            batch["timestamp"].append(ts)
            batch["master"].append(master)
            batch["observation.state"].append(state14.tolist())

            batch["observation.images.cam_top_rgb"].append(paths["cam_top_rgb"])
            batch["observation.images.cam_left_rgb"].append(paths["cam_left_rgb"])
            batch["observation.images.cam_right_rgb"].append(paths["cam_right_rgb"])
            batch["observation.images.cam_top_depth"].append(paths["cam_top_depth"])
            batch["observation.images.cam_left_depth"].append(paths["cam_left_depth"])
            batch["observation.images.cam_right_depth"].append(paths["cam_right_depth"])

            self._n += 1

            if len(batch["step"]) >= self.batch_rows:
                table = pa.Table.from_pydict(batch, schema=self._schema)
                self._pq_writer.write_table(table)
                # reset batch
                for k in batch:
                    batch[k].clear()
                self._last_flush = time.time()

        # drain & close
        if self._pq_writer:
            if len(batch["step"]) > 0:
                table = pa.Table.from_pydict(batch, schema=self._schema)
                self._pq_writer.write_table(table)
            self._pq_writer.close()

    def close(self):
        self._stop.set()

    def stats(self) -> Dict[str, int]:
        return {"rows_written": self._n}


# ----------------------------
# main
# ----------------------------
def main():
    rospy.init_node("fast_umi_lerobot_parquet_A", anonymous=False)

    out_root = str(rospy.get_param("~out_root", "./lerobot_out"))
    episode = str(rospy.get_param("~episode", "episode_0001"))

    buffer_size = int(rospy.get_param("~buffer_size", 4096))
    step_hz = float(rospy.get_param("~step_hz", 10.0))
    max_dt = float(rospy.get_param("~max_dt", 0.050))

    # 关键：如果你想“不齐也写”，设 false
    require_all = bool(rospy.get_param("~require_all", True))

    # master fallback：top->left->right
    stall_sec = float(rospy.get_param("~stall_sec", 0.5))

    jpg_quality = int(rospy.get_param("~jpg_quality", 90))

    bridge = CvBridge()
    rb = MultiStreamRingBuffer(maxlen=buffer_size)

    streams = [
        StreamConfig(key="left_joint",  topic="/left/joint_states_single",  msg_type=JointState, queue_size=2000, sub_queue_size=200, kind="joint"),
        StreamConfig(key="right_joint", topic="/right/joint_states_single", msg_type=JointState, queue_size=2000, sub_queue_size=200, kind="joint"),

        StreamConfig(key="cam_top_rgb",   topic="/cam_top/color/image_raw",   msg_type=Image, queue_size=200, sub_queue_size=10, kind="rgb"),
        StreamConfig(key="cam_left_rgb",  topic="/cam_left/color/image_raw",  msg_type=Image, queue_size=200, sub_queue_size=10, kind="rgb"),
        StreamConfig(key="cam_right_rgb", topic="/cam_right/color/image_raw", msg_type=Image, queue_size=200, sub_queue_size=10, kind="rgb"),

        StreamConfig(key="cam_top_dep",   topic="/cam_top/aligned_depth_to_color/image_raw",   msg_type=Image, queue_size=200, sub_queue_size=10, kind="dep"),
        StreamConfig(key="cam_left_dep",  topic="/cam_left/aligned_depth_to_color/image_raw",  msg_type=Image, queue_size=200, sub_queue_size=10, kind="dep"),
        StreamConfig(key="cam_right_dep", topic="/cam_right/aligned_depth_to_color/image_raw", msg_type=Image, queue_size=200, sub_queue_size=10, kind="dep"),
    ]

    workers = [StreamWorker(cfg, rb, bridge) for cfg in streams]

    step_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=200)

    master_candidates = ["cam_top_rgb", "cam_left_rgb", "cam_right_rgb"]
    ms = MasterSelector(rb, master_candidates, stall_sec=stall_sec)

    stream_keys = [cfg.key for cfg in streams]
    step_builder = StepBuilder(
        rb=rb,
        step_queue=step_queue,
        master_selector=ms,
        stream_keys=stream_keys,
        step_hz=step_hz,
        max_dt=max_dt,
        require_all=require_all,
    )

    writer = LeRobotParquetWriterA(
        out_root=out_root,
        episode=episode,
        step_queue=step_queue,
        jpg_quality=jpg_quality,
        batch_rows=64,
        flush_every_sec=2.0,
    )

    stop_mon = threading.Event()

    def monitor():
        while (not stop_mon.is_set()) and (not rospy.is_shutdown()):
            lens = rb.snapshot_lengths()
            wstat = {w.cfg.key: w.stats() for w in workers}
            sb = step_builder.stats()
            ws = writer.stats()
            rospy.loginfo(f"[MON] rb={lens} stepQ={step_queue.qsize()} workers={wstat} step={sb} writer={ws}")
            time.sleep(1.0)

    mon_th = threading.Thread(target=monitor, name="Monitor", daemon=True)
    mon_th.start()

    def on_shutdown():
        rospy.loginfo("Shutting down...")
        stop_mon.set()
        for w in workers:
            w.close()
        step_builder.close()
        writer.close()
        time.sleep(0.5)

    rospy.on_shutdown(on_shutdown)

    rospy.loginfo(
        f"Started. out_root={out_root} episode={episode} step_hz={step_hz} max_dt={max_dt} require_all={require_all} stall_sec={stall_sec}"
    )
    rospy.spin()


if __name__ == "__main__":
    main()


# python3 fast_umi_lerobot_parquet_A.py \
#   _out_root:=~/catkin_ws/recordings/lerobot_out \
#   _episode:=episode_0001 \
#   _step_hz:=10 \
#   _max_dt:=0.05 \
#   _require_all:=false \
#   _stall_sec:=0.5

