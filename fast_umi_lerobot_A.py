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

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


JOINT_ORDER = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]

# ============ time utils ============
def ros_time_to_float(stamp) -> float:
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9

def get_msg_time(msg) -> float:
    if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
        t = msg.header.stamp
        if t is not None and (t.secs != 0 or t.nsecs != 0):
            return ros_time_to_float(t)
    return time.time()

# ============ JointState -> vec7 ============
def jointstate_to_vec7(msg: JointState, order=JOINT_ORDER) -> np.ndarray:
    name_to_idx = {n: i for i, n in enumerate(msg.name)}
    out = np.zeros((len(order),), dtype=np.float32)
    for j, n in enumerate(order):
        idx = name_to_idx.get(n, None)
        if idx is not None and idx < len(msg.position):
            out[j] = float(msg.position[idx])
    return out

# ============ RingBuffer ============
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

# ============ StreamWorker ============
@dataclass
class StreamConfig:
    key: str
    topic: str
    msg_type: Any
    queue_size: int = 200
    sub_queue_size: int = 10
    kind: str = "rgb"  # "rgb" / "dep" / "joint"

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

# ============ image save ============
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

# ============ Master selector ============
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
        with self._lock:
            cur = self._master
            last_t = self._last_master_t

        cur_latest = self.rb.latest(cur)
        if cur_latest is not None:
            cur_t = cur_latest[0]
            if (last_t is None) or (cur_t > last_t):
                with self._lock:
                    self._last_master_t = cur_t
                return cur

            if last_t is not None and (time.time() - last_t) < self.stall_sec:
                return cur

        for k in self.candidates:
            v = self.rb.latest(k)
            if v is not None:
                with self._lock:
                    self._master = k
                    self._last_master_t = v[0]
                rospy.logwarn(f"[MasterSelector] switch master -> {k}")
                return k

        return cur

# ============ StepBuilder ============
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

# ============ RunningStats（在线统计，避免爆内存） ============
class RunningStats:
    def __init__(self, dim: int):
        self.dim = int(dim)
        self.n = 0
        self.mean = np.zeros((dim,), dtype=np.float64)
        self.m2 = np.zeros((dim,), dtype=np.float64)
        self.minv = np.full((dim,), np.inf, dtype=np.float64)
        self.maxv = np.full((dim,), -np.inf, dtype=np.float64)

    def update(self, x: np.ndarray):
        x = x.astype(np.float64, copy=False)
        if x.shape[0] != self.dim:
            raise ValueError(f"stats dim mismatch: got {x.shape}, expect ({self.dim},)")
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2
        self.minv = np.minimum(self.minv, x)
        self.maxv = np.maximum(self.maxv, x)

    def finalize(self) -> Dict[str, List[float]]:
        if self.n <= 1:
            var = np.zeros((self.dim,), dtype=np.float64)
        else:
            var = self.m2 / (self.n)  # population var
        std = np.sqrt(np.maximum(var, 0.0))
        return {
            "mean": self.mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "min": self.minv.astype(np.float32).tolist(),
            "max": self.maxv.astype(np.float32).tolist(),
        }

# ============ LeRobot v3 Writer ============
class LeRobotParquetWriterV3:
    """
    out_root/
      meta/info.json
      meta/tasks.parquet
      meta/stats.json
      meta/episodes/chunk-000/file-000.parquet
      data/chunk-000/file-000.parquet
      images/chunk-000/<video_key>/episode_000001/00000.jpg|png ...
    """
    def __init__(
        self,
        out_root: str,
        dataset_name: str,
        episode: str,
        step_queue: "queue.Queue[Dict[str, Any]]",
        step_hz: float,
        jpg_quality: int = 90,
        batch_rows: int = 64,
        flush_every_sec: float = 2.0,
    ):
        self.out_root = os.path.expanduser(out_root)
        self.dataset_name = str(dataset_name)
        self.episode = str(episode)
        self.step_queue = step_queue
        self.step_hz = float(step_hz)
        self.jpg_quality = int(jpg_quality)
        self.batch_rows = int(batch_rows)
        self.flush_every_sec = float(flush_every_sec)

        # episode_0001 -> 1
        try:
            self.episode_index = int(self.episode.split("_")[-1])
        except Exception:
            self.episode_index = 1

        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, name="ParquetWriterV3", daemon=True)

        self._n = 0
        self._pq_writer: Optional[pq.ParquetWriter] = None
        self._last_flush = time.time()

        # online stats
        self._stats_state = RunningStats(dim=14)
        self._stats_action = RunningStats(dim=14)

        # 结束帧 done=True：用“延迟一行写入”
        self._pending_row: Optional[Dict[str, Any]] = None
        self._pending_ts: Optional[float] = None

        self._th.start()

    @staticmethod
    def _img_struct_type():
        return pa.struct([("path", pa.string()), ("bytes", pa.binary())])

    def _ensure_layout_and_meta(self):
        _ensure_dir(os.path.join(self.out_root, "meta"))
        _ensure_dir(os.path.join(self.out_root, "meta", "episodes", "chunk-000"))
        _ensure_dir(os.path.join(self.out_root, "data", "chunk-000"))
        _ensure_dir(os.path.join(self.out_root, "images", "chunk-000"))

        # meta/info.json（尽量贴近你前面那套）
        info_path = os.path.join(self.out_root, "meta", "info.json")
        if not os.path.exists(info_path):
            info = {
                "codebase_version": "v3.0",
                "robot_type": "piper_vla",
                "total_tasks": 1,
                "fps": float(self.step_hz),
                "video": False,   # 我们落盘的是逐帧 jpg/png
                "depth": True,
                "data_path": "data/chunk-000/file-000.parquet",
                # 这里的 video_key 就是列名，例如 observation.images.top
                "image_path": "images/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}/{index:05d}.{ext}",
                "features": {
                    "action": {"dtype": "float32", "shape": [14], "names": None},
                    "observation.state": {"dtype": "float32", "shape": [14], "names": None},
                    "next.done": {"dtype": "bool", "shape": [1], "names": None},
                    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                    "index": {"dtype": "int64", "shape": [1], "names": None},
                    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                    "task_index": {"dtype": "int64", "shape": [1], "names": None},
                    "chunk_index": {"dtype": "int64", "shape": [1], "names": None},
                    "observation.images.top": {"dtype": "image", "shape": [3, 480, 640], "names": ["channel", "height", "width"]},
                    "observation.images.left": {"dtype": "image", "shape": [3, 480, 640], "names": ["channel", "height", "width"]},
                    "observation.images.right": {"dtype": "image", "shape": [3, 480, 640], "names": ["channel", "height", "width"]},
                    "observation.images.top_depth": {"dtype": "image", "shape": [1, 480, 640], "names": ["channel", "height", "width"]},
                    "observation.images.left_depth": {"dtype": "image", "shape": [1, 480, 640], "names": ["channel", "height", "width"]},
                    "observation.images.right_depth": {"dtype": "image", "shape": [1, 480, 640], "names": ["channel", "height", "width"]},
                },
            }
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

        # tasks.parquet（Index 模式：index=dataset_name）
        tasks_path = os.path.join(self.out_root, "meta", "tasks.parquet")
        if not os.path.exists(tasks_path):
            tasks_df = pd.DataFrame({"task_index": [0]}, index=[self.dataset_name])
            tasks_df.index.name = None
            tasks_df.to_parquet(tasks_path)

        # parquet schema（v3）
        img_t = self._img_struct_type()
        self._schema = pa.schema([
            ("timestamp", pa.float32()),
            ("index", pa.int64()),
            ("episode_index", pa.int64()),
            ("task_index", pa.int64()),
            ("chunk_index", pa.int64()),
            ("next.done", pa.bool_()),
            ("action", pa.list_(pa.float32())),
            ("observation.state", pa.list_(pa.float32())),

            ("observation.images.top", img_t),
            ("observation.images.left", img_t),
            ("observation.images.right", img_t),
            ("observation.images.top_depth", img_t),
            ("observation.images.left_depth", img_t),
            ("observation.images.right_depth", img_t),
        ])

        out_parquet = os.path.join(self.out_root, "data", "chunk-000", "file-000.parquet")
        self._pq_writer = pq.ParquetWriter(out_parquet, self._schema, compression="zstd")
        rospy.loginfo(f"[WriterV3] parquet: {out_parquet}")

    def _img_rel(self, video_key: str, frame_index: int, ext: str) -> str:
        # images/chunk-000/<video_key>/episode_000001/00000.jpg|png
        rel = os.path.join(
            "images",
            "chunk-000",
            video_key,
            f"episode_{self.episode_index:06d}",
            f"{frame_index:05d}.{ext}",
        ).replace("\\", "/")
        return rel

    def _save_one_image(self, arr: Any, video_key: str, frame_index: int, is_depth: bool) -> Dict[str, Any]:
        if arr is None:
            return {"path": "", "bytes": None}
        if is_depth:
            ext = "png"
            rel = self._img_rel(video_key, frame_index, ext)
            abs_path = os.path.join(self.out_root, rel)
            save_depth_png16(abs_path, arr)
        else:
            ext = "jpg"
            rel = self._img_rel(video_key, frame_index, ext)
            abs_path = os.path.join(self.out_root, rel)
            save_rgb_jpg(abs_path, arr, jpg_quality=self.jpg_quality)
        return {"path": rel, "bytes": None}

    def _make_row_from_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        frame_index = int(step["step_idx"])
        ts = float(step["timestamp"])

        # state 14维（left7 + right7）
        left_q = step.get("left_joint")
        right_q = step.get("right_joint")
        if left_q is None:
            left_q = np.full((7,), np.nan, np.float32)
        if right_q is None:
            right_q = np.full((7,), np.nan, np.float32)
        state14 = np.concatenate([left_q, right_q], axis=0).astype(np.float32)

        # action：先用 state 占位（结构兼容）
        action14 = state14.copy()

        # stats
        self._stats_state.update(state14)
        self._stats_action.update(action14)

        row = {
            "timestamp": np.float32(ts),
            "index": np.int64(frame_index),
            "episode_index": np.int64(self.episode_index),
            "task_index": np.int64(0),
            "chunk_index": np.int64(0),
            "next.done": False,  # 先占位，真正最后一行在 close 时置 True
            "action": action14.tolist(),
            "observation.state": state14.tolist(),

            # RGB
            "observation.images.top": self._save_one_image(step.get("cam_top_rgb"), "observation.images.top", frame_index, is_depth=False),
            "observation.images.left": self._save_one_image(step.get("cam_left_rgb"), "observation.images.left", frame_index, is_depth=False),
            "observation.images.right": self._save_one_image(step.get("cam_right_rgb"), "observation.images.right", frame_index, is_depth=False),

            # Depth
            "observation.images.top_depth": self._save_one_image(step.get("cam_top_dep"), "observation.images.top_depth", frame_index, is_depth=True),
            "observation.images.left_depth": self._save_one_image(step.get("cam_left_dep"), "observation.images.left_depth", frame_index, is_depth=True),
            "observation.images.right_depth": self._save_one_image(step.get("cam_right_dep"), "observation.images.right_depth", frame_index, is_depth=True),
        }
        return row

    def _write_rows(self, rows: List[Dict[str, Any]]):
        if not rows:
            return
        cols = {k: [] for k in self._schema.names}
        for r in rows:
            for k in cols:
                cols[k].append(r[k])
        table = pa.Table.from_pydict(cols, schema=self._schema)
        assert self._pq_writer is not None
        self._pq_writer.write_table(table)
        self._n += len(rows)
        self._last_flush = time.time()

    def _flush_and_reopen(self):
        # 简单粗暴：关掉再打开，保证落盘
        if self._pq_writer is not None:
            self._pq_writer.close()
        self._ensure_layout_and_meta()

    def _write_meta_v3(self):
        meta_dir = os.path.join(self.out_root, "meta")
        ep_meta_dir = os.path.join(meta_dir, "episodes", "chunk-000")
        _ensure_dir(ep_meta_dir)

        # stats.json
        stats = {
            "action": self._stats_action.finalize(),
            "observation.state": self._stats_state.finalize(),
        }
        with open(os.path.join(meta_dir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        # episodes parquet（与你前面脚本风格对齐）
        episodes_meta = [{
            "episode_index": int(self.episode_index),
            "index": 0,
            "dataset_from_index": 0,
            "dataset_to_index": int(self._n),
            "tasks": [0],
            "length": int(self._n),

            "images/observation.images.top/chunk_index": 0,
            "images/observation.images.left/chunk_index": 0,
            "images/observation.images.right/chunk_index": 0,
            "images/observation.images.top_depth/chunk_index": 0,
            "images/observation.images.left_depth/chunk_index": 0,
            "images/observation.images.right_depth/chunk_index": 0,
        }]
        pd.DataFrame(episodes_meta).to_parquet(os.path.join(ep_meta_dir, "file-000.parquet"))

    def _run(self):
        self._ensure_layout_and_meta()

        buffered_rows: List[Dict[str, Any]] = []

        while (not self._stop.is_set()) and (not rospy.is_shutdown()):
            try:
                step = self.step_queue.get(timeout=0.5)
            except queue.Empty:
                if self._pq_writer and (time.time() - self._last_flush) > self.flush_every_sec:
                    # 定时 flush
                    if buffered_rows:
                        self._write_rows(buffered_rows)
                        buffered_rows.clear()
                    self._flush_and_reopen()
                continue

            # 生成 row
            row = self._make_row_from_step(step)

            # 延迟一行写入：把上一行写入（done=False），把当前行当 pending
            if self._pending_row is not None:
                buffered_rows.append(self._pending_row)

            self._pending_row = row

            # 批量写
            if len(buffered_rows) >= self.batch_rows:
                self._write_rows(buffered_rows)
                buffered_rows.clear()

        # 退出：把 pending 最后一行 done=True 写入
        if self._pending_row is not None:
            self._pending_row["next.done"] = True
            buffered_rows.append(self._pending_row)
            self._pending_row = None

        if buffered_rows:
            self._write_rows(buffered_rows)
            buffered_rows.clear()

        if self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None

        # 写 meta（stats / episodes）
        self._write_meta_v3()

    def close(self):
        self._stop.set()
        # 等 writer thread 完整收尾（保证最后一行 done=True + meta 写完）
        self._th.join(timeout=5.0)

    def stats(self) -> Dict[str, int]:
        return {"rows_written": self._n}

# ============ main ============
def main():
    rospy.init_node("fast_umi_lerobot_parquet_v3", anonymous=False)

    out_root = str(rospy.get_param("~out_root", "./lerobot_out"))
    episode = str(rospy.get_param("~episode", "episode_0001"))
    dataset_name = str(rospy.get_param("~dataset_name", os.path.basename(os.path.abspath(out_root))))

    buffer_size = int(rospy.get_param("~buffer_size", 4096))
    step_hz = float(rospy.get_param("~step_hz", 10.0))
    max_dt = float(rospy.get_param("~max_dt", 0.050))
    require_all = bool(rospy.get_param("~require_all", True))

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

    writer = LeRobotParquetWriterV3(
        out_root=out_root,
        dataset_name=dataset_name,
        episode=episode,
        step_queue=step_queue,
        step_hz=step_hz,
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
        time.sleep(0.2)

    rospy.on_shutdown(on_shutdown)

    rospy.loginfo(
        f"Started(v3). out_root={out_root} dataset_name={dataset_name} episode={episode} "
        f"step_hz={step_hz} max_dt={max_dt} require_all={require_all} stall_sec={stall_sec}"
    )
    rospy.spin()

if __name__ == "__main__":
    main()

# 运行示例：
# python3 fast_umi_lerobot_parquet_v3.py \
#   _out_root:=~/catkin_ws/recordings/lerobot_out \
#   _dataset_name:=new \
#   _episode:=episode_0001 \
#   _step_hz:=10 \
#   _max_dt:=0.05 \
#   _require_all:=false \
#   _stall_sec:=0.5
