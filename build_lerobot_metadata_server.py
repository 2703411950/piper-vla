import os
import json
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
import cv2

# =============================================================================
# ⚙️ 全局配置
# =============================================================================

# 👇👇👇 数据集路径配置 👇👇👇
DATASET_FOLDER_NAME = "datasets/new" 

# 自动计算绝对路径
ABS_DATASET_ROOT = (Path.cwd().parent / DATASET_FOLDER_NAME).resolve()
DATASET_ROOT = str(ABS_DATASET_ROOT)

# ✅✅✅ 核心修改：提取数据集名字作为 Task 描述
# 例如: "datasets/new" -> "new"
DATASET_NAME_STR = Path(DATASET_FOLDER_NAME).name 
print(f"📍 锁定数据集绝对路径: {ABS_DATASET_ROOT}")
print(f"📝 设定任务名称 (Task Name): '{DATASET_NAME_STR}'")

FPS = 30
CAMERA_OFFSET = -0.08
IMAGE_FILENAME_FORMAT = "{index:05d}.png"

# 相机配置
CAMERA_CONFIG = [
    {"name": "observation.images.top",   "type": "video", "width": 640, "height": 480},
    {"name": "observation.images.left",  "type": "video", "width": 640, "height": 480},
    {"name": "observation.images.right", "type": "video", "width": 640, "height": 480},
    {"name": "observation.images.top_depth",   "type": "image", "width": 640, "height": 480},
    {"name": "observation.images.left_depth",  "type": "image", "width": 640, "height": 480},
    {"name": "observation.images.right_depth", "type": "image", "width": 640, "height": 480},
]

FEATURES = {
    "action": {"dtype": "float32", "shape": [14], "names": ["l_waist", "l_shoulder", "l_elbow", "l_forearm", "l_wrist_pitch", "l_wrist_roll", "l_gripper", "r_waist", "r_shoulder", "r_elbow", "r_forearm", "r_wrist_pitch", "r_wrist_roll", "r_gripper"]},
    "observation.state": {"dtype": "float32", "shape": [14], "names": ["l_waist", "l_shoulder", "l_elbow", "l_forearm", "l_wrist_pitch", "l_wrist_roll", "l_gripper", "r_waist", "r_shoulder", "r_elbow", "r_forearm", "r_wrist_pitch", "r_wrist_roll", "r_gripper"]},
    "next.done": {"dtype": "bool", "shape": [1], "names": None},
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
    "chunk_index": {"dtype": "int64", "shape": [1], "names": None}
}

def align_time(arm_df, cam_df):
    target_ts_abs = cam_df['sys_ts'].values + CAMERA_OFFSET
    source_ts_abs = arm_df['sys_timestamp'].values
    frames_raw = cam_df['frame_idx'].values
    frames_zero_based = frames_raw - frames_raw[0] 
    relative_ts = frames_zero_based / FPS
    aligned = {'timestamp': relative_ts, 'index': frames_zero_based}
    cols = [f'state_{i}' for i in range(14)] + [f'action_{i}' for i in range(14)]
    for c in cols:
        if c in arm_df.columns:
            aligned[c] = np.interp(target_ts_abs, source_ts_abs, arm_df[c].values)
    dones = np.zeros(len(relative_ts), dtype=bool)
    dones[-1] = True 
    aligned['next.done'] = dones
    return pd.DataFrame(aligned)

def calculate_stats(df):
    print("🧮 正在计算真实统计量...")
    stats = {}
    target_keys = ["action", "observation.state"]
    for key in target_keys:
        data_stack = np.vstack(df[key].values)
        stats[key] = {
            "mean": data_stack.mean(axis=0).tolist(),
            "std": data_stack.std(axis=0).tolist(),
            "min": data_stack.min(axis=0).tolist(),
            "max": data_stack.max(axis=0).tolist()
        }
    return stats

def main():
    root = Path(DATASET_ROOT)
    meta_dir = root / "meta"
    data_dir = root / "data"
    
    final_features = FEATURES.copy()
    for cam in CAMERA_CONFIG:
        channels = 1 if cam['type'] == 'image' else 3
        final_features[cam['name']] = {
            "dtype": cam['type'],
            "shape": [channels, cam['height'], cam['width']],
            "names": ["channel", "height", "width"]
        }

    if meta_dir.exists(): shutil.rmtree(meta_dir)
    if data_dir.exists(): shutil.rmtree(data_dir)
    meta_dir.mkdir(parents=True)
    
    csv_root = root / "temp_csv"
    arm_csvs = sorted([f for f in csv_root.glob("**/*.csv") if "_cam" not in f.name])
    
    print(f"📦 开始处理 {len(arm_csvs)} 个 Episode (Server Mode)...")
    
    all_frames_data = []
    episodes_meta = []
    total_frames = 0
    
    for i, arm_csv in enumerate(arm_csvs):
        ep_name = arm_csv.stem
        ep_idx = int(ep_name.split('_')[1])
        cam_csv = arm_csv.parent / f"{ep_name}_cam.csv"
        
        try: media_chunk_idx = int(arm_csv.parent.name.split('-')[-1])
        except: media_chunk_idx = 0

        if not cam_csv.exists(): continue
        print(f"\r处理进度: {i+1}/{len(arm_csvs)}", end="")
        
        try:
            arm_df = pd.read_csv(arm_csv)
            cam_df = pd.read_csv(cam_csv)
            df = align_time(arm_df, cam_df)
        except Exception as e:
            print(f"\n❌ {ep_name} 对齐失败: {e}")
            continue
        
        length = len(df)
        
        # A. Robot Data
        chunk_data = {
            "timestamp": df['timestamp'].astype(np.float32),
            "index": df['index'].astype(np.int64),
            "episode_index": np.full(length, ep_idx, dtype=np.int64),
            "task_index": np.full(length, 0, dtype=np.int64),
            "chunk_index": np.full(length, media_chunk_idx, dtype=np.int64),
            "action": list(df[[f'action_{x}' for x in range(14)]].values.astype(np.float32)),
            "observation.state": list(df[[f'state_{x}' for x in range(14)]].values.astype(np.float32)),
            "next.done": df['next.done'].values
        }
        
        # 写入 Struct 格式图片路径
        for cam in CAMERA_CONFIG:
            if cam['type'] == 'image':
                image_dicts = []
                for frame_idx in df['index'].values: 
                    fname = IMAGE_FILENAME_FORMAT.format(index=frame_idx)
                    path_str = f"{ABS_DATASET_ROOT}/images/chunk-{media_chunk_idx:03d}/{cam['name']}/episode_{ep_idx:06d}/{fname}"
                    image_dicts.append({"path": path_str, "bytes": None})
                chunk_data[cam['name']] = image_dicts

        all_frames_data.append(pd.DataFrame(chunk_data))
        
        # B. Metadata
        ep_meta = {
            "episode_index": ep_idx,
            "index": total_frames,
            "dataset_from_index": total_frames,
            "dataset_to_index": total_frames + length,
            "tasks": [0],
            "length": length
        }
        
        for cam in CAMERA_CONFIG:
            key_type = "videos" if cam['type'] == 'video' else "images"
            ep_meta[f"{key_type}/{cam['name']}/chunk_index"] = media_chunk_idx
            if cam['type'] == 'video':
                ep_meta[f"{key_type}/{cam['name']}/file_index"] = ep_idx
                ep_meta[f"{key_type}/{cam['name']}/from_timestamp"] = 0.0
                ep_meta[f"{key_type}/{cam['name']}/to_timestamp"] = length / FPS
        
        episodes_meta.append(ep_meta)
        total_frames += length

    print("\n💾 保存数据...")
    if not all_frames_data:
        print("❌ 错误: 没有处理任何数据！请检查路径是否正确。")
        return

    full_df = pd.concat(all_frames_data, ignore_index=True)
    data_chunk_dir = data_dir / "chunk-000"
    data_chunk_dir.mkdir(parents=True)
    full_df.to_parquet(data_chunk_dir / "file-000.parquet", engine='pyarrow')
    
    real_stats = calculate_stats(full_df)
    with open(meta_dir / "stats.json", 'w') as f: json.dump(real_stats, f, indent=4)
    
    info = {
        "codebase_version": "v3.0",
        "robot_type": "piper_vla",
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": 1,
        "fps": FPS,
        "video": True,
        "depth": True,
        "data_path": "data/chunk-000/file-000.parquet",
        "video_path": "videos/chunk-{chunk_index:03d}/{video_key}/episode_{file_index:06d}.mp4",
        "image_path": f"images/chunk-{{chunk_index:03d}}/{{video_key}}/episode_{{episode_index:06d}}/{IMAGE_FILENAME_FORMAT}",
        "features": final_features
    }
    with open(meta_dir / "info.json", 'w') as f: json.dump(info, f, indent=4)
    
    # ✅✅✅ 核心修改：tasks.parquet
    # 同时写入 'task' 和 'language_instruction' 字段，防止命名冲突
    tasks_df = pd.DataFrame([{
        "task_index": 0, 
        "task": DATASET_NAME_STR,              # 例如 "new"
        "language_instruction": DATASET_NAME_STR # 例如 "new"
    }])
    tasks_df.to_parquet(meta_dir / "tasks.parquet")
    
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    ep_meta_dir.mkdir(parents=True)
    pd.DataFrame(episodes_meta).to_parquet(ep_meta_dir / "file-000.parquet")
    
    print(f"🎉 构建完成！任务名称已设为: '{DATASET_NAME_STR}'")

if __name__ == "__main__":
    main()