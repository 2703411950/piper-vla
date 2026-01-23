import os
import json
import csv
import pandas as pd
import numpy as np
from pathlib import Path

# ⚙️ 配置区域
DATASET_ROOT = "./data/new"
FPS = 30

# ✅ 相机时间偏移量 (秒)
# 如果视频里动作慢于曲线，设为负数 (如 -0.1 表示相机滞后100ms)
CAMERA_OFFSET = -0.05

FEATURES = {
    "action": {"dtype": "float32", "shape": [14], "names": ["l_waist", "l_shoulder", "l_elbow", "l_forearm", "l_wrist_pitch", "l_wrist_roll", "l_gripper", "r_waist", "r_shoulder", "r_elbow", "r_forearm", "r_wrist_pitch", "r_wrist_roll", "r_gripper"]},
    "observation.state": {"dtype": "float32", "shape": [14], "names": ["l_waist", "l_shoulder", "l_elbow", "l_forearm", "l_wrist_pitch", "l_wrist_roll", "l_gripper", "r_waist", "r_shoulder", "r_elbow", "r_forearm", "r_wrist_pitch", "r_wrist_roll", "r_gripper"]},
}

def align_and_interpolate_7streams(arm_df, cam_df):
    """
    7流智能对齐算法
    """
    # 1. 确定 Target 时间轴 (以 Top Cam 为主)
    # 优先用 top_ts (硬件时间)，如果看起来不对劲(比如全是0)则回退到 sys_ts
    if 'top_ts' in cam_df.columns and cam_df['top_ts'].max() > 1000:
        target_ts = cam_df['top_ts'].values
        # 应用人工设置的相机延迟补偿
        target_ts = target_ts + CAMERA_OFFSET
    else:
        print("⚠️ 警告: 未检测到有效的 Top 相机硬件时间戳，回退到系统时间")
        target_ts = cam_df['sys_ts'].values

    # 2. 检查时钟域并计算 Offset
    # 我们以 arm_df['sys_timestamp'] (系统时间) 为基准，检查其他硬件时间戳是否在一个 Epoch 上
    sys_base = arm_df['sys_timestamp'].iloc[0]
    
    # 4个独立的时间轴列名
    hw_ts_cols = ['l_joint_ts', 'l_grip_ts', 'r_joint_ts', 'r_grip_ts']
    offsets = {}
    
    for col in hw_ts_cols:
        if col not in arm_df.columns:
            # 如果 CSV 里没有这一列，回退到 sys_timestamp
            offsets[col] = 0.0
            arm_df[col] = arm_df['sys_timestamp'] # 补全数据
            continue

        hw_base = arm_df[col].iloc[0]
        
        # 如果硬件时间与系统时间差距过大 (>1000秒)
        # 说明一个是 Unix Time，一个是 Uptime
        if abs(sys_base - hw_base) > 1000:
            diff = sys_base - hw_base
            offsets[col] = diff
            # print(f"   ⏱️ 时钟域修正 [{col}]: +{diff:.2f}s")
        else:
            offsets[col] = 0.0

    aligned_data = {
        'timestamp': target_ts, # 最终保存的时间戳
        'index': cam_df['frame_idx'].values,
    }
    
    # 3. 分组执行插值
    # 定义各流包含的数据列
    groups = [
        (hw_ts_cols[0], [f'state_{i}' for i in range(0, 6)]),   # 左关节
        (hw_ts_cols[1], ['state_6']),                           # 左夹爪
        (hw_ts_cols[2], [f'state_{i}' for i in range(7, 13)]),  # 右关节
        (hw_ts_cols[3], ['state_13']),                          # 右夹爪
    ]
    
    for ts_col_name, data_cols in groups:
        # 修正时间轴：原始硬件时间 + 时钟域偏移
        source_ts = arm_df[ts_col_name].values + offsets[ts_col_name]
        
        for c in data_cols:
            source_vals = arm_df[c].values
            # 核心：线性插值
            aligned_data[c] = np.interp(target_ts, source_ts, source_vals)
            
            # 同时处理 Action (假设 Action ~= State)
            act_c = c.replace('state', 'action')
            if act_c in arm_df.columns:
                src_act = arm_df[act_c].values
                aligned_data[act_c] = np.interp(target_ts, source_ts, src_act)

    return pd.DataFrame(aligned_data)

def main():
    root = Path(DATASET_ROOT)
    temp_csv_dir = root / "temp_csv"
    data_out_dir = root / "data"
    meta_dir = root / "meta"

    if not temp_csv_dir.exists():
        print("❌ 找不到 temp_csv，请先录制数据")
        return

    # 1. 扫描文件
    all_csvs = sorted(list(temp_csv_dir.glob("**/*.csv")))
    arm_csvs = [f for f in all_csvs if "_cam.csv" not in f.name]
    print(f"🔍 发现 {len(arm_csvs)} 个 episode，开始处理...")
    print(f"⏱️  应用相机延迟补偿: {CAMERA_OFFSET*1000} ms")

    episodes_meta = []
    all_qpos = [] 
    all_actions = []

    for i, arm_csv in enumerate(arm_csvs):
        chunk_name = arm_csv.parent.name
        ep_name = arm_csv.stem
        ep_idx = int(ep_name.split('_')[1])
        cam_csv = arm_csv.parent / f"{ep_name}_cam.csv"
        
        if not cam_csv.exists():
            print(f"⚠️ 跳过 {ep_name}: 缺少 _cam.csv")
            continue

        print(f"🔄 处理 [{i+1}/{len(arm_csvs)}]: {ep_name}")

        arm_df = pd.read_csv(arm_csv)
        cam_df = pd.read_csv(cam_csv)
        
        # ✅ 执行对齐
        try:
            aligned_df = align_and_interpolate_7streams(arm_df, cam_df)
        except Exception as e:
            print(f"❌ 对齐失败: {e}")
            continue
            
        length = len(aligned_df)
        
        # 提取数据用于保存
        # 重新排序列名以符合 LeRobot 标准
        act_cols = [f'action_{i}' for i in range(14)]
        obs_cols = [f'state_{i}' for i in range(14)]
        
        # 收集统计数据 (采样)
        if i % 5 == 0:
            all_actions.append(aligned_df[act_cols].values)
            all_qpos.append(aligned_df[obs_cols].values)

        # 构建 Parquet
        pq_data = {
            "timestamp": aligned_df['timestamp'].values,
            "index": aligned_df['index'].values,
            "episode_index": np.full(length, ep_idx),
            "action": list(aligned_df[act_cols].values),
            "observation.state": list(aligned_df[obs_cols].values)
        }
        
        # 保存
        out_chunk = data_out_dir / chunk_name
        out_chunk.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pq_data).to_parquet(out_chunk / f"{ep_name}.parquet", engine='pyarrow')
        
        episodes_meta.append({
            "episode_index": ep_idx,
            "tasks": ["bimanual_manipulation"],
            "length": length
        })

    # 2. 生成元数据
    print("📊 计算统计量...")
    if all_qpos:
        q_cat = np.concatenate(all_qpos, 0)
        a_cat = np.concatenate(all_actions, 0)
        stats = {
            "action": {
                "mean": a_cat.mean(0).tolist(), "std": a_cat.std(0).tolist(),
                "min": a_cat.min(0).tolist(), "max": a_cat.max(0).tolist()
            },
            "observation.state": {
                "mean": q_cat.mean(0).tolist(), "std": q_cat.std(0).tolist(),
                "min": q_cat.min(0).tolist(), "max": q_cat.max(0).tolist()
            }
        }
    else: stats = {}
    
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "stats.json", 'w') as f: json.dump(stats, f, indent=4)

    info = {
        "codebase_version": "v2.0",
        "fps": FPS,
        "robot_type": "piper_vla",
        "features": FEATURES,
        "video": True,
        "depth": True
    }
    with open(meta_dir / "info.json", 'w') as f: json.dump(info, f, indent=4)

    with open(meta_dir / "episodes.jsonl", 'w') as f:
        for ep in episodes_meta: f.write(json.dumps(ep) + "\n")

    print(f"✅ 处理完成！数据集根目录: {DATASET_ROOT}")

if __name__ == "__main__":
    main()