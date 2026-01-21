import h5py
import numpy as np
import os
import argparse
from pathlib import Path
from PIL import Image

# 导入路径修正
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

def convert_aloha_to_lerobot(raw_dir, local_dir, repo_id, fps=30):
    raw_dir = Path(raw_dir)
    local_dir = Path(local_dir)
    
    episode_files = sorted([f for f in raw_dir.glob("episode_*.h5")])
    if not episode_files:
        print(f"❌ 未在 {raw_dir} 找到 .h5 文件")
        return

    print(f"🔍 发现 {len(episode_files)} 个 episode，准备转换...")

    # ... (Features 定义部分不用变) ...
    features = {
        "action": {"dtype": "float32", "shape": (14,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
        "observation.images.top": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channel"]},
        "observation.images.left": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channel"]},
        "observation.images.right": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channel"]},
        "observation.images.top_depth": {"dtype": "image", "shape": (480, 640), "names": ["height", "width"]},
        "observation.images.left_depth": {"dtype": "image", "shape": (480, 640), "names": ["height", "width"]},
        "observation.images.right_depth": {"dtype": "image", "shape": (480, 640), "names": ["height", "width"]}
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id, fps=fps, root=local_dir, features=features,
        use_videos=True, image_writer_processes=4 # 稍微降低并发数以省内存
    )

    for ep_idx, file_path in enumerate(episode_files):
        print(f"🔄 [{ep_idx+1}/{len(episode_files)}] 处理: {file_path.name}")
        
        # ✅ 关键修改 1: 使用 'rdcc_nbytes' 优化 HDF5 缓存
        with h5py.File(file_path, 'r', rdcc_nbytes=1024*1024*4) as f:
            
            # ✅ 关键修改 2: 不要加 [:] !
            # 不加 [:]，变量只是一个指向硬盘文件的指针，不占用内存
            actions = f['action']
            states = f['observations/qpos']
            
            img_top = f['observations/images/top']
            img_left = f['observations/images/left']
            img_right = f['observations/images/right']

            dep_top_raw = f['observations/images/top_depth']
            dep_left_raw = f['observations/images/left_depth']
            dep_right_raw = f['observations/images/right_depth']

            # ✅ 关键修改 3: 流式生成 PIL 对象
            # 我们不先读取 numpy 数组，而是直接从 hdf5 指针里逐帧读
            def to_pil_list_lazy(hdf5_dataset):
                pil_list = []
                # 这里的 frame 是每次循环从硬盘读出来的，用完即扔，不会堆积内存
                for i in range(len(hdf5_dataset)):
                    frame = hdf5_dataset[i] # 只读这一帧
                    img = Image.fromarray(frame, mode='I;16') 
                    pil_list.append(img)
                    
                    # 简单的进度打印，防止以为卡死
                    if i % 100 == 0:
                        print(f"\r   - 深度图转换进度: {i}/{len(hdf5_dataset)}", end="")
                print("") # 换行
                return pil_list
            
            # 注意：LeRobot 的 dataset.add_episode 目前还是需要传入完整列表
            # 但通过上面的 lazy 读取，我们避免了 "Numpy大数组 + PIL大列表" 同时存在的情况
            # 内存占用会减少一半左右。
            
            episode_dict = {
                "action": actions[:], # 这种小数据可以直接读入内存
                "observation.state": states[:],
                
                # RGB 传 hdf5 dataset 对象试试，如果不兼容再改回 [:]
                # 通常 LeRobot 需要 numpy，所以这里 RGB 可能还得读入，但深度图是大头
                "observation.images.top": img_top[:], 
                "observation.images.left": img_left[:],
                "observation.images.right": img_right[:],
                
                # 深度图使用优化后的生成器
                "observation.images.top_depth": to_pil_list_lazy(dep_top_raw),
                "observation.images.left_depth": to_pil_list_lazy(dep_left_raw),
                "observation.images.right_depth": to_pil_list_lazy(dep_right_raw),
            }
            
            dataset.add_episode(episode_dict)
            
            # ✅ 显式清理内存
            del episode_dict
            import gc
            gc.collect()

    print("💾 正在整合数据...")
    dataset.consolidate()
    print(f"✅ 转换完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="./data/task_bimanual", help="原始 HDF5 文件夹")
    parser.add_argument("--out_dir", type=str, default="./lerobot_data", help="输出文件夹")
    parser.add_argument("--name", type=str, default="piper_bimanual_depth", help="数据集名称")
    args = parser.parse_args()

    convert_aloha_to_lerobot(args.raw_dir, args.out_dir, args.name)