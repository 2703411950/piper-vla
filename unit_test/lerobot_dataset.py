import numpy as np
from pathlib import Path
import shutil
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 1. 特征定义
features = {
    "observation.images.main": {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]},
    "observation.images.wrist": {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]},
    "observation.state": {"dtype": "float32", "shape": (7,), "names": [f"j{i}" for i in range(7)]},
    "action": {"dtype": "float32", "shape": (7,), "names": [f"a{i}" for i in range(7)]},
}

# 2. 路径处理
# 注意：LeRobot 内部会自动处理 repo_id，这里我们直接把 root 指向我们想要的文件夹
dataset_path = Path("/root/workspace/cyy/lerobot-piper-data/data/test1")

if dataset_path.exists():
    shutil.rmtree(dataset_path)

# 3. 创建数据集 (确保 dataset_path 这一层目前不存在)
dataset = LeRobotDataset.create(
    repo_id="test1", 
    fps=30,
    features=features,
    root=dataset_path, 
    use_videos=True,
)

# 4. 模拟生成
try:
    for ep_idx in range(1):
        print(f"模拟录制 Episode {ep_idx}...")
        for _ in range(30): 
            # 关键点：强制转换数据格式
            state_data = np.random.randn(7).astype(np.float32).reshape(7) # 显式指定 shape
            action_data = np.random.randn(7).astype(np.float32).reshape(7)

            frame = {
                "observation.images.mainrgb": np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
                "observation.images.maindepth": np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
                "observation.images.leftwristrgb": np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
                "observation.images.rightwristrgb": np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
                "observation.images.wristdepth": np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
                "observation.state": state_data,
                "action": action_data,
                "task": "mock task",
            }

            # 调试：打印一下进入 add_frame 前的真实 shape
            # print(f"State shape: {frame['observation.state'].shape}") 

            dataset.add_frame(frame)
        dataset.save_episode()
finally:
    dataset.finalize()

print(f"成功！数据集已保存在: {dataset_path}")