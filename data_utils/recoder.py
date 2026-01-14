# data_collector/recorder.py
import h5py
import time
from drivers.base import ArmBase, CameraBase

class DataRecorder:
    def __init__(self, arm: ArmBase, camera: CameraBase, save_dir):
        self.arm = arm
        self.camera = camera
        self.data_buffer = []

    def step(self):
        # 核心：确保获取的是同一时刻的数据
        img = self.camera.get_image()
        state = self.robot.get_state()
        timestamp = time.time()
        
        frame = {
            "image": img,
            "state": state,
            "timestamp": timestamp,
            "action": None # 采集示教数据时，这里记录遥操作器的输入
        }
        self.data_buffer.append(frame)

    def save_to_disk(self):
        # 建议保存为HDF5格式，这是Robotics界（如SimplerEnv, Robomimic）的标准
        with h5py.File(f"{self.save_dir}/episode_0.h5", 'w') as f:
            # ... 写入逻辑 ...
            pass