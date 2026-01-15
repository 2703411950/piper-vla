import time
import numpy as np
from drivers.base import ArmBase, CameraBase

class RobotController:
    def __init__(self, arm: ArmBase, camera: CameraBase):
        """
        初始化数据收集器
        """
        self.arm = arm
        self.camera = camera

    def collect_data(self):
        """
        从硬件获取数据，打包成原生 Python/Numpy 对象
        :return: 包含原始数据的字典 (不要转 JSON string)
        """
        # 1. 获取时间戳 (尽量在读取硬件前记录，或取硬件返回的硬件时间戳)
        timestamp = time.time()

        # 2. 获取硬件数据
        # 假设 arm.get_state() 已经在 driver 层处理好，返回的是字典或 Dataclass
        state = self.arm.get_state()
        
        # 获取图像 (保持 numpy 格式，不要 tolist!)
        rgb_image = self.camera.get_rgb_image()     # Expected: (H, W, 3) np.uint8
        depth_image = self.camera.get_depth_image() # Expected: (H, W) np.uint16

        # 3. 组装数据包
        # 这里的数据结构要和 InferenceClient.predict 入参对应
        frame_data = {
            'timestamp': timestamp,
            'state': state,          
            'rgb_image': rgb_image,  # 直接传 numpy 数组
            'depth_image': depth_image,
            'instruction': ""        # 预留给后续的语言指令
        }

        return frame_data
    
    def execute_action(self, action):
        """
        执行动作
        :param action: 来自模型推理的动作指令 (通常是 numpy 数组)
        """
        self.arm.execute_action(action)