# drivers/base.py
from abc import ABC, abstractmethod

class ArmBase(ABC):
    @abstractmethod
    def get_state(self):
        """返回标准化的字典，如 {'joint_pos': [...], 'ee_pose': [...]}"""
        pass

    @abstractmethod
    def execute_action(self, action):
        """执行动作，action通常是目标位姿或关节速度"""
        pass

class CameraBase(ABC):
    @abstractmethod
    def connect(self):
        """连接并初始化摄像头"""
        pass

    @abstractmethod
    def get_data(self):
        """
        获取同步的图像数据
        
        Returns:
            dict: 包含以下键值的字典 (如果获取失败返回 None)
            {
                'color_img': np.ndarray,  # (H, W, 3) BGR格式
                'depth_img': np.ndarray,  # (H, W) 原始深度数据(mm)
                'timestamp': float        # 时间戳(秒)
            }
        """
        pass

    @abstractmethod
    def close(self):
        """释放摄像头资源"""
        pass