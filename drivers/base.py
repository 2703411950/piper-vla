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
    def get_rgb_image(self):
        """返回标准numpy array (H, W, C)"""
        pass

    @abstractmethod
    def get_depth_image(self):
        """返回标准numpy array (H, W, C)"""
        pass