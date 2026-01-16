import time
import threading
import numpy as np
from collections import deque
from copy import deepcopy
from drivers.base import ArmBase, CameraBase

class RobotController:
    def __init__(self, arm: ArmBase, camera: CameraBase, buffer_size=200):
        """
        :param buffer_size: 机械臂历史数据缓存长度。
                            200Hz下，200长度意味着缓存最近1秒的数据，足够匹配对齐。
        """
        self.arm = arm
        self.camera = camera
        
        # --- 共享数据区 (需加锁保护) ---
        self._lock = threading.Lock()
        self._running = False
        
        # 机械臂历史队列：存储元组 (timestamp, state)
        # deque 会自动丢弃最旧的数据，保持固定长度
        self._arm_buffer = deque(maxlen=buffer_size) 
        
        # 相机最新数据：存储 (timestamp, rgb, depth)
        self._latest_camera_data = None 

    def start(self):
        """启动后台采集线程"""
        self._running = True
        
        # 启动机械臂采集线程 (高频)
        self.arm_thread = threading.Thread(target=self._arm_worker, daemon=True)
        self.arm_thread.start()
        
        # 启动相机采集线程 (低频)
        self.cam_thread = threading.Thread(target=self._cam_worker, daemon=True)
        self.cam_thread.start()
        
        print("[Controller] Sensor threads started.")
        # 等待几秒让数据填满缓冲区
        time.sleep(1.0)

    def stop(self):
        self._running = False
        self.arm_thread.join()
        self.cam_thread.join()

    def _arm_worker(self):
        """
        机械臂后台线程：200Hz 循环
        """
        period = 1.0 / 200.0  # 5ms
        while self._running:
            start_time = time.time()
            
            # 1. 获取状态
            state = self.arm.get_state()
            ts = time.time() # 记录获取时刻的时间戳
            
            # 2. 存入缓冲区
            with self._lock:
                self._arm_buffer.append((ts, state))
            
            # 3. 频率控制 (扣除执行时间，保持精确的200Hz)
            elapsed = time.time() - start_time
            sleep_time = max(0, period - elapsed)
            time.sleep(sleep_time)

    def _cam_worker(self):
        """
        相机后台线程：30Hz 循环 (或由硬件阻塞决定)
        """
        while self._running:
            # 相机通常是阻塞的 (wait_for_frames)，所以不需要手动 sleep
            # 如果是非阻塞SDK，需要限制频率
            
            # 1. 获取图像
            rgb = self.camera.get_rgb_image()
            depth = self.camera.get_depth_image()
            ts = time.time() # 图像捕获时刻
            
            # 2. 更新最新帧
            with self._lock:
                self._latest_camera_data = (ts, rgb, depth)

    def _find_closest_arm_state(self, target_timestamp):
        """
        核心算法：在历史队列中找到时间戳最接近 target_timestamp 的状态
        """
        with self._lock:
            # 这是一个浅拷贝，为了不阻塞写入线程，尽快释放锁
            # list(deque) 稍微耗时，但在几百个元素规模下是微秒级的
            buffer_snapshot = list(self._arm_buffer)

        if not buffer_snapshot:
            return None

        # 寻找时间差最小的帧
        # 逻辑：min(iterable, key=func)
        closest_record = min(buffer_snapshot, key=lambda x: abs(x[0] - target_timestamp))
        
        # 如果误差太大 (比如超过 50ms)，说明系统卡顿或没同步上
        time_diff = abs(closest_record[0] - target_timestamp)
        if time_diff > 0.05: 
            print(f"Warning: Time sync lag large: {time_diff*1000:.2f}ms")
            
        return closest_record[1] # 返回 state

    def collect_data(self):
        """
        推理主循环调用的接口：获取当前“对齐后”的一帧数据
        """
        # 1. 取出最新的图像
        with self._lock:
            if self._latest_camera_data is None:
                print("Waiting for camera...")
                return None
            cam_ts, rgb, depth = self._latest_camera_data

        # 2. 【关键】根据图像的时间戳，去历史里找对应的机械臂状态
        aligned_state = self._find_closest_arm_state(cam_ts)
        
        if aligned_state is None:
            return None

        # 3. 组装
        frame_data = {
            'timestamp': cam_ts,       # 统一使用图像的时间戳作为本帧时间
            'state': aligned_state,    # 这是最接近图像拍摄时刻的机械臂状态
            'rgb_image': rgb,
            'depth_image': depth,
            'instruction': ""
        }
        
        return frame_data

    def execute_action(self, action):
        """执行动作不需要复杂的同步，直接下发即可"""
        self.arm.execute_action(action)


if __name__ == "__main__":
    rc = RobotController()
    rc.start()