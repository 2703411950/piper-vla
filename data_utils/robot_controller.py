import time
import logging
import threading
import numpy as np
from collections import deque
from copy import deepcopy

logger = logging.getLogger(__name__)

class RobotController:
    def __init__(self, 
                 left_arm=None, right_arm=None, 
                 main_cam=None, left_cam=None, right_cam=None, 
                 arm_buffer_size=400,  # 200Hz * 2s = 400
                 cam_buffer_size=60):  # 30Hz * 2s = 60
        
        self.arms = {'left': left_arm, 'right': right_arm}
        self.cams = {'main': main_cam, 'left': left_cam, 'right': right_cam}
        
        # --- 数据缓冲区设计 ---
        
        # 1. 机械臂 Buffer (需要根据 Main Cam 时间回溯查找)
        self._arm_buffers = {
            'left': deque(maxlen=arm_buffer_size),
            'right': deque(maxlen=arm_buffer_size)
        }
        
        # 2. 副相机 Buffer (左/右相机也需要回溯查找)
        self._side_cam_buffers = {
            'left': deque(maxlen=cam_buffer_size),
            'right': deque(maxlen=cam_buffer_size)
        }
        
        # 3. 主相机 (仅保留最新一帧，作为 Anchor)
        self._latest_main_cam = None

        self._lock = threading.Lock()
        self._running = False
        self._threads = []

    def start(self):
        self._running = True
        
        # 启动所有传感器线程
        # 1. 机械臂线程
        for name, driver in self.arms.items():
            t = threading.Thread(target=self._arm_worker, args=(name, driver), daemon=True)
            t.start()
            self._threads.append(t)
            
        # 2. 副相机线程
        for name in ['left', 'right']:
            t = threading.Thread(target=self._cam_worker_buffered, args=(name, self.cams[name]), daemon=True)
            t.start()
            self._threads.append(t)
            
        # 3. 主相机线程 (逻辑不同，单独启动)
        t_main = threading.Thread(target=self._cam_worker_latest, args=(self.cams['main'],), daemon=True)
        t_main.start()
        self._threads.append(t_main)
            
        logger.info("[RobotController] Sync System Started. Waiting for buffers fill...")
        time.sleep(1.0) 

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join()

    # --- Worker: 机械臂 (存入 Buffer) ---
    def _arm_worker(self, name, driver):
        while self._running:
            try:
                # 获取原始复杂字典
                raw_data = driver.get_state()
                
                # 提取 joint 的时间戳用于对齐 (根据你的需求)
                ts = raw_data['joint']['time_stamp']
                
                with self._lock:
                    self._arm_buffers[name].append((ts, raw_data))
                
                time.sleep(0.002) # ~500Hz check, 实际受限于 driver IO
            except Exception as e:
                logger.error(f"[Error] Arm {name}: {e}")
                time.sleep(0.1)

    # --- Worker: 副相机 (存入 Buffer) ---
    def _cam_worker_buffered(self, name, driver):
        while self._running:
            try:
                # {'color_img': ..., 'depth_img': ..., 'timestamp': ...}
                data = driver.get_data()
                ts = data['timestamp']
                
                with self._lock:
                    self._side_cam_buffers[name].append((ts, data))
                
                # 相机通常阻塞，不需要 sleep
            except Exception as e:
                logger.error(f"[Error] Side Cam {name}: {e}")
                time.sleep(0.1)

    # --- Worker: 主相机 (只更替最新变量) ---
    def _cam_worker_latest(self, driver):
        while self._running:
            try:
                data = driver.get_data()
                # 不需要 Buffer，直接覆盖
                with self._lock:
                    self._latest_main_cam = data
            except Exception as e:
                logger.error(f"[Error] Main Cam: {e}")
                time.sleep(0.1)

    # --- 核心对齐算法 ---
    def _find_closest_data(self, buffer, target_ts, max_tolerance=0.1):
        """
        通用查找函数：在 Buffer 中找时间戳最接近 target_ts 的数据
        Buffer item 格式: (timestamp, data_content)
        """
        if not buffer:
            return None
            
        # 1. 寻找时间差最小的记录
        # 注意：这里会遍历整个 buffer (len < 400)，速度很快
        closest_record = min(buffer, key=lambda x: abs(x[0] - target_ts))
        
        ts_found, data_found = closest_record
        
        # 2. 检查时间偏差
        delta = abs(ts_found - target_ts)
        if delta > max_tolerance:
            # 如果偏差超过 100ms，说明该传感器数据严重滞后或丢失
            logger.warning(f"[Sync Warning] Lag {delta*1000:.1f}ms found.")
            # 策略：即使延迟也返回数据，比返回 None 强，或者由上层决定
            pass 
            
        return data_found

    def _parse_arm_data(self, raw_data):
        """从复杂的 Arm 字典中提取 joint 和 gripper 数据"""
        if raw_data is None:
            return None
        return {
            'joint_deg': raw_data['joint']['deg'],
            'joint_ts': raw_data['joint']['time_stamp'],
            'gripper_mm': raw_data['gripper']['stroke_mm'],
            'gripper_ts': raw_data['gripper']['time_stamp']
        }

    def collect_data(self):
        """
        【主接口】
        1. 获取 Main Cam 最新帧 -> 确定 Target Timestamp
        2. 去 Left/Right Cam Buffer 找对齐帧
        3. 去 Left/Right Arm Buffer 找对齐帧
        4. 打包返回
        """
        # 1. 获取锚点 (Anchor)
        with self._lock:
            if self._latest_main_cam is None:
                return None # 主相机还没准备好
            
            # 浅拷贝引用，尽快释放锁
            main_cam_data = self._latest_main_cam
            
            # 快照所有 Buffers (转 list 以便安全遍历)
            l_cam_buf = list(self._side_cam_buffers['left'])
            r_cam_buf = list(self._side_cam_buffers['right'])
            l_arm_buf = list(self._arm_buffers['left'])
            r_arm_buf = list(self._arm_buffers['right'])

        # 确定基准时间
        anchor_ts = main_cam_data['timestamp']

        # 2. 对齐副相机
        l_cam_data = self._find_closest_data(l_cam_buf, anchor_ts)
        r_cam_data = self._find_closest_data(r_cam_buf, anchor_ts)

        # 3. 对齐机械臂
        raw_l_arm = self._find_closest_data(l_arm_buf, anchor_ts)
        raw_r_arm = self._find_closest_data(r_arm_buf, anchor_ts)

        # 检查是否所有数据都找到了 (可选：如果缺数据是否容忍)
        if None in [l_cam_data, r_cam_data, raw_l_arm, raw_r_arm]:
            logger.info("Waiting for sync of all sensors...")
            return None

        # 4. 解析机械臂数据 (提取 deg 和 stroke)
        l_arm_feat = self._parse_arm_data(raw_l_arm)
        r_arm_feat = self._parse_arm_data(raw_r_arm)

        # 5. 组装最终格式
        frame_data = {
            'timestamp': anchor_ts,  # 全局统一使用 Main Cam 时间
            
            # 状态 (解析后的干净数据)
            'state': {
                'left': l_arm_feat,
                'right': r_arm_feat
            },
            
            # 图像 (直接传 Numpy)
            'rgb_image': {
                'main': main_cam_data['color_img'],
                'left': l_cam_data['color_img'],
                'right': r_cam_data['color_img']
            },
            'depth_image': {
                'main': main_cam_data['depth_img'],
                'left': l_cam_data['depth_img'],
                'right': r_cam_data['depth_img']
            },
            
            'instruction': " ", # 预留
            
            # 辅助：QPos 拼接 (14维或16维向量，方便模型输入)
            # 顺序: [Left Joint, Left Gripper, Right Joint, Right Gripper]
            # 注意：gripper_mm 是一维标量，需要 expand 或者 [] 包装
            'qpos': np.concatenate([
                np.array(l_arm_feat['joint_deg']),
                np.array([l_arm_feat['gripper_mm']]),
                np.array(r_arm_feat['joint_deg']),
                np.array([r_arm_feat['gripper_mm']])
            ])
        }

        return frame_data
        

    def collect_mock_data(self):
        """
        【Mock 模式】
        绕过真实硬件，直接返回随机生成的伪数据，保持数据结构完全一致。
        """
        # ----------------配置项----------------
        IMG_H, IMG_W = 480, 640  # 假设的分辨率
        ARM_DOF = 6              # 假设机械臂自由度 (例如 UR5 或 xArm6)
        # -------------------------------------

        # 1. 生成基准时间 (模拟 Main Cam 时间戳)
        anchor_ts = time.time()

        # 2. 模拟机械臂数据 (随机生成关节角度和夹爪开度)
        # 假设关节范围 -1.0 到 1.0，夹爪范围 0 到 100mm
        l_arm_feat = {
            'joint_deg': np.random.uniform(-1.0, 1.0, size=(ARM_DOF,)).tolist(),
            'gripper_mm': np.random.uniform(0, 100)
        }
        r_arm_feat = {
            'joint_deg': np.random.uniform(-1.0, 1.0, size=(ARM_DOF,)).tolist(),
            'gripper_mm': np.random.uniform(0, 100)
        }

        # 3. 模拟图像数据 (生成随机噪声图)
        # RGB: uint8 [0, 255], 形状 (H, W, 3)
        mock_rgb = np.random.randint(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8)
        
        # Depth: float 或 uint16, 形状 (H, W)
        mock_depth = np.random.rand(IMG_H, IMG_W).astype(np.float32)

        # 4. 组装最终格式 (与原代码完全一致)
        frame_data = {
            'timestamp': anchor_ts,  # 模拟的时间戳
            
            # 状态
            'state': {
                'left': l_arm_feat,
                'right': r_arm_feat
            },
            
            # 图像 (为了演示，所有相机都返回相同的随机图，实际可按需生成不同的)
            'rgb_image': {
                'main': mock_rgb.copy(),
                'left': mock_rgb.copy(),
                'right': mock_rgb.copy()
            },
            'depth_image': {
                'main': mock_depth.copy(),
                'left': mock_depth.copy(),
                'right': mock_depth.copy()
            },
            
            'instruction': "mock instruction", # 模拟指令
            
            # 辅助：QPos 拼接 (保持原有逻辑)
            # 顺序: [Left Joint, Left Gripper, Right Joint, Right Gripper]
            'qpos': np.concatenate([
                np.array(l_arm_feat['joint_deg']),
                np.array([l_arm_feat['gripper_mm']]),
                np.array(r_arm_feat['joint_deg']),
                np.array([r_arm_feat['gripper_mm']])
            ])
        }

        # 模拟实际采集的耗时 (可选，例如 sleep 0.03s 模拟 30fps)
        # time.sleep(0.033) 

        return frame_data


    # def execute_action_chunk(self, result):
    #     """
    #     :param control_frequency: 模型训练时的控制频率 (例如 ACT 通常是 50Hz, OpenVLA 是 5-10Hz)
    #     """
    #     actions = result['action']

    #     # 循环执行每一行
    #     for i, action_step in enumerate(actions):
    #         logger.info(f"[RobotController] Executing action step {i+1}/{len(actions)}")
    #         # self.execute_action(action_step)
    #         start = time.time()
    #         self.arms['right'].execute_action(action_step)
    #         end = time.time()
    #         print(f"exection cost : {end - start}")
    #         time.sleep(1/30)
    def execute_action_chunk(self, result, smoothing_alpha=0.7):
        """
        执行动作序列，包含精准计时和平滑滤波
        :param smoothing_alpha: 平滑系数 (0~1)，越大越接近原始值，越小越平滑但有滞后。推荐 0.5-0.8
        """
        actions = result['action']
        
        # 假设控制频率为 30Hz (根据你的 sleep(1/30) 推断)
        # 如果模型是 50Hz 训练的，请改为 1.0/50.0
        dt = 1.0 / 30.0 
        
        # 精准计时的基准时间
        next_execution_time = time.time()
        
        # 记录上一次的动作，用于平滑
        if not hasattr(self, '_last_executed_action'):
            self._last_executed_action = None

        for i, raw_action in enumerate(actions):
            # --- 1. 动作平滑 (EMA Filter) ---
            if self._last_executed_action is not None:
                # 简单滤波：当前执行 = alpha * 新指令 + (1-alpha) * 上次指令
                # 注意：raw_action 是 numpy array 或 list
                current_action = np.array(raw_action) * smoothing_alpha + \
                                 np.array(self._last_executed_action) * (1 - smoothing_alpha)
            else:
                current_action = raw_action
            
            # 更新历史记录
            self._last_executed_action = current_action
            
            # --- 2. 执行动作 ---
            # 这里的 execute_action 已经是我们优化过的非阻塞版本
            self.arms['right'].execute_action(current_action)
            
            # 左臂逻辑同理，如果需要的话：
            # if self.arms['left']: self.arms['left'].execute_action(...)

            # --- 3. 精准休眠 (Busy wait 或 sleep 修正) ---
            next_execution_time += dt
            time_to_sleep = next_execution_time - time.time()
            
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            else:
                # 如果代码执行太慢，超过了 dt，就不要 sleep 了，并记录警告
                # logger.warning(f"Control loop lagging by {-time_to_sleep*1000:.2f}ms")
                pass
    


if __name__ == "__main__":
    pass

