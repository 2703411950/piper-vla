import h5py
import time
import logging
import numpy as np
import os
from drivers.camera import RealSenseCamera

logger = logging.getLogger(__name__)

CAMERA_CONFIG = {
    "top":   "151222071331",
    "right": "152122078363",
    "left": "213622075557"
}

class DataRecorder:
    def __init__(self, left_arm, right_arm, save_dir="./data", fps=30):
        self.left_arm = left_arm
        self.right_arm = right_arm
        self.save_dir = save_dir
        self.fps = fps
        self.sync_threshold = 1.0 / fps 

        self.cameras = {}
        logger.info("\n[Recorder] 正在初始化多相机系统 (RGB + Depth)...")
        for name, serial in CAMERA_CONFIG.items():
            try:
                # 确保这里 width/height 和你的相机驱动设置一致
                cam = RealSenseCamera(device_id=serial, width=640, height=480, fps=fps)
                cam.connect()
                self.cameras[name] = cam
                logger.info(f"✅ 相机 [{name}] 就绪")
            except Exception as e:
                logger.error(f"❌ 相机 [{name}] 初始化失败: {e}")
                raise e 

        self._init_buffer()
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def _init_buffer(self):
        self.data_buffer = []

    def _extract_7d(self, arm_state):
        if arm_state is None or arm_state['ts'] is None:
            return np.zeros(7, dtype=np.float32)
        joints = arm_state['joint']['deg']
        gripper = arm_state['gripper']['stroke_mm']
        return np.array(joints + [gripper], dtype=np.float32)

    def step(self):
        capture_timestamp = time.time()
        
        # --- 1. 获取机械臂数据 ---
        raw_left = self.left_arm.get_state()
        state_left = self._extract_7d(raw_left)
        
        raw_right = self.right_arm.get_state()
        state_right = self._extract_7d(raw_right)
        
        robot_state_14d = np.concatenate([state_left, state_right])

        # --- 2. 获取相机数据 (RGB + Depth) ---
        current_imgs = {}
        current_depths = {} # ✅ 新增深度图字典
        
        for name, cam in self.cameras.items():
            data = cam.get_data()
            if data is None: 
                logger.warning(f"[Recorder] ❌ 丢帧: {name}")
                return False
            
            current_imgs[name] = data['color_img']
            # ✅ 保存深度图 (通常是 uint16, 单位 mm)
            current_depths[name] = data['depth_img'] 

        # --- 3. 存入 Buffer ---
        frame = {
            'timestamp': capture_timestamp,
            'action': robot_state_14d, 
            'observations': {
                'images': current_imgs,
                'depths': current_depths, # ✅ 存入 buffer
                'qpos': robot_state_14d,
            }
        }
        
        self.data_buffer.append(frame)
        return True

    def save_to_disk(self, episode_idx):
        length = len(self.data_buffer)
        if length == 0: return

        file_path = os.path.join(self.save_dir, f"episode_{episode_idx}.h5")
        logger.info(f"\n[Recorder] 正在保存 {length} 帧 (RGB+Depth) 到: {file_path}")
        
        try:
            with h5py.File(file_path, 'w') as f:
                f.attrs['sim'] = False
                f.attrs['fps'] = self.fps
                
                # 1. 保存 Action
                actions = np.array([frame['action'] for frame in self.data_buffer])
                f.create_dataset('action', data=actions)
                
                # 2. 保存 Observations (qpos)
                obs = f.create_group('observations')
                qpos_data = np.array([frame['observations']['qpos'] for frame in self.data_buffer])
                obs.create_dataset('qpos', data=qpos_data)
                
                # 3. 保存图像 (RGB + Depth)
                img_grp = obs.create_group('images')
                
                for cam_name in self.cameras.keys():
                    # --- A. 保存 RGB ---
                    rgb_list = [frame['observations']['images'][cam_name] for frame in self.data_buffer]
                    img_grp.create_dataset(cam_name, 
                                         data=np.array(rgb_list), 
                                         compression='gzip', compression_opts=4)
                    
                    # --- B. 保存 Depth (新增) ---
                    # 命名惯例：{cam_name}_depth，例如 top_depth
                    depth_list = [frame['observations']['depths'][cam_name] for frame in self.data_buffer]
                    
                    # 注意：深度图必须存为 uint16 以节省空间并保持 mm 精度
                    img_grp.create_dataset(f"{cam_name}_depth", 
                                         data=np.array(depth_list, dtype=np.uint16), 
                                         compression='gzip', compression_opts=4)
                    
            logger.info("✅ 保存成功 (包含深度图)")
        except Exception as e:
            logger.error(f"❌ 保存失败: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._init_buffer()

    def close(self):
        for cam in self.cameras.values(): cam.close()
        self.left_arm.close()
        self.right_arm.close()