import h5py
import time
import logging
import numpy as np
import os
import threading
import bisect
from drivers.camera import RealSenseCamera

logger = logging.getLogger(__name__)

# 相机序列号配置
CAMERA_CONFIG = {
    "top":   "151222071331",
    "right": "152122078363",
    "left":  "213622075557"
}

class DataRecorder:
    def __init__(self, left_arm, right_arm, save_dir="./data", fps=30, arm_fps=200, flush_threshold=60, enable_cameras=True):
        """
        :param fps: 相机帧率 (默认 30)
        :param arm_fps: 机械臂采样率 (默认 200)
        """
        self.left_arm = left_arm
        self.right_arm = right_arm
        self.save_dir = save_dir
        self.fps = fps
        self.arm_fps = arm_fps
        self.sync_tolerance = (1.0 / fps) * 1.5 
        self.flush_threshold = flush_threshold 
        self.enable_cameras = enable_cameras

        self.running = False
        self.saving = False 
        
        self.data_lock = threading.Lock()
        
        self.arm_thread = None
        self.cam_thread = None
        self.writer_thread = None

        self.h5_file = None
        self.datasets = {}
        self.total_frames_written = 0

        # 初始化相机
        self.cameras = {}
        if self.enable_cameras:
            # ✅ 修改 1: 分辨率改为 640x480
            logger.info(f"\n[Recorder] 初始化 (全线程模式 | Cam: {fps}Hz | Arm: {arm_fps}Hz | 640x480)...")
            for name, serial in CAMERA_CONFIG.items():
                try:
                    is_top = (name == 'top')
                    is_top = True
                    # 实例化相机，传入 640, 480
                    cam = RealSenseCamera(device_id=serial, 
                                        width=640,  # ⬆️ 改回 640
                                        height=480, # ⬆️ 改回 480
                                        fps=fps, 
                                        laser_on=is_top)
                    cam.connect()
                    self.cameras[name] = cam
                    logger.info(f"✅ 相机 [{name}] 就绪")
                except Exception as e:
                    logger.error(f"❌ 相机 [{name}] 初始化失败: {e}")
                    raise e 
        else:
            logger.info("\n⚠️ [Recorder] 调试模式: 相机已禁用")

        self._init_buffer()
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def _init_buffer(self):
        self.raw_data = {
            'top_cam':   {'ts': [], 'rgb': [], 'depth': []},
            'left_cam':  {'ts': [], 'rgb': [], 'depth': []},
            'right_cam': {'ts': [], 'rgb': [], 'depth': []},
            'left_joint': {'ts': [], 'val': []}, 'left_grip':  {'ts': [], 'val': []},
            'right_joint': {'ts': [], 'val': []}, 'right_grip':  {'ts': [], 'val': []}
        }

    def start(self):
        if self.running: return
        self.running = True
        self.saving = True
        
        self.arm_thread = threading.Thread(target=self._arm_worker, daemon=True)
        self.arm_thread.start()
        
        if self.enable_cameras:
            self.cam_thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.cam_thread.start()
        
        self.writer_thread = threading.Thread(target=self._writer_worker, daemon=True)
        self.writer_thread.start()

    def stop(self):
        self.running = False 
        if self.arm_thread: self.arm_thread.join()
        if self.cam_thread: self.cam_thread.join()

    def _arm_worker(self):
        logger.info(f"🚀 [Arm Worker] 启动 ({self.arm_fps}Hz)")
        dt = 1.0 / self.arm_fps
        while self.running:
            try:
                l_state = self.left_arm.get_state()
                r_state = self.right_arm.get_state()
            except: 
                time.sleep(0.001)
                continue

            with self.data_lock:
                self._save_arm_state(l_state, 'left')
                self._save_arm_state(r_state, 'right')
            
            time.sleep(dt) 

    def _save_arm_state(self, state, prefix):
        if state is None: return
        try:
            ts_j = state['joint'].get('time_stamp', time.time())
            val_j = state['joint']['deg']
            ts_g = state['gripper'].get('time_stamp', time.time())
            val_g = state['gripper']['stroke_mm']
            self.raw_data[f'{prefix}_joint']['ts'].append(ts_j)
            self.raw_data[f'{prefix}_joint']['val'].append(val_j)
            self.raw_data[f'{prefix}_grip']['ts'].append(ts_g)
            self.raw_data[f'{prefix}_grip']['val'].append(val_g)
        except: 
            pass

    def _camera_worker(self):
        logger.info(f"📷 [Camera Worker] 启动 ({self.fps}FPS)")
        while self.running:
            temp_data = {}
            for name, cam in self.cameras.items():
                temp_data[name] = cam.get_data()
            
            with self.data_lock:
                for name, data in temp_data.items():
                    if data:
                        key = f"{name}_cam"
                        self.raw_data[key]['ts'].append(data['timestamp'])
                        self.raw_data[key]['rgb'].append(data['color_img'])
                        self.raw_data[key]['depth'].append(data['depth_img'])

    def _writer_worker(self):
        while self.saving:
            data_chunk = None
            should_flush = False
            
            with self.data_lock:
                if self.enable_cameras:
                    if len(self.raw_data['top_cam']['ts']) >= self.flush_threshold:
                        should_flush = True
                else:
                    if len(self.raw_data['left_joint']['ts']) >= self.arm_fps * 2: 
                        should_flush = True
            
            if should_flush:
                with self.data_lock:
                    data_chunk = self._slice_and_keep(keep_last=10)
            
            if data_chunk:
                self._process_and_save_chunk(data_chunk)
            else:
                time.sleep(0.1)

    def _slice_and_keep(self, keep_last=10):
        chunk = {}
        master_key = 'top_cam' if self.enable_cameras else 'left_joint'
        
        if master_key not in self.raw_data or len(self.raw_data[master_key]['ts']) == 0:
            return None
            
        ts_master = self.raw_data[master_key]['ts']
        
        if len(ts_master) <= keep_last: 
            return None
        
        n_cut_master = len(ts_master) - keep_last
        
        if n_cut_master == len(ts_master):
            cut_timestamp = float('inf')
        else:
            cut_timestamp = ts_master[n_cut_master]
        
        for key, buffer in self.raw_data.items():
            chunk[key] = {}
            
            if 'ts' not in buffer or len(buffer['ts']) == 0:
                continue

            if key == master_key:
                idx = n_cut_master
            else:
                idx = bisect.bisect_left(buffer['ts'], cut_timestamp)
            
            for subkey in buffer:
                chunk[key][subkey] = buffer[subkey][:idx]
                buffer[subkey] = buffer[subkey][idx:] 
                
        return chunk

    def open_new_episode(self, episode_idx):
        file_path = os.path.join(self.save_dir, f"episode_{episode_idx}.h5")
        self.h5_file = h5py.File(file_path, 'w')
        self.h5_file.attrs['sim'] = False
        self.h5_file.attrs['fps'] = self.fps
        self.datasets['action'] = self.h5_file.create_dataset('action', (0, 14), maxshape=(None, 14), dtype='f4')
        self.datasets['timestamp'] = self.h5_file.create_dataset('timestamp', (0,), maxshape=(None,), dtype='f8')
        obs = self.h5_file.create_group('observations')
        self.datasets['qpos'] = obs.create_dataset('qpos', (0, 14), maxshape=(None, 14), dtype='f4')
        img_grp = obs.create_group('images')
        
        # ✅ 修改 2: HDF5 存储尺寸改为 480, 640
        h, w = 480, 640 
        
        for k in ['top', 'left', 'right']:
            self.datasets[k] = img_grp.create_dataset(k, (0, h, w, 3), maxshape=(None, h, w, 3), dtype='uint8')
            self.datasets[f"{k}_depth"] = img_grp.create_dataset(f"{k}_depth", (0, h, w), maxshape=(None, h, w), dtype='uint16')
        
        self.total_frames_written = 0
        self._init_buffer()
        logger.info(f"[Recorder] 文件已创建: {file_path}")

    def _process_and_save_chunk(self, chunk_data):
        try:
            aligned_chunk = self._align_chunk_data(chunk_data)
            if not aligned_chunk or not aligned_chunk['timestamp']: return
            
            new_len = self.total_frames_written + len(aligned_chunk['timestamp'])
            
            self.datasets['action'].resize(new_len, axis=0)
            self.datasets['timestamp'].resize(new_len, axis=0)
            self.datasets['qpos'].resize(new_len, axis=0)
            
            self.datasets['action'][self.total_frames_written:] = np.array(aligned_chunk['action'])
            self.datasets['timestamp'][self.total_frames_written:] = np.array(aligned_chunk['timestamp'])
            self.datasets['qpos'][self.total_frames_written:] = np.array(aligned_chunk['qpos'])
            
            if self.enable_cameras:
                for k in ['top', 'left', 'right']:
                    self.datasets[k].resize(new_len, axis=0)
                    self.datasets[k][self.total_frames_written:] = np.array(aligned_chunk['images'][k])
                    self.datasets[f"{k}_depth"].resize(new_len, axis=0)
                    self.datasets[f"{k}_depth"][self.total_frames_written:] = np.array(aligned_chunk['depths'][k])
            
            self.total_frames_written = new_len
        except Exception as e:
            logger.error(f"❌ 写入失败: {e}")

    def _align_chunk_data(self, chunk):
        aligned = { 'action': [], 'qpos': [], 'timestamp': [], 'images': {'top': [], 'left': [], 'right': []}, 'depths': {'top': [], 'left': [], 'right': []} }
        
        master_ts = chunk['top_cam']['ts'] if self.enable_cameras else chunk['left_joint']['ts']
        n_limit = len(master_ts)
        DEG2RAD = np.pi / 180.0
        
        def interp_val(t, k):
            ts, val = np.array(chunk[k]['ts']), np.array(chunk[k]['val'])
            if len(ts) < 2: return np.zeros(6) if 'joint' in k else 0.0
            return np.interp(t, ts, val) if val.ndim == 1 else np.array([np.interp(t, ts, val[:, i]) for i in range(6)])

        def get_frame(t, k):
            if not self.enable_cameras: return None, None
            ts = np.array(chunk[k]['ts'])
            if len(ts)==0: return None, None
            idx = np.searchsorted(ts, t)
            dist, best_i = float('inf'), -1
            for c in [idx-1, idx]:
                if 0 <= c < len(ts):
                    d = abs(ts[c] - t)
                    if d < dist: dist, best_i = d, c
            return (None, None) if dist > self.sync_tolerance else (chunk[k]['rgb'][best_i], chunk[k]['depth'][best_i])

        for i in range(n_limit):
            t = master_ts[i]
            if self.enable_cameras:
                img_top, dep_top = chunk['top_cam']['rgb'][i], chunk['top_cam']['depth'][i]
                img_left, dep_left = get_frame(t, 'left_cam')
                img_right, dep_right = get_frame(t, 'right_cam')
                if img_left is None or img_right is None: continue
            else:
                img_top, dep_top, img_left, dep_left, img_right, dep_right = [None]*6

            l_j, l_g = interp_val(t, 'left_joint') * DEG2RAD, interp_val(t, 'left_grip')
            r_j, r_g = interp_val(t, 'right_joint') * DEG2RAD, interp_val(t, 'right_grip')
            action = np.concatenate([l_j, [l_g], r_j, [r_g]]).astype(np.float32)

            aligned['timestamp'].append(t)
            aligned['action'].append(action)
            aligned['qpos'].append(action)
            if self.enable_cameras:
                for k, im, dep in [('top', img_top, dep_top), ('left', img_left, dep_left), ('right', img_right, dep_right)]:
                    aligned['images'][k].append(im); aligned['depths'][k].append(dep)
        return aligned

    def finish_recording(self):
        self.stop()
        self.saving = False
        if self.writer_thread: self.writer_thread.join()
        with self.data_lock:
            final_chunk = self._slice_and_keep(keep_last=0)
        if final_chunk: self._process_and_save_chunk(final_chunk)
        if self.h5_file: self.h5_file.close()
        if self.enable_cameras: 
            for cam in self.cameras.values(): cam.close()