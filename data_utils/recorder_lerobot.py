import time
import os
import threading
import queue
import cv2
import csv
import numpy as np
from drivers.camera import RealSenseCamera

# 📷 请替换为你实际的相机序列号
CAMERA_CONFIG = {
    "top":   "151222071331",
    "right": "152122078363",
    "left":  "213622075557"
}

class LeRobotRecorderV2:
    def __init__(self, left_arm, right_arm, root_dir="./data/my_dataset", fps=30, arm_fps=200, enable_cameras=True):
        self.left_arm = left_arm
        self.right_arm = right_arm
        self.root_dir = root_dir
        self.fps = fps
        self.arm_fps = arm_fps
        self.enable_cameras = enable_cameras
        
        self.running = False
        self.write_queue = queue.Queue()
        
        # 文件句柄
        self.csv_file = None
        self.csv_writer = None
        self.cam_meta_file = None
        self.cam_meta_writer = None
        self.video_writers = {}
        
        # 线程
        self.producer_threads = []
        self.writer_thread = None
        
        # 初始化相机
        self.cameras = {}
        if self.enable_cameras:
            print(f"[Recorder] 初始化相机 (640x480 @ {fps}fps)...")
            for name, serial in CAMERA_CONFIG.items():
                try:
                    is_top = (name == 'top')
                    is_top = True
                    # 确保你的 Camera 类 get_data() 返回了 'timestamp' 字段
                    cam = RealSenseCamera(device_id=serial, width=640, height=480, fps=fps, laser_on=is_top)
                    cam.connect()
                    self.cameras[name] = cam
                    print(f"✅ 相机 {name} 就绪")
                except Exception as e:
                    print(f"❌ 相机 {name} 失败: {e}")

    def start_episode(self, episode_idx):
        chunk_id = episode_idx // 1000
        chunk_str = f"chunk-{chunk_id:03d}"
        ep_str = f"episode_{episode_idx:06d}"

        # 1. 创建目录
        self.paths = {
            "video_base": os.path.join(self.root_dir, "videos", chunk_str),
            "depth_base": os.path.join(self.root_dir, "images", chunk_str), 
            "csv_base":   os.path.join(self.root_dir, "temp_csv", chunk_str)
        }
        for p in self.paths.values():
            if not os.path.exists(p): os.makedirs(p)

        # 2. 初始化机械臂 CSV (包含详细的硬件时间戳)
        csv_path = os.path.join(self.paths["csv_base"], f"{ep_str}.csv")
        self.csv_file = open(csv_path, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        # 表头：系统时间 + 4个硬件时间 + 动作/状态数据
        header = ['sys_timestamp', 
                  'l_joint_ts', 'l_grip_ts', 'r_joint_ts', 'r_grip_ts'] + \
                 [f'action_{i}' for i in range(14)] + \
                 [f'state_{i}' for i in range(14)]
        self.csv_writer.writerow(header)

        # 3. 初始化相机 Meta CSV (包含每个相机的硬件时间戳)
        cam_meta_path = os.path.join(self.paths["csv_base"], f"{ep_str}_cam.csv")
        self.cam_meta_file = open(cam_meta_path, 'w', newline='')
        self.cam_meta_writer = csv.writer(self.cam_meta_file)
        # 表头：帧号 + 3个相机硬件时间 + 系统接收时间
        self.cam_meta_writer.writerow(['frame_idx', 'top_ts', 'left_ts', 'right_ts', 'sys_ts'])

        # 4. 初始化视频写入器
        if self.enable_cameras:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            for name in self.cameras.keys():
                vid_folder = os.path.join(self.paths["video_base"], f"observation.images.{name}")
                if not os.path.exists(vid_folder): os.makedirs(vid_folder)
                vid_path = os.path.join(vid_folder, f"{ep_str}.mp4")
                self.video_writers[name] = cv2.VideoWriter(vid_path, fourcc, self.fps, (640, 480))
                
                depth_folder = os.path.join(self.paths["depth_base"], f"observation.images.{name}_depth", ep_str)
                if not os.path.exists(depth_folder): os.makedirs(depth_folder)
                self.video_writers[f"{name}_depth_dir"] = depth_folder

        # 5. 启动线程
        self.running = True
        self.producer_threads = []
        
        # 写入线程单独启动
        self.writer_thread = threading.Thread(target=self._writer_worker, daemon=True)
        self.writer_thread.start()
        
        # 采集线程
        self.producer_threads.append(threading.Thread(target=self._arm_worker, daemon=True))
        if self.enable_cameras:
            self.producer_threads.append(threading.Thread(target=self._camera_worker, daemon=True))
        
        for t in self.producer_threads: t.start()
        print(f"🔴 开始录制 {ep_str} (硬件时间戳模式)")

    def stop_episode(self):
        self.running = False
        print("🛑 正在停止采集...")
        
        # 等待采集线程结束
        for t in self.producer_threads: t.join()
        
        # 等待写入队列清空
        q_size = self.write_queue.qsize()
        if q_size > 0:
            print(f"💾 正在写入剩余 {q_size} 帧数据...")
            while not self.write_queue.empty():
                time.sleep(0.5)
        
        self.write_queue.put(None) # 毒丸
        if self.writer_thread: self.writer_thread.join()
        
        # 关闭文件
        if self.csv_file: self.csv_file.close()
        if self.cam_meta_file: self.cam_meta_file.close()
        for k, v in self.video_writers.items():
            if isinstance(v, cv2.VideoWriter): v.release()
        self.video_writers = {}
        print("✅ 保存完成")

    def close(self):
        if self.enable_cameras:
            for cam in self.cameras.values(): cam.close()

    def _arm_worker(self):
        dt = 1.0 / self.arm_fps
        while self.running:
            start = time.time()
            try:
                l_state = self.left_arm.get_state()
                r_state = self.right_arm.get_state()
                
                if l_state and r_state:
                    now = time.time()
                    # 获取硬件时间戳 (如果为None则用系统时间兜底)
                    # 注意: l_state['joint']['time_stamp'] 取决于你的 Arm 驱动实现
                    l_j_ts = l_state['joint'].get('time_stamp') or now
                    l_g_ts = l_state['gripper'].get('time_stamp') or now
                    r_j_ts = r_state['joint'].get('time_stamp') or now
                    r_g_ts = r_state['gripper'].get('time_stamp') or now
                    
                    vec = l_state['joint']['deg'] + [l_state['gripper']['stroke_mm']] + \
                          r_state['joint']['deg'] + [r_state['gripper']['stroke_mm']]
                    
                    # 发送: (Type, SystemTime, 4xHW_Time, Vector)
                    self.write_queue.put(('arm', now, l_j_ts, l_g_ts, r_j_ts, r_g_ts, vec))
            except Exception:
                pass
            
            elapsed = time.time() - start
            if elapsed < dt: time.sleep(dt - elapsed)

    def _camera_worker(self):
        idx = 0
        while self.running:
            frame_bundle = {}
            hw_timestamps = {} 
            all_valid = True
            
            # 记录这次循环的系统时间
            sys_ts_start = time.time()
            
            for name, cam in self.cameras.items():
                d = cam.get_data() # 阻塞获取
                if d is None: 
                    all_valid = False
                    break
                frame_bundle[name] = d
                hw_timestamps[name] = d.get('timestamp', sys_ts_start)
            
            if all_valid:
                # 发送: (Type, Idx, Frames, HW_Times, SystemTime)
                self.write_queue.put(('cam', idx, frame_bundle, hw_timestamps, sys_ts_start))
                idx += 1

    def _writer_worker(self):
        while True:
            item = self.write_queue.get()
            if item is None: self.write_queue.task_done(); break
            
            tag = item[0]
            if tag == 'arm':
                _, sys_ts, l_j_ts, l_g_ts, r_j_ts, r_g_ts, vec = item
                self.csv_writer.writerow([sys_ts, l_j_ts, l_g_ts, r_j_ts, r_g_ts] + vec + vec)
                
            elif tag == 'cam':
                _, idx, frames, hw_ts_dict, sys_ts = item
                
                # 提取各相机时间
                t_top = hw_ts_dict.get('top', sys_ts)
                t_left = hw_ts_dict.get('left', sys_ts)
                t_right = hw_ts_dict.get('right', sys_ts)
                
                # 写入 Meta
                self.cam_meta_writer.writerow([idx, t_top, t_left, t_right, sys_ts])
                
                # 写入图像
                for name, d in frames.items():
                    if name in self.video_writers:
                        self.video_writers[name].write(d['color_img'])
                    depth_dir = self.video_writers.get(f"{name}_depth_dir")
                    if depth_dir:
                        p = os.path.join(depth_dir, f"{idx:05d}.png")
                        # 压缩等级 1，速度快
                        cv2.imwrite(p, d['depth_img'], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        
            self.write_queue.task_done()