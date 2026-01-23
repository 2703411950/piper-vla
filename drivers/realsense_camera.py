import pyrealsense2 as rs
import numpy as np
import time
from drivers.base import CameraBase 

class RealSenseCamera(CameraBase):
    def __init__(self, device_id=None, width=640, height=480, fps=30, laser_on=True):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.laser_on = laser_on
        
        self.pipeline = None
        self.config = None
        
        # ✅ 1. 初始化对齐对象 (将深度图对齐到 RGB 坐标系)
        self.align = None 
        
        # ✅✅✅ 激进型抗闪烁配置 ✅✅✅
        self.temporal_filter = rs.temporal_filter()
        
        # 1. 极低 Alpha: 让画面像糖浆一样“粘稠”，极大抑制数值跳动
        # (副作用: 快速移动时会有类似长曝光的拖影)
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4) 
        
        # 2. 高 Delta: 即使像素深度跳变很大(80mm内)，也强行平滑，不让它乱跳
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20)
        
        # 3. 持久化模式 7 (Persist Indefinitely): 
        # 如果一个像素这帧突然变黑(无效)，强行保留上一帧的值，填补闪烁的黑洞
        # 这是消除“对齐边缘闪烁”的最强杀招
        self.temporal_filter.set_option(rs.option.holes_fill, 7)
        
        self.is_connected = False
        self.depth_scale = 0.001

    def connect(self):
        print(f"[RealSense] 正在连接设备: {self.device_id if self.device_id else 'Any'} ...")
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            if self.device_id:
                self.config.enable_device(str(self.device_id))
            
            # 使用 16位 深度格式 (z16) 和 BGR8 颜色格式
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            
            profile = self.pipeline.start(self.config)
            
            device = profile.get_device()
            depth_sensor = device.first_depth_sensor()
            rgb_sensor = device.first_color_sensor()

            # --- 激光控制逻辑 ---
            if depth_sensor.supports(rs.option.emitter_enabled):
                if self.laser_on:
                    print(f"   🔦 [{self.device_id}] 激光: ON (主光源)")
                    depth_sensor.set_option(rs.option.emitter_enabled, 1.0)
                    if depth_sensor.supports(rs.option.laser_power):
                        depth_sensor.set_option(rs.option.laser_power, 360) 
                else:
                    print(f"   🌑 [{self.device_id}] 激光: OFF (被动模式)")
                    depth_sensor.set_option(rs.option.emitter_enabled, 0.0)

            # High Density 预设 (有助于填充)
            if depth_sensor.supports(rs.option.visual_preset):
                depth_sensor.set_option(rs.option.visual_preset, 4)

            # 50Hz 防频闪
            if rgb_sensor.supports(rs.option.power_line_frequency):
                rgb_sensor.set_option(rs.option.power_line_frequency, 1)

            self.depth_scale = depth_sensor.get_depth_scale()
            
            # 创建对齐对象
            self.align = rs.align(rs.stream.color)
            
            self.is_connected = True
            
            print(f"[RealSense] {self.device_id} 预热中...")
            for _ in range(30):
                self.pipeline.wait_for_frames()
            print(f"[RealSense] {self.device_id} 就绪。")
            
        except Exception as e:
            print(f"[RealSense] {self.device_id} 连接失败: {e}")
            self.is_connected = False
            raise e

    def get_data(self):
        if not self.is_connected:
            return None
        try:
            # 保持 2000ms 超时以防 USB 拥堵
            frames = self.pipeline.wait_for_frames(timeout_ms=2000)
            
            # ✅ 1. 对齐 (Align)
            # 这是一个 CPU 密集型操作，会将深度图变换到 RGB 坐标系下
            aligned_frames = self.align.process(frames)
            
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not aligned_depth_frame or not color_frame: return None
            
            # ✅ 2. 时域滤波 (Temporal Filter)
            # 在对齐之后执行，用于消除因重投影产生的边缘噪点和闪烁
            # 注意：滤波后的结果需要赋值回去
            aligned_depth_frame = self.temporal_filter.process(aligned_depth_frame)

            # 3. 转 Numpy
            depth_image = np.array(aligned_depth_frame.get_data())
            color_image = np.array(color_frame.get_data())
            timestamp_s = frames.get_timestamp() / 1000.0

            return {
                'color_img': color_image,
                'depth_img': depth_image,
                'timestamp': timestamp_s
            }
        except RuntimeError:
            return None
        except Exception as e:
            # print(f"Error: {e}")
            return None

    def close(self):
        if self.is_connected and self.pipeline:
            try: self.pipeline.stop()
            except: pass
            self.is_connected = False
            print(f"[RealSense] {self.device_id} 断开。")