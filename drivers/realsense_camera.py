# camera.py
import pyrealsense2 as rs
import numpy as np
import time
from drivers.base import CameraBase 

class RealSenseCamera(CameraBase):
    def __init__(self, device_id=None, width=640, height=480, fps=30):
        """
        初始化 RealSense 相机参数
        :param device_id: 摄像头序列号 (字符串)
        :param width: 分辨率宽
        :param height: 分辨率高
        :param fps: 帧率 (建议多相机时设为 15)
        """
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        
        self.pipeline = None
        self.config = None
        self.align = None
        self.is_connected = False
        self.depth_scale = 0.001 # 默认值

    def connect(self):
        print(f"[RealSense] 正在连接设备: {self.device_id if self.device_id else 'Any'} ...")
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            # 绑定序列号
            if self.device_id:
                self.config.enable_device(str(self.device_id))
            
            # 配置数据流 (注意：使用传入的 width, height, fps)
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            
            # 启动管道
            profile = self.pipeline.start(self.config)
            
            # 获取深度比例系数
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            
            # 关闭 RGB 自动曝光优先 (稳定 FPS)
            rgb_sensor = profile.get_device().first_color_sensor()
            if rgb_sensor.supports(rs.option.auto_exposure_priority):
                rgb_sensor.set_option(rs.option.auto_exposure_priority, 0)
            
            # 初始化对齐 (深度对齐到彩色)
            self.align = rs.align(rs.stream.color)
            
            self.is_connected = True
            
            # 预热相机
            print(f"[RealSense] {self.device_id} 正在预热...")
            for _ in range(30):
                self.pipeline.wait_for_frames()
                
            print(f"[RealSense] {self.device_id} 连接成功且已就绪。")
            
        except Exception as e:
            print(f"[RealSense] {self.device_id} 连接失败: {e}")
            self.is_connected = False
            # 这里可以选择抛出异常，或者在外部处理
            raise e

    def get_data(self):
        """
        实现父类方法：返回包含 color, depth, timestamp 的字典
        """
        if not self.is_connected:
            print("[RealSense] 错误：尝试从断开的相机获取数据")
            return None

        try:
            # 1. 阻塞等待帧 (超时 5000ms)
            frames = self.pipeline.wait_for_frames()
            
            # 2. 对齐处理
            aligned_frames = self.align.process(frames)
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            # 验证数据有效性
            if not aligned_depth_frame or not color_frame:
                return None

            # 3. 转换为 Numpy 数组
            depth_image = np.array(aligned_depth_frame.get_data())
            color_image = np.array(color_frame.get_data())
            
            # 4. 获取时间戳 (秒)
            timestamp_ms = frames.get_timestamp()
            timestamp_s = timestamp_ms / 1000.0

            # 5. 返回字典 (替代原本的 CameraData 类)
            return {
                'color_img': color_image,
                'depth_img': depth_image,
                'timestamp': timestamp_s
            }

        except RuntimeError as e:
            print(f"[RealSense] {self.device_id} 获取帧超时或错误: {e}")
            return None

    def close(self):
        if self.is_connected and self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass # 忽略关闭时的错误
            self.is_connected = False
            print(f"[RealSense] {self.device_id} 已断开连接。")

# --- 简单测试 ---
# if __name__ == "__main__":
#     import cv2
    
#     # 实例化并连接 (注意：如果你在多相机环境，记得在这里传 fps=15)
#     cam = RealSenseCamera(width=640, height=480, fps=30) 
    
#     try:
#         cam.connect()
#         while True:
#             data = cam.get_data() # 现在 data 是一个字典
            
#             if data is not None:
#                 color = data['color_img']
#                 depth = data['depth_img']
#                 ts = data['timestamp']
                
#                 # 简单显示彩色图
#                 cv2.putText(color, f"TS: {ts:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#                 cv2.imshow("Test", color)
            
#             if cv2.waitKey(1) == ord('q'):
#                 break
#     except Exception as e:
#         print(f"Main Loop Error: {e}")
#     finally:
#         cam.close()
#         cv2.destroyAllWindows()