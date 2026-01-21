# transport/client.py
import requests
import logging
from .protocol import SimpleSerializer

logger = logging.getLogger(__name__)

class InferenceClient:
    def __init__(self, server_ip: str, port: int = 8000):
        # 组装 HTTP URL
        self.url = f"http://{server_ip}:{port}/predict"
        # 使用 Session 可以保持 TCP 连接复用，比每次 request 都新建连接要快
        self.session = requests.Session()

    def predict(self, input_data: dict):
        """
        构造数据包并发送 HTTP POST 请求
        """

        # 从 input_data 中提取各部分
        image_main = input_data['rgb_image']['main']
        image_wrist = input_data['rgb_image']['left']  # 假设右相机在手腕位置
        instruction = input_data.get('instruction', "")
        robot_state = input_data['qpos'][:7]  # 包含 left 和 right 两个机械臂状态

        # 1. 准备数据负载
        payload = {
            "image_main": image_main,
            "image_wrist": image_wrist,
            "instruction": instruction,
            "state": robot_state
        }

        # 2. 序列化
        data_bytes = SimpleSerializer.pack(payload)

        try:
            # 3. 发送 POST 请求
            # headers={'Content-Type': 'application/octet-stream'} 告诉服务器这是二进制
            response = self.session.post(
                self.url, 
                data=data_bytes, 
                headers={'Content-Type': 'application/octet-stream'},
                timeout=100.0  # 设置2秒超时，防止机械臂卡死
            )

            # 4. 检查状态码
            if response.status_code == 200:
                return SimpleSerializer.unpack(response.content)
            else:
                logger.error(f"[Client] Server Error: {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            logger.error("[Client] Request Timed Out!")
            return None
        except requests.exceptions.ConnectionError:
            logger.error("[Client] Connection Failed! Is server running?")
            return None
        except Exception as e:
            logger.error(f"[Client] Unknown Error: {e}")
            return None