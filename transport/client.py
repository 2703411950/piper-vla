# transport/client.py
import requests
import logging
# 【修改】引入新的序列化工具
from .protocol import packb, unpackb

logger = logging.getLogger(__name__)

class InferenceClient:
    def __init__(self, server_url: str):
        """
        :param server_url: 云环境提供的完整代理地址
                           例如: "https://nat-notebook.../proxy/8000"
                           注意：不需要手动加 /predict, 代码会自动处理
        """
        # 处理 URL，确保拼接正确
        base_url = server_url.rstrip("/")
        if not base_url.endswith("predict"):
             self.url = f"{base_url}/predict"
        else:
             self.url = base_url
             
        logger.info(f"[Client] Inference URL set to: {self.url}")

        # 使用 Session 保持长连接
        self.session = requests.Session()
        # 【修改】设置默认 Header
        self.session.headers.update({"Content-Type": "application/msgpack"})

    def predict(self, input_data: dict):
        """
        构造数据包并发送 HTTP POST 请求
        """
        # 从 input_data 中提取各部分 (业务逻辑保持不变)
        try:
            image_main = input_data['rgb_image']['main']
            # 注意：请确保 RobotController 里的 key 和这里一致
            # image_wrist = input_data['rgb_image'].get('right') or input_data['rgb_image'].get('wrist')
            image_wrist = input_data['rgb_image'].get('right')
            instruction = input_data.get('instruction', "")
            
            # 确保 qpos 存在
            if 'qpos' in input_data:
                robot_state = input_data['qpos'][:7]
            else:
                # 兼容性处理
                robot_state = np.zeros(7)

            # 1. 准备数据负载
            payload = {
                "image_main": image_main,
                "image_wrist": image_wrist,
                "instruction": instruction,
                "state": robot_state
            }

            # 2. 【修改】序列化 (MsgPack + Numpy)
            data_bytes = packb(payload)

            # 3. 发送 POST 请求
            response = self.session.post(
                self.url, 
                data=data_bytes, 
                timeout=100.0 
            )

            # 4. 检查状态码
            if response.status_code == 200:
                # 【修改】反序列化响应
                return unpackb(response.content)
            else:
                logger.error(f"[Client] Server Error: {response.status_code} - {response.text[:100]}")
                return None

        except requests.exceptions.Timeout:
            logger.error("[Client] Request Timed Out!")
            return None
        except requests.exceptions.ConnectionError:
            logger.error("[Client] Connection Failed! Is server running/URL correct?")
            return None
        except Exception as e:
            logger.error(f"[Client] Unknown Error: {e}")
            return None