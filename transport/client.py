# transport/client.py
import requests
import logging
import numpy
# 【修改】引入新的序列化工具
from .protocol import packb, unpackb

logger = logging.getLogger(__name__)

class InferenceClient:

    def __init__(self, server_url: str):
        # 1. 设置 URL (保持不变)
        base_url = server_url.rstrip("/")
        if not base_url.endswith("predict"):
             self.url = f"{base_url}/predict"
        else:
             self.url = base_url
             
        logger.info(f"[Client] Inference URL set to: {self.url}")

        # 2. 初始化 Session
        self.session = requests.Session()
        
        # 3. 【关键修改】配置 SOCKS5 代理
        # 这告诉 requests：所有流量都通过你 SSH 建立的那个 10800 端口出去
        # 注意：这里假设你的 SSH 隧道已经建立好了 (ssh -D 10800 ...)
        proxies = {
            'http': 'socks5h://127.0.0.1:10800',
            'https': 'socks5h://127.0.0.1:10800'
        }
        # 注意使用 'socks5h://' 而不是 'socks5://'
        # socks5h 表示让代理服务器(跳板机)去解析域名，而不是在本地解析
        # 这正好解决了你本地 ping 不通域名的问题！
        
        self.session.proxies.update(proxies)

        self.session.headers.update({"Content-Type": "application/msgpack"})
        
        # 可选：打印一下，确认代理已设置
        logger.info(f"[Client] Proxy configured: {proxies}")

    def predict(self, input_data: dict):
        """
        构造数据包并发送 HTTP POST 请求
        """
        try:
            image_main = input_data['rgb_image']['main']
            
            # ===========【修改开始】===========
            # 错误写法 (导致报错): 
            # image_wrist = input_data['rgb_image'].get('left') or input_data['rgb_image'].get('wrist')
            
            # 正确写法: 显式判断 None
            image_wrist = input_data['rgb_image'].get('right')
            # if image_wrist is None:
            #     image_wrist = input_data['rgb_image'].get('wrist')
                
            # 如果还是 None (例如只有单臂)，为了防止序列化报错，可以给个 None 或者全黑图
            # 这里假设如果没图就给 None，服务端处理
            # ===========【修改结束】===========

            instruction = input_data.get('instruction', "")
            
            # 确保 qpos 存在
            if 'qpos' in input_data:
                robot_state = input_data['qpos'][:7]
            else:
                # 兼容性处理
                robot_state = np.zeros(7)

            image_main = image_main[:, :, [2, 1, 0]]  # 交换第0和第2通道
            image_wrist = image_wrist[:, :, [2, 1, 0]]  # 交换第0和第2通道

            # from einops import rearrange
            # image_main = rearrange(image_main, 'h w c -> c h w')
            # image_wrist = rearrange(image_wrist, 'h w c -> c h w')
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