# transport/server.py
from fastapi import FastAPI, Request, Response
import uvicorn
import logging
import numpy as np
from .protocol import SimpleSerializer
import logging
import time

logger = logging.getLogger(__name__)

# 定义接口类，方便外部注入模型
class HTTPServer:
    def __init__(self, port: int = 8000, inference_engine=None):
        self.port = port
        self.engine = inference_engine
        self.app = FastAPI()

        # 注册路由
        self.app.add_api_route("/predict", self.predict_endpoint, methods=["POST"])

    async def predict_endpoint(self, request: Request):
        """
        接收二进制流 -> 反序列化 -> 推理 -> 序列化 -> 返回二进制流
        """
        try:
            # 1. 获取原始二进制数据
            raw_body = await request.body()
            
            # 2. 反序列化
            input_data = SimpleSerializer.unpack(raw_body)
            # input_data 结构示例: {'image': np.array(...), 'text': 'pick up cup'}
            logging.info(f"Received input data: {input_data}")

            # 3. 推理 (如果引擎未加载，返回空)
            start_time = time.time()
            if self.engine:
                result = self.engine.predict(input_data)
            else:
                result = {"status": "error", "msg": "Engine not loaded"}
            end_time = time.time()
            logging.info(f"Inference time: {end_time - start_time:.4f} seconds")

            # 4. 序列化结果
            response_bytes = SimpleSerializer.pack(result)

            # 5. 返回二进制响应 (media_type很重要)
            return Response(content=response_bytes, media_type="application/octet-stream")

        except Exception as e:
            logger.error(f"Server Error: {e}")
            return Response(content=str(e).encode(), status_code=500)

    def run(self):
        """启动服务"""
        logger.info(f"Starting HTTP Inference Server on port {self.port}...")
        uvicorn.run(self.app, host="0.0.0.0", port=self.port)