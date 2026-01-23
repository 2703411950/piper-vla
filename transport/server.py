# transport/server.py
from fastapi import FastAPI, Request, Response
import uvicorn
import logging
import time
# 【修改】引入新的序列化工具
from .protocol import unpackb, packb

logger = logging.getLogger(__name__)

class HTTPServer:
    def __init__(self, port: int = 8000, inference_engine=None):
        self.port = port
        self.engine = inference_engine
        self.app = FastAPI(title="VLA Inference Server")

        # 注册路由
        self.app.add_api_route("/predict", self.predict_endpoint, methods=["POST"])
        # 【新增】健康检查接口，方便在浏览器确认 Proxy 是否通畅
        self.app.add_api_route("/", self.health_check, methods=["GET"])

    async def health_check(self):
        return {"status": "ok", "msg": "VLA Server is running"}

    async def predict_endpoint(self, request: Request):
        try:
            # 1. 获取原始二进制数据
            raw_body = await request.body()
            
            # 2. 【修改】反序列化 (MsgPack -> Dict/Numpy)
            input_data = unpackb(raw_body)
            
            # 记录日志 (只打印 keys 防止刷屏)
            if isinstance(input_data, dict):
                logger.info(f"Received keys: {list(input_data.keys())}")
                
            

            # 3. 推理
            start_time = time.time()
            if self.engine:
                result = self.engine.predict(input_data)
            else:
                result = {"status": "error", "msg": "Engine not loaded"}
            
            cost_time = time.time() - start_time
            logger.info(f"Inference time: {cost_time:.4f}s")

            # 4. 【修改】序列化结果
            response_bytes = packb(result)

            # 5. 【修改】返回二进制响应，设置正确的 Header
            return Response(content=response_bytes, media_type="application/msgpack")

        except Exception as e:
            logger.error(f"Server Error: {e}", exc_info=True)
            return Response(content=str(e).encode(), status_code=500)

    def run(self):
        logger.info(f"Starting HTTP Inference Server on port {self.port}...")
        uvicorn.run(self.app, host="0.0.0.0", port=self.port)