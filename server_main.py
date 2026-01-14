# server_main.py
from transport.server import HTTPServer
import numpy as np

# 模拟一个 VLA 模型类
class MockVLAModel:
    def predict(self, inputs):
        print(f"Received Image Main Shape: {inputs['image_main'].shape}")
        print(f"Received Image Wrist Shape: {inputs['image_wrist'].shape}")
        print(f"Instruction: {inputs['instruction']}")
        # 返回一个假动作
        return {"action": np.random.rand(7), "status": "ok"}

if __name__ == "__main__":
    engine = MockVLAModel()
    server = HTTPServer(port=8000, inference_engine=engine)
    server.run()