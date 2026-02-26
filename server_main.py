# server_main.py
import sys
import logging
from transport.server import HTTPServer
from inference.mantis_engine import MantisEngine
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler("log/robot_operation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("RobotMain")

# 模拟一个 VLA 模型类
class MockVLAModel:
    def predict(self, inputs):
        print(f"Received Image Main Shape: {inputs['image_main'].shape}")
        print(f"Received Image Wrist Shape: {inputs['image_wrist'].shape}")
        print(f"Instruction: {inputs['instruction']}")
        # 返回一个假动作
        return {"action": np.random.rand(7), "status": "ok"}

def main():
    engine = MantisEngine(
        model_path="/inspire/hdd/global_user/yangyi-253108120173/inspire_shared/mount/advanced-machine-learning-and-deep-learning-applications/cyy/Mantis/output_unscrew_the_bottle_cap_agibot_image_action/mantis_unscrew_the_bottle_cap_image_action_agibot/checkpoint-54750",  # 替换为实际路径
        norm_file_path="inference/mantis_models/norm_stats.json"  # 替换为实际路径
    )
    engine.load_model()
    engine.warmup()
    
    server = HTTPServer(port=8000, inference_engine=engine)
    server.run()

if __name__ == "__main__":
    main()