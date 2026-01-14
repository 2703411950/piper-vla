# robot_main.py
from transport.client import InferenceClient
import numpy as np
import time

def MockDataCollector():
    # 模拟数据
    fake_image_main = np.zeros((224, 224, 3), dtype=np.uint8)
    fake_image_wrist = np.zeros((224, 224, 3), dtype=np.uint8)
    fake_task = "Pick up the red cup"
    fake_state = [0.1, 0.2, 0.3]

    return fake_image_main, fake_image_wrist, fake_task, fake_state

def main():
    client = InferenceClient(server_ip="127.0.0.1", port=8000)

    fake_image_main, fake_image_wrist, fake_task, fake_state = MockDataCollector()

    print("Sending request...")
    start_time = time.time()

    result = client.predict(fake_image_main, fake_image_wrist, fake_task, fake_state)

    cost = (time.time() - start_time) * 1000
    print(f"Got response in {cost:.2f}ms: {result}")

if __name__ == "__main__":
    main()