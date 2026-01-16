# robot_main.py
from transport.client import InferenceClient
import numpy as np
import time
import json

def MockDataCollector():
    # 模拟数据
    fake_image_main = np.zeros((224, 224, 3), dtype=np.uint8)
    fake_image_wrist = np.zeros((224, 224, 3), dtype=np.uint8)
    fake_task = "Pick up the red cup"
    fake_state = [0.1, 0.2, 0.3]

    return fake_image_main, fake_image_wrist, fake_task, fake_state

def main():
    client = InferenceClient(server_ip="127.0.0.1", port=8000)

    # --- 1. 连接两个从臂 (Slave Arms) ---
    try:
        # enable_for_sampling=True 必须开，否则读不到电机数据
        # 不需要 set_can_ctrl_mode，因为从臂已经被底层主从模式接管了
        print("正在连接从臂...")
        left_arm = PiperArm(can_name="can0", enable_for_sampling=True)
        right_arm = PiperArm(can_name="can1", enable_for_sampling=True)
        print("✅ 双臂连接成功")
    except Exception as e:
        print(f"❌ 机械臂连接失败: {e}")
        return

    print("\n[Recorder] 正在初始化多相机系统 (RGB + Depth)...")
    cameras = {}
    for name, serial in CAMERA_CONFIG.items():
        try:
            # 确保这里 width/height 和你的相机驱动设置一致
            cam = RealSenseCamera(device_id=serial, width=640, height=480, fps=30)
            cam.connect()
            cameras[name] = cam
            print(f"✅ 相机 [{name}] 就绪")
        except Exception as e:
            print(f"❌ 相机 [{name}] 初始化失败: {e}")
            raise e 

    rc = RobotController(left_arm, right_arm, cameras["main"], cameras["left"], cameras["right"])

    input_data = rc.collect_data()
    input_data['instruction'] = "Move to the target position"
    print(json.dumps(input_data, indent=4, ensure_ascii=False))

    print("Sending request...")
    start_time = time.time()
    result = client.predict(input_data)

    cost = (time.time() - start_time) * 1000
    print(f"Got response in {cost:.2f}ms: {result}")

    rc.stop()

if __name__ == "__main__":
    main()