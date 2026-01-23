# robot_main.py
from transport.client import InferenceClient
import numpy as np
import time
import json
import logging
import sys
import os


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler("log/robot_operation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("RobotMain")

from data_utils.robot_controller import RobotController
from drivers.piper_arm import PiperArm
from drivers.realsense_camera import RealSenseCamera

CAMERA_CONFIG = {
    "main":   "151222071331",
    "right": "152122078363",
    "left": "213622075557"
}

def start_devices():
    # --- 1. 连接两个从臂 (Slave Arms) ---
    try:
        logger.info("正在连接从臂...")
        left_arm = PiperArm(can_name="can0", enable_for_sampling=True)
        right_arm = PiperArm(can_name="can1", enable_for_sampling=True)
        logger.info("✅ 双臂连接成功")
    except Exception as e:
        logger.error(f"❌ 机械臂连接失败: {e}", exc_info=True)
        raise e  # 连接失败直接抛出，不要返回 None

    logger.info("\n[Recorder] 正在初始化多相机系统 (RGB + Depth)...")
    cameras = {}
    for name, serial in CAMERA_CONFIG.items():
        try:
            cam = RealSenseCamera(device_id=serial, width=640, height=480, fps=30)
            cam.connect()
            cameras[name] = cam
            logger.info(f"✅ 相机 [{name}] 就绪")
        except Exception as e:
            logger.error(f"❌ 相机 [{name}] 初始化失败: {e}")
            raise e 
    return left_arm, right_arm, cameras

def stop_devices(left_arm, right_arm, cameras):
    logger.info("正在停止设备...")
    try:
        if left_arm: left_arm.close()
        if right_arm: right_arm.close()
        if cameras:
            for cam in cameras.values():
                cam.close()
        logger.info("✅ 所有设备已断开连接。")
    except Exception as e:
        logger.error(f"关闭设备时发生错误: {e}")

def main():
    proxy_url = "https://nat-notebook-inspire.sii.edu.cn/ws-6040202d-b785-4b37-98b0-c68d65dd52ce/project-3cc580f0-7528-47d3-8456-ed6994854373/user-c544f38e-05a6-49f5-88a8-77b047301bc4/vscode/d1da3813-0b66-47c4-8f1d-9c084003107b/d5fc2dba-3ad6-4ea3-9823-945ba77bc8ba/proxy/8000/"
    # 初始化客户端
    client = InferenceClient(server_url=proxy_url)
    
    # 变量初始化，防止 finally 中访问未定义的变量报错
    left_arm, right_arm, cameras = None, None, None
    rc = None

    try:
        # 1. 启动硬件
        # left_arm, right_arm, cameras = start_devices()
        
        # 2. 启动控制器线程
        rc = RobotController(left_arm, right_arm, cameras["main"], cameras["left"], cameras["right"])
        # rc = RobotController()
        rc.start()

        logger.info("🚀 系统就绪，开始进入推理循环 (按 Ctrl+C 停止)...")
        
        # --- 核心循环 ---
        step_count = 0
        while True:
            step_start = time.time()
            step_count += 1
            
            # A. 收集数据
            logger.debug(f"[{step_count}] Collecting data...")
            input_data = rc.collect_data()
            # input_data = rc.collect_mock_data()
            
            if input_data is None:
                logger.warning(f"[{step_count}] 数据收集失败 (传感器未同步)，跳过本帧...")
                time.sleep(0.01)
                continue

            # B. 添加指令 (如果是固定指令)
            input_data['instruction'] = "Pick up both bottles and put down"
            
            # C. 发送推理请求
            logger.info(f"[{step_count}] Sending request...")
            inf_start = time.time()
            try:
                result = client.predict(input_data)
            except Exception as e:
                logger.error(f"[{step_count}] 推理请求失败: {e}")
                time.sleep(0.1)
                continue
            
            inf_cost = (time.time() - inf_start) * 1000
            logger.info(f"[{step_count}] Inference: {inf_cost:.2f}ms")

            # D. 执行动作
            # 注意：execute_action_chunk 内部需要有控制频率的 sleep，否则循环会跑得太快
            rc.execute_action_chunk(result)

    except KeyboardInterrupt:
        logger.info("\n🛑 捕获到 Ctrl+C，正在安全退出...")
    
    except Exception as e:
        logger.error(f"发生未预期的错误: {e}", exc_info=True)
    
    finally:
        # 无论如何（正常退出或报错）都执行清理
        if rc:
            rc.stop()
            pass
        stop_devices(left_arm, right_arm, cameras)
        logger.info("程序已结束。")

if __name__ == "__main__":
    main()