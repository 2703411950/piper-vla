import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_utils.robot_controller import RobotController
from drivers.piper_arm import PiperArm
from drivers.realsense_camera import RealSenseCamera

CAMERA_CONFIG = {
    "main":   "151222071331",
    "right": "152122078363",
    "left": "213622075557"
}

def main():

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

    rc.start()
    print("RobotController 已启动，运行 2 秒钟进行测试...")
    time.sleep(2)

    res = rc.collect_data()
    print("✅ 数据采集完成，结果预览:")
    print(res)

    # print(f"采集到的数据条数: {len(res['arm']['left'])} (左臂), {len(res['arm']['right'])} (右臂)")
    # print(f"采集到的图像帧数: {len(res['cam']['left'])} (左相机), {len(res['cam']['right'])} (右相机), {len(res['cam']['main'])} (主相机)")

    rc.stop()

    


if __name__ == "__main__":
    main()