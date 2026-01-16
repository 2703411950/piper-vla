import time
import numpy as np
import cv2
from drivers.arm import PiperArm
from drivers.camera import RealSenseCamera
from data_utils.recoder import DataRecorder

def main():
    print("=== 双臂被动数据采集 (只采从臂) ===")
    
    # --- 1. 连接两个从臂 (Slave Arms) ---
    try:
        # enable_for_sampling=True 必须开，否则读不到电机数据
        # 不需要 set_can_ctrl_mode，因为从臂已经被底层主从模式接管了
        print("正在连接从臂...")
        slave_left = PiperArm(can_name="can0", enable_for_sampling=True)
        slave_right = PiperArm(can_name="can1", enable_for_sampling=True)
        print("✅ 双臂连接成功")
    except Exception as e:
        print(f"❌ 机械臂连接失败: {e}")
        return

    # --- 2. 初始化录制器 ---
    recorder = DataRecorder(left_arm=slave_left, right_arm=slave_right, save_dir="../data", fps=30)
    
    print("\n等待系统预热 (2秒)...")
    time.sleep(2)
    print("\n=== 系统就绪 | 请操作主手 | 按 Ctrl+C 结束录制 ===")

    episode_idx = 0
    
    try:
        while True:
            t0 = time.time()
            
            # --- 核心采集 ---
            # 不需要传 action，recorder 内部会自动读取从臂状态作为 action
            success = recorder.step()
            
            # --- 可视化 (可选) ---
            # if success:
            #     latest = recorder.data_buffer[-1]
            #     # 拼图
            #     imgs = latest['observations']['images']
            #     preview = np.hstack((imgs['top'], imgs['right'], imgs['left']))
            #     preview = cv2.resize(preview, (0, 0), fx=0.5, fy=0.5)
                
            #     # 打印数据监视
            #     # qpos 是 14维向量，前7个是左臂，后7个是右臂
            #     qpos = latest['observations']['qpos']
            #     left_grip = qpos[6]   # 左臂夹爪
            #     right_grip = qpos[13] # 右臂夹爪
                
            #     cv2.putText(preview, f"L_Grip:{left_grip:.1f} R_Grip:{right_grip:.1f}", 
            #                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
            #     cv2.imshow("Passive Recording", preview)
            #     if cv2.waitKey(1) == ord('q'): break

            # 打印进度
            if success:
                print(f"\r[Rec] Buffer: {len(recorder.data_buffer)} | Ep: {episode_idx}", end="")
            
            # 30Hz 控频
            dt = time.time() - t0
            time.sleep(max(0, 0.033 - dt))

    except KeyboardInterrupt:
        print("\n\n停止录制，保存数据...")
        recorder.save_to_disk(episode_idx)
        # episode_idx += 1 # 如果你想在这里接着录下一集
        
    finally:
        recorder.close()
        # cv2.destroyAllWindows()

if __name__ == "__main__":
    main()