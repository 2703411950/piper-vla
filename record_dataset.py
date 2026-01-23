import time
import numpy as np
import cv2
import os
import sys
from drivers.arm import PiperArm
from data_utils.recoder import DataRecorder

def main():
    print("=== 双臂数据采集系统 (自动摇操记录版) ===")
    
    # 1. 连接机械臂
    slave_left = PiperArm(can_name="can0", enable_for_sampling=True)
    slave_right = PiperArm(can_name="can1", enable_for_sampling=True)
    print("✅ 机械臂连接成功")

    # ✅ 修改1: 把保存路径提取成变量，方便后面扫描用
    save_path = "./data/task_bimanual"

    # 2. 初始化录制器
    recorder = DataRecorder(left_arm=slave_left, right_arm=slave_right, 
                            save_dir=save_path, # ✅ 修改2: 这里使用变量 save_path
                            fps=30, 
                            enable_cameras=True) 
    
    # 3. 启动所有后台线程
    recorder.start()
    
    print("\n=== 系统就绪 | 请直接操作机械臂 | 按 Ctrl+C 结束录制 ===")
    
    # ✅✅✅ [新增代码块 START] 自动计算下一个编号 ✅✅✅
    # 扫描文件夹，找到当前最大的编号，然后 +1
    if not os.path.exists(save_path): os.makedirs(save_path)
    exist_files = [f for f in os.listdir(save_path) if f.startswith('episode_') and f.endswith('.h5')]
    idxs = [int(f.split('_')[1].split('.')[0]) for f in exist_files]
    next_idx = max(idxs) + 1 if idxs else 0
    print(f"🔢 自动生成编号: Episode {next_idx}")
    # ✅✅✅ [新增代码块 END] ✅✅✅

    # ✅ 修改3: 这里传入计算好的 next_idx，而不是 0
    recorder.open_new_episode(next_idx) 
    
    start_time = time.time()
    
    try:
        while True:
            # 显示状态
            # 注意：recorder.raw_data 可能还没初始化完 top_cam，加个简单判断防报错
            if 'top_cam' in recorder.raw_data:
                cam_frames = len(recorder.raw_data['top_cam']['ts'])
            else:
                cam_frames = 0
                
            saved_frames = recorder.total_frames_written
            print(f"\r[Rec] Buffer: {cam_frames} | Saved: {saved_frames} | Time: {time.time()-start_time:.1f}s", end="")
            
            time.sleep(0.1)
            
            # 90秒自动停止
            if time.time() - start_time > 90: 
                print("\n⏰ 时间到，自动停止")
                break

    except KeyboardInterrupt:
        print("\n🛑 停止录制...")
        
    finally:
        recorder.finish_recording()
        slave_left.close()
        slave_right.close()
        # ✅ 修改4: 打印一下最终保存的文件名
        print(f"💾 文件已保存: episode_{next_idx}.h5")

if __name__ == "__main__":
    main()