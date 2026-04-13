import time
import os
import argparse
import re
from drivers.arm import PiperArm
from data_utils.recorder_lerobot import LeRobotRecorderV2 # 引用新的录制器

def get_next_episode_idx(save_dir):
    """从 temp_csv 目录推断下一个编号"""
    # 扫描 temp_csv 下的所有 chunk 目录
    csv_root = os.path.join(save_dir, "temp_csv")
    if not os.path.exists(csv_root): return 0
    
    max_idx = -1
    for chunk in os.listdir(csv_root):
        chunk_path = os.path.join(csv_root, chunk)
        if os.path.isdir(chunk_path):
            for file in os.listdir(chunk_path):
                # 匹配 episode_000000.csv (排除 _cam.csv)
                if file.endswith(".csv") and "_cam" not in file:
                    try:
                        idx = int(file.split('_')[1].split('.')[0])
                        if idx > max_idx: max_idx = idx
                    except: pass
    return max_idx + 1

def main():
    parser = argparse.ArgumentParser(description="双臂流式数据采集")
    parser.add_argument('--task', type=str, default='task_bimanual', help='任务名称')
    parser.add_argument('--episode_idx', type=int, default=-1, help='起始编号')
    args = parser.parse_args()

    save_dir = os.path.join("./data", args.task)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 自动计算编号
    if args.episode_idx < 0:
        episode_idx = get_next_episode_idx(save_dir)
    else:
        episode_idx = args.episode_idx

    print(f"=== 双臂采集系统 (LeRobot V2 Ready) ===")
    print(f"📂 任务目录: {save_dir}")
    print(f"🔢 起始编号: {episode_idx}")

    # 连接机械臂
    try:
        slave_left = PiperArm(can_name="can0", enable_for_sampling=True)
        slave_right = PiperArm(can_name="can1", enable_for_sampling=True)
        print("✅ 机械臂连接成功")
    except Exception as e:
        print(f"❌ 机械臂错误: {e}")
        return

    # 初始化录制器
    recorder = LeRobotRecorderV2(
        left_arm=slave_left, 
        right_arm=slave_right, 
        root_dir=save_dir, 
        fps=30, 
        arm_fps=200, 
        enable_cameras=True
    )

    try:
        while True:
            print(f"\n--- 准备录制 Episode {episode_idx} ---")
            i = input("👉 按 Enter 开始 (q 退出): ")
            if i.lower() == 'q': break
            
            # 开始
            recorder.start_episode(episode_idx)
            start_t = time.time()
            print("🔴 正在录制... (按 Enter 停止)")
            
            try:
                input() # 阻塞等待停止
            except KeyboardInterrupt:
                pass 
            
            # 停止
            duration = time.time() - start_t
            print(f"💾 正在保存 (时长 {duration:.1f}s)...")
            recorder.stop_episode()
            
            episode_idx += 1

    except KeyboardInterrupt:
        print("\n🛑 程序中断")
    finally:
        recorder.close()
        print("👋 退出")

if __name__ == "__main__":
    main()