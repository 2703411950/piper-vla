import h5py
import numpy as np
import os
import argparse
import matplotlib

# ✅ 设置无头模式，无需显示器也能运行，防止报错
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

DEFAULT_PATH = "./data/task_bimanual/episode_0.h5"
OUTPUT_PLOT = "verification_plot.png"

def save_joint_plot(qpos, timestamps, filename):
    """
    保存关节曲线图到文件
    保留原版布局: 上方左右分栏显示关节，下方通栏显示夹爪
    """
    print(f"📈 正在绘制关节数据曲线...")
    try:
        plt.figure(figsize=(12, 6))
        
        # 左臂 (左上角)
        plt.subplot(2, 2, 1)
        for i in range(6):
            plt.plot(timestamps, qpos[:, i], label=f'J{i+1}')
        plt.title("Left Arm Joints (Rad)")
        plt.legend(fontsize='small', loc='upper right')
        plt.grid(True)

        # 右臂 (右上角)
        plt.subplot(2, 2, 2)
        for i in range(6):
            plt.plot(timestamps, qpos[:, 7+i], label=f'J{i+1}')
        plt.title("Right Arm Joints (Rad)")
        plt.legend(fontsize='small', loc='upper right')
        plt.grid(True)

        # 夹爪 (下方整行)
        plt.subplot(2, 1, 2)
        plt.plot(timestamps, qpos[:, 6], label='Left Gripper (mm)', color='blue')
        plt.plot(timestamps, qpos[:, 13], label='Right Gripper (mm)', color='orange')
        plt.title("Grippers (mm)")
        plt.legend()
        plt.grid(True)
        plt.xlabel("Time (s)")
        
        plt.tight_layout()
        plt.savefig(filename) # ✅ 保存图片
        print(f"📊 关节曲线图已保存至: {filename}")
        plt.close()
    except Exception as e:
        print(f"⚠️ 绘图失败: {e}")

def check_dataset(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return

    print(f"🔍 正在检查: {file_path}")
    
    try:
        with h5py.File(file_path, 'r') as f:
            # --- 基础信息 ---
            fps = f.attrs.get('fps', 30)
            
            # 兼容性读取
            if 'action' in f:
                data_len = f['action'].shape[0]
            elif 'observations/qpos' in f:
                data_len = f['observations/qpos'].shape[0]
            else:
                print("❌ 无法找到数据长度")
                return

            # 计算时长
            duration = data_len / fps if fps > 0 else 0
            print(f"  - 总帧数: {data_len}")
            print(f"  - 估算时长: {duration:.2f} 秒 ({duration/60:.2f} 分钟)")
            
            # 读取数据
            qpos = f['observations/qpos'][:]
            timestamps = f['timestamp'][:]
            
            # 数据完整性检查
            if np.allclose(qpos, 0):
                print("❌ 警告: 机械臂数据全为 0！")
            else:
                print("✅ 数据校验通过 (非全0)")

            # --- 仅执行绘图 ---
            save_joint_plot(qpos, timestamps, OUTPUT_PLOT)
            
            # 提示用户虽然不生成视频，但文件里其实是有图的
            if 'observations/images' in f:
                print("ℹ️  (注: 视频生成已跳过，但HDF5文件中包含图像数据)")

    except Exception as e:
        print(f"❌ 读取失败: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default=DEFAULT_PATH, help='HDF5文件路径')
    args = parser.parse_args()
    
    check_dataset(args.file)