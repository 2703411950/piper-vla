import h5py
import numpy as np
import cv2
import os
import argparse
import matplotlib.pyplot as plt

DEFAULT_PATH = "./data/task_bimanual/episode_0.h5"
OUTPUT_VIDEO = "verification_video.mp4"
OUTPUT_PLOT = "verification_plot.png"

def normalize_depth(depth_img):
    depth_img = np.clip(depth_img, 0, 2000) 
    norm = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    color_depth = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return color_depth

def save_joint_plot(qpos, timestamps, filename):
    """保存关节曲线图到文件，而不是弹窗显示"""
    try:
        plt.figure(figsize=(12, 6))
        
        # 左臂
        plt.subplot(2, 2, 1)
        for i in range(6):
            plt.plot(timestamps, qpos[:, i], label=f'J{i+1}')
        plt.title("Left Arm Joints (Rad)")
        plt.legend(fontsize='small', loc='upper right')
        plt.grid(True)

        # 右臂
        plt.subplot(2, 2, 2)
        for i in range(6):
            plt.plot(timestamps, qpos[:, 7+i], label=f'J{i+1}')
        plt.title("Right Arm Joints (Rad)")
        plt.legend(fontsize='small', loc='upper right')
        plt.grid(True)

        # 夹爪
        plt.subplot(2, 1, 2)
        plt.plot(timestamps, qpos[:, 6], label='Left Gripper (mm)', color='blue')
        plt.plot(timestamps, qpos[:, 13], label='Right Gripper (mm)', color='orange')
        plt.title("Grippers (mm)")
        plt.legend()
        plt.grid(True)
        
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
    
    with h5py.File(file_path, 'r') as f:
        # --- 基础信息 ---
        fps = f.attrs.get('fps', 30)
        count = f['action'].shape[0]
        print(f"  - 总帧数: {count} | FPS: {fps}")
        
        qpos = f['observations/qpos'][:]
        timestamps = f['timestamp'][:]
        
        if np.allclose(qpos, 0):
            print("❌ 警告: 机械臂数据全为 0！")
        
        # --- 1. 保存曲线图 ---
        save_joint_plot(qpos, timestamps, OUTPUT_PLOT)

        # --- 2. 生成验证视频 ---
        if 'observations/images' in f:
            print(f"🎬 正在生成验证视频: {OUTPUT_VIDEO} ...")
            img_grp = f['observations/images']
            
            # 读取数据
            rgb_top = img_grp['top'][:]
            rgb_left = img_grp['left'][:]
            rgb_right = img_grp['right'][:]
            dep_top = img_grp['top_depth'][:]
            dep_left = img_grp['left_depth'][:]
            dep_right = img_grp['right_depth'][:]
            
            # 初始化视频写入器
            # 先计算一帧的大小来确定视频尺寸
            sample_h, sample_w = rgb_top[0].shape[:2]
            # 最终画面是 2行3列，但缩放了 0.6 倍
            # 原始拼图尺寸: (H*2, W*3)
            canvas_h, canvas_w = sample_h * 2, sample_w * 3
            target_w = int(canvas_w * 0.6)
            target_h = int(canvas_h * 0.6)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 或者 'XVID'
            out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (target_w, target_h))

            for idx in range(count):
                # 拼接 RGB
                row_rgb = np.hstack([rgb_left[idx], rgb_top[idx], rgb_right[idx]])
                # 拼接 Depth
                d_l = normalize_depth(dep_left[idx])
                d_t = normalize_depth(dep_top[idx])
                d_r = normalize_depth(dep_right[idx])
                row_dep = np.hstack([d_l, d_t, d_r])
                
                # 组合
                full_frame = np.vstack([row_rgb, row_dep])
                full_frame = cv2.resize(full_frame, (target_w, target_h))

                # 文字
                info = f"Frame: {idx}/{count} | Time: {timestamps[idx]:.3f}s"
                cv2.putText(full_frame, info, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                l_j1 = qpos[idx][0]
                r_j1 = qpos[idx][7]
                cv2.putText(full_frame, f"L_J1: {l_j1:.2f} | R_J1: {r_j1:.2f}", 
                           (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                # ✅ 写入视频帧而不是显示
                out.write(full_frame)
                
                if idx % 50 == 0:
                    print(f"\r   进度: {idx}/{count}", end="")

            out.release()
            print(f"\n✅ 视频生成完成! 请下载 {OUTPUT_VIDEO} 查看。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, default=DEFAULT_PATH, help='HDF5文件路径')
    args = parser.parse_args()
    
    check_dataset(args.file)