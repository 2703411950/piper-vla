import cv2
import pandas as pd
import numpy as np
import argparse
import os
import sys
from pathlib import Path

# 配置：最大深度显示距离 (毫米)
MAX_DEPTH_MM = 1500 

def normalize_depth(depth_img):
    """将 16-bit 深度图转换为 8-bit 彩色热力图"""
    depth_img = np.clip(depth_img, 0, MAX_DEPTH_MM)
    depth_norm = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_norm.astype(np.uint8)
    return cv2.applyColorMap(255 - depth_uint8, cv2.COLORMAP_JET)

def draw_plots(img, data_history, current_idx, width, height):
    """绘制数据波形图 (已修复索引偏移 Bug)"""
    plot_bg = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 安全检查
    if data_history is None or len(data_history) == 0: 
        return plot_bg

    # 定义窗口范围
    window_size = 150
    start = max(0, current_idx - window_size)
    end = min(len(data_history), current_idx + 50)
    
    segment = data_history[start:end]
    seg_len = len(segment)
    
    if seg_len < 2: return plot_bg

    # ✅ 修复后的坐标映射函数
    # i 是 segment 内部的索引 (0 到 seg_len)，不需要减 start
    def to_pt(i, val):
        # X轴: 均匀分布在画布宽度上
        x = int(i * (width / seg_len))
        
        # Y轴: 简单放大数值 (根据你的数据范围调整)
        # 假设关节角度/夹爪行程范围大概在 -100 到 100 之间
        # 这里用 height/2 作为零点
        scale_y = 3.0 # 垂直放大倍率，觉得波形太平可以改大
        y = int(height/2 - val * scale_y)
        y = np.clip(y, 0, height-1)
        return (x, y)

    # 画线
    # 注意：segment 的索引是从 0 到 seg_len
    for i in range(1, seg_len):
        # 左夹爪 (Index 6) - 绿色
        l_val = segment[i][6] 
        l_prev = segment[i-1][6]
        cv2.line(plot_bg, to_pt(i, l_val), to_pt(i-1, l_prev), (0, 255, 0), 2)
        
        # 右夹爪 (Index 13) - 蓝色
        r_val = segment[i][13]
        r_prev = segment[i-1][13]
        cv2.line(plot_bg, to_pt(i, r_val), to_pt(i-1, r_prev), (255, 100, 0), 2)

    # ✅ 画当前帧竖线 (红色)
    # 红线代表 current_idx，它在 segment 中的位置是 current_idx - start
    red_line_local_idx = current_idx - start
    curr_x = int(red_line_local_idx * (width / seg_len))
    
    cv2.line(plot_bg, (curr_x, 0), (curr_x, height), (0, 0, 255), 2)
    
    cv2.putText(plot_bg, "Green: Left Gripper | Blue: Right Gripper", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return plot_bg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='task_bimanual', help='任务名称')
    parser.add_argument('--episode', type=int, default=0, help='要查看的 episode 编号')
    parser.add_argument('--output', type=str, default='vis_output.mp4', help='保存的视频文件名')
    args = parser.parse_args()

    root = Path(f"./data/{args.task}")
    chunk_id = args.episode // 1000
    chunk_str = f"chunk-{chunk_id:03d}"
    ep_str = f"episode_{args.episode:06d}"

    # 1. 加载 Parquet
    parquet_path = root / "data" / chunk_str / f"{ep_str}.parquet"
    if not parquet_path.exists():
        print(f"❌ 找不到 Parquet 文件: {parquet_path}")
        return
    
    print(f"📂 加载数据: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    actions = np.array(df['action'].tolist()) 
    timestamps = df['timestamp'].values
    total_frames = len(df)

    # 2. 准备视频源
    video_caps = {}
    video_names = ["top", "left", "right"]
    for name in video_names:
        vid_path = root / "videos" / chunk_str / f"observation.images.{name}" / f"{ep_str}.mp4"
        if vid_path.exists():
            video_caps[name] = cv2.VideoCapture(str(vid_path))

    # 3. 准备深度图源
    depth_paths = {}
    for name in video_names:
        d_path = root / "images" / chunk_str / f"observation.images.{name}_depth" / ep_str
        if d_path.exists():
            depth_paths[name] = sorted(list(d_path.glob("*.png")))

    # 4. 准备输出视频写入器
    writer = None
    print(f"🎬 开始生成视频，共 {total_frames} 帧...")

    for idx in range(total_frames):
        # --- 读取画面 ---
        images_to_show = []
        for name in video_names:
            if name in video_caps:
                video_caps[name].set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = video_caps[name].read()
                if ret:
                    cv2.putText(frame, f"RGB: {name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                    images_to_show.append(frame)
                else:
                    images_to_show.append(np.zeros((480, 640, 3), dtype=np.uint8))

        # --- 读取深度 ---
        depth_images_show = []
        for name in video_names:
            if name in depth_paths and idx < len(depth_paths[name]):
                depth_raw = cv2.imread(str(depth_paths[name][idx]), cv2.IMREAD_UNCHANGED)
                if depth_raw is not None:
                    depth_color = normalize_depth(depth_raw)
                    cv2.putText(depth_color, f"Depth: {name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
                    depth_images_show.append(depth_color)
                else:
                    depth_images_show.append(np.zeros((480, 640, 3), dtype=np.uint8))
            else:
                 depth_images_show.append(np.zeros((480, 640, 3), dtype=np.uint8))

        # --- 拼合 ---
        if images_to_show:
            top_row = np.hstack(images_to_show)
            bot_row = np.hstack(depth_images_show) if depth_images_show else None
            
            if bot_row is not None:
                full_img = np.vstack([top_row, bot_row])
            else:
                full_img = top_row
            
            # --- 绘制数据曲线 ---
            h, w, _ = full_img.shape
            plot_img = draw_plots(None, actions, idx, w, 200)
            
            # 最终合成
            final_display = np.vstack([full_img, plot_img])
            
            # 缩放 (保持偶数尺寸，否则 mp4 编码器可能会报错)
            display_h, display_w = final_display.shape[:2]
            scale = 0.8
            if display_w > 1920: scale = 0.6
            new_w = int(display_w * scale)
            new_h = int(display_h * scale)
            # 确保是偶数
            if new_w % 2 != 0: new_w -= 1
            if new_h % 2 != 0: new_h -= 1
            
            final_display = cv2.resize(final_display, (new_w, new_h))
            
            # 绘制信息
            ts = timestamps[idx]
            info_txt = f"Frame: {idx}/{total_frames} | Time: {ts:.3f}s"
            cv2.putText(final_display, info_txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # --- 初始化写入器 (第一帧时) ---
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(args.output, fourcc, 30, (new_w, new_h))
                print(f"📏 视频分辨率: {new_w}x{new_h}")

            # 写入文件
            writer.write(final_display)

            # 打印进度
            if idx % 10 == 0:
                print(f"\r⏳ 处理进度: {idx}/{total_frames} ({(idx/total_frames)*100:.1f}%)", end="")
                sys.stdout.flush()

    print("\n✅ 处理完成！")
    
    # 释放资源
    if writer: writer.release()
    for cap in video_caps.values(): cap.release()
    
    print(f"💾 视频已保存为: {args.output}")
    print("👉 请将该文件下载到本地播放以检查对齐情况。")

if __name__ == "__main__":
    main()