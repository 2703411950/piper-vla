import pyrealsense2 as rs
import time

def reset_all_devices():
    ctx = rs.context()
    devices = ctx.query_devices()
    
    if len(devices) == 0:
        print("❌ 未检测到任何 RealSense 设备！(请检查 USB 连接)")
        return

    print(f"🔄 检测到 {len(devices)} 个设备，正在执行硬复位...")

    # 收集所有设备的序列号，因为复位会导致设备列表变化
    serials = []
    for dev in devices:
        try:
            sn = dev.get_info(rs.camera_info.serial_number)
            serials.append(sn)
            # 发送复位指令
            dev.hardware_reset()
            print(f"   - 设备 {sn} 已发送复位指令")
        except Exception as e:
            print(f"   - 设备复位失败: {e}")

    print("⏳ 等待设备重启并重新枚举 (约 5 秒)...")
    time.sleep(5)
    
    # 验证是否回来
    ctx = rs.context()
    new_devices = ctx.query_devices()
    print(f"✅ 复位完成。当前在线设备数: {len(new_devices)}")

if __name__ == "__main__":
    reset_all_devices()