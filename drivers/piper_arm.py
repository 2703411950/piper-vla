from multiprocessing import JoinableQueue
from .base import ArmBase
# from piper_sdk.interface.piper_interface_v2 import C_PiperInterface_V2
# from piper_sdk.utils.logger_mag import LogLevel
from piper_sdk import C_PiperInterface_V2, LogLevel
from typing import Dict, Any, Optional, List
import math
import time

JOINT_FACTOR = 57295.7795 # 1000 * 180 / 3.1415926
GRIPPER_FACTOR = 70 * 1000 # 0.001 mm -> mm

def _enum_to_name(x: Any) -> Any:
    return getattr(x, "name", x)


def _obj_bool_dict(obj: Any) -> Optional[Dict[str, bool]]:
    if obj is None:
        return None
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            if isinstance(v, bool):
                out[k] = v
        return out
    return None


class PiperArm(ArmBase):
    def __init__(self, can_name: str, enable_for_sampling: bool = False, set_can_ctrl_mode: bool = False):
        self.name = can_name
        self.driver = C_PiperInterface_V2(
            can_name=can_name,
            judge_flag=True,
            can_auto_init=True,
            logger_level=LogLevel.WARNING,
        )
        self._connected = False
        self._enabled = False

        self.driver.ConnectPort(can_init=False, piper_init=True, start_thread=True)
        self._connected = True

        if set_can_ctrl_mode:
            self.driver.ModeCtrl(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=30, is_mit_mode=0x00)

        if enable_for_sampling:
            self.driver.EnableArm(motor_num=7, enable_flag=0x02)
            self._enabled = True

        print("connect:", self.driver.get_connect_status())
        print("isOk:", self.driver.isOk())
        print("can_fps:", self.driver.GetCanFps())

    def get_state(self) -> Dict[str, Any]:
        DEG2RAD = math.pi / 180.0

        jmsg = self.driver.GetArmJointMsgs()  
        ts_joint: Optional[float] = jmsg.time_stamp
        j = jmsg.joint_state  
        joint_raw_mdeg = [j.joint_1 / JOINT_FACTOR, j.joint_2 / JOINT_FACTOR, j.joint_3 / JOINT_FACTOR, j.joint_4 / JOINT_FACTOR, j.joint_5 / JOINT_FACTOR, j.joint_6 / JOINT_FACTOR]  # 0.001 deg
        joint_deg = [v * 1e-3 for v in joint_raw_mdeg]
        joint_rad = [d * DEG2RAD for d in joint_deg]
        
        hmsg = self.driver.GetArmHighSpdInfoMsgs()  
        ts_high: Optional[float] = hmsg.time_stamp
        high_hz = hmsg.Hz

        motors = []
        for i in range(1, 7):
            m = getattr(hmsg, f"motor_{i}")  
            motors.append({
                "index": i,
                "can_id": m.can_id,
                "motor_speed_rad_s": m.motor_speed * 1e-3,  # 0.001 rad/s -> rad/s
                "current_raw": m.current,                   # 单位不明确，先 raw
                "pos_raw": m.pos,                           # 单位不明确，先 raw
                "effort_raw": m.effort,                     # 单位不明确，先 raw
            })

        gmsg = self.driver.GetArmGripperMsgs()  
        ts_gripper: Optional[float] = gmsg.time_stamp
        g = gmsg.gripper_state

        stroke_mm = g.grippers_angle / GRIPPER_FACTOR     # 0.001 mm -> mm
        effort_Nm = g.grippers_effort * 1e-3    # 0.001 -> Nm 
        status_code = getattr(g, "_status_code")  
        foc_status_obj = g.foc_status

        smsg = self.driver.GetArmStatus()  
        ts_status: Optional[float] = smsg.time_stamp
        s = smsg.arm_status 

        ctrl_mode = _enum_to_name(s._ctrl_mode)
        arm_status = _enum_to_name(s._arm_status)
        mode_feed = _enum_to_name(s._mode_feed)
        teach_status = _enum_to_name(s._teach_status)
        motion_status = _enum_to_name(s._motion_status)
        trajectory_num = s.trajectory_num
        err_code = getattr(s, "_err_code")
        err_status_obj = s.err_status

        ts_candidates = [x for x in [ts_joint, ts_high, ts_gripper, ts_status] if isinstance(x, (int, float))]
        ts = max(ts_candidates) if ts_candidates else None

        return {
            "ts": ts,
            "joint": {
                "time_stamp": ts_joint,
                "Hz": jmsg.Hz,
                "raw_mdeg": joint_raw_mdeg,
                "deg": joint_deg,
                "rad": joint_rad,
            },
            "high_spd": {
                "time_stamp": ts_high,
                "Hz": high_hz,
                "motors": motors,
            },
            "gripper": {
                "time_stamp": ts_gripper,
                "Hz": gmsg.Hz,
                "stroke_mm": stroke_mm,
                "effort_Nm": effort_Nm,
                "status_code": status_code,
                "foc_status": _obj_bool_dict(foc_status_obj),
            },
            "status": {
                "time_stamp": ts_status,
                "Hz": smsg.Hz,
                "ctrl_mode": ctrl_mode,
                "arm_status": arm_status,
                "mode_feed": mode_feed,
                "teach_status": teach_status,
                "motion_status": motion_status,
                "trajectory_num": trajectory_num,
                "err_code": err_code,
                "err_status": _obj_bool_dict(err_status_obj),
            },
        }

    def execute_action(self, action: List):

        print('right arm execute_action:', action)

        while(not self.driver.EnablePiper()):
            time.sleep(0.0005)
        self.driver.GripperCtrl(0,1000,0x01, 0)
            
        joint_0 = round(action[0] * JOINT_FACTOR)
        joint_1 = round(action[1] * JOINT_FACTOR)
        joint_2 = round(action[2] * JOINT_FACTOR)
        joint_3 = round(action[3] * JOINT_FACTOR)
        joint_4 = round(action[4] * JOINT_FACTOR)
        joint_5 = round(action[5] * JOINT_FACTOR)
        joint_6 = round(action[6] * GRIPPER_FACTOR)
        self.driver.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        self.driver.JointCtrl(joint_0, joint_1, joint_2, joint_3, joint_4, joint_5)
        self.driver.GripperCtrl(abs(joint_6), 1000, 0x01, 0)
        print(self.driver.GetArmStatus())

        # time.sleep(0.0005)

    def close(self):
        if self._connected:
            self.driver.DisconnectPort()
            self._connected = False

if __name__ == '__main__':
    pa = PiperArm('can0')

    total_time = 0.0
    time_list = []

    for i in range(101):
        start = time.time()
        # res = pa.driver.GetArmGripperMsgs()
        res = pa.get_state()
        end = time.time()
        single_time = end - start
        
        # 跳过第1次执行的耗时统计
        if i > 0:
            total_time += single_time
            time_list.append(single_time)

    # 计算99次的平均耗时
    avg_time = total_time / 100
    print(f"排除首次冷启动后, 100次平均耗时: {avg_time:.10f}秒")


    # print(pa.driver.GetArmGripperMsgs()) 

    # print(pa.get_state())
    