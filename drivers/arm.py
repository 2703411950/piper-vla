from base import ArmBase
from piper_sdk.piper_sdk.interface.piper_interface_v2 import C_PiperInterface_V2
from piper_sdk.piper_sdk.utils.logger_mag import LogLevel
from typing import Dict, Any, Optional, List
import math


def _enum_to_name(x: Any) -> Any:
    # Enum => .name, 否则原样返回
    return getattr(x, "name", x)


def _obj_bool_dict(obj: Any) -> Optional[Dict[str, bool]]:
    # foc_status / err_status 这种对象：转成 {field: bool}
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
    def __init__(self, name: str, enable_for_sampling: bool = False, set_can_ctrl_mode: bool = False):
        self.name = name
        self.driver = C_PiperInterface_V2(
            can_name="can0",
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

        # ===== Joint =====
        jmsg = self.driver.GetArmJointMsgs()  # ArmJoint
        ts_joint: Optional[float] = jmsg.time_stamp
        j = jmsg.joint_state  # ArmMsgFeedBackJointStates (确定存在)
        joint_raw_mdeg = [j.joint_1, j.joint_2, j.joint_3, j.joint_4, j.joint_5, j.joint_6]  # 0.001 deg
        joint_deg = [v * 1e-3 for v in joint_raw_mdeg]
        joint_rad = [d * DEG2RAD for d in joint_deg]

        # ===== HighSpd =====
        hmsg = self.driver.GetArmHighSpdInfoMsgs()  # ArmMotorDriverInfoHighSpd
        ts_high: Optional[float] = hmsg.time_stamp
        high_hz = hmsg.Hz

        motors = []
        for i in range(1, 7):
            m = getattr(hmsg, f"motor_{i}")  # motor_1..motor_6 确定存在
            motors.append({
                "index": i,
                "can_id": m.can_id,
                "motor_speed_rad_s": m.motor_speed * 1e-3,  # 0.001 rad/s -> rad/s
                "current_raw": m.current,                   # 单位不在 dump 中明确，先 raw
                "pos_raw": m.pos,                           # 单位不在 dump 中明确，先 raw
                "effort_raw": m.effort,                     # dump 显示已是 float(经过系数)，先 raw
            })

        # ===== Gripper =====
        gmsg = self.driver.GetArmGripperMsgs()  # ArmGripper
        ts_gripper: Optional[float] = gmsg.time_stamp
        g = gmsg.gripper_state  # ArmMsgFeedBackGripper

        stroke_mm = g.grippers_angle * 1e-3     # 0.001 mm -> mm
        effort_Nm = g.grippers_effort * 1e-3    # 0.001 -> Nm (按你之前注释)
        status_code = getattr(g, "_status_code")  # 你 dump 里就是 _status_code
        foc_status_obj = g.foc_status

        # ===== Status =====
        smsg = self.driver.GetArmStatus()  # ArmStatus
        ts_status: Optional[float] = smsg.time_stamp
        s = smsg.arm_status  # ArmMsgFeedbackStatus

        ctrl_mode = _enum_to_name(s._ctrl_mode)
        arm_status = _enum_to_name(s._arm_status)
        mode_feed = _enum_to_name(s._mode_feed)
        teach_status = _enum_to_name(s._teach_status)
        motion_status = _enum_to_name(s._motion_status)
        trajectory_num = s.trajectory_num
        err_code = getattr(s, "_err_code")
        err_status_obj = s.err_status

        # ===== unified ts =====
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

    def execute_action(self):
        raise NotImplementedError("")

    def close(self):
        if self._connected:
            self.driver.DisconnectPort()
            self._connected = False

# arm = PiperArm("piper", enable_for_sampling=False, set_can_ctrl_mode=False)
# 在main中初始化对象 然后调用