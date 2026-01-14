from base import ArmBase
from piper_sdk import *
from typing import Dict,Any,Optional,List
import math

class PiperArm(ArmBase):
    def __init__(self,driver):
        self.driver=driver

    def get_state(self)->Dict[str,Any]:
        """
        Returns
        -------
        state : Dict[str, Any]
            标准化状态字典，字段如下：

            - ts: Optional[float]
                本次状态快照的统一时间戳（秒）。
                取 ts_joint 与 ts_gripper 中较新的一个（max）。
                *注意*：关节与夹爪来自不同 CAN 消息，时间戳可能不完全一致。

            - ts_joint: Optional[float]
                关节角反馈消息的时间戳（秒），来自 GetArmJointMsgs().time_stamp。

            - ts_gripper: Optional[float]
                夹爪反馈消息的时间戳（秒），来自 GetArmGripperMsgs().time_stamp。

            - joint_pos: List[float]
                6 个关节角，单位：弧度 (rad)。
                顺序：[j1, j2, j3, j4, j5, j6]
                由 SDK 的 0.001 度反馈转换而来：
                    joint_deg = raw * 1e-3 (deg)
                    joint_rad = deg * pi / 180

            - joint_pos_deg: List[float]
                6 个关节角，单位：度 (deg)。

            - gripper: Dict[str, Any]
                夹爪状态字典：
                - stroke_mm: float
                    夹爪行程/开合量，单位：毫米 (mm)，由 0.001 mm 转换而来（raw * 1e-3）。
                - effort_Nm: float
                    夹爪力矩，单位：牛·米 (N·m)，由 0.001 N·m 转换而来（raw * 1e-3）。
                - foc_status: Any
                    夹爪状态码/状态位（SDK 原样返回）。

            - arm_status: Optional[Dict[str, Any]]
                （可选）机械臂整体状态（若 driver 提供 GetArmStatus）。
                字段包括：
                - ctrl_mode: int
                - arm_status: int
                - mode_feed: int
                - teach_status: int
                - motion_status: int
                - trajectory_num: int
                - err_status: Any
                - ts_status: Optional[float]
                如果 driver 不支持 GetArmStatus 或读取异常，则为 None。
        """
        j=self.driver.GetArmJointMsgs()
        ts_joint:Optional[float]=getattr(j,"time_stamp",None)
        joint_deg:List[float]=[ 
            # 将毫度转成度 
            j.joint_1*1e-3,
            j.joint_2*1e-3,
            j.joint_3*1e-3,
            j.joint_4*1e-3,
            j.joint_5*1e-3,
            j.joint_6*1e-3,
        ]
        joint_rad:List[float]=[d*math.pi/180.0 for d in joint_deg]

        g=self.driver.GetArmGripperMsgs()
        ts_gripper:Optional[float]=getattr(g,"time_stamp",None)
        gripper={
            "stroke_mm":g.grippers_angle*1e-3,
            "effort_Nm":g.grippers_effort*1e-3,
            "foc_status":g.foc_status,
        }

        ts_candidates=[t for t in [ts_joint,ts_gripper] if t is not None]
        ts:Optional[float]=max(ts_candidates) if ts_candidates else None

        arm_status=None
        if hasattr(self.driver,"GetArmstatus"):
            try:
                s=self.driver.GetArmStatus()
                arm_status={
                    "ctrl_mode":s.ctrl_mode,
                    "arm_status":s.arm_status,
                    "mode_feed":s.mode_feed,
                    "teach_status":s.teach_status,
                    "motion_status":s.motion_status,
                    "trajectory_num":s.trajectory_num,
                    "err_status":s.err_status,
                    "ts_status":getattr(s,"time_stamp",None)
                }
            except:
                arm_status=None

        return {
            "ts":ts,
            "ts_joint":ts_joint,
            "ts_gripper":ts_gripper,
            "joint_pos":joint_rad,
            "joint_pos_deg":joint_deg,
            "gripper":gripper,
            "arm_status":arm_status
        }
    
    def execute_action(self, action):
        raise NotImplementedError("")


        

    
