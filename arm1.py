#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_monitor_node.py

上位机“只监听/发布反馈”的 Piper 节点（不发送任何运动控制帧）
- 不做 MasterSlaveConfig
- 不发送 MotionCtrl/JointCtrl/GripperCtrl/Enable/Disable
- 仅发布：arm_status / joint_states_single / end_pose / end_pose_euler
- 话题使用相对名，配合 roslaunch <group ns="left/right"> 隔离
"""

import math
import rospy
import rosnode
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_euler

from piper_sdk import C_PiperInterface
from piper_msgs.msg import PiperStatusMsg, PiperEulerPose


def check_ros_master():
    try:
        rosnode.rosnode_ping("rosout", max_count=1, verbose=False)
        rospy.loginfo("ROS Master is running.")
    except rosnode.ROSNodeIOException:
        rospy.logerr("ROS Master is not running.")
        raise RuntimeError("ROS Master is not running.")


class C_PiperMonitorNode:
    def __init__(self) -> None:
        check_ros_master()
        # 监听节点名建议稳定；namespace 用 group ns 做隔离
        rospy.init_node("piper_monitor_node", anonymous=False)

        # ---- Params ----
        self.can_port: str = rospy.get_param("~can_port", "can0")
        rospy.loginfo("%s = %s", rospy.resolve_name("~can_port"), self.can_port)

        self.gripper_exist: bool = bool(rospy.get_param("~gripper_exist", True))
        rospy.loginfo("%s = %s", rospy.resolve_name("~gripper_exist"), self.gripper_exist)

        self.pub_rate_hz: float = float(rospy.get_param("~pub_rate_hz", 200.0))
        self.pub_rate_hz = max(1.0, min(self.pub_rate_hz, 500.0))
        rospy.loginfo("%s = %s", rospy.resolve_name("~pub_rate_hz"), self.pub_rate_hz)

        # ---- Pub ----
        self.joint_pub = rospy.Publisher("joint_states_single", JointState, queue_size=1)
        self.arm_status_pub = rospy.Publisher("arm_status", PiperStatusMsg, queue_size=1)
        self.end_pose_pub = rospy.Publisher("end_pose", PoseStamped, queue_size=1)
        self.end_pose_euler_pub = rospy.Publisher("end_pose_euler", PiperEulerPose, queue_size=1)

        # JointState template
        self.joint_states = JointState()
        self.joint_states.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]
        self.joint_states.position = [0.0] * 7
        self.joint_states.velocity = [0.0] * 7
        self.joint_states.effort = [0.0] * 7

        # ---- Piper init (只连接，不发控制) ----
        self.piper = C_PiperInterface(can_name=self.can_port)
        self.piper.ConnectPort()

        rospy.loginfo("Piper monitor node started. (NO control frames will be sent)")

    def spin(self):
        rate = rospy.Rate(self.pub_rate_hz)
        while not rospy.is_shutdown():
            self.publish_arm_state()
            self.publish_arm_end_pose()
            self.publish_arm_joint_and_gripper()
            rate.sleep()

    def publish_arm_state(self):
        st = self.piper.GetArmStatus().arm_status
        msg = PiperStatusMsg()
        msg.ctrl_mode = st.ctrl_mode
        msg.arm_status = st.arm_status
        msg.mode_feedback = st.mode_feed
        msg.teach_status = st.teach_status
        msg.motion_status = st.motion_status
        msg.trajectory_num = st.trajectory_num
        msg.err_code = st.err_code
        msg.joint_1_angle_limit = st.err_status.joint_1_angle_limit
        msg.joint_2_angle_limit = st.err_status.joint_2_angle_limit
        msg.joint_3_angle_limit = st.err_status.joint_3_angle_limit
        msg.joint_4_angle_limit = st.err_status.joint_4_angle_limit
        msg.joint_5_angle_limit = st.err_status.joint_5_angle_limit
        msg.joint_6_angle_limit = st.err_status.joint_6_angle_limit
        msg.communication_status_joint_1 = st.err_status.communication_status_joint_1
        msg.communication_status_joint_2 = st.err_status.communication_status_joint_2
        msg.communication_status_joint_3 = st.err_status.communication_status_joint_3
        msg.communication_status_joint_4 = st.err_status.communication_status_joint_4
        msg.communication_status_joint_5 = st.err_status.communication_status_joint_5
        msg.communication_status_joint_6 = st.err_status.communication_status_joint_6
        self.arm_status_pub.publish(msg)

    def publish_arm_joint_and_gripper(self):
        deg2rad = math.pi / 180.0

        js = self.piper.GetArmJointMsgs().joint_state
        j0 = (js.joint_1 / 1000.0) * deg2rad
        j1 = (js.joint_2 / 1000.0) * deg2rad
        j2 = (js.joint_3 / 1000.0) * deg2rad
        j3 = (js.joint_4 / 1000.0) * deg2rad
        j4 = (js.joint_5 / 1000.0) * deg2rad
        j5 = (js.joint_6 / 1000.0) * deg2rad

        gripper_m = 0.0
        gripper_eff = 0.0
        if self.gripper_exist:
            g = self.piper.GetArmGripperMsgs().gripper_state
            gripper_m = g.grippers_angle / 1e6
            gripper_eff = g.grippers_effort / 1000.0

        hs = self.piper.GetArmHighSpdInfoMsgs()
        vel = [
            hs.motor_1.motor_speed / 1000.0,
            hs.motor_2.motor_speed / 1000.0,
            hs.motor_3.motor_speed / 1000.0,
            hs.motor_4.motor_speed / 1000.0,
            hs.motor_5.motor_speed / 1000.0,
            hs.motor_6.motor_speed / 1000.0,
            0.0,
        ]
        eff = [
            hs.motor_1.effort / 1000.0,
            hs.motor_2.effort / 1000.0,
            hs.motor_3.effort / 1000.0,
            hs.motor_4.effort / 1000.0,
            hs.motor_5.effort / 1000.0,
            hs.motor_6.effort / 1000.0,
            gripper_eff,
        ]

        self.joint_states.header.stamp = rospy.Time.now()
        self.joint_states.position = [j0, j1, j2, j3, j4, j5, gripper_m]
        self.joint_states.velocity = vel
        self.joint_states.effort = eff
        self.joint_pub.publish(self.joint_states)

    def publish_arm_end_pose(self):
        ep = self.piper.GetArmEndPoseMsgs().end_pose

        endpos = PoseStamped()
        endpos.pose.position.x = ep.X_axis / 1e6
        endpos.pose.position.y = ep.Y_axis / 1e6
        endpos.pose.position.z = ep.Z_axis / 1e6

        roll = math.radians(ep.RX_axis / 1000.0)
        pitch = math.radians(ep.RY_axis / 1000.0)
        yaw = math.radians(ep.RZ_axis / 1000.0)

        q = quaternion_from_euler(roll, pitch, yaw)
        endpos.pose.orientation.x = q[0]
        endpos.pose.orientation.y = q[1]
        endpos.pose.orientation.z = q[2]
        endpos.pose.orientation.w = q[3]
        endpos.header.stamp = rospy.Time.now()
        self.end_pose_pub.publish(endpos)

        euler = PiperEulerPose()
        euler.header.stamp = rospy.Time.now()
        euler.x = ep.X_axis / 1e6
        euler.y = ep.Y_axis / 1e6
        euler.z = ep.Z_axis / 1e6
        euler.roll = roll
        euler.pitch = pitch
        euler.yaw = yaw
        self.end_pose_euler_pub.publish(euler)


if __name__ == "__main__":
    try:
        node = C_PiperMonitorNode()
        node.spin()
    except rospy.ROSInterruptException:
        pass
