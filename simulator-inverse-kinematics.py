from math import cos

import mujoco
import mujoco.viewer
import numpy as np
import math
import time

#Loads our data from our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)



def solve_3dof_ik(target_x, target_y, target_z, effector_offset, link1_length, link2_length, shoulder_offset, effector_orientation):
    """
    Returns the joint angles for my arm to travel to given (x, y, z) coordinates

    Parameters
    ----------------
    target_x : float
        The x coordinate the arm is moving to.
    target_y : float
        The y coordinate the arm is moving to.
    target_z : float
        The z coordinate the arm is moving to.
    effector_offset : list[int]
        The vector to the gripper from the wrist.
    link1_length : float
        The length of the arm's first link
    link2_length : float
        The length of the arm's second link
    shoulder_offset: list[int]
        The vector from the arm's origin (middle of the base) to the shoulder
    effector_orientation: float
        The orientation at which an arm grabs an object (phi).

    Returns
    -----------
    Elbow-up angles : tuple[float, float, float, float]
        A solution containing the base, shoulder, elbow, and wrist angles for an elbow-up configuration
    Elbow-down angles : tuple[float, float, float, float]
        A solution containing the base, shoulder, elbow, and wrist angles for an elbow-down configuration
    """

    #Calculates the base rotation and the horizontal radial distance.
    base_angle = math.atan2(target_y, target_x)
    xy_distance = math.hypot(target_x,target_y)


    #Two helper terms used frequently in my calculations (I am simply making the code more readable here).
    intermediate_term_1 = xy_distance - effector_offset[0] * math.cos(effector_orientation) + effector_offset[1] * math.sin(effector_orientation) - shoulder_offset[0]
    intermediate_term_2 = target_z - effector_offset[0] * math.sin(effector_orientation) - effector_offset[1] * math.cos(effector_orientation) - shoulder_offset[1]

    #Amplitude and phase angles used in trig substitution for solving the inverse Kinematics.
    trig_amplitude = math.sqrt(4 * (intermediate_term_1 ** 2) * (link1_length ** 2) + 4 * (intermediate_term_2 ** 2) * (link1_length ** 2))
    phase_angle = math.atan2(intermediate_term_1, intermediate_term_2)

    #Represents the shoulder angle + alpha.
    intermediate_angle = math.asin((intermediate_term_1 ** 2 + intermediate_term_2 ** 2 + link1_length ** 2 - link2_length ** 2) / trig_amplitude)

    #Two shoulder angles as arcsin has two solutions.
    shoulder_angle_1 = intermediate_angle - phase_angle
    shoulder_angle_2 = math.pi - intermediate_angle - phase_angle

    #Two different elbow angles based on the shoulder angle.
    elbow_angle_1 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_angle_1)
    elbow_angle_2 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_angle_2)

    #Two different wrist angles based on the elbow angle.
    wrist_angle_1 = effector_orientation - elbow_angle_1 - shoulder_angle_1
    wrist_angle_2 = effector_orientation - elbow_angle_2 - shoulder_angle_2

    return (base_angle, shoulder_angle_1, elbow_angle_1, wrist_angle_1), (base_angle, shoulder_angle_2, elbow_angle_2, wrist_angle_2) # Two IK solutions: elbow-up and elbow-down

#Helper for the elbow calculation as it is large and repeated
def calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_angle):
    return math.atan2(intermediate_term_2-link1_length*math.sin(shoulder_angle),intermediate_term_1-link1_length*math.cos(shoulder_angle)) - shoulder_angle

def adapt_ik_to_so101_joints(inverse_kinematics_angles):
    """
    Applies transformations based on the SO-ARM101's hardware to send the correct angles to joints.

    Parameters
    ----------------
    inverse_kinematics_angles : tuple[float, float, float, float]
        The angles produced by my inverse kinematics.
        In order base, shoulder, elbow, wrist

    Returns
    -----------
    Final angles : tuple[float, float, float, float]
        The final angles sent to my arm.
    """

    so101_angles = list(inverse_kinematics_angles)

    #Offsets angles based on the arm's 0° configuration
    so101_angles[1] -= math.pi/2
    so101_angles[2] -= 3*(math.pi/2)


    #Converts anticlockwise angles to clockwise angles
    for angle_index in range(len(so101_angles)):
        so101_angles[angle_index] *= -1

    #Ensures angles sit in the -pi to pi range
    for angle_index in range(len(so101_angles)):
        #Reduces angle to 0-2pi
        current_angle = so101_angles[angle_index] % (2*math.pi)

        #Clamps angles above pi.
        if current_angle > math.pi:
            current_angle -= 2*math.pi

        so101_angles[angle_index] = current_angle

    return tuple(so101_angles)

def compute_forward_kinematics(joint_angles):
    """
    Calculates where the arm would be positioned given a set of input parameters
    Does not consider the offsets of the arm's geometry

    Parameters
    ----------------
    joint_angles : tuple[float, float, float, float]
        The angles sent to each joint. Does not count for the SO-ARM101's  0 configuration.
        In order base, shoulder, elbow, wrist

    Returns
    -----------
    Final position : tuple[float, float]
        The final x, y and z position of the gripper
    """

    # xy_distance =
    # z_position =








mujoco.viewer.launch(model,data)









