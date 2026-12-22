import mujoco
import mujoco.viewer
import numpy as np
import math
import time

#--- Assigning Constants ---

#A helper function for finding angles between vectors
#Expects 2D vectors.

def compute_angle_between_vectors(vector1: tuple[float,float], vector2: tuple[float,float]):
    dot_product = vector1[0]*vector2[0] + vector1[1]*vector2[1]
    vector1_magnitude = math.hypot(vector1[0], vector1[1])
    vector2_magnitude = math.hypot(vector2[0], vector2[1])
    angle = math.acos(dot_product/(vector1_magnitude*vector2_magnitude))
    return angle

#Positions of the joints when the arm is at 0 degrees (derived from model)
SHOULDER_0_POS = (3.88353e-02, -8.97657e-09, 6.24000e-02)
UPPER_ARM_0_POS = (0.0692345, -0.01827781, 0.1166)
LOWER_ARM_0_POS = (0.0972345, -0.01827781, 0.22917)
WRIST_0_POS = (0.2321345, -0.01827781, 0.23437)
GRIPPER_FRAME_0_POS = (3.91361900e-01, -1.12552870e-05, 2.26468745e-01)

#Vectors between joints, reduced to XZ plane
XZ_SHOULDER_TO_UPPER_ARM = (UPPER_ARM_0_POS[0] - SHOULDER_0_POS[0], UPPER_ARM_0_POS[2] - SHOULDER_0_POS[2])
XZ_UPPER_ARM_TO_LOWER_ARM = (LOWER_ARM_0_POS[0] - UPPER_ARM_0_POS[0], LOWER_ARM_0_POS[2] - UPPER_ARM_0_POS[2])
XZ_LOWER_ARM_TO_WRIST = (WRIST_0_POS[0] - LOWER_ARM_0_POS[0], WRIST_0_POS[2] - LOWER_ARM_0_POS[2])
XZ_WRIST_TO_GRIPPER_FRAME = (GRIPPER_FRAME_0_POS[0] - WRIST_0_POS[0], GRIPPER_FRAME_0_POS[2] - WRIST_0_POS[2])

#Defines constants used in IK calculations
SHOULDER_OFFSET = (XZ_SHOULDER_TO_UPPER_ARM[0], XZ_SHOULDER_TO_UPPER_ARM[1])
UPPER_ARM_LENGTH = math.hypot(XZ_UPPER_ARM_TO_LOWER_ARM[0], XZ_UPPER_ARM_TO_LOWER_ARM[1])
LOWER_ARM_LENGTH = math.hypot(XZ_LOWER_ARM_TO_WRIST[0], XZ_LOWER_ARM_TO_WRIST[1])
EFFECTOR_OFFSET = (math.hypot(XZ_WRIST_TO_GRIPPER_FRAME[0], XZ_WRIST_TO_GRIPPER_FRAME[1]), 0)

#0 degree offsets
#Last two are negated to align with my model
UPPER_ARM_ANGLE_OFFSET = math.atan2(XZ_UPPER_ARM_TO_LOWER_ARM[1], XZ_UPPER_ARM_TO_LOWER_ARM[0]) #Theta1
LOWER_ARM_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_UPPER_ARM_TO_LOWER_ARM, XZ_LOWER_ARM_TO_WRIST) #Theta2
WRIST_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_LOWER_ARM_TO_WRIST, XZ_WRIST_TO_GRIPPER_FRAME) #Theta3

#--- Inverse Kinematics ---

def solve_3dof_ik(target_x, target_y, target_z, shoulder_offset, link1_length, link2_length, effector_offset, effector_orientation):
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
    shoulder_offset: tuple[float, float]
        The vector from the arm's origin (middle of the base) to the shoulder.
        tx and ty in my derivation.
    link1_length : float
        The length of the arm's first link.
        Represents the 'upper arm', the link directly connecting to the shoulder.
        l1 in my derivation.
    link2_length : float
        The length of the arm's second link.
        Represents the 'lower arm', the link which connects to the upper arm and the wrist.
        l2 in my derivation.
    effector_offset : tuple[float, float]
        The vector to the middle of the gripper from the upper arm.
        Includes both wrist length and the gripper's position.
        small a and small b in my derivation.
    effector_orientation: float
        The orientation at which an arm grabs an object (phi).

    Returns
    -----------
    elbow_up_angles : tuple[float, float, float, float]
        A solution containing the base, shoulder, elbow, and wrist angles for an elbow-up configuration
    elbow_down_angles : tuple[float, float, float, float]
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
    final_angles : tuple[float, float, float, float]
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


#--- Forward Kinematics ---

def compute_3dof_fk(transformed_joint_angles, shoulder_offset, link1_length, link2_length, effector_offset):
    """
    Calculates where the arm would be positioned given a set of input parameters.
    Does not consider the offsets of the arm's geometry.
    Function is used to check if my IK aligns with the arm's actual position.

    Parameters
    ----------------
    transformed_joint_angles : tuple[float, float, float, float]
        The angle each joint reports after transformations.
        In order base, shoulder, elbow, wrist
    shoulder_offset: tuple[float, float]
        The vector from the arm's origin (middle of the base) to the shoulder.
        tx and ty in my derivation.
    link1_length : float
        The length of the arm's first link.
        Represents the 'upper arm', the link directly connecting to the shoulder.
        l1 in my derivation.
    link2_length : float
        The length of the arm's second link.
        Represents the 'lower arm', the link which connects to the upper arm and the wrist.
        l2 in my derivation.
    effector_offset : tuple[float, float]
        The vector to the middle of the gripper from the upper arm.
        Includes both wrist length and the gripper's position.
        small a and small b in my derivation.

    Returns
    -----------
    final_position : tuple[float, float, float]
        The final x, y and z position of the gripper
    """

    #Applies my forward kinematics matrix.
    xy_distance = effector_offset[0]*math.cos(transformed_joint_angles[1]+ transformed_joint_angles[2] + transformed_joint_angles[3]) - effector_offset[1]*math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length*math.cos(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length*math.cos(transformed_joint_angles[1]) + shoulder_offset[0]
    final_z = effector_offset[0]*math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + effector_offset[1]*math.cos(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length*math.sin(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length*math.sin(transformed_joint_angles[1]) + shoulder_offset[1]

    #Applies basic trigonometry to calculate the final x and y positions.
    final_x = xy_distance * math.cos(transformed_joint_angles[0])
    final_y = xy_distance * math.sin(transformed_joint_angles[0])

    return final_x,final_y,final_z

def adapt_so101_joints_to_ik(joint_angles):
    """
    Applies transformations based on the SO-ARM101's hardware to change angles read from joints to anticlockwise
    angles I would receive from inverse kinematics.

    Parameters
    ----------------
    joint_angles: tuple[float, float, float, float]
        The angles the arm currently reads.
        In order base, shoulder, elbow, wrist

    Returns
    -----------
    transformed_joint_angles : tuple[float, float, float, float]
        The final angles sent to my arm.
    """

    transformed_joint_angles = list(joint_angles)

    #Converts clockwise angles to anticlockwise angles
    for angle_index in range(len(transformed_joint_angles)):
        transformed_joint_angles[angle_index] *= -1

    #Offsets angles based on the arm's 0° configuration
    transformed_joint_angles[1] += math.pi/2
    transformed_joint_angles[2] += 3*(math.pi/2)

    #Ensures angles sit in the -pi to pi range
    for angle_index in range(len(transformed_joint_angles)):
        #Reduces angle to 0-2pi
        current_angle = transformed_joint_angles[angle_index] % (2*math.pi)

        #Clamps angles above pi.
        if current_angle > math.pi:
            current_angle -= 2*math.pi

        transformed_joint_angles[angle_index] = current_angle

    return tuple(transformed_joint_angles)

#--- MuJoCo Simulation ---

#Loads our data from our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)














