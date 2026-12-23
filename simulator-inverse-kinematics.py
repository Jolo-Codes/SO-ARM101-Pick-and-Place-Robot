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
UPPER_ARM_LENGTH = math.hypot(XZ_UPPER_ARM_TO_LOWER_ARM[0], XZ_UPPER_ARM_TO_LOWER_ARM[1])
LOWER_ARM_LENGTH = math.hypot(XZ_LOWER_ARM_TO_WRIST[0], XZ_LOWER_ARM_TO_WRIST[1])
M3_WRIST_TO_GRIPPER_FRAME = (math.hypot(XZ_WRIST_TO_GRIPPER_FRAME[0], XZ_WRIST_TO_GRIPPER_FRAME[1]), 0)

#0 degree offsets
#Last two are negated to align with my model
UPPER_ARM_ANGLE_OFFSET = math.atan2(XZ_UPPER_ARM_TO_LOWER_ARM[1], XZ_UPPER_ARM_TO_LOWER_ARM[0]) #Theta1
LOWER_ARM_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_UPPER_ARM_TO_LOWER_ARM, XZ_LOWER_ARM_TO_WRIST) #Theta2
WRIST_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_LOWER_ARM_TO_WRIST, XZ_WRIST_TO_GRIPPER_FRAME) #Theta3
JOINT_OFFSETS = (0, UPPER_ARM_ANGLE_OFFSET, LOWER_ARM_ANGLE_OFFSET, WRIST_ANGLE_OFFSET)

#--- Inverse Kinematics ---

def solve_3dof_ik(target_x, target_y, target_z, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation):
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
    shoulder_to_upper_arm: tuple[float, float]
        The vector from the arm's shoulder to the upper arm.
        tx and ty in my derivation.
    link1_length : float
        The length of the arm's first link.
        Represents the 'upper arm', the link directly connecting to the shoulder.
        l1 in my derivation.
    link2_length : float
        The length of the arm's second link.
        Represents the 'lower arm', the link which connects to the upper arm and the wrist.
        l2 in my derivation.
    m3_wrist_to_gripper_frame : tuple[float, float]
        The vector from the upper arm to the gripper site, specifically in the m3 movement frame.
        Includes both wrist length and the gripper's position.
        small a and small b in my derivation.
    effector_orientation: float
        The orientation at which an arm grabs an object (phi).

    Returns
    -----------
    elbow_up_angles : tuple[float, float, float, float]
        A solution containing the shoulder, upper arm, lower arm and wrist angles for an elbow-up configuration
    elbow_down_angles : tuple[float, float, float, float]
        A solution containing the shoulder, upper arm, lower arm and wrist angles for an elbow-down configuration
    """

    #Calculates the base rotation and the horizontal radial distance.
    base_angle = math.atan2(target_y, target_x)
    xy_distance = math.hypot(target_x,target_y)


    #Two helper terms used frequently in my calculations (I am simply making the code more readable here).
    intermediate_term_1 = xy_distance - m3_wrist_to_gripper_frame[0] * math.cos(effector_orientation) + m3_wrist_to_gripper_frame[1] * math.sin(effector_orientation) - shoulder_to_upper_arm[0]
    intermediate_term_2 = target_z - m3_wrist_to_gripper_frame[0] * math.sin(effector_orientation) - m3_wrist_to_gripper_frame[1] * math.cos(effector_orientation) - shoulder_to_upper_arm[1]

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
        In order shoulder, upper arm, lower arm, wrist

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

def compute_3dof_fk(transformed_joint_angles, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame):
    """
    Calculates where the arm's gripper would be positioned given a set of (transformed) joint angles.
    Assumes joints have been transformed to account for the SO-ARM101 0 degree configuration
    Used to check if my IK aligns with the arm's actual position.

    Parameters
    ----------------
    transformed_joint_angles : tuple[float, float, float, float]
        The angle each joint reports after transformations.
        In order shoulder, upper arm, lower arm, wrist
    origin_to_shoulder : tuple[float, float, float]
        The vector from the origin to the shoulder joint.
    shoulder_to_upper_arm: tuple[float, float]
        The vector from the arm's shoulder to the upper arm.
        tx and ty in my derivation.
    link1_length : float
        The length of the arm's first link.
        Represents the 'upper arm', the link directly connecting to the shoulder.
        l1 in my derivation.
    link2_length : float
        The length of the arm's second link.
        Represents the 'lower arm', the link which connects to the upper arm and the wrist.
        l2 in my derivation.
    m3_wrist_to_gripper_frame : tuple[float, float]
        The vector from the upper arm to the gripper site, specifically in the m3 movement frame.
        Includes both wrist length and the gripper's position.
        small a and small b in my derivation.

    Returns
    -----------
    final_coordinates : tuple[float, float, float]
        The final x, y and z position of the gripper
    """

    #Applies my forward kinematics matrix.
    intermediate_xy_distance = m3_wrist_to_gripper_frame[0] * math.cos(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) - m3_wrist_to_gripper_frame[1] * math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length * math.cos(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length * math.cos(transformed_joint_angles[1]) + shoulder_to_upper_arm[0]
    intermediate_z = m3_wrist_to_gripper_frame[0] * math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + m3_wrist_to_gripper_frame[1] * math.cos(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length * math.sin(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length * math.sin(transformed_joint_angles[1]) + shoulder_to_upper_arm[1]

    #Applies basic trigonometry to calculate the final x and y positions.
    intermediate_x = intermediate_xy_distance * math.cos(transformed_joint_angles[0])
    intermediate_y = intermediate_xy_distance * math.sin(transformed_joint_angles[0])

    #Adds the initial offsets to find the final x,y and z
    final_x = intermediate_x + origin_to_shoulder[0]
    final_y = intermediate_y + origin_to_shoulder[1]
    final_z = intermediate_z + origin_to_shoulder[2]

    return final_x, final_y, final_z

def adapt_so101_joints_to_ik(joint_angles, joint_offsets):
    """
    Applies transformations based on the SO-ARM101's hardware to change angles read from joints to anticlockwise
    angles I would receive from inverse kinematics.

    Parameters
    ----------------
    joint_angles: tuple[float, float, float, float]
        The angles the arm currently reads.
        In order shoulder, upper arm, lower arm, wrist
    joint_offsets: tuple[float, float, float, float]
        The offsets the joints are at when the arm is at 0 degrees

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
    transformed_joint_angles[0] += joint_offsets[0]
    transformed_joint_angles[1] += joint_offsets[1]
    transformed_joint_angles[2] += joint_offsets[2]
    transformed_joint_angles[3] += joint_offsets[3]

    #Ensures angles sit in the -pi to pi range
    for angle_index in range(len(transformed_joint_angles)):
        #Reduces angle to 0-2pi
        current_angle = transformed_joint_angles[angle_index] % (2*math.pi)

        #Clamps angles above pi.
        if current_angle > math.pi:
            current_angle -= 2*math.pi

        transformed_joint_angles[angle_index] = current_angle

    return tuple(transformed_joint_angles)

def compute_full_fk(joint_angles, joint_offsets, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame):
    """
    Composes my two forward kinematics functions to compute the world position from raw SO_ARM101 joint readings

    Parameters
    ----------------
    joint_angles: tuple[float, float, float, float]
        The angles the arm currently reads.
        In order shoulder, upper arm, lower arm, wrist
    joint_offsets: tuple[float, float, float, float]
        The offsets the joints are at when the arm is at 0 degrees
    origin_to_shoulder : tuple[float, float, float]
        The vector from the origin to the shoulder joint.
    shoulder_to_upper_arm: tuple[float, float]
        The vector from the arm's shoulder to the upper arm.
        tx and ty in my derivation.
    link1_length : float
        The length of the arm's first link.
        Represents the 'upper arm', the link directly connecting to the shoulder.
        l1 in my derivation.
    link2_length : float
        The length of the arm's second link.
        Represents the 'lower arm', the link which connects to the upper arm and the wrist.
        l2 in my derivation.
    m3_wrist_to_gripper_frame : tuple[float, float]
        The vector from the upper arm to the gripper site, specifically in the m3 movement frame.
        Includes both wrist length and the gripper's position.
        small a and small b in my derivation.

    Returns
    -----------
    final_coordinates : tuple[float, float, float]
        The final x, y and z position of the gripper
    """

    transformed_joint_angles = adapt_so101_joints_to_ik(joint_angles, joint_offsets)
    final_coordinates = compute_3dof_fk(transformed_joint_angles, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame)
    return final_coordinates


#--- MuJoCo Simulation ---

#small function for computing the error in my work
def print_positional_error(calculated_position : tuple[float, float, float], true_position):
    positional_error = math.dist(calculated_position, true_position)
    print(f"You calculated a position of {calculated_position}, but the true position was {true_position}. These points are {positional_error} apart")



#Loads our data from our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

#Finds the joint names (for alignment)
joint_names = [model.joint(k).name for k in range(model.njnt)]

with mujoco.viewer.launch_passive(model,data) as viewer:
    mujoco.mj_step(model, data)
    viewer.sync()

    print("Pre-Rotation")

    print(f"\n{model.site(1).name} is at {data.site_xpos[1]}\n")
    for i in range(len(joint_names)):
        print(f"{joint_names[i]} is at {data.qpos[i]}")

    current_joint_angles = (data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3])
    computed_coordinates = compute_full_fk(current_joint_angles, JOINT_OFFSETS, SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)

    print("")
    print_positional_error(computed_coordinates, data.site_xpos[1])

    print("\nPost-Rotation")
    data.ctrl[0] = -0.595
    data.ctrl[1] = -0.471
    data.ctrl[2] = -0.169
    data.ctrl[3] = 0.763


    for i in range(1000):
        mujoco.mj_step(model, data)
        viewer.sync()
    viewer.sync()

    print(f"\n{model.site(1).name} is at {data.site_xpos[1]}\n")
    for i in range(len(joint_names)):
        print(f"{joint_names[i]} is at {data.qpos[i]}")

    current_joint_angles = (data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3])
    computed_coordinates = compute_full_fk(current_joint_angles, JOINT_OFFSETS, SHOULDER_0_POS,
                                           XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH,
                                           M3_WRIST_TO_GRIPPER_FRAME)

    print("")
    print_positional_error(computed_coordinates, data.site_xpos[1])

    while viewer.is_running():
        pass


















