import random
import statistics

import mujoco
import mujoco.viewer
import math
import time

#--- Assigning Constants ---

#Vectors are named with reference to the bodies (rather than joints) as it felt more intuitive. Bodies and joints have the same coordinates.
#By convention, joint tuples/lists will be ordered: (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex)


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

#0 degree offsets (anticlockwise).
#Last two are negated to align with my model
UPPER_ARM_ANGLE_OFFSET = math.atan2(XZ_UPPER_ARM_TO_LOWER_ARM[1], XZ_UPPER_ARM_TO_LOWER_ARM[0]) #Theta1
LOWER_ARM_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_UPPER_ARM_TO_LOWER_ARM, XZ_LOWER_ARM_TO_WRIST) #Theta2
WRIST_ANGLE_OFFSET = -compute_angle_between_vectors(XZ_LOWER_ARM_TO_WRIST, XZ_WRIST_TO_GRIPPER_FRAME) #Theta3
JOINT_OFFSETS = (0, UPPER_ARM_ANGLE_OFFSET, LOWER_ARM_ANGLE_OFFSET, WRIST_ANGLE_OFFSET)

#--- Inverse Kinematics ---

def solve_3dof_ik(target_x, target_y, target_z, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation):
    """
    Returns the (untransformed, total anticlockwise) joint angles actuated to my arm given (x, y, z) coordinates.

    Parameters
    ----------------
    target_x : float
        The x coordinate the arm is moving to.
    target_y : float
        The y coordinate the arm is moving to.
    target_z : float
        The z coordinate the arm is moving to.
    origin_to_shoulder : tuple[float, float, float]
        The vector from the origin to the shoulder body.
    shoulder_to_upper_arm: tuple[float, float]
        The vector from the arm's shoulder body to the upper arm body.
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
        The vector from the wrist to the gripper site, specifically in the m3 movement frame.
        Small a and small b in my derivation.
    effector_orientation: float
        The orientation at which an arm grabs an object (phi).

    Returns
    -----------
    solution_angles_1 : tuple[float, float, float, float]
        First inverse kinematics solution.
    solution_angles_2 : tuple[float, float, float, float]
        Second inverse kinematics solution.
    """

    #Calculates the base rotation and the horizontal radial distance. Considers the shoulder's offset from the origin
    shoulder_pan = math.atan2(target_y - origin_to_shoulder[1], target_x - origin_to_shoulder[0])
    xy_distance = math.hypot(target_y - origin_to_shoulder[1], target_x - origin_to_shoulder[0])


    #Two helper terms used frequently in my calculations (I am simply making the code more readable here).
    intermediate_term_1 = xy_distance - m3_wrist_to_gripper_frame[0] * math.cos(effector_orientation) + m3_wrist_to_gripper_frame[1] * math.sin(effector_orientation) - shoulder_to_upper_arm[0]
    intermediate_term_2 = target_z - origin_to_shoulder[2] - m3_wrist_to_gripper_frame[0] * math.sin(effector_orientation) - m3_wrist_to_gripper_frame[1] * math.cos(effector_orientation) - shoulder_to_upper_arm[1]

    #Amplitude and phase angles used in trig substitution for solving the inverse Kinematics.
    trig_amplitude = math.sqrt(4 * (intermediate_term_1 ** 2) * (link1_length ** 2) + 4 * (intermediate_term_2 ** 2) * (link1_length ** 2))
    phase_angle = math.atan2(intermediate_term_1, intermediate_term_2)

    #Represents the shoulder angle + alpha.
    intermediate_angle = math.asin((intermediate_term_1 ** 2 + intermediate_term_2 ** 2 + link1_length ** 2 - link2_length ** 2) / trig_amplitude)

    #Two shoulder angles as arcsin has two solutions.
    shoulder_lift_1 = intermediate_angle - phase_angle
    shoulder_lift_2 = math.pi - intermediate_angle - phase_angle

    #Two different elbow angles based on the shoulder angle.
    elbow_flex_1 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_lift_1)
    elbow_flex_2 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_lift_2)

    #Two different wrist angles based on the elbow angle.
    wrist_flex_1 = effector_orientation - elbow_flex_1 - shoulder_lift_1
    wrist_flex_2 = effector_orientation - elbow_flex_2 - shoulder_lift_2

    return (shoulder_pan, shoulder_lift_1, elbow_flex_1, wrist_flex_1), (shoulder_pan, shoulder_lift_2, elbow_flex_2, wrist_flex_2)

#Helper for the elbow calculation as it is large and repeated
def calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_angle):
    """Returns the elbow angle for a given shoulder lift."""
    return math.atan2(intermediate_term_2-link1_length*math.sin(shoulder_angle),intermediate_term_1-link1_length*math.cos(shoulder_angle)) - shoulder_angle

def adapt_ik_to_so101_joints(inverse_kinematics_angles, joint_offsets):
    """
    Applies transformations based on the SO-ARM101's hardware to convert calculated angles to the
    correct angle sent to joints.

    Parameters
    ----------------
    inverse_kinematics_angles : tuple[float, float, float, float]
        The angles calculated by my inverse kinematics.
    joint_offsets: tuple[float, float, float, float]
        The offsets the joints are at when the arm is at 0 degrees.

    Returns
    -----------
    final_angles : tuple[float, float, float, float]
        The final angles sent to my arm.
    """

    so101_angles = list(inverse_kinematics_angles)

    #Offsets angles based on the arm's 0° configuration
    so101_angles[0] -= joint_offsets[0]
    so101_angles[1] -= joint_offsets[1]
    so101_angles[2] -= joint_offsets[2]
    so101_angles[3] -= joint_offsets[3]


    #Converts anticlockwise angles to clockwise angles
    for angle_index in range(len(so101_angles)):
        so101_angles[angle_index] *= -1

    #Ensures angles sit in the -pi to pi range
    for angle_index in range(len(so101_angles)):
        #Reduces angle to 0-2pi
        current_angle = so101_angles[angle_index] % (2*math.pi)

        #Wraps angles above pi.
        if current_angle > math.pi:
            current_angle -= 2*math.pi

        so101_angles[angle_index] = current_angle

    return tuple(so101_angles)

def solve_full_3dof_ik(target_x, target_y, target_z, joint_offsets, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation):
    """
    Computes the joint angles sent to the SO-ARM101 (radians) given a desired (x, y, z) gripper position.
    See adapt_ik_to_so101_joints for joint_offsets, and solve_3dof_ik for the geometry parameters.

    """

    ik_solution_1, ik_solution_2 = solve_3dof_ik(target_x, target_y, target_z, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation)
    final_joint_angles_1, final_joint_angles_2 = adapt_ik_to_so101_joints(ik_solution_1, joint_offsets), adapt_ik_to_so101_joints(ik_solution_2, joint_offsets)

    return final_joint_angles_1, final_joint_angles_2


#--- Forward Kinematics ---

def compute_3dof_fk(transformed_joint_angles, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame):
    """
    Calculates where the arm's gripper would be positioned given a set of (transformed) joint angles.

    Parameters
    ----------------
    transformed_joint_angles : tuple[float, float, float, float]
        The angle at each joint (after transformations).
    origin_to_shoulder : tuple[float, float, float]
        The vector from the origin to the shoulder body.
    shoulder_to_upper_arm: tuple[float, float]
        The vector from the arm's shoulder body to the upper arm body.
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
        The vector from the wrist to the gripper site, specifically in the m3 movement frame.
        Small a and small b in my derivation.

    Returns
    -----------
    final_coordinates : tuple[float, float, float]
        The final x, y and z position of the gripper
    """

    #Applies my forward kinematics matrix.
    intermediate_xy_distance = m3_wrist_to_gripper_frame[0] * math.cos(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) - m3_wrist_to_gripper_frame[1] * math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length * math.cos(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length * math.cos(transformed_joint_angles[1]) + shoulder_to_upper_arm[0]
    intermediate_z = m3_wrist_to_gripper_frame[0] * math.sin(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + m3_wrist_to_gripper_frame[1] * math.cos(transformed_joint_angles[1] + transformed_joint_angles[2] + transformed_joint_angles[3]) + link2_length * math.sin(transformed_joint_angles[2] + transformed_joint_angles[1]) + link1_length * math.sin(transformed_joint_angles[1]) + shoulder_to_upper_arm[1]

    #Applies basic trigonometry to calculate the intermediate x and y positions.
    intermediate_x = intermediate_xy_distance * math.cos(transformed_joint_angles[0])
    intermediate_y = intermediate_xy_distance * math.sin(transformed_joint_angles[0])

    #Adds the shoulder's offset from the origin to find the final x,y and z
    final_x = intermediate_x + origin_to_shoulder[0]
    final_y = intermediate_y + origin_to_shoulder[1]
    final_z = intermediate_z + origin_to_shoulder[2]

    return final_x, final_y, final_z

def adapt_so101_joints_to_ik(current_joint_angles, joint_offsets):
    """
    Applies transformations based on the SO-ARM101's hardware to change angles read from joints to anticlockwise
    angles I would work with mathematically.

    Parameters
    ----------------
    current_joint_angles: tuple[float, float, float, float]
        The angles the arm currently reads.
    joint_offsets: tuple[float, float, float, float]
        The offsets the joints are at when the arm is at 0 degrees.

    Returns
    -----------
    transformed_joint_angles : tuple[float, float, float, float]
        The angle at each joint (after transformations).
    """

    transformed_joint_angles = list(current_joint_angles)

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

        #Wraps angles above pi.
        if current_angle > math.pi:
            current_angle -= 2*math.pi

        transformed_joint_angles[angle_index] = current_angle

    return tuple(transformed_joint_angles)

def compute_full_3dof_fk(current_joint_angles, joint_offsets, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame):
    """
    Computes the gripper's (x, y, z) position from SO-ARM101 joint readings (radians).
    See adapt_so101_joints_to_ik for current_joint_angles and joint_offsets, and compute_3dof_fk for the geometry parameters.

    """

    transformed_joint_angles = adapt_so101_joints_to_ik(current_joint_angles, joint_offsets)
    final_coordinates = compute_3dof_fk(transformed_joint_angles, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame)
    return final_coordinates


#--- MuJoCo Simulation ---

#Small function for computing the error in my work
def print_and_return_positional_error_fk(calculated_position, true_position):
    positional_error = math.dist(calculated_position, true_position)
    #print(f"You calculated a gripper position of {calculated_position}, but the true position was {true_position}. These points are {positional_error*(10**3)}mm apart.")
    return positional_error

def print_and_return_positional_error_ik(calculated_position, true_position):
    positional_error = math.dist(calculated_position, true_position)
    #print(f"You actuated the gripper to {calculated_position}, but the intended position was {true_position}. These points are {positional_error*(10**3)}mm apart.")
    return positional_error

#Test 1
def test_forward_kinematics(model, data, test_number):
    total_positional_error = 0

    #Iterates our tests multiple times
    for test in range(test_number):
        #Sets the joint angles to something arbitrary
        data.ctrl[0] = random.uniform(-1.5,1.5)
        data.ctrl[1] = random.uniform(-0.5,0.5)
        data.ctrl[2] = random.uniform(-1,1)
        data.ctrl[3] = random.uniform(-1, 1)

        #Moves the simulation forward to move my arm
        for step in range(1000):
            mujoco.mj_step(model, data)

        #Runs my forward kinematics
        live_joint_angles = (data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3])
        computed_coordinates = compute_full_3dof_fk(live_joint_angles, JOINT_OFFSETS, SHOULDER_0_POS,
                                                    XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH,
                                                    M3_WRIST_TO_GRIPPER_FRAME)

        #Returns the error!
        current_positional_error = print_and_return_positional_error_fk(computed_coordinates, data.site_xpos[1])
        total_positional_error += current_positional_error

    print(f"\nAcross your {test_number} test[s], you had a mean positional error of {(total_positional_error / test_number)*(10**3)}mm")


def test_inverse_kinematics(model, data, test_number):
    total_positional_error_elbow_up = 0
    total_positional_error_elbow_down = 0
    elbow_up_errors = []
    elbow_down_errors = []

    #Iterates our tests multiple times
    for test in range(test_number):

        #If the randomized position is not possible, we simply generate a new position (crude solution)
        while True:
            try:
                # Sets the joint angles to something arbitrary (to set a random position which SHOULD be reachable)
                data.ctrl[0] = random.uniform(-1.92, 1.92)
                data.ctrl[1] = random.uniform(-1.75, 1.75)
                data.ctrl[2] = random.uniform(-1.69, 1.69)
                data.ctrl[3] = random.uniform(-1.66, 1.66)

                # Moves the simulation forward to move my arm
                for step in range(1000):
                    mujoco.mj_step(model, data)

                randomised_gripper_position = data.site_xpos[1].copy()
                elbow_up_angles, elbow_down_angles = solve_full_3dof_ik(randomised_gripper_position[0],
                                                                        randomised_gripper_position[1],
                                                                        randomised_gripper_position[2], JOINT_OFFSETS,
                                                                        SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM,
                                                                        UPPER_ARM_LENGTH, LOWER_ARM_LENGTH,
                                                                        M3_WRIST_TO_GRIPPER_FRAME, math.radians(-90))

                #Compares the position my arm produces to the intended position. This does it for elbow up.
                data.ctrl[0] = elbow_up_angles[0]
                data.ctrl[1] = elbow_up_angles[1]
                data.ctrl[2] = elbow_up_angles[2]
                data.ctrl[3] = elbow_up_angles[3]

                print("\nSWITCHING TO ELBOW UP\n")
                print(f"The joints will be actuated to shoulder pan: {elbow_up_angles[0]}, shoulder flex: {elbow_up_angles[1]}, elbow flex: {elbow_up_angles[2]} and wrist flex: {elbow_up_angles[3]}\n")
                for step in range(1000):
                    mujoco.mj_step(model, data)

                current_positional_error_1 = print_and_return_positional_error_ik(data.site_xpos[1], randomised_gripper_position)

                #Same thing but for the elbow down configuration
                data.ctrl[0] = elbow_down_angles[0]
                data.ctrl[1] = elbow_down_angles[1]
                data.ctrl[2] = elbow_down_angles[2]
                data.ctrl[3] = elbow_down_angles[3]

                print("\nSWITCHING TO ELBOW DOWN\n")
                print(f"The joints will be actuated to shoulder pan: {elbow_down_angles[0]}, shoulder flex: {elbow_down_angles[1]}, elbow flex: {elbow_down_angles[2]} and wrist flex: {elbow_down_angles[3]}\n")

                for step in range(1000):
                    mujoco.mj_step(model, data)

                current_positional_error_2 = print_and_return_positional_error_ik(data.site_xpos[1], randomised_gripper_position)
                total_positional_error_elbow_up += current_positional_error_1
                total_positional_error_elbow_down += current_positional_error_2

                elbow_up_errors.append(current_positional_error_1*(10**3))
                elbow_down_errors.append(current_positional_error_2*(10**3))


                break
            except:
                continue


    print(f"\nAcross your {test_number} test[s] for elbow up, you had a mean positional error of {(total_positional_error_elbow_up / test_number) * (10 ** 3)}mm. You had a median error of {statistics.median(elbow_up_errors)}mm")
    print(f"\nAcross your {test_number} test[s] for elbow down, you had a mean positional error of {(total_positional_error_elbow_down / test_number) * (10 ** 3)}mm. You had a median error of {statistics.median(elbow_down_errors)}mm")

def test_fk_vs_ik(test_number):
    total_positional_error_up = 0
    total_positional_error_down = 0

    #Iterates our tests multiple times
    for test in range(test_number):
        while True:
            try:
                #Sets the joint angles to something arbitrary to generate a random position
                data.ctrl[0] = random.uniform(-1.5,1.5)
                data.ctrl[1] = random.uniform(-0.5,0.5)
                data.ctrl[2] = random.uniform(-1,1)
                data.ctrl[3] = random.uniform(-1, 1)

                #Moves the simulation forward to move my arm
                for step in range(1000):
                    mujoco.mj_step(model, data)

                #Runs IK
                randomised_gripper_position = data.site_xpos[1].copy()
                elbow_up_angles, elbow_down_angles = solve_full_3dof_ik(randomised_gripper_position[0],
                                                                        randomised_gripper_position[1],
                                                                        randomised_gripper_position[2], JOINT_OFFSETS,
                                                                        SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM,
                                                                        UPPER_ARM_LENGTH, LOWER_ARM_LENGTH,
                                                                        M3_WRIST_TO_GRIPPER_FRAME, math.radians(-90))

                #Runs my forward kinematics
                computed_coordinates_up = compute_full_3dof_fk(elbow_up_angles, JOINT_OFFSETS, SHOULDER_0_POS,
                                                               XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH,
                                                               LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)
                computed_coordinates_down = compute_full_3dof_fk(elbow_down_angles, JOINT_OFFSETS, SHOULDER_0_POS,
                                                                 XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH,
                                                                 LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)


                #Returns the error!
                current_positional_error_up = print_and_return_positional_error_fk(computed_coordinates_up, randomised_gripper_position)
                current_positional_error_down = print_and_return_positional_error_fk(computed_coordinates_down, randomised_gripper_position)

                total_positional_error_up += current_positional_error_up
                total_positional_error_down += current_positional_error_down
                break
            except:
                continue

    print(f"Mean up error was {(total_positional_error_up/test_number)*(10**3)}mm, Mean down error was {(total_positional_error_down/test_number)*(10**3)}")


#--- Calling Functions ---


#Loads our data from our model
model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
data = mujoco.MjData(model)

test_number = 100

test_forward_kinematics(model, data, test_number)
test_inverse_kinematics(model, data, test_number)
test_fk_vs_ik(test_number)
























