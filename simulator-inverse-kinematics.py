import random
import statistics

import mujoco
import mujoco.viewer
import math

#--- Assigning Constants ---

#Vectors are named with reference to the bodies (rather than joints) as it felt more intuitive. Bodies and joints have the same coordinates.

#By convention, joint tuples/lists will be ordered: (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex)
#By convention, angles are generally in radians.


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
JOINT_LIMITS = ((-1.919,1.919), (-1.745,1.745), (-1.690,1.690), (-1.658,1.658)) # Rounded down from the actual limits

#--- Inverse Kinematics ---

def solve_3dof_ik(target_x, target_y, target_z, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation):
    """
    Returns the (untransformed, total anticlockwise) my arm joints need to be at given (x, y, z) coordinates.
    View whiteboard derivation for mathematical detail (this code is slightly cryptic).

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

    Raises
    -----------
    ValueError: If a point cannot be reached using the arm's current geometry parameters.
    """

    shoulder_pan = math.atan2(target_y - origin_to_shoulder[1], target_x - origin_to_shoulder[0])
    xy_distance = math.hypot(target_y - origin_to_shoulder[1], target_x - origin_to_shoulder[0])

    #Two helper terms used frequently in my calculations (I am simply making the code more readable here).
    intermediate_term_1 = xy_distance - m3_wrist_to_gripper_frame[0] * math.cos(effector_orientation) + m3_wrist_to_gripper_frame[1] * math.sin(effector_orientation) - shoulder_to_upper_arm[0]
    intermediate_term_2 = target_z - origin_to_shoulder[2] - m3_wrist_to_gripper_frame[0] * math.sin(effector_orientation) - m3_wrist_to_gripper_frame[1] * math.cos(effector_orientation) - shoulder_to_upper_arm[1]

    trig_amplitude = math.sqrt(4 * (intermediate_term_1 ** 2) * (link1_length ** 2) + 4 * (intermediate_term_2 ** 2) * (link1_length ** 2))
    phase_angle = math.atan2(intermediate_term_1, intermediate_term_2)

    try:
        intermediate_angle = math.asin((intermediate_term_1 ** 2 + intermediate_term_2 ** 2 + link1_length ** 2 - link2_length ** 2) / trig_amplitude)
    except ValueError:
        raise ValueError("This point cannot be reached with these geometry parameters.") #I did not simply restrict the argument as this feels more readable + I won't necessarily be testing edge cases.

    #Two shoulder angles as arcsin has two solutions.
    shoulder_lift_1 = intermediate_angle - phase_angle
    shoulder_lift_2 = math.pi - intermediate_angle - phase_angle

    elbow_flex_1 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_lift_1)
    elbow_flex_2 = calculate_elbow_angle(intermediate_term_2, link1_length, intermediate_term_1, shoulder_lift_2)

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
    For parameters, see at adapt_ik_to_so101_joints and solve_3dof_ik.

    """

    ik_solution_1, ik_solution_2 = solve_3dof_ik(target_x, target_y, target_z, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame, effector_orientation)
    final_joint_angles_1, final_joint_angles_2 = adapt_ik_to_so101_joints(ik_solution_1, joint_offsets), adapt_ik_to_so101_joints(ik_solution_2, joint_offsets)

    return final_joint_angles_1, final_joint_angles_2

def verify_ik_solution(final_joint_angles, joint_limits):
    """
    Verifies if the joint angles produced by my IK can be reached by the arm

    Parameters
    ----------------
    final_joint_angles : tuple[float, float, float, float]
        The final angles calculated by my inverse kinematics.
    joint_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
        The maximum and minimum angle each joint may be at
        First value is the minimum, second value is the maximum

    Returns
    -----------
    test_result : bool
        A boolean indicating if the angles were possible.
    """

    for joint_index in range(len(final_joint_angles)):
        if final_joint_angles[joint_index] < joint_limits[joint_index][0] or final_joint_angles[joint_index] > joint_limits[joint_index][1]:
            return False
    return True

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
    For parameters, see at adapt_so101_joints_to_ik and compute_3dof_fk.

    """

    transformed_joint_angles = adapt_so101_joints_to_ik(current_joint_angles, joint_offsets)
    final_coordinates = compute_3dof_fk(transformed_joint_angles, origin_to_shoulder, shoulder_to_upper_arm, link1_length, link2_length, m3_wrist_to_gripper_frame)
    return final_coordinates

#--- Kinematic Testing Functions ---

def print_and_return_positional_error(calculated_position, true_position):
    """Prints and returns the positional error between a calculated and true position (m)"""
    positional_error = math.dist(calculated_position, true_position)
    print(f"You calculated a position of {calculated_position}, but the true position was {true_position}. These points are {positional_error*(10**3)}mm apart.")
    return positional_error

def return_positional_error(calculated_position, true_position):
    """Returns the positional error between a calculated and true position (m)"""
    return math.dist(calculated_position, true_position)

def print_summary_statistics(test_number, error_list, joint_angle_list):
    """Prints the mean, median, highest and lowest positional error (mm). Additionally, prints the joint inputs which caused the highest and lowest errors"""
    print(f"Across {len(error_list)} successful test[s] out of {test_number} attempt[s], you had a mean positional error of {(statistics.mean(error_list))*(10**3)}mm and a median error of {statistics.median(error_list)*(10**3)}mm")
    print(f"Your highest error was {max(error_list)*(10**3)}mm and your lowest error was {min(error_list)*(10**3)}mm. At the highest error, the joints were actuated to {joint_angle_list[error_list.index(max(error_list))]}. At the lowest error, the joints were actuated to {joint_angle_list[error_list.index(min(error_list))]}.")


def test_forward_kinematics(model, data, test_number):
    """
    Prints the mean, median, highest and lowest positional error (mm) in my forward kinematics across multiple test runs.
    Actuates my gripper to a random position, and compares the position I calculate against the gripper's true position.
    By default, resets the arms position each iteration. Comment out mujoco.mj_resetData to change this.
    Omits points which cause collisions.

    """

    error_list = []
    joint_angle_list = []

    for test in range(test_number):

        mujoco.mj_resetData(model, data)
        #Uncomment previous line to resets simulation to initial state each iteration


        #Sets the joint angles to something arbitrary
        data.ctrl[0] = random.uniform(-1.90, 1.90)
        data.ctrl[1] = random.uniform(-1.70, 1.70)
        data.ctrl[2] = random.uniform(-1.60, 1.60)
        data.ctrl[3] = random.uniform(-1.60, 1.60)

        #Moves the simulation forward to actuate my arm
        for step in range(1000):
            mujoco.mj_step(model, data)

        if data.ncon == 0: #Collisions can mess up our forward kinematics benchmarking, so we avoid them.
            current_joint_angles = (data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3])
            nicer_formatted_joint_angles = (float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]), float(data.qpos[3])) #Makes it more readable by removing the numpy formatting.
            computed_coordinates = compute_full_3dof_fk(current_joint_angles, JOINT_OFFSETS, SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)

            #current_positional_error = print_and_return_positional_error(computed_coordinates, data.site_xpos[1])
            #Uncomment previous line and comment next if we want to return individual errors
            current_positional_error = return_positional_error(computed_coordinates, data.site_xpos[1])

            error_list.append(current_positional_error)
            joint_angle_list.append(nicer_formatted_joint_angles)

    #print("") For readability if we want to return individual errors
    print_summary_statistics(test_number, error_list, joint_angle_list)


def test_inverse_kinematics(model, data, test_number, effector_orientation):
    """
    Prints the mean, median, highest and lowest positional error (mm) in my inverse kinematics across multiple test runs.
    Generates a random position, sends my arm to the position using IK, and computes the error between the achieved position and target position.
    By convention, resets the arm's position each iteration (as points are close to each other).
    Omits angles which cause collisions or go beyond joint limits.

    """

    error_list_1 = []
    joint_angle_list_1 = []

    error_list_2 = []
    joint_angle_list_2 = []

    for test in range(test_number):
        #If the randomized position is not possible, we simply generate a new position (crude solution)
        while True:
            try:

                #Resets the model's state at the start of each loop
                mujoco.mj_resetData(model, data)

                #Sets the joint angles to something arbitrary (to a random position which SHOULD be reachable)
                data.ctrl[0] = random.uniform(-1.90, 1.90)
                data.ctrl[1] = random.uniform(-1.70, 1.70)
                data.ctrl[2] = random.uniform(-1.60, 1.60)
                data.ctrl[3] = random.uniform(-1.60, 1.60)

                #Moves the simulation forward to actuate my arm
                for step in range(1000):
                    mujoco.mj_step(model, data)

                #Saves the randomized position, and runs my IK.
                randomised_gripper_position = data.site_xpos[1].copy()
                joint_angles_1, joint_angles_2 = solve_full_3dof_ik(randomised_gripper_position[0], randomised_gripper_position[1], randomised_gripper_position[2], JOINT_OFFSETS, SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME, effector_orientation)

                #Test for IK Solution Set 1

                mujoco.mj_resetData(model, data)

                #Only completes the test if the points can be reached
                #Does not return/continue as it seems useful to know if a valid solution is produced but cannot be reached (and its slightly easier).
                if verify_ik_solution(joint_angles_1, JOINT_LIMITS):

                    data.ctrl[0] = joint_angles_1[0]
                    data.ctrl[1] = joint_angles_1[1]
                    data.ctrl[2] = joint_angles_1[2]
                    data.ctrl[3] = joint_angles_1[3]

                    for step in range(1000):
                        mujoco.mj_step(model, data)

                    if data.ncon == 0: #Collisions can mess up our IK benchmarking, so we avoid them.
                        #current_positional_error_1 = print_and_return_positional_error(data.site_xpos[1], randomised_gripper_position)
                        #Uncomment previous line and comment next if we want to return individual errors
                        current_positional_error_1 = return_positional_error(data.site_xpos[1], randomised_gripper_position)

                        error_list_1.append(current_positional_error_1)
                        joint_angle_list_1.append(joint_angles_1)


                #Test for IK Solution Set 2

                mujoco.mj_resetData(model, data)

                #Only completes the test if the points can be reached for same reason as before
                if verify_ik_solution(joint_angles_2, JOINT_LIMITS):
                    data.ctrl[0] = joint_angles_2[0]
                    data.ctrl[1] = joint_angles_2[1]
                    data.ctrl[2] = joint_angles_2[2]
                    data.ctrl[3] = joint_angles_2[3]

                    for step in range(1000):
                        mujoco.mj_step(model, data)

                    if data.ncon == 0: #Again, only completes the test if there are 0 collisions
                        #current_positional_error_2 = print_and_return_positional_error(data.site_xpos[1], randomised_gripper_position)
                        #Uncomment previous line and comment next if we want to return individual errors
                        current_positional_error_2 = return_positional_error(data.site_xpos[1], randomised_gripper_position)

                        error_list_2.append(current_positional_error_2)
                        joint_angle_list_2.append(joint_angles_2)

                break
            except ValueError:
                continue

    #Notice that we still return the joint positions as they are generally more useful than positions for debugging.
    print("Solution set 1\n")
    if len(error_list_1) != 0:
        print_summary_statistics(test_number, error_list_1, joint_angle_list_1)
    else:
        print("No valid values arose after the tests")

    print("\nSolution set 2\n")
    if len(error_list_2) != 0:
        print_summary_statistics(test_number, error_list_2, joint_angle_list_2)
    else:
        print("No valid values arose after the tests")


def test_fk_ik_consistency(model, data, test_number, effector_orientation):
    """
    Prints the mean, median, highest and lowest positional error (mm) when performing IK and then FK (to see if my functions are inverses of each other).
    Computes IK with a random position, then computes FK with the produced joint angles. We then compare the computed position against the inital position.
    No error or collision checking as it is pure maths.

    """
    error_list_1 = []
    joint_angle_list_1 = []

    error_list_2 = []
    joint_angle_list_2 = []

    for test in range(test_number):
        #If the randomized position is not possible, we simply generate a new position (crude solution)
        while True:
            try:
                #Resets the model's state at the start of each loop
                mujoco.mj_resetData(model, data)

                #Sets the joint angles to something arbitrary (to a random position which SHOULD be reachable)
                data.ctrl[0] = random.uniform(-1.90, 1.90)
                data.ctrl[1] = random.uniform(-1.70, 1.70)
                data.ctrl[2] = random.uniform(-1.60, 1.60)
                data.ctrl[3] = random.uniform(-1.60, 1.60)

                #Moves the simulation forward to actuate my arm
                for step in range(1000):
                    mujoco.mj_step(model, data)

                #Saves the randomized position, and runs my IK.
                randomised_gripper_position = data.site_xpos[1].copy()
                joint_angles_1, joint_angles_2 = solve_full_3dof_ik(randomised_gripper_position[0], randomised_gripper_position[1], randomised_gripper_position[2], JOINT_OFFSETS, SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME, effector_orientation)

                #Runs my forward kinematics on the angles generated by my IK.
                computed_coordinates_1 = compute_full_3dof_fk(joint_angles_1, JOINT_OFFSETS, SHOULDER_0_POS, XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)
                computed_coordinates_2 = compute_full_3dof_fk(joint_angles_2, JOINT_OFFSETS, SHOULDER_0_POS,XZ_SHOULDER_TO_UPPER_ARM, UPPER_ARM_LENGTH, LOWER_ARM_LENGTH, M3_WRIST_TO_GRIPPER_FRAME)

                #Computes the error

                # current_positional_error_1 = print_and_return_positional_error(computed_coordinates_1, randomised_gripper_position)
                # current_positional_error_2 = print_and_return_positional_error(computed_coordinates_2, randomised_gripper_position)
                # Uncomment previous lines and comment next if we want to return individual errors
                current_positional_error_1 = return_positional_error(computed_coordinates_1, randomised_gripper_position)
                current_positional_error_2 = return_positional_error(computed_coordinates_2, randomised_gripper_position)

                error_list_1.append(current_positional_error_1)
                error_list_2.append(current_positional_error_2)
                joint_angle_list_1.append(joint_angles_1)
                joint_angle_list_2.append(joint_angles_2)

                break
            except ValueError:
                continue

    print("Solution set 1\n")
    print_summary_statistics(test_number, error_list_1, joint_angle_list_1)

    print("\nSolution set 2\n")
    print_summary_statistics(test_number, error_list_2, joint_angle_list_2)

#--- Calling Functions ---

#As I will import these methods into another file.
if __name__ == "__main__":

    model = mujoco.MjModel.from_xml_path("SO101-Model/scene.xml")
    data = mujoco.MjData(model)

    test_number = 2000

    print("---Testing FK---\n")
    test_forward_kinematics(model, data, test_number)
    print("\n---Testing IK---\n")
    test_inverse_kinematics(model, data, test_number, math.radians(-90))
    # print("\n---Testing FK against IK---\n")
    # test_fk_ik_consistency(model, data, test_number, math.radians(-90))
























