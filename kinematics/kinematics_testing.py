import math
import random
import statistics

import mujoco

import kinematics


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
    if len(error_list) != 0:
        print_summary_statistics(test_number, error_list, joint_angle_list)
    else:
        print("No valid values arose after the tests (unlucky seed)")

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

if __name__ == "__main__":

    model = mujoco.MjModel.from_xml_path("../SO101-Model/scene.xml")
    data = mujoco.MjData(model)

    test_number = 2000

    print("---Testing FK---\n")
    test_forward_kinematics(model, data, test_number)
    print("\n---Testing IK---\n")
    test_inverse_kinematics(model, data, test_number, math.radians(-90))
    # print("\n---Testing FK against IK---\n")
    # test_fk_ik_consistency(model, data, test_number, math.radians(-90))
