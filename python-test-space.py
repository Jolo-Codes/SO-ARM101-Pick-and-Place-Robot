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
        print(final_joint_angles[joint_index])
        if final_joint_angles[joint_index] < joint_limits[joint_index][0] or final_joint_angles[joint_index] > joint_limits[joint_index][1]:
            return False
    return True

print(verify_ik_solution((2.0,1.0,2.0,3.0),((1,4),(4,5),(4,5),(2,3))))