import math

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
UPPER_ARM_ANGLE_OFFSET = math.atan2(XZ_UPPER_ARM_TO_LOWER_ARM[1], XZ_UPPER_ARM_TO_LOWER_ARM[0]) #Theta1
LOWER_ARM_ANGLE_OFFSET = compute_angle_between_vectors(XZ_UPPER_ARM_TO_LOWER_ARM, XZ_LOWER_ARM_TO_WRIST) #Theta2
WRIST_ANGLE_OFFSET = compute_angle_between_vectors(XZ_LOWER_ARM_TO_WRIST, XZ_WRIST_TO_GRIPPER_FRAME) #Theta3

print(math.degrees(UPPER_ARM_ANGLE_OFFSET),math.degrees(LOWER_ARM_ANGLE_OFFSET),math.degrees(WRIST_ANGLE_OFFSET))