ARM_NAMES={s:[s+'_arm_joint'+str(i) for i in range(1,7)] for s in ('left','right')}

FINGERS={s:[s+'_gripper_finger_joint'+str(i) for i in (1,2)] for s in ('left','right')}

WHEELS=['wheel_motor_joint'+str(i) for i in (1,2,3)]

STEER=['steer_motor_joint'+str(i) for i in (1,2,3)]

TORSO=['torso_joint'+str(i) for i in (1,2,3,4)]

def set_positions(robot,mapping):
    indices=[robot.dof_names.index(name) for name in mapping]
    robot.set_dof_position_targets([list(mapping.values())],dof_indices=indices)

