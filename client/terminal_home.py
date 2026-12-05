"""Return directly to the saved pose using the configured servo speed."""
import time

from client.home_position import HomeMotion, JOINT_IDS, PERIOD, measured_positions, send_positions


def return_home(robot, target, lease):
    from lerobot.motors.feetech import OperatingMode

    bus = robot.bus
    modes = bus.sync_read("Operating_Mode", normalize=False, num_retry=2)
    if set(modes) != set(JOINT_IDS) or any(mode != OperatingMode.POSITION.value for mode in modes.values()):
        raise ValueError("Моторы follower должны быть в режиме позиционирования")
    if not lease.active():
        return False
    start = measured_positions(robot)
    # Establish the current position as the goal before turning torque back on.
    send_positions(robot, start)
    goals = bus.sync_read("Goal_Position", num_retry=2)
    if any(abs(goals[name] - value) > 1.0 for name, value in zip(JOINT_IDS, start)):
        raise RuntimeError("Не удалось подтвердить начальное положение моторов")
    if not lease.active():
        return False
    bus.enable_torque(num_retry=2)
    motion = HomeMotion(start, target, time.monotonic())
    reached = False
    try:
        while lease.active():
            now = time.monotonic()
            actual = measured_positions(robot)
            if motion.reached(actual):
                reached = True
                return True
            if now > motion.started_at + motion.duration + 5:
                raise RuntimeError("Рука не достигла home за отведённое время")
            if not lease.active():
                return False
            send_positions(robot, motion.target)
            lease.stopped.wait(max(0, PERIOD - (time.monotonic() - now)))
        return False
    finally:
        if not reached:
            send_positions(robot, measured_positions(robot))
