"""Load the taught Home pose and access calibrated follower positions."""
import json
from pathlib import Path
from hardware import CALIBRATIONS, JOINT_IDS, calibration_snapshots
from home import HomeMotion, HomeStore, checked_positions

HOME_DIR = Path.home() / ".config/multivla"
HOME_FILE = HOME_DIR / "so101e_inference_home.json"
LEGACY_HOME = HOME_DIR / "so101e_home.json"
PERIOD = 1 / 20

def follower_calibration():
    calibration = json.loads(CALIBRATIONS["follower"].read_text())
    if set(calibration) != set(JOINT_IDS):
        raise ValueError("Калибровка follower должна содержать все семь моторов")
    for name, motor_id in JOINT_IDS.items():
        item = calibration[name]
        if item["id"] != motor_id or item["range_min"] >= item["range_max"]:
            raise ValueError(f"Некорректная калибровка {name}")
    return {"follower": calibration}

def home_target():
    calibration = follower_calibration()
    store = HomeStore(HOME_FILE)
    if store.error:
        raise ValueError(store.error)
    if HOME_FILE.exists():
        return store.target(calibration)
    legacy = HomeStore(LEGACY_HOME)
    if legacy.pose:
        try:
            return legacy.target(calibration_snapshots())
        except ValueError as exc:
            raise ValueError("Старая home записана с другой калибровкой. Запомни текущую позу") from exc
    raise ValueError("Поставь руку в исходную позу и нажми «Запомнить текущую позу»")

def measured_positions(robot):
    positions = robot.get_observation()
    return checked_positions([positions[f"{name}.pos"] for name in JOINT_IDS])

def send_positions(robot, positions):
    robot.send_action({f"{name}.pos": value for name, value in zip(JOINT_IDS, positions)})
