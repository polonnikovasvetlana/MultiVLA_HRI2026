"""Synthetic and real observation sources, including camera and follower lifetime."""

from collections import deque
import json
from pathlib import Path
import threading
import time

from client.protocol import HEIGHT, NAMES, WIDTH, fingerprint, vector


class Demo:
    calibration = None

    def __init__(self):
        self.rgb = bytes(WIDTH * HEIGHT * 3)

    def observation(self):
        return [0, 0, 0, 0, 0, 50, 0], self.rgb, time.monotonic()

    def close(self):
        pass


class Hardware:
    """Follower only. No leader, teleop, calibration, or default-pose motion."""

    def __init__(self, port, robot_id, calibration_dir, camera):
        self.robot = self.cap = self.thread = None
        self.joint_thread = None
        self.robot_lock = threading.Lock()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frame, self.error = None, None
        self.capture_times = deque(maxlen=90)
        self.joint_samples = deque(maxlen=120)
        self.capture_id = 0
        root = Path(calibration_dir).expanduser()
        calibration_file = root / (robot_id + ".json")
        self.calibration = fingerprint(json.loads(calibration_file.read_text()))
        try:
            import cv2
            from lerobot_robot_so101e import SO101EFollower, SO101EFollowerConfig

            self.cv2 = cv2
            self.robot = SO101EFollower(
                SO101EFollowerConfig(
                    port=port,
                    id=robot_id,
                    calibration_dir=root,
                    cameras={},
                    max_relative_target=None,
                )
            )
            self.robot.connect(calibrate=False)
            if not self.robot.bus.is_calibrated:
                raise RuntimeError("Motor calibration does not match the calibration file")
            if set(self.robot.action_features) != set(NAMES):
                raise ValueError("Driver action names do not match SO101E")
            self.cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                raise RuntimeError("Cannot open camera")
            self.thread = threading.Thread(target=self._capture, daemon=True)
            self.joint_thread = threading.Thread(target=self._sample_joints, daemon=True)
            self.joint_thread.start()
            self.thread.start()
            deadline = time.monotonic() + 5
            while (self.frame is None or not self.joint_samples) and self.error is None and time.monotonic() < deadline:
                self.stop.wait(0.02)
            if self.frame is None or not self.joint_samples:
                raise RuntimeError(self.error or "Camera/joints startup timeout")
        except BaseException:
            self.close()
            raise

    def _capture(self):
        try:
            while not self.stop.is_set():
                ok, bgr = self.cap.read()
                received = time.monotonic()
                if not ok or bgr.shape != (HEIGHT, WIDTH, 3):
                    raise RuntimeError("Camera read failed or wrong image dimensions")
                rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB).tobytes()
                with self.lock:
                    self.capture_id += 1
                    self.capture_times.append(received)
                    self.frame = (rgb, received, self.capture_id)
        except Exception as exc:
            self.error = str(exc)

    def _sample_joints(self):
        try:
            while not self.stop.is_set():
                with self.robot_lock:
                    before = time.monotonic()
                    observation = self.robot.get_observation()
                    after = time.monotonic()
                state = vector([float(observation[name]) for name in NAMES])
                with self.lock:
                    self.joint_samples.append(((before + after) / 2, state))
                self.stop.wait(0.025)
        except Exception as exc:
            self.error = str(exc)

    def latest_image(self):
        with self.lock:
            if self.frame is None or self.error:
                return None
            rgb, received, frame_id = self.frame
            times = self.capture_times
            fps = (
                (len(times) - 1) / (times[-1] - times[0])
                if len(times) > 1 and times[-1] > times[0]
                else 0.0
            )
            return rgb, received, frame_id, {"capture_fps": round(fps, 2)}

    def state(self):
        with self.robot_lock:
            observation = self.robot.get_observation()
        return vector([float(observation[name]) for name in NAMES])

    def observation(self):
        with self.lock:
            frame = self.frame
        if self.error or frame is None:
            raise RuntimeError(self.error or "No camera frame")
        rgb, received, self.observation_frame_id = frame
        if time.monotonic() - received > 0.25:
            raise RuntimeError("Camera frame is stale")
        # A current bus read is NOT the pose at which this image was captured.
        with self.lock:
            samples = tuple(self.joint_samples)
        if not samples:
            raise RuntimeError("No timestamped joint measurement")
        joint_time, state = min(samples, key=lambda sample: abs(sample[0] - received))
        if abs(joint_time - received) > 0.075:
            raise RuntimeError("Camera/joint timestamps differ by more than 75 ms")
        self.observation_joint_time = joint_time
        return state, rgb, received

    def send(self, action):
        with self.robot_lock:
            return self.robot.send_action(dict(zip(NAMES, vector(action))))

    def hold(self):
        if self.robot is not None and self.robot.bus.is_connected:
            self.send(self.state())

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        if self.joint_thread is not None:
            self.joint_thread.join(timeout=1)
        if self.cap is not None and (self.thread is None or not self.thread.is_alive()):
            self.cap.release()
        if self.robot is not None and self.robot.bus.is_connected:
            # Preserve torque: disabling it could let the arm fall under gravity.
            self.robot.bus.disconnect(disable_torque=False)
