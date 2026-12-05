"""Report elapsed task time without adding waits to the motion loop."""
import threading
import time


class TaskTimer:
    def __init__(self):
        self.started_at = None
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self._report, daemon=True, name="task-timer")

    def start(self):
        self.started_at = time.monotonic()
        print("task_elapsed_s=0,000", flush=True)
        self.thread.start()

    def _report(self):
        while not self.finished.wait(1.0):
            elapsed = time.monotonic() - self.started_at
            print(f"task_elapsed_s={elapsed:.3f}".replace(".", ","), flush=True)

    def stop(self):
        ended_at = time.monotonic()
        self.finished.set()
        if self.thread.is_alive():
            self.thread.join()
        if self.started_at is not None:
            print(f"task_duration_s={ended_at - self.started_at:.3f}".replace(".", ","), flush=True)
