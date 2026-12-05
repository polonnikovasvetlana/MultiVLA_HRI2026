"""Use short horizons near grasp without editing joint or gripper targets."""


class MinimalApproach:
    def __init__(self, steps):
        self.steps = min(steps, 20)
        self.request_steps = self.steps

    def plan(self, actions, state, visual):
        phase = (visual.get("phase_control") or {}).get("active_phase")
        coverage = (visual.get("guarded_fingertips") or {}).get("coverage", 0)
        count = self.steps
        if phase == "grasp":
            count = min(count, 4)
        elif phase == "approach" and coverage >= 0.025:
            count = min(count, 2)
        self.request_steps = count
        return actions[:count], None
