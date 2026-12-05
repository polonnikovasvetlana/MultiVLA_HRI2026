"""Calibration checks and timed execution of postprocessed action chunks."""

import math
import time

from client.protocol import FPS, NAMES, calibration_matches, positive, validate_contract, vector

from client.transition import transition_targets


class ChunkExpired(RuntimeError):
    def __init__(self, actions_sent):
        self.actions_sent = actions_sent
        super().__init__(f"Observation/action chunk expired; actions_sent={actions_sent}")


def check_execution(contract, source, execute):
    validate_contract(contract)
    if execute and (contract["mock"] or source.calibration is None):
        raise ValueError("Execution requires real hardware and a learned backend")
    if source.calibration is not None and not calibration_matches(contract, source.calibration):
        # Mock mode is deliberately restricted to synthetic inputs.
        raise ValueError("Follower calibration differs from the training dataset")


def validate_speed_scale(value):
    if not 0.5 <= value <= 1.0:
        raise ValueError("--speed-scale must be between 0.5 and 1.0")
    return value


def execute_chunk(
    source,
    actions,
    observed_at,
    max_age,
    max_step=None,
    clock=time.monotonic,
    sleep=time.sleep,
    on_step=None,
    *,
    transition_steps=0,
    stop_before_step=None,
    permit_step=None,
    speed_scale=1.0,
):
    """Pace the requested horizon and optionally blend from fresh motor feedback."""
    positive(max_age)
    period = 1 / (FPS * validate_speed_scale(speed_scale))
    if max_step is not None:
        positive(max_step)
    if type(transition_steps) is not int or transition_steps < 0:
        raise ValueError("transition_steps must be a nonnegative integer")
    if not math.isfinite(observed_at) or observed_at > clock():
        raise ValueError("Invalid monotonic camera timestamp")
    for action in actions:
        vector(action)
    planned = actions
    last_sent = None
    start = clock()
    for index, raw in enumerate(actions):
        due = start + index * period
        sleep(max(0, due - clock()))
        if clock() - observed_at > max_age:
            raise ChunkExpired(index)
        if clock() - due > 1 / FPS:
            raise RuntimeError("Control loop missed its deadline")
        if stop_before_step is not None:
            before_control_check = clock()
            if stop_before_step():
                return index
            if clock() - before_control_check > 1 / FPS:
                # After reconnecting, request a fresh observation/chunk instead of
                # catching up with the old motor schedule.
                raise ChunkExpired(index)
        read_feedback = transition_steps or max_step is not None or on_step is not None
        current = vector(source.state()) if read_feedback else None
        if transition_steps and index == 0:
            planned = transition_targets(current, actions, transition_steps)
        action = planned[index]
        if max_step is not None:
            deltas = [a - b for a, b in zip(action, current)]
            largest = max(range(len(deltas)), key=lambda joint: abs(deltas[joint]))
            if abs(deltas[largest]) > max_step:
                raise RuntimeError(
                    f"Predicted target exceeds --max-step: action_index={index}, "
                    f"joint={NAMES[largest]}, current={current[largest]:.3f}, "
                    f"target={action[largest]:.3f}, delta={deltas[largest]:+.3f}, "
                    f"limit={max_step:.3f}; actions_sent={index}; rejected command not sent"
                )
        if transition_steps and last_sent is not None:
            # A late write must not produce two back-to-back commands.
            sleep(max(0, last_sent + period - clock()))
        if clock() - observed_at > max_age:
            raise ChunkExpired(index)
        if clock() - due > 1 / FPS:
            raise RuntimeError("State read exceeded the control deadline")
        if permit_step is not None and not permit_step(index, clock()):
            return index
        if stop_before_step is not None:
            before_control_check = clock()
            if stop_before_step():
                return index
            if clock() - before_control_check > 1 / FPS:
                # After reconnecting, request a fresh observation/chunk instead of
                # catching up with the old motor schedule.
                raise ChunkExpired(index)
        # The stop callback can pause while heartbeat reconnects.
        if clock() - observed_at > max_age:
            raise ChunkExpired(index)
        sent_at = clock()
        driver_command = source.send(action)
        last_sent = sent_at
        if on_step is not None:
            on_step(
                {
                    "chunk_step_1based": index + 1,
                    "sent_monotonic": sent_at,
                    "command_after_postprocessing": raw[:],
                    "executor_target": action[:],
                    "frame_age_s": sent_at - observed_at,
                    "measured_state_before_command": current,
                    "driver_returned_command": driver_command,
                }
            )
    return len(actions)
