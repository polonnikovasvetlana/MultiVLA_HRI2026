"""Blend calibrated SO-101E arm targets on the original command time grid."""

from math import isfinite

GRIPPER = 5


def blend_prefix(measured, actions, ticks):
    """Return a new prefix and preserve all gripper samples and the original tail.

    The caller validates the seven-axis protocol and reads measured after inference.
    Short chunks use the same ramp duration, so a one-step horizon can make progress.
    """
    if type(ticks) is not int or ticks < 1:
        raise ValueError("transition ticks must be a positive integer")
    if not actions:
        return []
    count = min(ticks, len(actions))
    prefix = [row[:] for row in actions[:count]]
    for axis, start in enumerate(measured):
        if axis == GRIPPER:
            continue
        raw = [row[axis] for row in prefix]
        # Use the largest existing raw increment on THIS axis in THIS prefix.
        peak = max(abs(b - a) for a, b in zip([start] + raw, raw))
        previous = start
        for i, value in enumerate(raw):
            u = (i + 1) / ticks
            weight = u * u * (3 - 2 * u)
            desired = start + weight * (value - start)
            # Leave enough travel to rejoin the original trajectory on time.
            # For a short chunk there is no scheduled rejoin in this horizon.
            low, high = previous - peak, previous + peak
            if count == ticks:
                reach = (count - 1 - i) * peak
                low, high = max(low, raw[-1] - reach), min(high, raw[-1] + reach)
            previous = min(max(desired, low), high)
            if i + 1 == ticks:
                previous = raw[-1]
            if not isfinite(previous):
                raise ValueError("Non-finite transition target")
            prefix[i][axis] = previous
    return prefix + actions[count:]


def transition_targets(measured, actions, ticks):
    """Smooth internal arm targets on the original time grid, then blend the entry.

    Two centered passes preserve a constant-speed segment. Pin both endpoints
    of the filter and pass gripper samples through exactly at every tick.
    """
    targets = actions
    for _ in range(2):
        updated = [row[:] for row in targets]
        for i in range(1, len(targets) - 1):
            for axis in range(len(measured)):
                if axis != GRIPPER:
                    updated[i][axis] = (targets[i - 1][axis] + 2 * targets[i][axis]
                                        + targets[i + 1][axis]) * 0.25
        targets = updated
    return blend_prefix(measured, targets, ticks)
