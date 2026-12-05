"""Canonical instructions shared by the trained two-task policy and client presets."""

import re

OBJECTS = {
    "statue": ("the gray statue in a thinking pose", "on the yellow cube"),
    "tea": ("the tea bag", "inside the blue mug"),
}


def task_id_from_text(text):
    text = text.lower()
    if "gray statue" in text:
        return "statue"
    if "tea bag" in text:
        return "tea"
    return None


def side_from_text(text):
    matches = re.findall(
        r"Approach the object from the (left|right)(?: in the fixed camera view)?\.", text
    )
    if "Approach the object from above." in text:
        matches.append("top")
    return matches[0] if len(set(matches)) == 1 else None


def task_instruction(task_id, side, search=False):
    if task_id not in OBJECTS or side not in ("left", "right", "top"):
        raise ValueError(
            "Provide --task, or --task-id statue/tea and --approach-side left/right/top"
        )
    obj, destination = OBJECTS[task_id]
    text = (
        f"Find {obj}, pick it up and place it {destination}."
        if search
        else f"Pick up {obj} and place it {destination}."
    )
    return text + (
        " Approach the object from above."
        if side == "top"
        else f" Approach the object from the {side}."
    )


def resolve_task(text, task_id, side, search, contract):
    if text is None:
        text = task_instruction(task_id, side, bool(search))
    inferred_task, inferred_side = task_id_from_text(text), side_from_text(text)
    if task_id is not None and inferred_task is not None and task_id != inferred_task:
        raise ValueError("--task and --task-id refer to different objects")
    if side is not None and inferred_side is not None and side != inferred_side:
        raise ValueError("--task and --approach-side disagree")
    task_id, side = task_id or inferred_task, side or inferred_side
    supported = contract.get("task_instructions")
    if supported and text not in {row["text"] for row in supported}:
        raise ValueError("Instruction differs from this checkpoint's frozen training prompts")
    return text, task_id, side
