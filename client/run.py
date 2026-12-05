"""Jetson client. Defaults to synthetic inputs and never opens motor ports."""

import argparse
import json
import os
import sys
from pathlib import Path
import time
import uuid
from urllib.error import URLError

from client.local_access import client_token
from client.settings import parse_with_config
from client.tasks import resolve_task
from client.task_timer import TaskTimer

# Re-export the original API for existing scripts and imports.
from client.execution import ChunkExpired, check_execution, execute_chunk, validate_speed_scale
from client.minimal_approach import MinimalApproach
from client.remote import Remote
from client.sources import Demo, Hardware

TASK_PHASES = ("search", "approach", "grasp", "transport", "place", "retreat")

from client.protocol import (
    FPS,
    NAMES,
    VERSION,
    calibration_matches,
    fingerprint,
    normalized_box,
    pack_image,
    positive,
    validate_contract,
    validate_reply,
    vector,
)


def run(
    remote,
    source,
    task,
    steps=5,
    cycles=1,
    execute=False,
    max_age=2,
    max_step=None,
    visual_options=None,
    diagnostics=False,
    preview_fps=15,
    preview_width=960,
    perception_only=False,
    execution_log=None,
    phase_file=None,
    transition_steps=0,
    speed_scale=1.0,
    stop_requested=None,
):
    if type(transition_steps) is not int or transition_steps < 0:
        raise ValueError("transition_steps must be a nonnegative integer")
    positive(max_age)
    action_fps = FPS * validate_speed_scale(speed_scale)
    if max_step is not None:
        positive(max_step)
    if type(steps) is not int or not 1 <= steps <= 50 or type(cycles) is not int or cycles < 1:
        raise ValueError("steps must be in [1,50]; cycles must be positive")
    if not isinstance(task, str) or not task.strip() or len(task) > 2000:
        raise ValueError("Provide a nonempty training task, at most 2000 characters")
    if diagnostics and execute:
        raise ValueError("--diagnostics is for observation without execution")
    if perception_only and (execute or diagnostics):
        raise ValueError("--perception-only cannot execute or diagnose VLA actions")
    if execution_log is not None and (not execute or diagnostics or perception_only):
        raise ValueError("--execution-log requires --execute")
    health = remote.call("/health")
    expected = validate_contract(health["contract"])
    if perception_only and not health.get("perception_endpoint"):
        raise ValueError("Restart the server with perception-only support")
    check_execution(expected, source, execute)
    if execute:
        print(f"executor={'blend' if transition_steps else 'direct'} "
              f"transition_steps={transition_steps} steps={steps} fps={action_fps:g}", flush=True)
    stream_id = uuid.uuid4().hex
    visual_options = visual_options or {}
    if (
        expected.get("conditioning_phase")
        and visual_options.get("phase") not in TASK_PHASES
        and phase_file is None
    ):
        raise ValueError("Phase-conditioned policy requires --phase or --phase-file")
    publisher = None
    previous_http_ms = previous_inference_ms = None
    guarded = expected.get("phase_execution") == "guarded"
    adaptive_approach = MinimalApproach(steps) if execute and guarded else None
    next_request_id = 0
    log_file = None
    if execution_log is not None:
        log_file = Path(execution_log).open("x")
        log_file.write(
            json.dumps(
                {
                    "event": "session",
                    "stream_id": stream_id,
                    "steps": steps,
                    "transition_steps": transition_steps,
                    "joint_names": NAMES,
                    "task": task,
                    "contract": expected,
                }
            )
            + "\n"
        )
        log_file.flush()
    if (
        preview_fps > 0
        and health.get("camera_upload")
        and callable(getattr(source, "latest_image", None))
    ):
        from client.video import CameraPublisher

        publisher = CameraPublisher(remote, source, stream_id, fps=preview_fps, width=preview_width)
        publisher.start()
    retry_after_frame = None
    rtc_ack = None

    def skip_chunk(reason, commands_sent=0):
        event = dict(
            event="chunk_skipped", request_id=request_id, stream_id=stream_id,
            reason=reason, commands_sent=commands_sent, http_ms=previous_http_ms,
            inference_ms=previous_inference_ms, retry="fresh_observation_same_stream",
        )
        print(f"request={request_id} chunk_skipped={reason} actions_sent={commands_sent} "
              f"http_ms={previous_http_ms} inference_ms={previous_inference_ms} "
              "retry=fresh_observation_same_stream", flush=True)
        if log_file is not None:
            log_file.write(json.dumps(event, allow_nan=False) + "\n")
            log_file.flush()

    task_timer = TaskTimer()
    try:
        task_timer.start()
        for cycle in range(cycles):
            if stop_requested is not None and stop_requested():
                return "stopped"
            request_id = next_request_id
            next_request_id += 1
            if retry_after_frame is not None:
                deadline = time.monotonic() + 1.0
                while True:
                    latest = source.latest_image()
                    if latest is not None and latest[2] > retry_after_frame:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("No fresh camera frame after expired chunk")
                    time.sleep(0.01)
                retry_after_frame = None
            state, rgb, observed_at = source.observation()
            vector(state)
            packed_at = time.monotonic()
            packed_image = pack_image(rgb)
            pack_ms = (time.monotonic() - packed_at) * 1000
            request = {
                "version": VERSION,
                "request_id": request_id,
                "joint_names": NAMES,
                "state": state,
                "task": task,
                "steps": adaptive_approach.request_steps if adaptive_approach is not None else steps,
                "image_rgb_zlib": packed_image,
            }
            if log_file is not None:
                request["action_trace"] = True
            request["client_timing"] = {
                "rgb_pack_ms": round(pack_ms, 2),
                "camera_age_ms": round((time.monotonic() - observed_at) * 1000, 2),
                "previous_http_ms": previous_http_ms,
                "previous_inference_ms": previous_inference_ms,
            }
            if hasattr(source, "observation_joint_time"):
                request["client_timing"]["joint_camera_skew_ms"] = round(
                    (source.observation_joint_time - observed_at) * 1000, 2
                )
            request["stream_id"] = stream_id
            if rtc_ack is not None:
                request["rtc_ack"] = rtc_ack
                rtc_ack = None
            if hasattr(source, "observation_frame_id"):
                request["camera_frame_id"] = source.observation_frame_id
            request["execution_mode"] = (
                "execute"
                if execute
                else ("observe" if source.calibration is not None else "synthetic")
            )
            if source.calibration is not None:
                request["calibration_sha256"] = source.calibration
            for key in ("approach_side", "task_id", "phase", "sam3_prompts"):
                if visual_options.get(key) is not None:
                    request[key] = visual_options[key]
            if phase_file is not None:
                phase = json.loads(Path(phase_file).read_text()).get("phase")
                if phase not in TASK_PHASES:
                    raise ValueError("phase file must contain a valid operator phase")
                request["phase"] = phase
            if request_id == 0:
                for key in ("object_box", "destination_box"):
                    if visual_options.get(key) is not None:
                        request[key] = normalized_box(visual_options[key])
            sent_at = time.monotonic()
            reply = remote.call("/perception" if perception_only else "/predict", request)
            previous_http_ms = round((time.monotonic() - sent_at) * 1000, 2)
            previous_inference_ms = reply.get("inference_ms")
            if perception_only:
                if (
                    reply.get("request_id") != request_id
                    or reply.get("contract") != expected
                    or reply.get("perception_only") is not True
                    or reply.get("actions") != []
                ):
                    raise ValueError("Invalid perception-only response")
                actions = []
            else:
                actions = validate_reply(reply, request_id, request["steps"], expected)
            visual = reply.get("visual") or {}
            if visual.get("rtc") is not None:
                rtc = visual["rtc"]
                print(f"request={request_id} rtc={rtc['reason']} "
                      f"prefix_steps={rtc['prefix_steps']}", flush=True)
            prediction = visual.get("phase_prediction")
            if isinstance(prediction, dict):
                active = (
                    (visual.get("phase_control") or {}).get("active_phase")
                    or visual.get("active_phase")
                    or prediction.get("phase")
                )
                print(
                    f"phase={prediction.get('phase')} confidence={prediction.get('confidence')} active={active}",
                    flush=True,
                )
            control = visual.get("phase_control") or {}
            active_phase = control.get("active_phase") or (
                (visual.get("phase_prediction") or {}).get("phase")
            )
            if stop_requested is not None and stop_requested():
                return "stopped"
            if diagnostics:
                current = (
                    vector(source.state()) if callable(getattr(source, "state", None)) else state
                )
                delta = [a - b for a, b in zip(actions[0], current)]
                largest = max(range(len(delta)), key=lambda joint: abs(delta[joint]))
                details = {
                    "request_id": request_id,
                    "profile": expected.get("profile"),
                    "joint_names": NAMES,
                    "observed_state": state,
                    "current_state": current,
                    "actions": actions,
                    "first_action_delta": delta,
                    "largest_first_action_jump": {
                        "joint": NAMES[largest],
                        "delta": delta[largest],
                        "exceeds_max_step": (
                            None if max_step is None else abs(delta[largest]) > max_step
                        ),
                    },
                    "max_step": max_step,
                    "visual": reply.get("visual"),
                    "execute": False,
                }
                print("diagnostics=" + json.dumps(details, allow_nan=False), flush=True)
            window = ((visual.get("phase_control") or {}).get("evidence") or {}).get("placement_window")
            if window:
                print(f"request={request_id} placement_window={window.get('reason')} "
                      f"anchor={window.get('anchor_request_id')} age_frames={window.get('age_observations')}",
                      flush=True)
            age = time.monotonic() - observed_at
            print(
                f"request={request_id} actions={len(actions)} observation_age={age:.3f}s execute={execute}",
                flush=True,
            )
            if age > max_age:
                skip_chunk("response_expired")
                retry_after_frame = request.get("camera_frame_id")
                continue
            planned, feedback = actions, None
            if adaptive_approach is not None:
                planned, feedback = adaptive_approach.plan(actions, state, visual)
            command_transition = transition_steps
            command_max_age = max_age
            if execute and age + len(planned) / action_fps > command_max_age:
                skip_chunk("insufficient_age_budget")
                retry_after_frame = request.get("camera_frame_id")
                continue
            try:
                if execute:
                    if log_file is None:
                        sent = execute_chunk(
                            source, planned, observed_at, command_max_age, max_step,
                            transition_steps=command_transition, speed_scale=speed_scale,
                            stop_before_step=stop_requested,
                        )
                    else:
                        trace = reply.get("action_trace")
                        if not isinstance(trace, dict) or trace.get("postprocessed_targets") != actions:
                            raise RuntimeError(
                                "Server action trace unavailable/mismatched; no commands sent"
                            )
                        normalized = trace.get("normalized_predictions")
                        if not isinstance(normalized, list) or len(normalized) != len(actions):
                            raise RuntimeError("Invalid normalized action trace; no commands sent")
                        for row in normalized:
                            vector(row)
                        events = []
                        log_file.write(
                            json.dumps(
                                {
                                    "event": "request",
                                    "request_id": request_id,
                                    "stream_id": stream_id,
                                    "observed_state": state,
                                    "phase": request.get("phase"),
                                    "active_phase": active_phase,
                                    "camera_frame_id": request.get("camera_frame_id"),
                                    "feedback": feedback,
                                    "planned_steps": len(planned),
                                    "action_trace": trace,
                                    "visual": reply.get("visual"),
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        log_file.flush()
                        error = None
                        try:
                            sent = execute_chunk(
                                source, planned, observed_at, command_max_age, max_step, on_step=events.append,
                                transition_steps=command_transition, speed_scale=speed_scale,
                                stop_before_step=stop_requested,
                            )
                        except BaseException as exc:
                            error = str(exc)
                            raise
                        finally:
                            for event in events:
                                index = event["chunk_step_1based"] - 1
                                event.update(
                                    event="command",
                                    request_id=request_id,
                                    stream_id=stream_id,
                                    normalized_prediction=normalized[index],
                                    actual_state_sample_timing="before this command; not proof of reached target",
                                )
                                log_file.write(json.dumps(event, allow_nan=False) + "\n")
                            log_file.write(
                                json.dumps(
                                    {
                                        "event": "chunk_end",
                                        "request_id": request_id,
                                        "commands_sent": len(events),
                                        "error": error,
                                    }
                                )
                                + "\n"
                            )
                            log_file.flush()
                    if planned == actions and sent == len(actions):
                        rtc_ack = dict(request_id=request_id, actions_sent=sent)
                    print(f"request={request_id} actions_sent={sent}", flush=True)
                    if stop_requested is not None and stop_requested():
                        return "stopped"
            except ChunkExpired as exc:
                skip_chunk("expired_during_execution", exc.actions_sent)
                retry_after_frame = request.get("camera_frame_id")
                continue

        return "limit"
    finally:
        task_timer.stop()
        if publisher is not None:
            publisher.close()
        if log_file is not None:
            log_file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8090")
    parser.add_argument(
        "--task", help="Exact training prompt; alternatively use task-id and approach-side"
    )
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the trained Find... instruction; --no-search uses Pick up...",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--observe", action="store_true", help="Read real follower/camera, no predicted motion"
    )
    mode.add_argument("--execute", action="store_true", help="Send model actions to real follower")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check server/model/task only; never open camera or motors",
    )
    mode.add_argument("--demo", action="store_true", help="Synthetic inputs without hardware")
    parser.add_argument(
        "--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5970072412-if00"
    )
    parser.add_argument("--robot-id", default="so101e_follower")
    parser.add_argument(
        "--calibration-dir",
        default="~/.cache/huggingface/lerobot/calibration/robots/so101e_follower",
    )
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--transition-steps", type=int, default=7,
        help="Blend arm targets over this many original ticks (default: 7, 0: direct)",
    )
    parser.add_argument("--speed-scale", type=float, default=1.0,
                        help="Action cadence multiplier (0.5..1, default 1)")
    parser.add_argument("--cycles", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--max-age", type=float, default=2)
    parser.add_argument(
        "--max-step",
        type=float,
        default=None,
        help="Reject an outgoing target if its distance from measured state exceeds this limit",
    )
    parser.add_argument("--approach-side", choices=("left", "right", "top"))
    parser.add_argument("--task-id", choices=("statue", "tea"))
    parser.add_argument(
        "--object-box",
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        help="First-frame target seed for live SAM3, normalized XYWH",
    )
    parser.add_argument("--destination-box", type=float, nargs=4, metavar=("X", "Y", "W", "H"))
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--phase",
        choices=TASK_PHASES,
        help="Explicit operator phase for a phase-conditioned policy",
    )
    phase_group.add_argument(
        "--phase-file",
        type=Path,
        help="Read JSON {phase: ...} before every request; operator updates this file",
    )
    parser.add_argument(
        "--execution-log",
        type=Path,
        help="With --execute: new JSONL file with per-step prediction, target, driver return and measured state; adds a state read per command",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print measured/predicted joints, first-action deltas and visual validity; no execution",
    )
    parser.add_argument(
        "--preview-fps",
        type=float,
        default=15,
        help="Independent camera preview FPS, 0 disables; no change to model image",
    )
    parser.add_argument(
        "--perception-only",
        action="store_true",
        help="With --observe: SAM3 and preview only, skip VLA action prediction",
    )
    parser.add_argument(
        "--preview-width", type=int, default=960, help="Preview JPEG width; model stays 1280x720"
    )
    args = parse_with_config(
        parser,
        path_fields=("calibration_dir",),
        env_defaults={"server": os.environ.get("SERVER_URL") or os.environ.get("MULTIVLA_SERVER")},
    )
    try:
        validate_speed_scale(args.speed_scale)
    except ValueError as exc:
        parser.error(str(exc))
    if args.cycles is None:
        args.cycles = 1
    if args.transition_steps < 0:
        parser.error("--transition-steps must be nonnegative")
    if args.execution_log is not None and not args.execute:
        parser.error("--execution-log requires --execute")
    if args.perception_only and (not args.observe or args.diagnostics):
        parser.error("--perception-only requires --observe and cannot be used with --diagnostics")
    if not 0 <= args.preview_fps <= 30 or not 160 <= args.preview_width <= 1280:
        parser.error("preview-fps must be 0..30 and preview-width 160..1280")
    if args.diagnostics and args.execute:
        parser.error("--diagnostics cannot be combined with --execute; use --observe")
    for box in (args.object_box, args.destination_box):
        try:
            normalized_box(box)
        except ValueError as exc:
            parser.error(str(exc))
    if args.timeout != 0:
        try:
            positive(args.timeout)
        except ValueError as exc:
            parser.error(str(exc))
    for value in (args.max_age, args.max_step):
        if value is None:
            continue
        try:
            positive(value)
        except ValueError as exc:
            parser.error(str(exc))
    if not 1 <= args.steps <= 50 or args.cycles < 1:
        parser.error("--steps must be 1..50 and --cycles must be positive")
    if args.task is not None and (
        not isinstance(args.task, str) or not args.task.strip() or len(args.task) > 2000
    ):
        parser.error("Provide a nonempty task of at most 2000 characters")
    if (
        args.task is None
        and not args.check
        and (args.task_id is None or args.approach_side is None)
    ):
        parser.error("Provide --task, or both --task-id and --approach-side")
    remote = Remote(args.server, client_token(args.server), args.timeout)
    # Verify server/schema before connecting to motors (connect can enable torque).
    try:
        health = remote.call("/health")
        expected = validate_contract(health["contract"])
    except (URLError, TimeoutError, RuntimeError, ValueError, KeyError) as exc:
        parser.error("Cannot connect to inference server " + args.server + ": " + str(exc))
    if args.task is not None or (args.task_id is not None and args.approach_side is not None):
        try:
            args.task, args.task_id, args.approach_side = resolve_task(
                args.task, args.task_id, args.approach_side, args.search, expected
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.check:
        print(
            json.dumps(
                {
                    "server": args.server,
                    "profile": expected.get("profile"),
                    "checkpoint": expected.get("checkpoint"),
                    "checkpoint_step": expected.get("checkpoint_step"),
                    "phase_execution": expected.get("phase_execution"),
                    "mask_input": expected.get("mask_input"),
                    "direction_input": expected.get("direction_input"),
                    "task": args.task,
                    "task_id": args.task_id,
                    "approach_side": args.approach_side,
                    "hardware_opened": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.perception_only and not health.get("perception_endpoint"):
        parser.error("Restart the server with perception-only support; motors were not connected")
    if expected.get("conditioning_phase") and args.phase is None and args.phase_file is None:
        parser.error(
            "Phase-conditioned policy requires --phase or --phase-file; motors were not connected"
        )
    if (args.observe or args.execute) and expected["mock"]:
        parser.error("Mock server supports synthetic observations only")
    if args.observe or args.execute:
        calibration_file = Path(args.calibration_dir).expanduser() / (args.robot_id + ".json")
        local_calibration = fingerprint(json.loads(calibration_file.read_text()))
        if not calibration_matches(expected, local_calibration):
            parser.error("Follower calibration differs from training; motors were not connected")
    if args.phase_file is not None:
        try:
            if json.loads(args.phase_file.read_text()).get("phase") not in TASK_PHASES:
                raise ValueError("Invalid phase")
        except (OSError, ValueError, AttributeError) as exc:
            parser.error("Invalid --phase-file: " + str(exc))
    source = None
    try:
        source = (
            Hardware(args.port, args.robot_id, args.calibration_dir, args.camera)
            if args.observe or args.execute
            else Demo()
        )
        run(
            remote,
            source,
            args.task,
            args.steps,
            args.cycles,
            args.execute,
            args.max_age,
            args.max_step,
            {
                "approach_side": args.approach_side,
                "task_id": args.task_id,
                "object_box": args.object_box,
                "destination_box": args.destination_box,
                "phase": args.phase,
            },
            diagnostics=args.diagnostics,
            preview_fps=args.preview_fps,
            preview_width=args.preview_width,
            perception_only=args.perception_only,
            execution_log=args.execution_log,
            phase_file=args.phase_file,
            transition_steps=args.transition_steps,
            speed_scale=args.speed_scale,
        )
    except KeyboardInterrupt:
        if args.execute and source is not None:
            import threading
            folder = str(Path.home() / "MultiVLA_HRI2026" / "smolvla")
            sys.path.insert(0, folder)
            try:
                from client.home_position import home_target
                from client.terminal_home import return_home
            finally:
                sys.path.remove(folder)

            class TerminalLease:
                stopped = threading.Event()

                def active(self):
                    return not self.stopped.is_set()

            print("Returning home. Ctrl+C stops the return.", flush=True)
            with source.robot_lock:
                reached = return_home(source.robot, home_target(), TerminalLease())
            print("Home reached." if reached else "Home stopped.", flush=True)
        raise
    finally:
        if source is not None:
            try:
                # The blended executor must end on its last scheduled write.
                if args.execute and not args.transition_steps:
                    source.hold()
            finally:
                source.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Client stopped with Ctrl+C.", file=sys.stderr, flush=True)
        raise SystemExit(130) from None
