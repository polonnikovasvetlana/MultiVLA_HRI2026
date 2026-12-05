# Jetson inference client

Terminal control for the seven-axis SO-101E follower and wrist camera using
SAM3 spatial-map CNN inference, JPEG quality 88 and synchronous RTC.

## Setup

Use the existing LeRobot environment with the SO101E robot plugin.
The default interpreter is ~/venvs/lerobot/bin/python. Set
MULTIVLA_CLIENT_PYTHON to override it. Launchers resolve their own checkout.
Edit client/configs/free.json or client/configs/guarded.json for device paths,
server addresses and execution settings. CLI arguments override JSON defaults.
Pairing is read from ~/.config/multivla/inference-access.json, with
MULTIVLA_TOKEN available as an environment override.

## Free

Start the SAM3 spatial CNN RTC Free server, then on Jetson run:

```bash
cd ~/MultiVLA_HRI2026-client-release
source client/run_pick.sh free
run_pick \
  --task 'Find the teabag, pick it up and place it inside the blue mug. Approach the object from above.' \
  --task-id tea --approach-side top --search \
  --object-prompt 'teabag' --destination-prompt 'blue mug'
```

The default endpoint is port 8093, with up to 20 actions per request.

## Guarded

The Guarded server must report guarded_controller=model_phase_minimal.
Select its launcher in the same terminal:

```bash
source client/run_pick.sh guarded
run_pick \
  --task 'Find the gray statue in a thinking pose, pick it up and place it on the yellow cube. Approach the object from the right.' \
  --task-id statue --approach-side right --search \
  --object-prompt 'gray statue' --destination-prompt 'yellow cube'
```

The default endpoint is port 8094. The server accepts a new phase after two
matching model predictions on distinct frames. The client executes up to
20 actions, up to two during close approach and up to four during grasp.
Arm and gripper targets come from the policy with the configured transition
blend applied by the executor.

For another object, supply its instruction and object/destination prompts.
Use statue as the existing general holding-region profile and tea for the
teabag profile. Approach sides are left, right and top. Each invocation
creates a new stream and resets task context.

## Timing and Home

Defaults are execution, speed scale 0.7, seven transition steps, 300 requests,
and a maximum observation age of five seconds.
The timer prints task_elapsed_s once per second and task_duration_s on exit,
using a decimal comma. Timing starts before the first task observation.
Ctrl+C reports duration and returns to the saved Home pose using the configured
servo speed. Another Ctrl+C stops the return. Home duration is excluded.
The gripper follows the saved Home target during return.

Home uses smolvla/home.py and smolvla/hardware.py from this checkout.
The taught pose is read from ~/.config/multivla/so101e_inference_home.json.
The older so101e_home.json is supported with matching calibration.

## Validation and observation

```bash
bash client/start_guarded.sh --check --task-id tea --approach-side top
bash client/start_free.sh --observe --task-id tea --approach-side top
```

--check reads the server contract without opening hardware. --observe opens
camera and follower and reports predictions. --execution-log PATH records
commands and observations. --max-step VALUE optionally limits each target
relative to motor feedback.

The latest deployment uses checkpoint
clearml_spatial-map-cnn-eval4000_ebd37adcf95a47068dea2ce5b251dda0/checkpoints/020000/pretrained_model.
Server installation and launch files are maintained separately.
