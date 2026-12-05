"""Versioned JSON protocol. No pickle, model imports, or hardware side effects."""

import base64
import binascii
import hashlib
import io
import json
import math
import zlib

VERSION = 1
JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
    "elbow_rotate",
]
NAMES = [name + ".pos" for name in JOINTS]
CAMERA = "observation.images.front"
WIDTH, HEIGHT, FPS = 1280, 720, 20
MAX_BODY = 5 * 1024 * 1024


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def positive(value):
    if not finite_number(value) or value <= 0:
        raise ValueError("Expected a finite positive number")
    return value


def vector(values):
    if not isinstance(values, list) or len(values) != 7 or not all(map(finite_number, values)):
        raise ValueError("Expected seven finite joint values in SO101E order")
    return values


def fingerprint(calibration):
    if not isinstance(calibration, dict) or set(calibration) != set(JOINTS):
        raise ValueError("Expected SO101E calibration with seven joints")
    return hashlib.sha256(
        json.dumps(calibration, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def contract(mock=False, calibration=None):
    return {
        "version": VERSION,
        "joint_names": NAMES,
        "camera": CAMERA,
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "mock": mock,
        "calibration_sha256": calibration,
    }


def validate_contract(value):
    expected = contract()
    if not isinstance(value, dict):
        raise ValueError("Invalid server contract")
    for key in ("version", "joint_names", "camera", "width", "height", "fps"):
        if value.get(key) != expected[key]:
            raise ValueError("Server/client schema mismatch: " + key)
    if type(value.get("mock")) is not bool:
        raise ValueError("Missing backend mode")
    allowed = value.get("allowed_calibration_sha256")
    if allowed is not None and (
        not isinstance(allowed, list)
        or not allowed
        or any(not isinstance(x, str) or not x for x in allowed)
    ):
        raise ValueError("Invalid calibration allowlist")
    return value


def calibration_matches(value, calibration):
    """Accept only a verified training calibration; retain legacy single-hash contracts."""
    validate_contract(value)
    allowed = value.get("allowed_calibration_sha256")
    return (
        calibration in allowed
        if allowed is not None
        else calibration == value.get("calibration_sha256")
    )


def normalized_box(value):
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or not all(finite_number(v) for v in value)
    ):
        raise ValueError("bbox must be normalized XYWH with four finite numbers")
    x, y, w, h = map(float, value)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.000001 or y + h > 1.000001:
        raise ValueError("bbox is outside the image")
    return [x, y, w, h]


def pack_mask(mask):
    if len(mask) != WIDTH * HEIGHT or mask.strip(b"\x00\xff"):
        raise ValueError("Expected 1280x720 binary mask bytes, 0/255")
    return base64.b64encode(zlib.compress(mask, level=1)).decode("ascii")


def unpack_mask(encoded):
    if not isinstance(encoded, str) or len(encoded) > MAX_BODY:
        raise ValueError("Invalid mask")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(encoded, validate=True), WIDTH * HEIGHT + 1)
        if (
            len(raw) != WIDTH * HEIGHT
            or not decoder.eof
            or decoder.unused_data
            or decoder.unconsumed_tail
            or raw.strip(b"\x00\xff")
        ):
            raise ValueError("Invalid binary mask stream")
        return raw
    except (binascii.Error, zlib.error) as exc:
        raise ValueError("Invalid compressed mask") from exc


def pack_image(rgb):
    if len(rgb) != WIDTH * HEIGHT * 3:
        raise ValueError("Expected 1280x720 RGB uint8 bytes")
    return base64.b64encode(zlib.compress(rgb, level=1)).decode("ascii")


def unpack_image(encoded):
    if not isinstance(encoded, str) or len(encoded) > MAX_BODY:
        raise ValueError("Invalid image")
    try:
        compressed = base64.b64decode(encoded, validate=True)
        decoder = zlib.decompressobj()
        rgb = decoder.decompress(compressed, WIDTH * HEIGHT * 3 + 1)
        if (
            len(rgb) != WIDTH * HEIGHT * 3
            or not decoder.eof
            or decoder.unused_data
            or decoder.unconsumed_tail
        ):
            raise ValueError("Invalid RGB length or compressed stream")
        return rgb
    except (binascii.Error, zlib.error) as exc:
        raise ValueError("Invalid compressed RGB") from exc


def pack_jpeg_image(rgb):
    from PIL import Image

    if len(rgb) != WIDTH * HEIGHT * 3:
        raise ValueError("Expected 1280x720 RGB uint8 bytes")
    with Image.frombytes("RGB", (WIDTH, HEIGHT), rgb) as frame, io.BytesIO() as encoded:
        frame.save(encoded, format="JPEG", quality=88, subsampling=2)
        return base64.b64encode(encoded.getvalue()).decode("ascii")


def unpack_jpeg_image(encoded):
    from PIL import Image

    if not isinstance(encoded, str) or len(encoded) > MAX_BODY:
        raise ValueError("Invalid JPEG")
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as frame:
            if frame.size != (WIDTH, HEIGHT):
                raise ValueError("Expected a 1280x720 JPEG")
            return frame.convert("RGB").tobytes()
    except (OSError, binascii.Error, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG") from exc


def validate_request(data):
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise ValueError("Unsupported protocol version")
    if type(data.get("request_id")) is not int or data["request_id"] < 0:
        raise ValueError("Invalid request_id")
    if data.get("joint_names") != NAMES:
        raise ValueError("Joint order mismatch")
    vector(data.get("state"))
    if (
        not isinstance(data.get("task"), str)
        or not data["task"].strip()
        or len(data["task"]) > 2000
    ):
        raise ValueError("A nonempty task of at most 2000 characters is required")
    if type(data.get("steps")) is not int or not 1 <= data["steps"] <= 50:
        raise ValueError("steps must be in [1, 50]")
    if "approach_side" in data and data["approach_side"] not in ("left", "right", "top"):
        raise ValueError("Invalid approach_side")
    if "stream_id" in data and (
        not isinstance(data["stream_id"], str) or not 1 <= len(data["stream_id"]) <= 128
    ):
        raise ValueError("Invalid stream_id")
    for name in ("object_box", "destination_box"):
        if name in data:
            normalized_box(data[name])
    if "image_rgb_jpeg" in data:
        if "image_rgb_zlib" in data:
            raise ValueError("Provide one RGB image")
        return unpack_jpeg_image(data["image_rgb_jpeg"])
    return unpack_image(data.get("image_rgb_zlib"))


def validate_reply(reply, request_id, steps, expected_contract):
    if not isinstance(reply, dict) or reply.get("request_id") != request_id:
        raise ValueError("Response does not match request")
    validate_contract(reply.get("contract"))
    if reply["contract"] != expected_contract:
        raise ValueError("Server contract changed during run")
    actions = reply.get("actions")
    if not isinstance(actions, list) or len(actions) != steps:
        raise ValueError("Incorrect action chunk length")
    for action in actions:
        vector(action)
    return actions
