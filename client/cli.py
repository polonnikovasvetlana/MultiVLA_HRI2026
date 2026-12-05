"""Terminal entry point for SAM3 spatial CNN inference."""
import argparse
import sys
from urllib.parse import urlsplit

from client import run
from client.local_access import client_token
from client.protocol_jpeg88 import pack_jpeg_image
from client.remote import Remote
from client.tasks import resolve_task


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--policy-mode", choices=("free", "guarded"), required=True)
    parser.add_argument("--object-prompt")
    parser.add_argument("--destination-prompt")
    options, remaining = parser.parse_known_args()
    prompts = {
        role: value.strip()
        for role, value in (("object", options.object_prompt), ("destination", options.destination_prompt))
        if value is not None
    }
    if any(not value or len(value) > 200 for value in prompts.values()):
        parser.error("Prompts must contain 1..200 characters")

    class InferenceRemote(Remote):
        def __init__(self, url, token="", timeout=10):
            if not token and urlsplit(url).hostname == "10.16.112.164":
                token = client_token("http://10.16.112.164:8090")
            super().__init__(url, token, timeout)

        def call(self, path, payload=None):
            if path in ("/predict", "/perception") and payload is not None:
                payload = dict(payload)
                payload["image_rgb_jpeg"] = payload.pop("image_rgb_zlib")
                if prompts:
                    payload["sam3_prompts"] = prompts
            response = super().call(path, payload)
            if path == "/health":
                contract = response.get("contract", {})
                if contract.get("phase_execution") != options.policy_mode:
                    raise ValueError("Server phase mode differs from --policy-mode")
                if (contract.get("inference_variant") != "sam3-spatial-map-cnn-rtc"
                        or not contract.get("rtc", {}).get("enabled")
                        or not response.get("jpeg_inference")):
                    raise ValueError("This client requires the SAM3 spatial CNN RTC server with JPEG input")
                if (options.policy_mode == "guarded"
                        and contract.get("guarded_controller") != "model_phase_minimal"):
                    raise ValueError("Guarded requires the model_phase_minimal server controller")
            return response

    def resolve_instruction(text, task_id, side, search, contract):
        if text is not None:
            contract = {**contract, "task_instructions": [{"text": text}]}
        return resolve_task(text, task_id, side, search, contract)

    run.Remote = InferenceRemote
    run.pack_image = pack_jpeg_image
    run.resolve_task = resolve_instruction
    sys.argv[1:] = remaining
    run.main()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Client stopped with Ctrl+C.", file=sys.stderr, flush=True)
        raise SystemExit(130) from None
