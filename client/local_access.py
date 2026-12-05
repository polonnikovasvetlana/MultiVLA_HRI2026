"""Read the paired device configuration for the local inference deployment."""
import json
import os
from pathlib import Path


def _settings():
    path = Path.home() / ".config/multivla/inference-access.json"
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def client_token(url):
    settings = _settings()
    if url.rstrip("/") in settings.get("servers", []):
        return settings["token"]
    return os.environ.get("MULTIVLA_TOKEN", "")


def server_token():
    return _settings().get("token") or os.environ.get("MULTIVLA_TOKEN", "")
