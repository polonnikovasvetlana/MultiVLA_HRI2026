"""Bounded JSON transport for the inference server; no robot dependencies."""

import json
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

from client.protocol import MAX_BODY, positive


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise RuntimeError("Server redirects are not allowed")


class Remote:
    def __init__(self, url, token="", timeout=10):
        if not isinstance(token, str) or (
            token and (not token.isascii() or not token.isprintable())
        ):
            raise ValueError(
                "MULTIVLA_TOKEN must contain printable ASCII characters; use Latin letters and digits"
            )
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Expected http(s) server URL without embedded credentials")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError("Server URL must not contain a path, query, or fragment")
        self.url, self.token = url.rstrip("/"), token
        self.timeout = None if timeout == 0 else positive(timeout)
        # Local/Tailscale traffic must not go through an HTTP proxy.
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(self, path, payload=None):
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        if body is not None and len(body) > MAX_BODY:
            raise ValueError("Request is too large")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        request = Request(self.url + path, body, headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(MAX_BODY + 1)
        except HTTPError as exc:
            detail = ""
            try:
                payload = json.loads(exc.read(4096))
                if isinstance(payload, dict) and isinstance(payload.get("error"), str):
                    detail = ": " + payload["error"][:1000]
            except (ValueError, OSError):
                pass
            raise RuntimeError(f"Inference server returned HTTP {exc.code}{detail}") from None
        if len(raw) > MAX_BODY:
            raise ValueError("Response is too large")
        return json.loads(raw)
