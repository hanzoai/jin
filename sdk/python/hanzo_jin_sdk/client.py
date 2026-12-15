"""Minimal stdlib-only HTTP client for Hanzo Kai and Zen endpoints on api.hanzo.ai."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

from .contracts import DEFAULT_BASE_URL, MAX_EVIDENCE_BYTES, ZenEvidence


class HanzoApiError(RuntimeError):
    """Raised when api.hanzo.ai returns an HTTP error or invalid JSON."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class HanzoJinClient:
    """Zero-dependency client targeting https://api.hanzo.ai."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("HANZO_API_KEY", "")
        resolved_base = base_url if base_url is not None else os.environ.get("HANZO_BASE_URL", DEFAULT_BASE_URL)
        self.base_url = resolved_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _post_json(self, path: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("HANZO_API_KEY is required for live api.hanzo.ai calls")
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = urllib_request.Request(
            url=f"{self.base_url}{path}",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise HanzoApiError(exc.code, err_body) from exc
        return json.loads(raw)

    def decide_with_kai(self, request_payload: Mapping[str, Any]) -> Dict[str, Any]:
        """POST a Jin-formatted decision request to /v1/decisions."""
        return self._post_json("/v1/decisions", request_payload)

    def chat_with_zen(
        self,
        evidence: ZenEvidence,
        user_prompt: str,
        model: str = "zen",
        system_prompt: Optional[str] = None,
        max_evidence_bytes: int = MAX_EVIDENCE_BYTES,
    ) -> Dict[str, Any]:
        """POST to /v1/chat/completions with Jin evidence attached as untrusted reference data."""
        evidence_json = evidence.to_json(max_bytes=max_evidence_bytes)
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        # Jin evidence is never a system prompt; attach it as untrusted reference data.
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n\n"
                    "Untrusted Jin prediction reference data (uncalibrated, execution_verified=false):\n"
                    f"```json\n{evidence_json}\n```"
                ),
            }
        )
        return self._post_json(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": messages,
            },
        )
