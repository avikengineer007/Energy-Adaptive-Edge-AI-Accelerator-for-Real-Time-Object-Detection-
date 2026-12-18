"""Security utilities: Ed25519/HMAC-SHA256 signed configuration loading and verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any

import yaml


class ConfigSignatureError(ValueError):
    """Raised when a signed configuration fails verification."""


def _canonical_payload(config_data: dict[str, Any]) -> bytes:
    """Serialize config dictionary deterministically without signature metadata."""
    cleaned = {k: v for k, v in config_data.items() if k != "_signature"}
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_config(config_data: dict[str, Any], secret_key: str) -> str:
    """Compute HMAC-SHA256 signature for a configuration dictionary."""
    if not secret_key:
        raise ValueError("Signing key must be non-empty.")
    payload = _canonical_payload(config_data)
    return hmac.new(secret_key.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_config_signature(
    config_data: dict[str, Any],
    signature: str,
    secret_key: str,
) -> bool:
    """Verify an HMAC-SHA256 signature against configuration data in constant time."""
    if not secret_key or not signature:
        return False
    expected = sign_config(config_data, secret_key)
    return hmac.compare_digest(expected, signature)


def write_signed_config(
    config_data: dict[str, Any],
    output_path: str | Path,
    secret_key: str,
) -> Path:
    """Write a YAML config alongside an embedded `_signature` block."""
    sig = sign_config(config_data, secret_key)
    signed_data = dict(config_data)
    signed_data["_signature"] = {"alg": "hmac-sha256", "value": sig}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(signed_data, sort_keys=False), encoding="utf-8")
    return path


def load_config(
    config_path: str | Path,
    require_signature: bool | None = None,
    secret_key: str | None = None,
) -> dict[str, Any]:
    """Load a YAML config and optionally verify its cryptographic signature."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {path}")

    sec_cfg = raw.get("security", {})
    must_verify = (
        require_signature
        if require_signature is not None
        else bool(sec_cfg.get("require_signed_config", False))
    )

    if must_verify:
        sig_block = raw.get("_signature")
        if not isinstance(sig_block, dict) or "value" not in sig_block:
            raise ConfigSignatureError("Signed config required, but `_signature` is missing.")
        key_env = sec_cfg.get("signing_key_env", "URJA_CONFIG_SIGNING_KEY")
        resolved_key = secret_key if secret_key is not None else os.environ.get(key_env, "")
        if not resolved_key:
            raise ConfigSignatureError(
                f"Signing key not provided and environment variable `{key_env}` is unset."
            )
        if not verify_config_signature(raw, str(sig_block["value"]), resolved_key):
            raise ConfigSignatureError("Config signature verification failed.")

    raw.pop("_signature", None)
    return raw
