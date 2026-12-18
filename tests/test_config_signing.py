"""Tests for signed YAML configuration loading and verification."""

from pathlib import Path
import pytest

from urja_edge.security import (
    ConfigSignatureError,
    load_config,
    sign_config,
    verify_config_signature,
    write_signed_config,
)


def test_load_default_config():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg["seed"] == 42
    assert cfg["sla"]["latency_deadline_ms"] == 33.0


def test_signed_config_roundtrip(tmp_path: Path):
    data = {"seed": 7, "sla": {"latency_deadline_ms": 25.0}}
    secret = "test-ephemeral-signing-key"
    out = write_signed_config(data, tmp_path / "signed.yaml", secret)

    loaded = load_config(out, require_signature=True, secret_key=secret)
    assert loaded["seed"] == 7
    assert "_signature" not in loaded


def test_tampered_config_rejected(tmp_path: Path):
    data = {"seed": 7, "sla": {"latency_deadline_ms": 25.0}}
    secret = "test-ephemeral-signing-key"
    out = write_signed_config(data, tmp_path / "signed.yaml", secret)

    # Tamper with the file
    text = out.read_text(encoding="utf-8").replace("seed: 7", "seed: 99")
    out.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigSignatureError):
        load_config(out, require_signature=True, secret_key=secret)


def test_missing_signature_rejected(tmp_path: Path):
    p = tmp_path / "unsigned.yaml"
    p.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ConfigSignatureError):
        load_config(p, require_signature=True, secret_key="any-key")


def test_sign_and_verify_helper():
    payload = {"a": 1, "b": [2, 3]}
    sig = sign_config(payload, "k")
    assert verify_config_signature(payload, sig, "k")
    assert not verify_config_signature(payload, sig, "wrong")
