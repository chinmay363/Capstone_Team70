"""Host-dispatch tests for the OpenABE command provider."""

from __future__ import annotations

from hp_rag.encryption import OpenABECommandProvider


def provider() -> OpenABECommandProvider:
    return OpenABECommandProvider("/opt/openabe", "/srv/hp-rag/openabe", "Ubuntu")


def test_windows_host_dispatches_to_wsl(monkeypatch) -> None:
    monkeypatch.setattr("hp_rag.encryption.openabe.platform.system", lambda: "Windows")

    assert provider()._command_for_host(("arg-1", "arg-2")) == [
        "wsl.exe", "-d", "Ubuntu", "--", "bash", "-s", "--", "arg-1", "arg-2"
    ]


def test_linux_or_wsl_host_dispatches_to_native_bash(monkeypatch) -> None:
    monkeypatch.setattr("hp_rag.encryption.openabe.platform.system", lambda: "Linux")

    assert provider()._command_for_host(("arg-1", "arg-2")) == [
        "bash", "-s", "--", "arg-1", "arg-2"
    ]
