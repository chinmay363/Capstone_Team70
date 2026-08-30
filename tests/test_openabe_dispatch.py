"""Docker-dispatch tests for the OpenABE command provider."""

from __future__ import annotations

from hp_rag.encryption import OpenABEDockerProvider


def provider(tmp_path) -> OpenABEDockerProvider:
    return OpenABEDockerProvider("hp-rag-openabe-tool:local", str(tmp_path / "openabe-authority"))


def test_provider_dispatches_to_isolated_docker_tool_container(tmp_path) -> None:
    instance = provider(tmp_path)
    authority = (tmp_path / "openabe-authority").resolve()

    assert instance._command(("arg-1", "arg-2")) == [
        "docker", "run", "--rm", "-i", "--network", "none", "--mount",
        f"type=bind,src={authority},dst=/authority",
        "--workdir", "/authority", "--entrypoint", "/bin/bash",
        "hp-rag-openabe-tool:local", "-s", "--", "arg-1", "arg-2",
    ]
