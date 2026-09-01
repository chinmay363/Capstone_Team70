"""Command-line launcher for the explicit local protected HP-RAG demo."""

from __future__ import annotations

import argparse
import sys

from hp_rag.api.http import serve
from hp_rag.api.local_demo import bootstrap_local_secrets, bootstrap_local_users, build_local_demo_application, require_local_demo
from hp_rag.config import Settings
from hp_rag.exceptions import HPRAGError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hp_rag.api",
        description="Explicit local-development launcher for the real protected HP-RAG runtime.",
    )
    commands = parser.add_subparsers(dest="command")
    bootstrap = commands.add_parser("bootstrap", help="Generate ignored local runtime secrets.")
    bootstrap.add_argument("--reset-secrets", action="store_true", help="Replace local runtime secrets and invalidate existing sessions.")
    users = commands.add_parser("bootstrap-users", help="Interactively create hashed local demo credentials.")
    users.add_argument("--reset", action="store_true", help="Replace the existing local demo identities and credentials.")
    serve = commands.add_parser("serve", help="Start the real protected backend at 127.0.0.1:<configured port>.")
    serve.add_argument("--rebuild", action="store_true", help="Explicitly supersede the configured protected corpus after compatibility changes.")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    command = arguments.command or "serve"
    try:
        require_local_demo()
        settings = Settings.from_environment()
        settings.ensure_runtime_directories()
        if command == "bootstrap":
            bootstrap_local_secrets(settings, reset=arguments.reset_secrets)
            print("Local demo runtime secrets are ready in ignored local storage.")
            return 0
        if command == "bootstrap-users":
            bootstrap_local_users(settings, reset=arguments.reset)
            print("Local demo users are ready. Passwords were not stored in plaintext or printed.")
            return 0
        if command != "serve":
            raise ValueError("Unknown local demo command.")
        application = build_local_demo_application(settings, rebuild=arguments.rebuild)
        server = serve(application, host="127.0.0.1", port=settings.application_port)
        print(f"HP-RAG local demo backend listening on http://127.0.0.1:{settings.application_port}")
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            print("HP-RAG local demo backend stopping.")
        finally:
            server.server_close()
        return 0
    except (HPRAGError, ValueError, OSError) as exc:
        print(f"HP-RAG local demo backend did not start: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
