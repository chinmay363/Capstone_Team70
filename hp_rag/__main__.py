"""Command-line entry point for a local HP-RAG installation check."""

import json

from hp_rag.application import HP_RAGApplication


def main() -> None:
    application = HP_RAGApplication.from_environment()
    print(json.dumps(application.start().to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
