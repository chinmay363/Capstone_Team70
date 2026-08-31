"""Evaluation-only cumulative HP-RAG stage orchestration.

This package never changes a production runtime configuration.  It records
what an explicitly selected baseline or protected experiment adapter measured.
"""

from evaluation.stagewise.stages import Stage, StageDefinition, definition_for

__all__ = ["Stage", "StageDefinition", "definition_for"]
