"""Configuration for the non-private FinanceBench baseline only."""

from pathlib import Path
import os

DATASET_PATH = Path(os.environ.get("FINANCEBENCH_BASELINE_DATA_DIR", "data/financebench"))
TOP_K = int(os.environ.get("FINANCEBENCH_BASELINE_TOP_K", "5"))
RETRIEVAL_MODE = os.environ.get("FINANCEBENCH_BASELINE_RETRIEVAL_MODE", "global_retrieval")
