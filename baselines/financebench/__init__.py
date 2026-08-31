"""Non-private FinanceBench baseline adapter, configuration, and runner."""

from baselines.financebench.adapter import FinanceBenchAdapter, FinanceBenchQuestion
from baselines.financebench.config import FinanceBenchBaselineConfig
from baselines.financebench.pipeline import FinanceBenchBaselinePipeline
def run_questions(*args, **kwargs):
    """Lazily import the runner so ``python -m`` has no module warning."""
    from baselines.financebench.runner import run_questions as run
    return run(*args, **kwargs)

__all__ = ["FinanceBenchAdapter", "FinanceBenchBaselineConfig", "FinanceBenchBaselinePipeline", "FinanceBenchQuestion", "run_questions"]
