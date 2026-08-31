"""Dataset-neutral rank fusion used by non-private baseline retrievers."""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    dense: Sequence[int], lexical: Sequence[int], *, dense_weight: float, lexical_weight: float, rank_constant: int
) -> list[int]:
    scores: dict[int, float] = {}
    for rank, index in enumerate(dense, start=1):
        scores[index] = scores.get(index, 0.0) + dense_weight / (rank_constant + rank)
    for rank, index in enumerate(lexical, start=1):
        scores[index] = scores.get(index, 0.0) + lexical_weight / (rank_constant + rank)
    return [index for index, _ in sorted(scores.items(), key=lambda item: -item[1])]
