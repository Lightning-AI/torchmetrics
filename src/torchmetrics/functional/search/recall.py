# Copyright The Lightning team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Optional, Tuple

import torch
from torch import Tensor
from typing_extensions import Literal


def _search_recall_arg_validation(
    k: int,
    epsilon: Optional[float] = None,
    tolerance: float = 0.0,
    score_type: Literal["distance", "similarity"] = "distance",
) -> None:
    if not (isinstance(k, int) and k > 0):
        raise ValueError(f"Argument `k` has to be a positive integer, but got {k}.")
    if epsilon is not None and not (isinstance(epsilon, (int, float)) and epsilon >= 0):
        raise ValueError(f"Argument `epsilon` has to be a non-negative float or None, but got {epsilon}.")
    if not (isinstance(tolerance, (int, float)) and tolerance >= 0):
        raise ValueError(f"Argument `tolerance` has to be a non-negative float, but got {tolerance}.")
    if tolerance and epsilon is None:
        raise ValueError("Argument `tolerance` is only used together with `epsilon`, which is None.")
    if score_type not in ("distance", "similarity"):
        raise ValueError(f"Argument `score_type` has to be either `distance` or `similarity`, but got {score_type}.")


def _search_recall_format(
    ids: Tensor, scores: Optional[Tensor], name: str, score_type: Literal["distance", "similarity"]
) -> Tuple[Tensor, Optional[Tensor]]:
    """Check one set of search results and sort each row from the closest to the farthest item."""
    if ids.is_floating_point():
        raise ValueError(f"Argument `{name}` should be an integer tensor of item ids, but got {ids.dtype}.")
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
        scores = scores.unsqueeze(0) if scores is not None else None
    if ids.ndim != 2:
        raise ValueError(
            f"Argument `{name}` should be a 1D or 2D tensor of shape `(num_queries, num_results)`,"
            f" but got {ids.ndim} dimensions."
        )
    if scores is None:
        return ids, None
    if scores.shape != ids.shape:
        raise ValueError(f"Argument `{name}_scores` should have the same shape as `{name}`.")
    if not scores.is_floating_point():
        raise ValueError(f"Argument `{name}_scores` should be a floating point tensor, but got {scores.dtype}.")
    scores, order = torch.sort(scores, dim=-1, descending=score_type == "similarity", stable=True)
    return ids.gather(-1, order), scores


def _search_recall_update(
    preds: Tensor,
    target: Tensor,
    k: int,
    preds_scores: Optional[Tensor] = None,
    target_scores: Optional[Tensor] = None,
    epsilon: Optional[float] = None,
    tolerance: float = 0.0,
    score_type: Literal["distance", "similarity"] = "distance",
) -> Tensor:
    """Count the correct items among the first ``k`` results of every query.

    Returns:
        An integer tensor of shape ``(num_queries,)`` with the number of correct items of each query.

    """
    preds, preds_scores = _search_recall_format(preds, preds_scores, "preds", score_type)
    target, target_scores = _search_recall_format(target, target_scores, "target", score_type)
    if preds.shape[0] != target.shape[0]:
        raise ValueError(
            f"Arguments `preds` and `target` should have the same number of queries, but got {preds.shape[0]}"
            f" and {target.shape[0]}."
        )
    if target.shape[1] < k:
        raise ValueError(
            f"Argument `target` should hold at least `k={k}` exact neighbours per query, but got {target.shape[1]}."
        )

    found = preds[:, :k]
    valid = found >= 0
    if epsilon is None:
        # an exact neighbour counts once if it appears anywhere in the first k results
        hits = ((found.unsqueeze(-1) == target[:, :k].unsqueeze(-2)) & valid.unsqueeze(-1)).any(dim=1).sum(dim=-1)
    else:
        if preds_scores is None or target_scores is None:
            raise ValueError("Arguments `preds_scores` and `target_scores` are required when `epsilon` is set.")
        # a returned id counts once, as in the id-based recall: later copies of an id in the first k are misses
        repeated = (found.unsqueeze(-1) == found.unsqueeze(-2)).tril(diagonal=-1).any(dim=-1)
        valid = valid & ~repeated
        # distance (or similarity) of the k-th exact neighbour, relaxed by `epsilon` times its magnitude and by
        # `tolerance`, so that the threshold also relaxes for negative scores such as cosine similarities
        kth = target_scores[:, k - 1 : k]
        if score_type == "distance":
            hits = ((preds_scores[:, :k] <= kth + epsilon * kth.abs() + tolerance) & valid).sum(dim=-1)
        else:
            hits = ((preds_scores[:, :k] >= kth - epsilon * kth.abs() - tolerance) & valid).sum(dim=-1)
    return hits


def search_recall(
    preds: Tensor,
    target: Tensor,
    k: int,
    preds_scores: Optional[Tensor] = None,
    target_scores: Optional[Tensor] = None,
    epsilon: Optional[float] = None,
    tolerance: float = 0.0,
    score_type: Literal["distance", "similarity"] = "distance",
) -> Tensor:
    r"""Compute the recall@k of an approximate nearest neighbour (ANN) search against exact neighbours.

    This is the recall used by `ANN-Benchmarks`_ and by most vector-search libraries. For every query the ``k``
    items returned by the approximate search are compared with the ``k`` exact nearest neighbours (for example from
    a brute-force kNN search), and the recall of the query is the fraction of those ``k`` slots that are correct:

    .. math::
        \text{Recall@k} = \frac{|\text{ANN}_k \cap \text{kNN}_k|}{k}

    If ``epsilon`` is given, the comparison uses the scores instead of the ids, as in `ANN-Benchmarks`_: a returned
    item is correct if its distance is at most :math:`d_k + \epsilon\, |d_k| + \text{tolerance}`, where :math:`d_k`
    is the distance of the ``k``-th exact neighbour (:math:`(1 + \epsilon)\, d_k` for non-negative distances). For
    similarities the condition is :math:`s \geq s_k - \epsilon\, |s_k| - \text{tolerance}`, which relaxes the
    threshold for negative similarities, such as cosine similarities, too. This credits items that tie with the ``k``-th
    neighbour, or nearly do. ``epsilon=0.01`` gives the ``epsilon`` recall of `ANN-Benchmarks`_, and
    ``epsilon=0, tolerance=1e-3`` its ``knn`` recall, which allows for rounding errors in the distances. The
    returned value is the mean over all queries.

    Args:
        preds: ids of the items returned by the approximate search, an integer tensor of shape
            ``(num_queries, num_results)``. A 1D tensor is treated as a single query. Negative ids (``-1`` is what
            FAISS returns when it finds fewer than ``num_results`` items) never count as correct, and an id that
            appears more than once in the first ``k`` results counts only once.
        target: ids of the exact nearest neighbours, an integer tensor of shape ``(num_queries, num_neighbours)``
            with ``num_neighbours >= k``.
        k: number of neighbours to evaluate, i.e. the ``k`` in recall@k.
        preds_scores: optional distances (or similarities) of the returned items, same shape as ``preds``. When
            given, each row is ordered by these scores before the first ``k`` items are taken; otherwise the rows
            are assumed to be already ordered from the closest item to the farthest. For the ``epsilon`` recall
            these should be the exact distances of the returned items, not compressed or estimated ones.
        target_scores: optional distances (or similarities) of the exact neighbours, same shape as ``target``,
            used in the same way as ``preds_scores``.
        epsilon: if ``None`` (default) items are matched by id. Otherwise the non-negative relative tolerance of the
            score-based recall described above; ``preds_scores`` and ``target_scores`` are then required.
        tolerance: non-negative absolute tolerance added to the threshold of the score-based recall. Only used
            together with ``epsilon``.
        score_type: whether the scores are distances (lower is closer, default) or similarities (higher is closer).

    Returns:
        A single-value tensor with the recall@k averaged over the queries.

    Raises:
        ValueError:
            If ``k`` is not a positive integer, ``epsilon`` or ``tolerance`` is negative, ``tolerance`` is set
            without ``epsilon`` or ``score_type`` is not one of ``"distance"`` or ``"similarity"``.
        ValueError:
            If the inputs do not have the expected dtypes or shapes, or if ``epsilon`` is set without
            ``preds_scores`` and ``target_scores``.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.functional.search import search_recall
        >>> exact_ids = tensor([[0, 1, 2], [3, 4, 5]])
        >>> ann_ids = tensor([[0, 2, 7], [3, 4, 5]])
        >>> search_recall(ann_ids, exact_ids, k=3)
        tensor(0.8333)
        >>> # item 7 lies only 1% farther away than the 3rd exact neighbour of the first query
        >>> exact_dist = tensor([[1.0, 2.0, 3.0], [1.0, 1.5, 2.0]])
        >>> ann_dist = tensor([[1.0, 3.0, 3.03], [1.0, 1.5, 2.0]])
        >>> search_recall(ann_ids, exact_ids, k=3, preds_scores=ann_dist, target_scores=exact_dist, epsilon=0.01)
        tensor(1.)

    """
    _search_recall_arg_validation(k, epsilon, tolerance, score_type)
    hits = _search_recall_update(preds, target, k, preds_scores, target_scores, epsilon, tolerance, score_type)
    return hits.float().mean() / k
