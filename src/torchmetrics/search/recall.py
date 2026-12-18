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
from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.search.recall import _search_recall_arg_validation, _search_recall_update
from torchmetrics.metric import Metric
from torchmetrics.utilities.compute import _safe_divide
from torchmetrics.utilities.imports import _MATPLOTLIB_AVAILABLE
from torchmetrics.utilities.plot import _AX_TYPE, _PLOT_OUT_TYPE

if not _MATPLOTLIB_AVAILABLE:
    __doctest_skip__ = ["SearchRecall.plot"]


class SearchRecall(Metric):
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
    ``epsilon=0, tolerance=1e-3`` its ``knn`` recall, which allows for rounding errors in the distances.

    Unlike the metrics in :mod:`torchmetrics.retrieval`, which score a list of documents against relevance labels
    of the same documents, this metric compares two independent result lists per query, so the returned items do
    not need to be labelled.

    As input to ``forward`` and ``update`` the metric accepts the following input:

    - ``preds`` (:class:`~torch.Tensor`): An integer tensor of shape ``(num_queries, num_results)`` with the ids
      of the items returned by the approximate search. A 1D tensor is treated as a single query. Negative ids
      (``-1`` is what FAISS returns when it finds fewer than ``num_results`` items) never count as correct, and an
      id that appears more than once in the first ``k`` results counts only once.
    - ``target`` (:class:`~torch.Tensor`): An integer tensor of shape ``(num_queries, num_neighbours)`` with the
      ids of the exact nearest neighbours, where ``num_neighbours >= k``.
    - ``preds_scores`` (:class:`~torch.Tensor`, optional): distances (or similarities) of the returned items, same
      shape as ``preds``. When given, each row is ordered by these scores before the first ``k`` items are taken;
      otherwise the rows are assumed to be already ordered from the closest item to the farthest. For the
      ``epsilon`` recall these should be the exact distances of the returned items, not compressed or estimated
      ones.
    - ``target_scores`` (:class:`~torch.Tensor`, optional): distances (or similarities) of the exact neighbours,
      same shape as ``target``, used in the same way as ``preds_scores``.

    As output to ``forward`` and ``compute`` the metric returns the following output:

    - ``recall@k`` (:class:`~torch.Tensor`): A single-value tensor with the recall@k averaged over all queries.

    Args:
        k: number of neighbours to evaluate, i.e. the ``k`` in recall@k.
        epsilon: if ``None`` (default) items are matched by id. Otherwise the non-negative relative tolerance of the
            score-based recall described above; ``preds_scores`` and ``target_scores`` are then required.
        tolerance: non-negative absolute tolerance added to the threshold of the score-based recall. Only used
            together with ``epsilon``.
        score_type: whether the scores are distances (lower is closer, default) or similarities (higher is closer).
        kwargs: Additional keyword arguments, see :ref:`Metric kwargs` for more info.

    Raises:
        ValueError:
            If ``k`` is not a positive integer, ``epsilon`` or ``tolerance`` is negative, ``tolerance`` is set
            without ``epsilon`` or ``score_type`` is not one of ``"distance"`` or ``"similarity"``.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.search import SearchRecall
        >>> exact_ids = tensor([[0, 1, 2], [3, 4, 5]])
        >>> ann_ids = tensor([[0, 2, 7], [3, 4, 5]])
        >>> metric = SearchRecall(k=3)
        >>> metric(ann_ids, exact_ids)
        tensor(0.8333)
        >>> # item 7 lies only 1% farther away than the 3rd exact neighbour of the first query
        >>> exact_dist = tensor([[1.0, 2.0, 3.0], [1.0, 1.5, 2.0]])
        >>> ann_dist = tensor([[1.0, 3.0, 3.03], [1.0, 1.5, 2.0]])
        >>> metric = SearchRecall(k=3, epsilon=0.01)
        >>> metric(ann_ids, exact_ids, preds_scores=ann_dist, target_scores=exact_dist)
        tensor(1.)

    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False
    plot_lower_bound: float = 0.0
    plot_upper_bound: float = 1.0

    hits: Tensor
    total: Tensor

    def __init__(
        self,
        k: int,
        epsilon: Optional[float] = None,
        tolerance: float = 0.0,
        score_type: Literal["distance", "similarity"] = "distance",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _search_recall_arg_validation(k, epsilon, tolerance, score_type)
        self.k = k
        self.epsilon = epsilon
        self.tolerance = tolerance
        self.score_type = score_type

        self.add_state("hits", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(
        self,
        preds: Tensor,
        target: Tensor,
        preds_scores: Optional[Tensor] = None,
        target_scores: Optional[Tensor] = None,
    ) -> None:
        """Update state with the results of a batch of queries."""
        hits = _search_recall_update(
            preds, target, self.k, preds_scores, target_scores, self.epsilon, self.tolerance, self.score_type
        )
        self.hits += hits.sum()
        self.total += hits.numel()

    def compute(self) -> Tensor:
        """Compute the recall@k averaged over all queries seen so far."""
        return _safe_divide(self.hits, self.total * self.k)

    def plot(
        self, val: Optional[Union[Tensor, Sequence[Tensor]]] = None, ax: Optional[_AX_TYPE] = None
    ) -> _PLOT_OUT_TYPE:
        """Plot a single or multiple values from the metric.

        Args:
            val: Either a single result from calling `metric.forward` or `metric.compute` or a list of these results.
                If no value is provided, will automatically call `metric.compute` and plot that result.
            ax: An matplotlib axis object. If provided will add plot to that axis

        Returns:
            Figure and Axes object

        Raises:
            ModuleNotFoundError:
                If `matplotlib` is not installed

        .. plot::
            :scale: 75

            >>> import torch
            >>> from torchmetrics.search import SearchRecall
            >>> # Example plotting a single value
            >>> metric = SearchRecall(k=5)
            >>> metric.update(torch.randint(20, (10, 5)), torch.randint(20, (10, 5)))
            >>> fig_, ax_ = metric.plot()

        .. plot::
            :scale: 75

            >>> import torch
            >>> from torchmetrics.search import SearchRecall
            >>> # Example plotting multiple values
            >>> metric = SearchRecall(k=5)
            >>> values = []
            >>> for _ in range(10):
            ...     values.append(metric(torch.randint(20, (10, 5)), torch.randint(20, (10, 5))))
            >>> fig, ax = metric.plot(values)

        """
        return self._plot(val, ax)
