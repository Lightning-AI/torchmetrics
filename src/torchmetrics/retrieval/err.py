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
from typing import Any, Callable, Optional, Union

import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.retrieval.err import retrieval_expected_reciprocal_rank
from torchmetrics.retrieval.base import RetrievalMetric
from torchmetrics.utilities.checks import _check_retrieval_inputs
from torchmetrics.utilities.imports import _MATPLOTLIB_AVAILABLE
from torchmetrics.utilities.plot import _AX_TYPE, _PLOT_OUT_TYPE

if not _MATPLOTLIB_AVAILABLE:
    __doctest_skip__ = ["RetrievalExpectedReciprocalRank.plot"]


class RetrievalExpectedReciprocalRank(RetrievalMetric):
    """Compute Expected Reciprocal Rank (ERR) for information retrieval.

    Works with binary or non-negative integer relevance grades. Accepts float predictions from a model output.

    As input to ``forward`` and ``update`` the metric accepts the following input:

    - ``preds`` (:class:`~torch.Tensor`): A float tensor of shape ``(N, ...)``
    - ``target`` (:class:`~torch.Tensor`): A long or bool tensor of shape ``(N, ...)``
    - ``indexes`` (:class:`~torch.Tensor`): A long tensor of shape ``(N, ...)`` which indicate to which query a
      prediction belongs

    As output to ``forward`` and ``compute`` the metric returns the following output:

    - ``err@k`` (:class:`~torch.Tensor`): A single-value tensor with the ERR of the predictions
      ``preds`` w.r.t. the labels ``target``

    All ``indexes``, ``preds`` and ``target`` must have the same dimension and will be flattened at the beginning,
    so that for example, a tensor of shape ``(N, M)`` is treated as ``(N * M, )``. Predictions will be first grouped by
    ``indexes`` and then will be aggregated over each query.

    Args:
        empty_target_action:
            Specify what to do with queries that do not have at least a positive ``target``. Choose from:

            - ``'neg'``: those queries count as ``0.0`` (default)
            - ``'pos'``: those queries count as ``1.0``
            - ``'skip'``: skip those queries; if all queries are skipped, ``0.0`` is returned
            - ``'error'``: raise a ``ValueError``

        ignore_index: Ignore predictions where the target is equal to this number.
        top_k: Consider only the top k elements for each query (default: ``None``, which considers them all).
        max_grade: Maximum possible relevance grade ``g_max``. Required for non-boolean ``target`` tensors;
            for ``torch.bool`` targets, defaults to ``1`` when ``None``.
        aggregation:
            Specify how to aggregate over indexes. Can either be a custom callable function that takes in a single
            tensor and returns a scalar value or one of the following strings:

            - ``'mean'``: average value is returned
            - ``'median'``: median value is returned
            - ``'max'``: max value is returned
            - ``'min'``: min value is returned

        kwargs: Additional keyword arguments, see :ref:`Metric kwargs` for more info.

    Raises:
        ValueError:
            If ``empty_target_action`` is not one of ``error``, ``skip``, ``neg`` or ``pos``.
        ValueError:
            If ``ignore_index`` is not ``None`` or an integer.
        ValueError:
            If ``top_k`` is not ``None`` or an integer greater than 0.
        ValueError:
            If ``max_grade`` is not ``None`` or an integer greater than 0, is ``None`` when ``target`` is not
            boolean, or is smaller than the maximum filtered ``target`` value.
        ValueError:
            If filtered ``target`` contains negative values.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.retrieval import RetrievalExpectedReciprocalRank
        >>> indexes = tensor([0, 0, 0, 1, 1, 1, 1])
        >>> preds = tensor([0.2, 0.3, 0.5, 0.1, 0.3, 0.5, 0.2])
        >>> target = tensor([False, False, True, False, True, False, True])
        >>> err = RetrievalExpectedReciprocalRank()
        >>> err(preds, target, indexes=indexes)
        tensor(0.4167)

    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False
    plot_lower_bound: float = 0.0
    plot_upper_bound: float = 1.0

    def __init__(
        self,
        empty_target_action: str = "neg",
        ignore_index: Optional[int] = None,
        top_k: Optional[int] = None,
        max_grade: Optional[int] = None,
        aggregation: Union[Literal["mean", "median", "min", "max"], Callable] = "mean",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            empty_target_action=empty_target_action,
            ignore_index=ignore_index,
            aggregation=aggregation,
            **kwargs,
        )

        if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0):
            raise ValueError("`top_k` has to be a positive integer or None")
        if max_grade is not None and (not isinstance(max_grade, int) or isinstance(max_grade, bool) or max_grade <= 0):
            raise ValueError("`max_grade` has to be a positive integer or None")
        self.top_k = top_k
        self.max_grade = max_grade
        self.allow_non_binary_target = True

    def update(self, preds: Tensor, target: Tensor, indexes: Tensor) -> None:
        """Check inputs and accumulate state."""
        if indexes is None:
            raise ValueError("Argument `indexes` cannot be None")
        if self.max_grade is None and target.dtype != torch.bool:
            raise ValueError("`max_grade` must be provided for non-boolean `target` tensors.")

        indexes, preds, target = _check_retrieval_inputs(
            indexes,
            preds,
            target,
            allow_non_binary_target=self.allow_non_binary_target,
            ignore_index=self.ignore_index,
        )

        if target.min() < 0:
            raise ValueError("`target` must contain only non-negative relevance grades")

        effective_max_grade = 1 if self.max_grade is None else self.max_grade
        target_max = target.max().item()
        if effective_max_grade < target_max:
            raise ValueError(f"`max_grade` ({effective_max_grade}) must be >= max value in `target` ({target_max})")

        self.indexes.append(indexes)
        self.preds.append(preds)
        self.target.append(target)

    def _metric(self, preds: Tensor, target: Tensor) -> Tensor:
        effective_max_grade = 1 if self.max_grade is None else self.max_grade
        return retrieval_expected_reciprocal_rank(preds, target, top_k=self.top_k, max_grade=effective_max_grade)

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

            >>> # Example plotting a single value
            >>> import torch
            >>> from torchmetrics.retrieval import RetrievalExpectedReciprocalRank
            >>> metric = RetrievalExpectedReciprocalRank(max_grade=3)
            >>> metric.update(torch.rand(10,), torch.randint(4, (10,)), indexes=torch.randint(2, (10,)))
            >>> fig_, ax_ = metric.plot()

        .. plot::
            :scale: 75

            >>> # Example plotting multiple values
            >>> import torch
            >>> from torchmetrics.retrieval import RetrievalExpectedReciprocalRank
            >>> metric = RetrievalExpectedReciprocalRank(max_grade=3)
            >>> values = [ ]
            >>> for _ in range(10):
            ...     values.append(metric(torch.rand(10,), torch.randint(4, (10,)), indexes=torch.randint(2, (10,))))
            >>> fig_, ax_ = metric.plot(values)

        """
        return self._plot(val, ax)
