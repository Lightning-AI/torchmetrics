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
from typing import Any, Optional

import torch
from torch import Tensor

from torchmetrics.functional.classification.accuracy_within_k import (
    _accuracy_within_k_update,
    _accuracy_within_k_validate,
)
from torchmetrics.metric import Metric
from torchmetrics.utilities.compute import _safe_divide


class MulticlassAccuracyWithinK(Metric):
    """Compute accuracy within a class distance of ``k`` for ordered labels.

    Each prediction counts as correct when its absolute distance from the target is at most ``k``.
    Setting ``k=0`` gives exact micro accuracy. Unlike top-k accuracy, this compares class indices
    using only the highest-scoring prediction.

    As input to ``forward`` and ``update`` the metric accepts:

    - ``preds`` (:class:`~torch.Tensor`): Labels of shape ``(N, ...)`` or scores of shape ``(N, C, ...)``.
    - ``target`` (:class:`~torch.Tensor`): Integer labels of shape ``(N, ...)``.

    Returns a scalar accuracy over all non-ignored elements, or zero if none remain.

    Args:
        num_classes: Number of ordered classes, numbered from zero.
        k: Maximum absolute class distance, from zero to ``num_classes - 1``.
        ignore_index: Target value excluded from both counts.
        validate_args: Whether to validate inputs.
        kwargs: Additional keyword arguments passed to :class:`~torchmetrics.Metric`.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.classification import MulticlassAccuracyWithinK
        >>> metric = MulticlassAccuracyWithinK(num_classes=5, k=1)
        >>> metric(tensor([0, 2, 4, 1]), tensor([0, 3, 1, 1]))
        tensor(0.7500)

    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False
    correct: Tensor
    total: Tensor

    def __init__(
        self,
        num_classes: int,
        k: int = 1,
        ignore_index: Optional[int] = None,
        validate_args: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if validate_args:
            _accuracy_within_k_validate(num_classes, k, ignore_index)
        self.num_classes = num_classes
        self.k = k
        self.ignore_index = ignore_index
        self.validate_args = validate_args
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate correct and total counts."""
        correct, total = _accuracy_within_k_update(
            preds, target, self.num_classes, self.k, self.ignore_index, self.validate_args
        )
        self.correct += correct
        self.total += total

    def compute(self) -> Tensor:
        """Return the fraction within the requested distance."""
        return _safe_divide(self.correct, self.total)
