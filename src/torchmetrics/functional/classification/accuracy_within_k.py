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
from typing import Optional

from torch import Tensor

from torchmetrics.functional.classification.stat_scores import _multiclass_stat_scores_tensor_validation
from torchmetrics.utilities.compute import _safe_divide


def _accuracy_within_k_validate(num_classes: int, k: int, ignore_index: Optional[int]) -> None:
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("Expected `num_classes` to be an integer greater than 1.")
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < num_classes:
        raise ValueError("Expected `k` to be an integer in [0, num_classes).")
    if ignore_index is not None and not isinstance(ignore_index, int):
        raise ValueError("Expected `ignore_index` to be an integer or None.")


def _accuracy_within_k_update(
    preds: Tensor, target: Tensor, num_classes: int, k: int, ignore_index: Optional[int], validate_args: bool
) -> tuple[Tensor, Tensor]:
    if validate_args:
        _multiclass_stat_scores_tensor_validation(preds, target, num_classes, "global", ignore_index)
        if target.is_floating_point() or (preds.ndim == target.ndim and preds.is_floating_point()):
            raise ValueError("Expected integer class labels or a separate floating-point class dimension.")
    if preds.ndim == target.ndim + 1:
        preds = preds.argmax(dim=1)
    if validate_args and preds.shape != target.shape:
        raise ValueError("Expected matching batch sizes.")
    # Avoid unsigned wraparound in comparisons and subtraction.
    preds, target = preds.long(), target.long()
    if ignore_index is not None:
        keep = target != ignore_index
        preds, target = preds[keep], target[keep]
    if validate_args and ((preds < 0) | (preds >= num_classes) | (target < 0) | (target >= num_classes)).any():
        raise ValueError("Expected class labels in [0, num_classes).")
    correct = ((preds - target).abs() <= k).sum()
    return correct, correct.new_tensor(target.numel())


def multiclass_accuracy_within_k(
    preds: Tensor,
    target: Tensor,
    num_classes: int,
    k: int = 1,
    ignore_index: Optional[int] = None,
    validate_args: bool = True,
) -> Tensor:
    """Compute the fraction of predictions within ``k`` ordered classes of the target.

    Args:
        preds: Integer labels of shape ``(N, ...)`` or floating scores of shape ``(N, C, ...)``.
            For scores, the class with the highest score is used.
        target: Integer labels of shape ``(N, ...)``.
        num_classes: Number of ordered classes, numbered from zero.
        k: Maximum absolute class distance, from zero to ``num_classes - 1``.
        ignore_index: Target value excluded from both counts.
        validate_args: Whether to validate inputs.

    Returns:
        Scalar accuracy over all non-ignored elements, or zero if none remain.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.functional.classification import multiclass_accuracy_within_k
        >>> multiclass_accuracy_within_k(tensor([0, 2, 4, 1]), tensor([0, 3, 1, 1]), num_classes=5)
        tensor(0.7500)

    """
    if validate_args:
        _accuracy_within_k_validate(num_classes, k, ignore_index)
    correct, total = _accuracy_within_k_update(preds, target, num_classes, k, ignore_index, validate_args)
    return _safe_divide(correct, total)
