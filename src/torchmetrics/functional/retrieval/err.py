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

import torch
from torch import Tensor

from torchmetrics.utilities.checks import _check_retrieval_functional_inputs


def retrieval_expected_reciprocal_rank(
    preds: Tensor,
    target: Tensor,
    top_k: Optional[int] = None,
    max_grade: Optional[int] = None,
) -> Tensor:
    """Compute Expected Reciprocal Rank (ERR) for information retrieval.

    Implements the cascade-model metric introduced by Chapelle et al. (CIKM 2009):
    ``ERR@k = sum_{r=1}^k (1 / r) * R_r * prod_{i=1}^{r-1} (1 - R_i)``,
    where ``R_r = (2^{g_r} - 1) / 2^{g_max}`` is the probability that a user is satisfied by a document with
    relevance grade ``g_r``.

    ``preds`` and ``target`` should be of the same shape and live on the same device.
    ``target`` must be ``bool`` or non-negative ``integers`` and ``preds`` must be ``float``,
    otherwise an error is raised.

    Args:
        preds: estimated probabilities or scores of each document to be relevant.
        target: ground truth non-negative relevance grade for each document.
        top_k: consider only the top k elements (default: ``None``, which considers them all).
        max_grade: maximum possible relevance grade ``g_max``. Required for non-boolean ``target`` tensors;
            for ``torch.bool`` targets, defaults to ``1`` when ``None``.

    Return:
        A single-value tensor with the ERR of the predictions ``preds`` w.r.t. the labels ``target``.

    Raises:
        ValueError:
            If ``top_k`` parameter is not ``None`` or an integer larger than 0.
        ValueError:
            If ``max_grade`` is ``None`` for a non-boolean ``target``, is not an integer larger than 0,
            or is smaller than ``target.max()``.
        ValueError:
            If ``target`` contains negative values.

    Example:
        >>> from torchmetrics.functional.retrieval import retrieval_expected_reciprocal_rank
        >>> preds = torch.tensor([0.1, 0.2, 0.3, 4.0, 70.0])
        >>> target = torch.tensor([3, 0, 0, 1, 2])
        >>> retrieval_expected_reciprocal_rank(preds, target, max_grade=3)
        tensor(0.5098)

    """
    is_bool_target = target.dtype == torch.bool

    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0):
        raise ValueError("`top_k` has to be a positive integer or None")

    if max_grade is not None and (not isinstance(max_grade, int) or isinstance(max_grade, bool) or max_grade <= 0):
        raise ValueError("`max_grade` has to be a positive integer or None")

    if max_grade is None:
        if not is_bool_target:
            raise ValueError("`max_grade` must be provided for non-boolean `target` tensors.")
        effective_max_grade = 1
    else:
        effective_max_grade = max_grade

    preds, target = _check_retrieval_functional_inputs(preds, target, allow_non_binary_target=True)

    if target.numel() == 0:
        return torch.tensor(0.0, device=preds.device, dtype=torch.promote_types(preds.dtype, torch.float32))

    if target.min() < 0:
        raise ValueError("`target` must contain only non-negative relevance grades")

    target_max = target.max().item()
    if effective_max_grade < target_max:
        raise ValueError(f"`max_grade` ({effective_max_grade}) must be >= max value in `target` ({target_max})")

    k = preds.shape[-1] if top_k is None else min(top_k, preds.shape[-1])
    ranking = preds.argsort(descending=True, stable=True)[:k]
    ranked_target = target[ranking]

    compute_dtype = torch.promote_types(preds.dtype, torch.float32)
    grades = ranked_target.to(dtype=compute_dtype)
    max_grade_t = torch.tensor(effective_max_grade, device=preds.device, dtype=compute_dtype)

    # (2^g - 1) / 2^g_max = 2^(g - g_max) - 2^(-g_max), avoiding overflow for large grades.
    rel_prob = torch.exp2(grades - max_grade_t) - torch.exp2(-max_grade_t)
    not_satisfied = 1.0 - rel_prob

    if k > 1:
        ones = torch.ones(1, device=preds.device, dtype=compute_dtype)
        p_reach = torch.cat([ones, torch.cumprod(not_satisfied[:-1], dim=0)])
    else:
        p_reach = torch.ones(1, device=preds.device, dtype=compute_dtype)

    ranks = torch.arange(1, k + 1, device=preds.device, dtype=compute_dtype)
    return (p_reach * rel_prob / ranks).sum()
