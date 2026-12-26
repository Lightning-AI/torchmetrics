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
import math
from functools import partial
from typing import Callable, Optional, Union

import numpy as np
import pytest
import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.retrieval.err import retrieval_expected_reciprocal_rank
from torchmetrics.retrieval.err import RetrievalExpectedReciprocalRank
from unittests._helpers import seed_all
from unittests.retrieval.helpers import (
    RetrievalMetricTester,
    _custom_aggregate_fn,
    _default_metric_class_input_arguments_ignore_index,
    _default_metric_class_input_arguments_with_non_binary_target,
    _default_metric_functional_input_arguments_with_non_binary_target,
)

seed_all(42)


def _infer_test_max_grade(target: Tensor, ignore_index: Optional[int] = None) -> int:
    """Compute a fixed test scale ``max_grade`` for non-boolean fixture tensors."""
    valid = target[target != ignore_index] if ignore_index is not None else target
    if valid.numel() == 0:
        return 1
    return max(math.ceil(float(valid.max().item())), 1)


def _err_at_k(target: np.ndarray, preds: np.ndarray, top_k: Optional[int] = None, max_grade: Optional[int] = None):
    """Reference NumPy implementation of Expected Reciprocal Rank (Chapelle et al., CIKM 2009)."""
    assert target.shape == preds.shape
    assert len(target.shape) == 1

    if target.size == 0:
        return np.array(0.0)

    g_max = 1 if max_grade is None else max_grade
    order = np.argsort(-preds, kind="stable")
    if top_k is not None:
        order = order[:top_k]

    p_reach = 1.0
    err = 0.0
    for rank, idx in enumerate(order, start=1):
        g = float(target[idx])
        r = (2.0**g - 1.0) / (2.0**g_max)
        err += p_reach * r / rank
        p_reach *= 1.0 - r
    return np.array(err)


class TestERR(RetrievalMetricTester):
    """Test class for `RetrievalExpectedReciprocalRank` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    @pytest.mark.parametrize("empty_target_action", ["skip", "neg", "pos"])
    @pytest.mark.parametrize("ignore_index", [None, 3])
    @pytest.mark.parametrize("k", [None, 1, 4, 10])
    @pytest.mark.parametrize("aggregation", ["mean", "median", "max", "min", _custom_aggregate_fn])
    @pytest.mark.parametrize(**_default_metric_class_input_arguments_with_non_binary_target)
    def test_class_metric(
        self,
        ddp: bool,
        indexes: Tensor,
        preds: Tensor,
        target: Tensor,
        empty_target_action: str,
        ignore_index: int,
        k: int,
        aggregation: Union[Literal["mean", "median", "min", "max"], Callable],
    ):
        """Test class implementation of metric."""
        target = target if target.min() >= 0 else target - target.min()
        max_grade = None if target.dtype == torch.bool else _infer_test_max_grade(target, ignore_index)
        metric_args = {
            "empty_target_action": empty_target_action,
            "top_k": k,
            "max_grade": max_grade,
            "ignore_index": ignore_index,
            "aggregation": aggregation,
        }

        self.run_class_metric_test(
            ddp=ddp,
            indexes=indexes,
            preds=preds,
            target=target,
            metric_class=RetrievalExpectedReciprocalRank,
            reference_metric=_err_at_k,
            metric_args=metric_args,
        )

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    @pytest.mark.parametrize("empty_target_action", ["skip", "neg", "pos"])
    @pytest.mark.parametrize("k", [None, 1, 4, 10])
    @pytest.mark.parametrize(**_default_metric_class_input_arguments_ignore_index)
    def test_class_metric_ignore_index(
        self,
        ddp: bool,
        indexes: Tensor,
        preds: Tensor,
        target: Tensor,
        empty_target_action: str,
        k: int,
    ):
        """Test class implementation of metric with ignore_index argument."""
        valid_mask = target != -100
        if valid_mask.any() and target[valid_mask].min() < 0:
            target = target.clone()
            target[valid_mask] = target[valid_mask] - target[valid_mask].min()
        max_grade = None if target.dtype == torch.bool else _infer_test_max_grade(target, ignore_index=-100)
        metric_args = {
            "empty_target_action": empty_target_action,
            "top_k": k,
            "max_grade": max_grade,
            "ignore_index": -100,
        }

        self.run_class_metric_test(
            ddp=ddp,
            indexes=indexes,
            preds=preds,
            target=target,
            metric_class=RetrievalExpectedReciprocalRank,
            reference_metric=_err_at_k,
            metric_args=metric_args,
        )

    @pytest.mark.parametrize(**_default_metric_functional_input_arguments_with_non_binary_target)
    @pytest.mark.parametrize("k", [None, 1, 4, 10])
    def test_functional_metric(self, preds: Tensor, target: Tensor, k: int):
        """Test functional implementation of metric."""
        target = target if target.min() >= 0 else target - target.min()
        max_grade = None if target.dtype == torch.bool else _infer_test_max_grade(target)
        self.run_functional_metric_test(
            preds=preds,
            target=target,
            metric_functional=retrieval_expected_reciprocal_rank,
            reference_metric=_err_at_k,
            metric_args={"max_grade": max_grade},
            top_k=k,
        )

    @pytest.mark.parametrize(**_default_metric_class_input_arguments_with_non_binary_target)
    def test_precision_cpu(self, indexes: Tensor, preds: Tensor, target: Tensor):
        """Test dtype support of the metric on CPU."""
        target = target if target.min() >= 0 else target - target.min()
        if target.dtype == torch.bool:
            metric_module = RetrievalExpectedReciprocalRank
            metric_functional = retrieval_expected_reciprocal_rank
        else:
            max_grade = _infer_test_max_grade(target)
            metric_module = partial(RetrievalExpectedReciprocalRank, max_grade=max_grade)
            metric_functional = partial(retrieval_expected_reciprocal_rank, max_grade=max_grade)
        self.run_precision_test_cpu(
            indexes=indexes,
            preds=preds,
            target=target,
            metric_module=metric_module,
            metric_functional=metric_functional,
        )


def test_err_known_values_and_max_grade():
    """Verify exact closed-form ERR values with explicit max_grade and bool default."""
    preds = torch.tensor([0.1, 0.2, 0.3, 4.0, 70.0])
    target = torch.tensor([3, 0, 0, 1, 2])
    # Ranked grades: [2, 1, 0, 0, 3], with max_grade=3:
    # R = [3/8, 1/8, 0, 0, 7/8]
    # ERR = 3/8 + (5/8)*(1/8)/2 + (5/8)*(7/8)*(7/8)/5 = 0.375 + 0.0390625 + 0.095703125 = 0.509765625
    expected = 3 / 8 + (5 / 8) * (1 / 8) / 2 + (5 / 8) * (7 / 8) * (7 / 8) / 5
    res = retrieval_expected_reciprocal_rank(preds, target, max_grade=3)
    assert torch.allclose(res, torch.tensor(expected))

    # Explicit larger max_grade lowers satisfaction probabilities
    res_g4 = retrieval_expected_reciprocal_rank(preds, target, max_grade=4)
    assert res_g4 < res

    # Boolean targets default to max_grade=1 when max_grade is omitted
    bool_target = torch.tensor([True, False, False, False, True])
    res_bool = retrieval_expected_reciprocal_rank(preds, bool_target)
    res_bool_explicit = retrieval_expected_reciprocal_rank(preds, bool_target, max_grade=1)
    assert torch.allclose(res_bool, res_bool_explicit)


def test_err_fixed_scale_invariance_and_consistency():
    """Verify fixed max_grade preserves cutoff invariance, monotonicity, ranker order, and query consistency."""
    preds = torch.tensor([0.9, 0.1])
    err1_a = retrieval_expected_reciprocal_rank(preds, torch.tensor([2, 0]), top_k=1, max_grade=3)
    err1_b = retrieval_expected_reciprocal_rank(preds, torch.tensor([2, 3]), top_k=1, max_grade=3)
    err2_b = retrieval_expected_reciprocal_rank(preds, torch.tensor([2, 3]), top_k=2, max_grade=3)
    assert torch.allclose(err1_a, torch.tensor(0.375))
    assert torch.allclose(err1_a, err1_b)
    assert err2_b >= err1_b
    assert torch.allclose(err2_b, torch.tensor(0.6484375))

    # Changing rank-5 grade does not flip ERR@3 winner between rankers A and B under fixed max_grade=4
    rank_preds = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    for tail_grade in (0, 4):
        err_a = retrieval_expected_reciprocal_rank(
            rank_preds, torch.tensor([1, 3, 0, 3, tail_grade]), top_k=3, max_grade=4
        )
        err_b = retrieval_expected_reciprocal_rank(
            rank_preds, torch.tensor([0, 3, 3, 1, tail_grade]), top_k=3, max_grade=4
        )
        assert err_b > err_a

    # Class API: bool default works across queries, and explicit max_grade keeps grades consistent across queries
    bool_metric = RetrievalExpectedReciprocalRank()
    bool_res = bool_metric(
        torch.tensor([0.2, 0.3, 0.5, 0.1, 0.3, 0.5, 0.2]),
        torch.tensor([False, False, True, False, True, False, True]),
        indexes=torch.tensor([0, 0, 0, 1, 1, 1, 1]),
    )
    assert torch.allclose(bool_res, torch.tensor(5.0 / 12.0))

    graded_metric = RetrievalExpectedReciprocalRank(top_k=1, max_grade=3)
    graded_res = graded_metric(
        torch.tensor([0.9, 0.1, 0.9, 0.1]),
        torch.tensor([2, 0, 2, 3]),
        indexes=torch.tensor([0, 0, 1, 1]),
    )
    assert torch.allclose(graded_res, torch.tensor(0.375))


def test_err_validation_errors():
    """Verify invalid arguments and negative or non-bool omitted-max-grade targets raise ValueError."""
    preds = torch.tensor([0.5, 0.2, 0.1])
    target = torch.tensor([2, 1, 0])

    with pytest.raises(ValueError, match="`max_grade` must be provided for non-boolean `target` tensors"):
        retrieval_expected_reciprocal_rank(preds, target)

    with pytest.raises(ValueError, match="`max_grade` must be provided for non-boolean `target` tensors"):
        RetrievalExpectedReciprocalRank()(preds, target, indexes=torch.zeros(3, dtype=torch.long))

    with pytest.raises(ValueError, match="`top_k` has to be a positive integer or None"):
        retrieval_expected_reciprocal_rank(preds, target, top_k=0, max_grade=2)

    with pytest.raises(ValueError, match="`max_grade` has to be a positive integer or None"):
        retrieval_expected_reciprocal_rank(preds, target, max_grade=0)

    with pytest.raises(ValueError, match=r"`max_grade` .* must be >= max value in `target`"):
        retrieval_expected_reciprocal_rank(preds, target, max_grade=1)

    with pytest.raises(ValueError, match="`target` must contain only non-negative relevance grades"):
        retrieval_expected_reciprocal_rank(preds, torch.tensor([1, -1, 0]), max_grade=1)

    with pytest.raises(ValueError, match="`max_grade` has to be a positive integer or None"):
        RetrievalExpectedReciprocalRank(max_grade=-1)


def test_err_class_update_validates_target_range():
    """Verify class update validates filtered target bounds before appending state."""
    preds = torch.tensor([0.9, 0.1])
    indexes = torch.tensor([0, 0])

    # Targets summing to zero must still be rejected instead of hitting the empty-target branch in compute().
    metric_neg = RetrievalExpectedReciprocalRank(max_grade=1)
    with pytest.raises(ValueError, match="`target` must contain only non-negative relevance grades"):
        metric_neg(preds, torch.tensor([1, -1]), indexes=indexes)
    assert metric_neg.indexes == []
    assert metric_neg.preds == []
    assert metric_neg.target == []

    metric_pos_action = RetrievalExpectedReciprocalRank(max_grade=1, empty_target_action="pos")
    with pytest.raises(ValueError, match="`target` must contain only non-negative relevance grades"):
        metric_pos_action(preds, torch.tensor([2, -2]), indexes=indexes)
    assert metric_pos_action.indexes == []
    assert metric_pos_action.preds == []
    assert metric_pos_action.target == []

    metric_oob = RetrievalExpectedReciprocalRank(max_grade=1)
    with pytest.raises(ValueError, match=r"`max_grade` .* must be >= max value in `target`"):
        metric_oob(preds, torch.tensor([2, 0]), indexes=indexes)
    assert metric_oob.indexes == []
    assert metric_oob.preds == []
    assert metric_oob.target == []

    # Ignored sentinel values must be filtered out before range validation.
    metric_ignored = RetrievalExpectedReciprocalRank(max_grade=2, ignore_index=-100)
    res = metric_ignored(
        torch.tensor([0.8, 0.5, 0.2]),
        torch.tensor([-100, 2, 0]),
        indexes=torch.tensor([0, 0, 0]),
    )
    assert torch.allclose(res, torch.tensor(0.75))
