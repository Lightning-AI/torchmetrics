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

import numpy as np
import pytest
import torch
from torch import Tensor

from torchmetrics.functional.retrieval.ndcg import retrieval_normalized_dcg, retrieval_signed_normalized_dcg
from torchmetrics.retrieval.ndcg import RetrievalSignedNormalizedDCG
from torchmetrics.utilities.imports import _MATPLOTLIB_AVAILABLE
from unittests._helpers import seed_all

seed_all(42)


def _signed_ndcg_reference(target: np.ndarray, preds: np.ndarray, top_k: Optional[int] = None, gamma: float = 1.0):
    """Reference implementation of signed nDCG, computed directly from the definition in issue #3684.

    Gains are ``1`` for positive targets and ``-gamma`` for negative targets, discounted by ``1 / log2(rank + 1)``
    and normalized by the ideal discounted gain of the positives only. Tied predictions are averaged, mirroring
    ``retrieval_normalized_dcg``. Queries without positives score ``0.0``.

    """
    assert target.shape == preds.shape
    assert len(target.shape) == 1  # works only with single dimension inputs

    target = target.astype(np.float64)
    preds = preds.astype(np.float64)
    top_k = target.shape[0] if top_k is None else top_k

    gains = np.where(target == 1, 1.0, np.where(target == -1, -gamma, 0.0))
    discounts = 1.0 / np.log2(np.arange(target.shape[0]) + 2.0)

    # tie-averaged discounted cumulative gain
    order = np.argsort(-preds, kind="stable")
    sorted_preds, sorted_gains = preds[order], gains[order]
    dcg, idx = 0.0, 0
    while idx < target.shape[0]:
        end = idx
        while end + 1 < target.shape[0] and sorted_preds[end + 1] == sorted_preds[idx]:
            end += 1
        dcg += sorted_gains[idx : end + 1].mean() * discounts[idx : min(end + 1, top_k)].sum()
        idx = end + 1

    num_positives = int((target == 1).sum())
    if num_positives == 0:
        return np.array(0.0)
    ideal = discounts[: min(num_positives, top_k)].sum()
    return np.array(dcg / ideal)


def _signed_ndcg_reference_grouped(
    indexes: np.ndarray, preds: np.ndarray, target: np.ndarray, top_k: Optional[int] = None, gamma: float = 1.0
):
    """Apply the reference implementation per query and average, mirroring the class metric with default args."""
    scores = []
    for idx in np.unique(indexes):
        mask = indexes == idx
        if (target[mask] > 0).sum() == 0:
            scores.append(0.0)  # default `empty_target_action="neg"`
        else:
            scores.append(float(_signed_ndcg_reference(target[mask], preds[mask], top_k=top_k, gamma=gamma)))
    return np.array(np.mean(scores))


@pytest.mark.parametrize("top_k", [None, 1, 3, 5, 10])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_signed_ndcg_functional_random(top_k: Optional[int], gamma: float):
    """Test functional implementation against the reference on random signed targets."""
    for _ in range(10):
        preds = torch.rand(16)
        target = torch.randint(low=-1, high=2, size=(16,))
        expected = _signed_ndcg_reference(target.numpy(), preds.numpy(), top_k=top_k, gamma=gamma)
        result = retrieval_signed_normalized_dcg(preds, target, top_k=top_k, gamma=gamma)
        assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


@pytest.mark.parametrize("top_k", [None, 1, 3, 5, 10])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_signed_ndcg_class_random(top_k: Optional[int], gamma: float):
    """Test class implementation against the grouped reference on random signed targets."""
    for _ in range(10):
        indexes = torch.cat([torch.full((8,), i) for i in range(4)])
        preds = torch.rand(32)
        target = torch.randint(low=-1, high=2, size=(32,))
        expected = _signed_ndcg_reference_grouped(
            indexes.numpy(), preds.numpy(), target.numpy(), top_k=top_k, gamma=gamma
        )
        metric = RetrievalSignedNormalizedDCG(top_k=top_k, gamma=gamma)
        result = metric(preds, target, indexes=indexes)
        assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


def test_signed_ndcg_functional_with_ties():
    """Test that tied predictions are averaged, as in `retrieval_normalized_dcg`."""
    preds = torch.tensor([0.5, 0.5, 0.5, 0.1, 0.1])
    target = torch.tensor([1, -1, 0, 1, -1])
    for gamma in [0.0, 1.0, 2.0]:
        expected = _signed_ndcg_reference(target.numpy(), preds.numpy(), gamma=gamma)
        result = retrieval_signed_normalized_dcg(preds, target, gamma=gamma)
        assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


def test_signed_ndcg_perfect_and_reversed_ranking():
    """Test the extreme cases: a perfect ranking scores 1 at `top_k` covering only positives, negatives first < 0."""
    target = torch.tensor([1, 1, 0, -1, -1])
    preds = torch.tensor([0.9, 0.8, 0.5, 0.2, 0.1])
    # at top_k=2 only the two positives are considered, so the perfect ranking reaches the ideal score
    assert torch.allclose(retrieval_signed_normalized_dcg(preds, target, top_k=2), torch.tensor(1.0), atol=1e-6)
    # over the full list the negatives still subtract discounted gain, as specified in issue #3684
    expected = _signed_ndcg_reference(target.numpy(), preds.numpy())
    result = retrieval_signed_normalized_dcg(preds, target)
    assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)

    reversed_preds = torch.tensor([0.1, 0.2, 0.5, 0.8, 0.9])
    result = retrieval_signed_normalized_dcg(reversed_preds, target)
    expected = _signed_ndcg_reference(target.numpy(), reversed_preds.numpy())
    assert result < 0
    assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


def test_signed_ndcg_gamma_zero_reduces_to_ndcg():
    """Test that `gamma=0` reduces to the standard nDCG computed on the positives."""
    preds = torch.tensor([0.1, 0.4, 0.3, 0.9, 0.2, 0.7])
    target = torch.tensor([1, -1, 0, 1, -1, 1])
    for top_k in [None, 2, 4]:
        signed = retrieval_signed_normalized_dcg(preds, target, top_k=top_k, gamma=0.0)
        standard = retrieval_normalized_dcg(preds, (target == 1).long(), top_k=top_k)
        assert torch.allclose(signed, standard, atol=1e-6)


def test_signed_ndcg_no_positives_functional():
    """Test that the functional metric returns 0 for a query without positives."""
    preds = torch.tensor([0.9, 0.8, 0.1])
    target = torch.tensor([-1, 0, -1])
    assert retrieval_signed_normalized_dcg(preds, target) == 0.0


def test_signed_ndcg_query_with_balanced_targets_is_not_empty():
    """Test that a query with one positive and one negative (targets sum to zero) is not treated as empty."""
    indexes = torch.tensor([0, 0])
    preds = torch.tensor([0.9, 0.1])
    target = torch.tensor([1, -1])
    # with `empty_target_action="error"` this must not raise; the negative at rank 2 subtracts 1 / log2(3)
    metric = RetrievalSignedNormalizedDCG(empty_target_action="error")
    expected = _signed_ndcg_reference(target.numpy(), preds.numpy())
    result = metric(preds, target, indexes=indexes)
    assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


@pytest.mark.parametrize(
    ("empty_target_action", "expected"),
    [("neg", torch.tensor(0.0)), ("pos", torch.tensor(1.0)), ("skip", torch.tensor(0.0))],
)
def test_signed_ndcg_empty_target_action(empty_target_action: str, expected: Tensor):
    """Test the behaviour for queries without positives for each `empty_target_action`."""
    indexes = torch.tensor([0, 0, 1, 1])
    preds = torch.tensor([0.9, 0.1, 0.8, 0.2])
    target = torch.tensor([-1, 0, 1, 0])  # query 0 has no positives, query 1 scores 1.0
    metric = RetrievalSignedNormalizedDCG(empty_target_action=empty_target_action)
    result = metric(preds, target, indexes=indexes)
    if empty_target_action == "skip":
        assert torch.allclose(result, torch.tensor(1.0), atol=1e-6)
    else:
        assert torch.allclose(result, (expected + 1.0) / 2, atol=1e-6)


def test_signed_ndcg_empty_target_action_error():
    """Test that `empty_target_action="error"` raises for a query without positives."""
    indexes = torch.tensor([0, 0])
    preds = torch.tensor([0.9, 0.1])
    target = torch.tensor([-1, 0])
    metric = RetrievalSignedNormalizedDCG(empty_target_action="error")
    with pytest.raises(ValueError, match="no positive target"):
        metric(preds, target, indexes=indexes)


def test_signed_ndcg_class_update_and_forward_match():
    """Test that accumulating with `update` gives the same result as a single `forward` call."""
    indexes = torch.tensor([0, 0, 0, 1, 1, 1])
    preds = torch.tensor([0.2, 0.3, 0.5, 0.1, 0.3, 0.5])
    target = torch.tensor([1, 0, -1, 0, 1, -1])

    metric = RetrievalSignedNormalizedDCG()
    forward_result = metric(preds, target, indexes=indexes)

    metric = RetrievalSignedNormalizedDCG()
    metric.update(preds[:3], target[:3], indexes=indexes[:3])
    metric.update(preds[3:], target[3:], indexes=indexes[3:])
    assert torch.allclose(forward_result, metric.compute(), atol=1e-6)


def test_signed_ndcg_invalid_gamma():
    """Test that a negative or non-numeric `gamma` raises an error."""
    preds = torch.tensor([0.9, 0.1])
    target = torch.tensor([1, -1])
    with pytest.raises(ValueError, match="`gamma` has to be a non-negative number"):
        retrieval_signed_normalized_dcg(preds, target, gamma=-0.5)
    with pytest.raises(ValueError, match="`gamma` has to be a non-negative number"):
        RetrievalSignedNormalizedDCG(gamma=-1.0)


def test_signed_ndcg_invalid_top_k():
    """Test that an invalid `top_k` raises an error."""
    preds = torch.tensor([0.9, 0.1])
    target = torch.tensor([1, -1])
    with pytest.raises(ValueError, match="`top_k` has to be a positive integer or None"):
        retrieval_signed_normalized_dcg(preds, target, top_k=0)
    with pytest.raises(ValueError, match="`top_k` has to be a positive integer or None"):
        RetrievalSignedNormalizedDCG(top_k=0)


@pytest.mark.parametrize(
    "target",
    [
        torch.tensor([2, 0, -1]),  # integer value above the allowed set
        torch.tensor([1, 0, -2]),  # integer value below the allowed set
        torch.tensor([0.5, 1.0, -1.0]),  # floating point value outside the allowed set
        torch.tensor([1.0, 0.0, -1.0]),  # floating point dtype, even though the values are in the set
    ],
)
def test_signed_ndcg_invalid_target_functional(target: Tensor):
    """Test that the functional metric rejects float targets and values outside ``{-1, 0, 1}``."""
    preds = torch.tensor([0.9, 0.5, 0.1])
    with pytest.raises(ValueError, match="booleans or integers"):
        retrieval_signed_normalized_dcg(preds, target)


@pytest.mark.parametrize(
    "target",
    [
        torch.tensor([2, 0, -1]),
        torch.tensor([1, 0, -2]),
        torch.tensor([0.5, 1.0, -1.0]),
        torch.tensor([1.0, 0.0, -1.0]),
    ],
)
def test_signed_ndcg_invalid_target_class(target: Tensor):
    """Test that the class metric rejects float targets and values outside ``{-1, 0, 1}`` in `update` and `forward`."""
    preds = torch.tensor([0.9, 0.5, 0.1])
    indexes = torch.tensor([0, 0, 0])
    metric = RetrievalSignedNormalizedDCG()
    with pytest.raises(ValueError, match="booleans or integers"):
        metric.update(preds, target, indexes=indexes)
    metric = RetrievalSignedNormalizedDCG()
    with pytest.raises(ValueError, match="booleans or integers"):
        metric(preds, target, indexes=indexes)


def test_signed_ndcg_invalid_target_not_masked_by_empty_target_action():
    """Test that an out-of-set target raises instead of silently bypassing `empty_target_action`.

    A query with target ``[2, 0]`` contains no positive target, so before validation was added the class treated
    the ``2`` as a positive in `compute` and returned ``0.0`` even with ``empty_target_action="error"``.

    """
    preds = torch.tensor([0.9, 0.1])
    indexes = torch.tensor([0, 0])
    metric = RetrievalSignedNormalizedDCG(empty_target_action="error")
    with pytest.raises(ValueError, match="booleans or integers"):
        metric(preds, torch.tensor([2, 0]), indexes=indexes)


def test_signed_ndcg_ignore_index_positions_are_not_validated():
    """Test that positions removed by `ignore_index` are excluded before the target validation runs."""
    preds = torch.tensor([0.9, 0.5, 0.1])
    indexes = torch.tensor([0, 0, 0])
    target = torch.tensor([1, 5, -1])  # the out-of-set value 5 sits at an ignored position
    metric = RetrievalSignedNormalizedDCG(ignore_index=5)
    result = metric(preds, target, indexes=indexes)
    expected = _signed_ndcg_reference(np.array([1, -1]), np.array([0.9, 0.1]))
    assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)


def test_signed_ndcg_bool_target_accepted():
    """Test that boolean targets keep working, counting `True` as a positive."""
    preds = torch.tensor([0.9, 0.5, 0.1])
    bool_result = retrieval_signed_normalized_dcg(preds, torch.tensor([True, False, True]))
    long_result = retrieval_signed_normalized_dcg(preds, torch.tensor([1, 0, 1]))
    assert torch.allclose(bool_result, long_result, atol=1e-6)


def test_signed_ndcg_unbounded_below():
    """Test that signed nDCG has no lower bound: negatives ranked ahead of a single positive score below -1."""
    preds = torch.tensor([0.1, 0.9, 0.8, 0.7])
    target = torch.tensor([1, -1, -1, -1])
    result = retrieval_signed_normalized_dcg(preds, target, gamma=1.0)
    expected = _signed_ndcg_reference(target.numpy(), preds.numpy(), gamma=1.0)
    assert torch.allclose(result, torch.tensor(expected, dtype=result.dtype), atol=1e-6)
    assert result < -1.0
    # and it keeps decreasing as `gamma` grows, so no finite lower bound exists
    assert retrieval_signed_normalized_dcg(preds, target, gamma=2.0) < result


def test_signed_ndcg_plot_bounds():
    """Test that the plot lower bound is unset (the metric is unbounded below) while the upper bound stays 1."""
    assert RetrievalSignedNormalizedDCG.plot_lower_bound is None
    assert RetrievalSignedNormalizedDCG.plot_upper_bound == 1.0


@pytest.mark.skipif(not _MATPLOTLIB_AVAILABLE, reason="matplotlib is required for plotting")
def test_signed_ndcg_plot_does_not_clip_scores_below_minus_one():
    """Test that `plot` auto-scales its lower limit so valid scores below -1 are not clipped."""
    import matplotlib.pyplot as plt

    preds = torch.tensor([0.1, 0.9, 0.8, 0.7])
    target = torch.tensor([1, -1, -1, -1])
    metric = RetrievalSignedNormalizedDCG()
    value = metric(preds, target, indexes=torch.tensor([0, 0, 0, 0]))
    assert value < -1.0
    fig, ax = metric.plot([value])
    assert ax.get_ylim()[0] < value.item()
    plt.close(fig)
