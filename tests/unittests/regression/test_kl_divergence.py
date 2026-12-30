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
from functools import partial
from typing import NamedTuple, Optional

import numpy as np
import pytest
import torch
from scipy.stats import entropy
from torch import Tensor

from torchmetrics.functional.regression.kl_divergence import kl_divergence
from torchmetrics.regression.kl_divergence import KLDivergence
from unittests import BATCH_SIZE, EXTRA_DIM, NUM_BATCHES
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)


class _Input(NamedTuple):
    p: Tensor
    q: Tensor


_probs_inputs = _Input(
    p=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
    q=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
)

_log_probs_inputs = _Input(
    p=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM).softmax(dim=-1).log(),
    q=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM).softmax(dim=-1).log(),
)


def _wrap_reduction(p: Tensor, q: Tensor, log_prob: bool, reduction: Optional[str] = "mean"):
    if log_prob:
        p = p.softmax(dim=-1)
        q = q.softmax(dim=-1)
    res = entropy(p, q, axis=1)
    if reduction == "mean":
        return np.mean(res)
    if reduction == "sum":
        return np.sum(res)
    return res


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize(
    ("p", "q", "log_prob"),
    [(_probs_inputs.p, _probs_inputs.q, False), (_log_probs_inputs.p, _log_probs_inputs.q, True)],
)
class TestKLDivergence(MetricTester):
    """Test class for `KLDivergence` metric."""

    atol = 1e-6

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_kldivergence(self, reduction, p, q, log_prob, ddp):
        """Test class implementation of metric."""
        self.run_class_metric_test(
            ddp,
            p,
            q,
            KLDivergence,
            partial(_wrap_reduction, log_prob=log_prob, reduction=reduction),
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_kldivergence_functional(self, reduction, p, q, log_prob):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            p,
            q,
            kl_divergence,
            partial(_wrap_reduction, log_prob=log_prob, reduction=reduction),
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_kldivergence_differentiability(self, reduction, p, q, log_prob):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        self.run_differentiability_test(
            p,
            q,
            metric_module=KLDivergence,
            metric_functional=kl_divergence,
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_kldivergence_half_cpu(self, reduction, p, q, log_prob):
        """Test dtype support of the metric on CPU."""
        self.run_precision_test_cpu(p, q, KLDivergence, kl_divergence, {"log_prob": log_prob, "reduction": reduction})

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="test requires cuda")
    def test_kldivergence_half_gpu(self, reduction, p, q, log_prob):
        """Test dtype support of the metric on GPU."""
        self.run_precision_test_gpu(p, q, KLDivergence, kl_divergence, {"log_prob": log_prob, "reduction": reduction})


def test_error_on_different_shape():
    """Test that error is raised on different shapes of input."""
    metric = KLDivergence()
    with pytest.raises(RuntimeError, match="Predictions and targets are expected to have the same shape"):
        metric(torch.randn(100), torch.randn(50))


def test_error_on_multidim_tensors():
    """Test that error is raised if a larger than 2D tensor is given as input."""
    metric = KLDivergence()
    with pytest.raises(ValueError, match="Expected both p and q distribution to be 2D but got 3 and 3 respectively"):
        metric(torch.randn(10, 20, 5), torch.randn(10, 20, 5))


def test_zero_probability():
    """When p = 0 in kl divergence the score should not output Nan."""
    metric = KLDivergence()
    metric.update(
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        torch.tensor(torch.randn(3, 3).softmax(dim=-1)),
    )
    assert not torch.isnan(metric.compute())


def test_inf_case():
    """When q = 0 in kl divergence the score should be inf."""
    metric = KLDivergence()
    metric.update(torch.tensor([[0.3, 0.3, 0.4]]), torch.tensor([[0.5, 0.5, 0]]))
    assert not torch.isfinite(metric.compute())


@pytest.mark.parametrize(("dtype", "small"), [(torch.float16, 1e-5), (torch.float32, 1e-39), (torch.float64, 1e-309)])
def test_finite_kl_for_large_probability_ratios(dtype, small):
    """A finite KL divergence should not overflow when the probability ratio does."""
    p = torch.tensor([[0.875, 0.125], [1.0, 0.0]], dtype=dtype)
    q = torch.tensor([[small, 1.0], [1.0, 0.0]], dtype=dtype)
    expected = torch.tensor(entropy(p.double().numpy(), q.double().numpy(), axis=1), dtype=dtype)
    actual = kl_divergence(p, q, reduction="none")
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_kl_half_normalized_gradients(dtype):
    """The final gradients can be finite even if the normalized ratio exceeds the half range."""
    p = torch.tensor([[0.875, 0.125]], dtype=dtype)
    q = torch.tensor([[0.001, 100.0]], dtype=torch.float16, requires_grad=True)
    score = kl_divergence(p, q)
    assert score.dtype == dtype
    (grad,) = torch.autograd.grad(score, q)
    expected = (1 / q.double().sum() - p.double() / q.double()).half()
    torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize(
    ("reduction", "rows"),
    [
        (reduction, rows)
        for reduction in ("mean", "sum", "none", None)
        for rows in (10, 7000)
        if (reduction, rows) != ("mean", 7000)
    ],
)
def test_fp16_batch_reduction(reduction, rows):
    """A finite mean must not overflow when the intermediate sum is too large."""
    p = torch.tensor([[0.875, 0.125]], dtype=torch.float16).repeat(rows, 1)
    q = torch.tensor([[1e-5, 1.0]], dtype=torch.float16).repeat(rows, 1)
    expected = kl_divergence(p.double(), q.double(), reduction=reduction)
    actual = kl_divergence(p, q, reduction=reduction)
    torch.testing.assert_close(actual, expected.half(), rtol=2e-3, atol=1e-4)
    metric = KLDivergence(reduction=reduction)
    metric_expected = expected.half() if reduction in ["none", None] else expected.float()
    torch.testing.assert_close(metric(p, q), metric_expected, rtol=2e-3, atol=1e-4)
    torch.testing.assert_close(metric.compute(), metric_expected, rtol=2e-3, atol=1e-4)
    metric.reset()
    for p_part, q_part in zip(p.split(100), q.split(100)):
        metric.update(p_part, q_part)
    torch.testing.assert_close(metric.compute(), metric_expected, rtol=2e-3, atol=1e-4)


# Regression contributed by @karlwint in PR #3861:
# https://github.com/Lightning-AI/torchmetrics/pull/3861#issuecomment-8194461499
def test_kl_half_large_batch():
    """Only the batch sum exceeds the half range, not the mean."""
    half = torch.float16
    p = torch.tensor([[0.875, 0.125]], dtype=half).repeat(7000, 1)
    q = torch.tensor([[1e-5, 1.0]], dtype=half).repeat(7000, 1)
    expected = kl_divergence(p.double(), q.double())

    score = kl_divergence(p, q)
    assert score.dtype == half
    torch.testing.assert_close(score, expected.half())

    metric = KLDivergence()
    metric.update(p, q)
    result = metric.compute().double()
    torch.testing.assert_close(result, expected, rtol=1e-3, atol=0)

    assert kl_divergence(p, q, reduction="none").dtype == half


def test_kl_half_large_batch_split_updates():
    """Accumulate a large mean in default float32 state over split updates."""
    p = torch.tensor([[0.875, 0.125]], dtype=torch.float16).repeat(7000, 1)
    q = torch.tensor([[1e-5, 1.0]], dtype=torch.float16).repeat(7000, 1)
    expected = kl_divergence(p.double(), q.double()).float()
    metric = KLDivergence()
    for p_part, q_part in zip(p.split(100), q.split(100)):
        metric.update(p_part, q_part)
    torch.testing.assert_close(metric.compute(), expected, rtol=1e-3, atol=0)
    metric.reset()
    torch.testing.assert_close(metric(p, q), expected, rtol=1e-3, atol=0)
