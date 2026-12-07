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
from scipy.spatial.distance import jensenshannon
from torch import Tensor

from torchmetrics.functional.regression.js_divergence import jensen_shannon_divergence
from torchmetrics.regression.js_divergence import JensenShannonDivergence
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
    res = jensenshannon(p, q, axis=1) ** 2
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
class TestJensenShannonDivergence(MetricTester):
    """Test class for `JensenShannonDivergence` metric."""

    atol = 1e-6

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_jensen_shannon_divergence(self, reduction, p, q, log_prob, ddp):
        """Test class implementation of metric."""
        self.run_class_metric_test(
            ddp,
            p,
            q,
            JensenShannonDivergence,
            partial(_wrap_reduction, log_prob=log_prob, reduction=reduction),
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_jensen_shannon_divergence_functional(self, reduction, p, q, log_prob):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            p,
            q,
            jensen_shannon_divergence,
            partial(_wrap_reduction, log_prob=log_prob, reduction=reduction),
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_jensen_shannon_divergence_differentiability(self, reduction, p, q, log_prob):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        self.run_differentiability_test(
            p,
            q,
            metric_module=JensenShannonDivergence,
            metric_functional=jensen_shannon_divergence,
            metric_args={"log_prob": log_prob, "reduction": reduction},
        )

    def test_jensen_shannon_divergence_half_cpu(self, reduction, p, q, log_prob):
        """Test dtype support of the metric on CPU."""
        self.run_precision_test_cpu(
            p, q, JensenShannonDivergence, jensen_shannon_divergence, {"log_prob": log_prob, "reduction": reduction}
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="test requires cuda")
    def test_jensen_shannon_divergence_half_gpu(self, reduction, p, q, log_prob):
        """Test dtype support of the metric on GPU."""
        self.run_precision_test_gpu(
            p, q, JensenShannonDivergence, jensen_shannon_divergence, {"log_prob": log_prob, "reduction": reduction}
        )


def test_error_on_different_shape():
    """Test that error is raised on different shapes of input."""
    metric = JensenShannonDivergence()
    with pytest.raises(RuntimeError, match="Predictions and targets are expected to have the same shape"):
        metric(torch.randn(100), torch.randn(50))


def test_error_on_multidim_tensors():
    """Test that error is raised if a larger than 2D tensor is given as input."""
    metric = JensenShannonDivergence()
    with pytest.raises(ValueError, match="Expected both p and q distribution to be 2D but got 3 and 3 respectively"):
        metric(torch.randn(10, 20, 5), torch.randn(10, 20, 5))


def test_zero_probability():
    """When p = 0 in Jensen-Shannon divergence the score should not output Nan."""
    metric = JensenShannonDivergence()
    metric.update(
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        torch.tensor(torch.randn(3, 3).softmax(dim=-1)),
    )
    assert not torch.isnan(metric.compute())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_probability_log_prob(dtype):
    """When p or q has log(0) = -inf in log_prob=True mode, score and gradients should be finite."""
    p = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.3, 0.7]], dtype=dtype)
    q = torch.tensor([[0.2, 0.5, 0.3], [0.0, 0.5, 0.5], [0.0, 0.8, 0.2]], dtype=dtype)
    expected = jensen_shannon_divergence(p, q, log_prob=False)

    log_p = p.log().requires_grad_(True)
    log_q = q.log().requires_grad_(True)
    res = jensen_shannon_divergence(log_p, log_q, log_prob=True)
    torch.testing.assert_close(res, expected)
    res.backward()
    assert log_p.grad is not None
    assert log_q.grad is not None
    assert torch.isfinite(log_p.grad).all()
    assert torch.isfinite(log_q.grad).all()
    assert log_p.grad[1, 0] == 0.0
    assert log_q.grad[1, 0] == 0.0
    assert log_p.grad[2, 0] == 0.0
    assert log_q.grad[2, 0] == 0.0

    # Active-coordinate gradients on the asymmetric shared-zero row must match the non-zero sub-distribution.
    sub_p = p[2:3, 1:].log().requires_grad_(True)
    sub_q = q[2:3, 1:].log().requires_grad_(True)
    (jensen_shannon_divergence(sub_p, sub_q, log_prob=True) / p.shape[0]).backward()
    assert sub_p.grad is not None
    assert sub_q.grad is not None
    torch.testing.assert_close(log_p.grad[2:3, 1:], sub_p.grad)
    torch.testing.assert_close(log_q.grad[2:3, 1:], sub_q.grad)

    metric = JensenShannonDivergence(log_prob=True)
    m_log_p = p.log().requires_grad_(True)
    m_log_q = q.log().requires_grad_(True)
    m_res = metric(m_log_p, m_log_q)
    torch.testing.assert_close(m_res, expected)
    m_res.backward()
    assert m_log_p.grad is not None
    assert m_log_q.grad is not None
    assert torch.isfinite(m_log_p.grad).all()
    assert torch.isfinite(m_log_q.grad).all()
    torch.testing.assert_close(m_log_p.grad, log_p.grad)
    torch.testing.assert_close(m_log_q.grad, log_q.grad)
