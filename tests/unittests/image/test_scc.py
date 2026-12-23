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

import numpy as np
import pytest
import torch
from sewar.full_ref import scc as sewar_scc

from torchmetrics.functional.image import spatial_correlation_coefficient
from torchmetrics.functional.image.scc import _symmetric_reflect_pad_2d
from torchmetrics.image import SpatialCorrelationCoefficient
from unittests import BATCH_SIZE, NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)

_inputs = [
    _Input(
        preds=torch.randn(NUM_BATCHES, BATCH_SIZE, channels, 32, 32),
        target=torch.randn(NUM_BATCHES, BATCH_SIZE, channels, 32, 32),
    )
    for channels in [1, 3]
]
_kernels = [
    torch.tensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
    torch.tensor([[-1, 2, -1]]),
    torch.tensor([[-1], [2], [-1]]),
    torch.tensor([[1]]),
]


def _reference_sewar_scc(preds, target, hp_filter, window_size, reduction):
    """Wrapper around reference implementation of scc from sewar."""
    preds = torch.movedim(preds, 1, -1)
    target = torch.movedim(target, 1, -1)
    preds = preds.cpu().numpy()
    target = target.cpu().numpy()
    scc = [
        sewar_scc(GT=target[batch], P=preds[batch], win=hp_filter, ws=window_size) for batch in range(preds.shape[0])
    ]
    if reduction == "mean":
        return np.mean(scc)
    if reduction == "none":
        return scc
    return None


def _reference_sewar_scc_simple(preds, target):
    """Reference implementation of SCC from sewar."""
    hp_filter = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    return _reference_sewar_scc(preds, target, hp_filter, window_size=8, reduction="mean")


@pytest.mark.parametrize(("preds", "target"), [(i.preds, i.target) for i in _inputs])
class TestSpatialCorrelationCoefficient(MetricTester):
    """Tests for SpatialCorrelationCoefficient metric."""

    atol = 1e-8

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_scc(self, preds, target, ddp):
        """Test SpatialCorrelationCoefficient class usage."""
        self.run_class_metric_test(
            ddp, preds, target, metric_class=SpatialCorrelationCoefficient, reference_metric=_reference_sewar_scc_simple
        )

    @pytest.mark.parametrize("hp_filter", _kernels)
    @pytest.mark.parametrize("window_size", [8, 11])
    @pytest.mark.parametrize("reduction", ["mean", "none"])
    def test_scc_functional(self, preds, target, hp_filter, window_size, reduction):
        """Test SpatialCorrelationCoefficient functional usage."""
        kwargs = {"hp_filter": hp_filter, "window_size": window_size, "reduction": reduction}
        self.run_functional_metric_test(
            preds,
            target,
            metric_functional=spatial_correlation_coefficient,
            reference_metric=partial(_reference_sewar_scc, **kwargs),
            metric_args=kwargs,
        )


@pytest.mark.parametrize(
    ("pad", "expected"),
    [
        ((0, 0, 0, 0), [[[[1.0, 2.0], [3.0, 4.0]]]]),
        ((1, 0, 0, 0), [[[[1.0, 1.0, 2.0], [3.0, 3.0, 4.0]]]]),
        ((0, 1, 0, 0), [[[[1.0, 2.0, 2.0], [3.0, 4.0, 4.0]]]]),
        ((0, 0, 1, 0), [[[[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]]]]),
        ((0, 0, 0, 1), [[[[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]]]),
        ((1, 0, 1, 0), [[[[1.0, 1.0, 2.0], [1.0, 1.0, 2.0], [3.0, 3.0, 4.0]]]]),
        ((1, 0, 1, 1), [[[[1.0, 1.0, 2.0], [1.0, 1.0, 2.0], [3.0, 3.0, 4.0], [3.0, 3.0, 4.0]]]]),
        ((1, 1, 1, 0), [[[[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0]]]]),
    ],
)
def test_symmetric_reflect_pad_2d_zero_padding(pad, expected):
    """Test _symmetric_reflect_pad_2d handles zero padding on any side."""
    x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    out = _symmetric_reflect_pad_2d(x, pad)
    torch.testing.assert_close(out, torch.tensor(expected))


@pytest.mark.parametrize("pad", [(2, 1, 2, 1), (1, 0, 2, 0), (0, 2, 0, 1), (0, 0, 2, 2)])
def test_symmetric_reflect_pad_2d_matches_numpy_symmetric(pad):
    """Test non-degenerate symmetric padding and dtype preservation against NumPy."""
    x = torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4)
    out = _symmetric_reflect_pad_2d(x, pad)
    expected = np.pad(x.numpy(), ((0, 0), (0, 0), (pad[2], pad[3]), (pad[0], pad[1])), mode="symmetric")
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, torch.from_numpy(expected))


@pytest.mark.parametrize("hp_filter", _kernels[1:])
def test_scc_class_single_row_or_column_filter(hp_filter):
    """Test SpatialCorrelationCoefficient class with 1D/1x1 filters that trigger zero padding."""
    preds = _inputs[0].preds
    target = _inputs[0].target
    metric = SpatialCorrelationCoefficient(high_pass_filter=hp_filter, window_size=8)
    for pred_batch, target_batch in zip(preds, target):
        metric.update(pred_batch, target_batch)
    result = metric.compute()
    expected = torch.tensor(
        np.mean([
            _reference_sewar_scc(p, t, hp_filter=hp_filter.numpy(), window_size=8, reduction="mean")
            for p, t in zip(preds, target)
        ]),
        dtype=result.dtype,
    )
    torch.testing.assert_close(result, expected, atol=1e-7, rtol=0)
