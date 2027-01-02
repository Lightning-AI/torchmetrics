# Copyright The PyTorch Lightning team.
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
from typing import NamedTuple

import pytest
import sewar
import torch
from torch import Tensor

from torchmetrics.functional import root_mean_squared_error_using_sliding_window
from torchmetrics.image import RootMeanSquaredErrorUsingSlidingWindow
from unittests import BATCH_SIZE, NUM_BATCHES
from unittests._helpers.testers import MetricTester


class _InputWindowSized(NamedTuple):
    preds: Tensor
    target: Tensor
    window_size: int


_inputs = []
for size, channel, window_size, dtype in [
    (12, 3, 3, torch.float),
    (13, 1, 4, torch.float32),
    (14, 1, 5, torch.double),
    (15, 3, 8, torch.float64),
]:
    preds = torch.rand(NUM_BATCHES, BATCH_SIZE, channel, size, size, dtype=dtype)
    target = torch.rand(NUM_BATCHES, BATCH_SIZE, channel, size, size, dtype=dtype)
    _inputs.append(_InputWindowSized(preds=preds, target=target, window_size=window_size))


def _reference_sewar_rmse_sw(preds, target, window_size):
    rmse_mean = torch.tensor(0.0, dtype=preds.dtype)

    preds = preds.permute(0, 2, 3, 1).numpy()
    target = target.permute(0, 2, 3, 1).numpy()

    for idx, (pred, tgt) in enumerate(zip(preds, target)):
        rmse, _ = sewar.rmse_sw(tgt, pred, window_size)
        rmse_mean += (rmse - rmse_mean) / (idx + 1)

    return rmse_mean


@pytest.mark.parametrize(("preds", "target", "window_size"), [(i.preds, i.target, i.window_size) for i in _inputs])
class TestRootMeanSquareErrorWithSlidingWindow(MetricTester):
    """Testing of Root Mean Square Error With Sliding Window."""

    atol = 1e-2

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_rmse_sw(self, preds, target, window_size, ddp):
        """Test class implementation of metric."""
        self.run_class_metric_test(
            ddp,
            preds,
            target,
            metric_class=RootMeanSquaredErrorUsingSlidingWindow,
            reference_metric=partial(_reference_sewar_rmse_sw, window_size=window_size),
            metric_args={"window_size": window_size},
        )

    def test_rmse_sw_functional(self, preds, target, window_size):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            preds,
            target,
            metric_functional=root_mean_squared_error_using_sliding_window,
            reference_metric=partial(_reference_sewar_rmse_sw, window_size=window_size),
            metric_args={"window_size": window_size},
        )


def test_rmse_sw_different_image_sizes():
    """Images of different sizes can be given in consecutive updates and after a reset."""
    metric = RootMeanSquaredErrorUsingSlidingWindow(window_size=3)
    metric.update(torch.zeros(2, 3, 32, 32), torch.ones(2, 3, 32, 32))
    metric.update(torch.zeros(1, 3, 48, 40), torch.full((1, 3, 48, 40), 4.0))
    assert torch.isclose(metric.compute(), torch.tensor(2.0))
    metric.reset()
    metric.update(torch.zeros(1, 3, 48, 40), torch.full((1, 3, 48, 40), 2.0))
    assert torch.isclose(metric.compute(), torch.tensor(2.0))
