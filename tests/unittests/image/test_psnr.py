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
from skimage.metrics import peak_signal_noise_ratio as skimage_peak_signal_noise_ratio

from torchmetrics.functional.image import peak_signal_noise_ratio
from torchmetrics.image import PeakSignalNoiseRatio
from unittests import BATCH_SIZE, NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)


_input_size = (NUM_BATCHES, BATCH_SIZE, 32, 32)
_inputs = [
    _Input(
        preds=torch.randint(n_cls_pred, _input_size, dtype=torch.float),
        target=torch.randint(n_cls_target, _input_size, dtype=torch.float),
    )
    for n_cls_pred, n_cls_target in [(10, 10), (5, 10), (10, 5)]
]


def _to_sk_peak_signal_noise_ratio_inputs(value, dim):
    value = value.numpy()
    batches = value[None] if value.ndim == len(_input_size) - 1 else value

    if dim is None:
        return [batches]

    num_dims = np.size(dim)
    if not num_dims:
        return batches

    inputs = []
    for batch in batches:
        batch = np.moveaxis(batch, dim, np.arange(-num_dims, 0))
        psnr_input_shape = batch.shape[-num_dims:]
        inputs.extend(batch.reshape(-1, *psnr_input_shape))
    return inputs


def _reference_skimage_psnr(preds, target, data_range, reduction, dim):
    if isinstance(data_range, tuple):
        preds = preds.clamp(min=data_range[0], max=data_range[1])
        target = target.clamp(min=data_range[0], max=data_range[1])
        data_range = data_range[1] - data_range[0]
    sk_preds_lists = _to_sk_peak_signal_noise_ratio_inputs(preds, dim=dim)
    sk_target_lists = _to_sk_peak_signal_noise_ratio_inputs(target, dim=dim)
    np_reduce_map = {"elementwise_mean": np.mean, "none": np.array, "sum": np.sum}
    return np_reduce_map[reduction]([
        skimage_peak_signal_noise_ratio(sk_target, sk_preds, data_range=data_range)
        for sk_target, sk_preds in zip(sk_target_lists, sk_preds_lists)
    ])


def _reference_sklearn_psnr_log(preds, target, data_range, reduction, dim):
    return _reference_skimage_psnr(preds, target, data_range, reduction, dim) * np.log(10)


@pytest.mark.parametrize(
    ("preds", "target", "data_range", "reduction", "dim"),
    [
        (_inputs[0].preds, _inputs[0].target, 10, "elementwise_mean", None),
        (_inputs[1].preds, _inputs[1].target, 10, "elementwise_mean", None),
        (_inputs[2].preds, _inputs[2].target, 5, "elementwise_mean", None),
        (_inputs[2].preds, _inputs[2].target, 5, "elementwise_mean", 1),
        (_inputs[2].preds, _inputs[2].target, 5, "elementwise_mean", (1, 2)),
        (_inputs[2].preds, _inputs[2].target, 5, "sum", (1, 2)),
        (_inputs[0].preds, _inputs[0].target, (0.0, 1.0), "elementwise_mean", None),
    ],
)
@pytest.mark.parametrize(
    ("base", "ref_metric"),
    [
        (10.0, _reference_skimage_psnr),
        (2.718281828459045, _reference_sklearn_psnr_log),
    ],
)
class TestPSNR(MetricTester):
    """Test class for `PeakSignalNoiseRatio` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_psnr(self, preds, target, data_range, base, reduction, dim, ref_metric, ddp):
        """Test class implementation of metric."""
        _args = {"data_range": data_range, "base": base, "reduction": reduction, "dim": dim}
        self.run_class_metric_test(
            ddp,
            preds,
            target,
            metric_class=PeakSignalNoiseRatio,
            reference_metric=partial(ref_metric, data_range=data_range, reduction=reduction, dim=dim),
            metric_args=_args,
        )

    def test_psnr_functional(self, preds, target, ref_metric, data_range, base, reduction, dim):
        """Test functional implementation of metric."""
        _args = {"data_range": data_range, "base": base, "reduction": reduction, "dim": dim}
        self.run_functional_metric_test(
            preds,
            target,
            metric_functional=peak_signal_noise_ratio,
            reference_metric=partial(ref_metric, data_range=data_range, reduction=reduction, dim=dim),
            metric_args=_args,
        )

    def test_psnr_half_cpu(self, preds, target, data_range, reduction, dim, base, ref_metric):
        """Test dtype support of the metric on CPU."""
        self.run_precision_test_cpu(
            preds,
            target,
            PeakSignalNoiseRatio,
            peak_signal_noise_ratio,
            {"data_range": data_range, "base": base, "reduction": reduction, "dim": dim},
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="test requires cuda")
    def test_psnr_half_gpu(self, preds, target, data_range, reduction, dim, base, ref_metric):
        """Test dtype support of the metric on GPU."""
        self.run_precision_test_gpu(
            preds,
            target,
            PeakSignalNoiseRatio,
            peak_signal_noise_ratio,
            {"data_range": data_range, "base": base, "reduction": reduction, "dim": dim},
        )


@pytest.mark.parametrize("reduction", ["none", "sum"])
def test_reduction_for_dim_none(reduction):
    """Test that warnings are raised when then reduction parameter is combined with no dim provided arg."""
    match = f"The `reduction={reduction}` will not have any effect when `dim` is None."
    with pytest.warns(UserWarning, match=match):
        PeakSignalNoiseRatio(data_range=10.0, reduction=reduction, dim=None)

    with pytest.warns(UserWarning, match=match):
        peak_signal_noise_ratio(_inputs[0].preds, _inputs[0].target, data_range=10.0, reduction=reduction, dim=None)


@pytest.mark.parametrize("dim", [None, (1, 2, 3)])
@pytest.mark.parametrize(
    ("dtype", "shape", "error"),
    [
        (torch.float16, (2, 1, 256, 256), 1.0),
        (torch.float16, (2, 1, 1, 1), 256.0),
        (torch.bfloat16, (2, 1, 256, 257), 1.0),
    ],
)
def test_psnr_low_precision(dtype, shape, error, dim):
    """An error equal to the data range gives 0 dB even when its squared sum overflows or rounds."""
    preds = torch.full(shape, error, dtype=dtype)
    target = torch.zeros_like(preds)
    score = peak_signal_noise_ratio(preds, target, data_range=error, dim=dim)
    torch.testing.assert_close(score, torch.tensor(0.0))

    metric = PeakSignalNoiseRatio(data_range=error, dim=dim)
    metric.update(preds, target)
    torch.testing.assert_close(metric.compute(), torch.tensor(0.0))


def test_psnr_uint_dtype():
    """Check that automatic casting to float is done for uint dtype.

    See issue: https://github.com/Lightning-AI/torchmetrics/issues/2787

    """
    preds = torch.randint(0, 255, _input_size, dtype=torch.uint8)
    target = torch.randint(0, 255, _input_size, dtype=torch.uint8)
    psnr = peak_signal_noise_ratio(preds, target, data_range=255.0)
    prnr2 = peak_signal_noise_ratio(preds.float(), target.float(), data_range=255.0)
    assert torch.allclose(psnr, prnr2)
