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

import numpy as np
import pytest
import torch
from sewar.full_ref import vifp

from torchmetrics.functional.image.vif import visual_information_fidelity
from torchmetrics.image.vif import VisualInformationFidelity
from unittests import BATCH_SIZE, NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)


_inputs = [
    _Input(
        preds=torch.randint(0, 255, size=(NUM_BATCHES, BATCH_SIZE, channels, 41, 41), dtype=torch.float),
        target=torch.randint(0, 255, size=(NUM_BATCHES, BATCH_SIZE, channels, 41, 41), dtype=torch.float),
    )
    for channels in [1, 3]
]


def _reference_sewar_vif(preds, target, sigma_nsq=2, reduction="mean"):
    preds = torch.movedim(preds, 1, -1)
    target = torch.movedim(target, 1, -1)
    preds = preds.cpu().numpy()
    target = target.cpu().numpy()
    vif = [vifp(GT=target[batch], P=preds[batch], sigma_nsq=sigma_nsq) for batch in range(preds.shape[0])]
    if reduction == "none":
        return np.array(vif)
    return np.mean(vif)


@pytest.mark.parametrize(("preds", "target"), [(inputs.preds, inputs.target) for inputs in _inputs])
class TestVIF(MetricTester):
    """Test class for `VisualInformationFidelity` metric."""

    atol = 1e-6

    @pytest.mark.parametrize("reduction", ["mean", "none"])
    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_vif(self, preds, target, reduction, ddp):
        """Test class implementation of metric."""
        self.run_class_metric_test(
            ddp,
            preds,
            target,
            metric_class=VisualInformationFidelity,
            reference_metric=partial(_reference_sewar_vif, reduction=reduction),
            metric_args={"reduction": reduction},
            check_ddp_sorting=True,
        )

    @pytest.mark.parametrize("reduction", ["mean", "none"])
    def test_vif_functional(self, preds, target, reduction):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            preds,
            target,
            metric_functional=visual_information_fidelity,
            reference_metric=partial(_reference_sewar_vif, reduction=reduction),
            metric_args={"reduction": reduction},
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 255.0])
def test_vif_half_precision(dtype, scale):
    """Test that VIF handles float16 and bfloat16 inputs without NaNs or precision loss."""
    gen = torch.Generator().manual_seed(42)
    preds = torch.rand(2, 3, 41, 41, generator=gen) * scale
    target = torch.rand(2, 3, 41, 41, generator=gen) * scale

    preds_half = preds.to(dtype)
    target_half = target.to(dtype)

    ref_fp32 = visual_information_fidelity(preds, target)
    expected = visual_information_fidelity(preds_half.float(), target_half.float())

    func_out = visual_information_fidelity(preds_half, target_half)
    class_out = VisualInformationFidelity()(preds_half, target_half)

    assert torch.isfinite(func_out)
    assert torch.isfinite(class_out)
    assert torch.allclose(func_out, expected, atol=1e-6)
    assert torch.allclose(class_out, expected, atol=1e-6)
    assert torch.allclose(func_out, ref_fp32, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 255.0])
def test_vif_half_precision_identical(dtype, scale):
    """Test that VIF returns finite 1.0 for identical images in float16 and bfloat16."""
    gen = torch.Generator().manual_seed(42)
    img = (torch.rand(2, 3, 41, 41, generator=gen) * scale).to(dtype)

    func_out = visual_information_fidelity(img, img)
    class_out = VisualInformationFidelity()(img, img)

    assert torch.isfinite(func_out)
    assert torch.isfinite(class_out)
    assert torch.allclose(func_out, torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(class_out, torch.tensor(1.0), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_vif_differentiable(dtype):
    """Test that backward passes succeed with finite gradients across floating dtypes."""
    gen = torch.Generator().manual_seed(42)
    base_preds = torch.rand(2, 3, 41, 41, generator=gen) * 255.0
    target = (torch.rand(2, 3, 41, 41, generator=gen) * 255.0).to(dtype)

    preds_func = base_preds.to(dtype).requires_grad_(True)
    func_out = visual_information_fidelity(preds_func, target)
    assert func_out.requires_grad
    func_out.backward()
    assert preds_func.grad is not None
    assert torch.isfinite(preds_func.grad).all()
    assert preds_func.grad.abs().sum() > 0

    preds_class = base_preds.to(dtype).requires_grad_(True)
    class_out = VisualInformationFidelity()(preds_class, target)
    assert class_out.requires_grad
    class_out.backward()
    assert preds_class.grad is not None
    assert torch.isfinite(preds_class.grad).all()
    assert preds_class.grad.abs().sum() > 0


def test_vif_gradcheck():
    """Verify analytical gradients of visual_information_fidelity with gradcheck."""
    gen = torch.Generator().manual_seed(42)
    preds = torch.rand(1, 1, 41, 41, generator=gen, dtype=torch.float64, requires_grad=True)
    target = torch.rand(1, 1, 41, 41, generator=gen, dtype=torch.float64)
    assert torch.autograd.gradcheck(visual_information_fidelity, (preds, target), fast_mode=True)
