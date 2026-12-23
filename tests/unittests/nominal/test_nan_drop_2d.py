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
"""``nan_strategy="drop"`` with 2D inputs of shape ``(batch_size, num_classes)`` for the nominal metrics."""

import pytest
import torch

from torchmetrics.nominal import CramersV, PearsonsContingencyCoefficient, TheilsU, TschuprowsT

NUM_CLASSES = 3
_LABELS = torch.tensor([0, 1, 2, 0, 1, 2, 2, 0])
_NAN_ROW = 4
_KEEP = torch.tensor([i for i in range(len(_LABELS)) if i != _NAN_ROW])

_METRICS = [
    (CramersV, {"bias_correction": False}),
    (TschuprowsT, {"bias_correction": False}),
    (PearsonsContingencyCoefficient, {}),
    (TheilsU, {}),
]


def _inputs(nan_in: str, target_ndim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores for ``_LABELS`` with one sample of ``preds`` or ``target`` set to ``NaN``."""
    preds = torch.eye(NUM_CLASSES)[_LABELS]
    target = torch.eye(NUM_CLASSES)[_LABELS.roll(1)] if target_ndim == 2 else _LABELS.roll(1).float()
    if nan_in == "preds":
        preds[_NAN_ROW] = float("nan")
    else:
        target[_NAN_ROW] = float("nan")
    return preds, target


@pytest.mark.parametrize(("metric_class", "kwargs"), _METRICS)
@pytest.mark.parametrize(("nan_in", "target_ndim"), [("preds", 2), ("target", 2), ("preds", 1), ("target", 1)])
def test_drop_removes_nan_samples_of_2d_input(metric_class, kwargs, nan_in, target_ndim):
    """A sample whose scores contain ``NaN`` is dropped, as for 1D input, instead of being counted as a class."""
    preds, target = _inputs(nan_in, target_ndim)
    desired = metric_class(num_classes=NUM_CLASSES, **kwargs)(preds[_KEEP], target[_KEEP])
    assert not desired.isnan()

    actual = metric_class(num_classes=NUM_CLASSES, nan_strategy="drop", **kwargs)(preds, target)
    torch.testing.assert_close(actual, desired)


@pytest.mark.parametrize(("metric_class", "kwargs"), _METRICS)
def test_drop_keeps_2d_input_without_nan(metric_class, kwargs):
    """Without ``NaN`` the result does not depend on ``nan_strategy``."""
    preds = torch.eye(NUM_CLASSES)[_LABELS]
    target = torch.eye(NUM_CLASSES)[_LABELS.roll(1)]
    actual = metric_class(num_classes=NUM_CLASSES, nan_strategy="drop", **kwargs)(preds, target)
    desired = metric_class(num_classes=NUM_CLASSES, nan_strategy="replace", **kwargs)(preds, target)
    torch.testing.assert_close(actual, desired)
