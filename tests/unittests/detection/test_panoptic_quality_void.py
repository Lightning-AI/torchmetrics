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

import pytest
import torch

from torchmetrics.detection.panoptic_qualities import PanopticQuality
from torchmetrics.functional.detection import modified_panoptic_quality, panoptic_quality

KNOWN = 1
UNKNOWN = 255


def _row(known: int, count: int, *, instance: int = 1) -> torch.Tensor:
    return torch.tensor([[[KNOWN, instance]] * known + [[UNKNOWN, 0]] * (count - known)])


@pytest.mark.parametrize(("known", "expected"), [(10, 1.0), (6, 0.6), (5, 0.0), (4, 0.0), (0, 0.0)])
def test_prediction_void_retains_ground_truth_pixels(known: int, expected: float) -> None:
    """Do not inflate the IoU or miss an unmatched ground-truth segment."""
    options = {"things": {KNOWN}, "stuffs": set(), "allow_unknown_preds_category": True}
    functional = panoptic_quality(_row(known, 10), _row(10, 10), **options)
    metric = PanopticQuality(**options)
    metric.update(_row(known, 10), _row(10, 10))
    torch.testing.assert_close(functional, functional.new_tensor(expected))
    torch.testing.assert_close(metric.compute(), functional)


def test_target_void_remains_ignored_in_union() -> None:
    """Keep the reference convention for void areas in the target."""
    options = {"things": {KNOWN}, "stuffs": set(), "allow_unknown_preds_category": True}
    result = panoptic_quality(_row(10, 10), _row(6, 10), **options)
    torch.testing.assert_close(result, result.new_tensor(1.0))


def test_modified_panoptic_stuff_keeps_unpredicted_area_in_iou() -> None:
    """Count uncovered target stuff pixels in the union of the modified metric."""
    result = modified_panoptic_quality(
        _row(4, 10, instance=0),
        _row(10, 10, instance=0),
        things=set(),
        stuffs={KNOWN},
        allow_unknown_preds_category=True,
    )
    torch.testing.assert_close(result, result.new_tensor(0.4))
