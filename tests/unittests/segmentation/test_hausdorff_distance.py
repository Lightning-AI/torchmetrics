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
from typing import Any

import pytest
import torch
from monai.metrics.hausdorff_distance import compute_hausdorff_distance as monai_hausdorff_distance

from torchmetrics.functional.segmentation.hausdorff_distance import hausdorff_distance
from torchmetrics.segmentation.hausdorff_distance import HausdorffDistance
from unittests import NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)
BATCH_SIZE = 4  # use smaller than normal batch size to reduce test time
NUM_CLASSES = 3  # use smaller than normal class size to reduce test time

_inputs1 = _Input(
    preds=torch.randint(0, 2, (NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)),
    target=torch.randint(0, 2, (NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)),
)
_inputs2 = _Input(
    preds=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 32, 32)),
    target=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 32, 32)),
)
_inputs3 = _Input(
    preds=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 16, 16)),
    target=torch.randint(0, 2, (NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)),
)
_inputs4 = _Input(
    preds=torch.randint(0, 2, (NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)),
    target=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 16, 16)),
)

_inputs5 = _Input(
    preds=(torch.rand((NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)) * 12 - 6),
    target=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 16, 16)),
)


def reference_metric(preds, target, input_format, reduce, **kwargs: Any):
    """Reference implementation of metric."""
    if input_format == "index":
        preds = torch.nn.functional.one_hot(preds, num_classes=NUM_CLASSES).movedim(-1, 1)
        target = torch.nn.functional.one_hot(target, num_classes=NUM_CLASSES).movedim(-1, 1)
    elif input_format == "mixed":
        if preds.dim() == (target.dim() + 1):
            if torch.is_floating_point(preds):
                preds = preds.argmax(dim=1)
                preds = torch.nn.functional.one_hot(preds, num_classes=NUM_CLASSES).movedim(-1, 1)
            target = torch.nn.functional.one_hot(target, num_classes=NUM_CLASSES).movedim(-1, 1)
        elif (preds.dim() + 1) == target.dim():
            if torch.is_floating_point(target):
                target = target.argmax(dim=1)
                target = torch.nn.functional.one_hot(target, num_classes=NUM_CLASSES).movedim(-1, 1)
            preds = torch.nn.functional.one_hot(preds, num_classes=NUM_CLASSES).movedim(-1, 1)
    score = monai_hausdorff_distance(preds, target, **kwargs)
    return score.mean() if reduce else score


@pytest.mark.parametrize(
    ("inputs", "input_format"),
    [(_inputs1, "one-hot"), (_inputs2, "index"), (_inputs3, "mixed"), (_inputs4, "mixed"), (_inputs5, "mixed")],
)
@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("spacing", [None, [2, 2]])
class TestHausdorffDistance(MetricTester):
    """Test class for `HausdorffDistance` metric."""

    atol = 1e-5

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_hausdorff_distance_class(self, inputs, input_format, distance_metric, directed, spacing, ddp):
        """Test class implementation of metric."""
        if spacing is not None and distance_metric != "euclidean":
            pytest.skip("Spacing is only supported for Euclidean distance metric.")
        preds, target = inputs
        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            target=target,
            metric_class=HausdorffDistance,
            reference_metric=partial(
                reference_metric,
                input_format=input_format,
                distance_metric=distance_metric,
                directed=directed,
                spacing=spacing,
                reduce=True,
            ),
            metric_args={
                "num_classes": NUM_CLASSES,
                "distance_metric": distance_metric,
                "directed": directed,
                "spacing": spacing,
                "input_format": input_format,
            },
        )

    def test_hausdorff_distance_functional(self, inputs, input_format, distance_metric, directed, spacing):
        """Test functional implementation of metric."""
        if spacing is not None and distance_metric != "euclidean":
            pytest.skip("Spacing is only supported for Euclidean distance metric.")
        preds, target = inputs
        self.run_functional_metric_test(
            preds=preds,
            target=target,
            metric_functional=hausdorff_distance,
            reference_metric=partial(
                reference_metric,
                input_format=input_format,
                distance_metric=distance_metric,
                directed=directed,
                spacing=spacing,
                reduce=False,
            ),
            metric_args={
                "num_classes": NUM_CLASSES,
                "distance_metric": distance_metric,
                "directed": directed,
                "spacing": spacing,
                "input_format": input_format,
            },
        )


def test_hausdorff_distance_raises_error():
    """Check that metric raises appropriate errors."""
    preds, target = _inputs1


def test_hausdorff_distance_non_square_input():
    """Check that functional Hausdorff distance works for height > width inputs."""
    preds = torch.randint(0, 2, (1, 1, 11, 10))
    target = torch.randint(0, 2, (1, 1, 11, 10))

    result = hausdorff_distance(preds, target, num_classes=1)
    reference = monai_hausdorff_distance(preds, target)

    assert torch.allclose(result, reference.to(result))


@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("directed", [False, True])
def test_hausdorff_distance_3d(distance_metric, directed):
    """Check functional and modular HausdorffDistance on 3D volumes."""
    gen = torch.Generator().manual_seed(0)
    shape = (24, 20, 16)
    grid = torch.stack(torch.meshgrid([torch.arange(s, dtype=torch.float32) for s in shape], indexing="ij"))
    preds = torch.zeros(2, 3, *shape, dtype=torch.long)
    target = torch.zeros_like(preds)
    for b in range(2):
        for c in range(1, 3):
            for out in (preds, target):
                center = 6.0 + 6.0 * torch.rand(3, generator=gen)
                radius = 3.0 + 3.0 * torch.rand(3, generator=gen)
                out[b, c] = (((grid - center[:, None, None, None]) / radius[:, None, None, None]) ** 2).sum(0) <= 1.0

    spacing = [1.0, 2.0, 0.5] if distance_metric == "euclidean" else None
    func_result = hausdorff_distance(
        preds, target, num_classes=3, distance_metric=distance_metric, spacing=spacing, directed=directed
    )
    metric = HausdorffDistance(num_classes=3, distance_metric=distance_metric, spacing=spacing, directed=directed)
    class_result = metric(preds, target)
    reference = monai_hausdorff_distance(
        preds, target, include_background=False, distance_metric=distance_metric, spacing=spacing, directed=directed
    )

    assert torch.allclose(func_result, reference.to(func_result))
    assert torch.allclose(class_result, reference.mean().to(class_result))
