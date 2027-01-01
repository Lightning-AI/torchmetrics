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
import pytest
import torch
from torch.testing import assert_close

from torchmetrics.classification import MulticlassAccuracyWithinK
from torchmetrics.functional.classification import multiclass_accuracy, multiclass_accuracy_within_k


@pytest.mark.parametrize("k", [0, 1, 2, 4])
@pytest.mark.parametrize("scores", [True, False])
def test_ordinal_accuracy(k, scores):
    """Count ordered distances across unequal batches and extra dimensions."""
    labels = torch.tensor([[0, 1], [4, 4], [2, 0]])
    target = torch.tensor([[1, 1], [0, 3], [2, -1]])
    preds = torch.nn.functional.one_hot(labels, 5).movedim(-1, 1).float() if scores else labels
    expected = torch.tensor(sum(d <= k for d in [1, 0, 4, 1, 0]) / 5)
    metric = MulticlassAccuracyWithinK(5, k=k, ignore_index=-1)
    metric.update(preds[:1], target[:1])
    metric.update(preds[1:], target[1:])
    assert_close(metric.compute(), expected)
    assert_close(multiclass_accuracy_within_k(preds, target, 5, k=k, ignore_index=-1), expected)
    if k == 0:
        assert_close(expected, multiclass_accuracy(preds, target, 5, average="micro", ignore_index=-1))


def test_unsigned_ordinal_labels():
    """Subtract in a signed dtype even when the prediction is smaller."""
    preds = torch.tensor([0, 3], dtype=torch.uint8)
    target = torch.tensor([1, 0], dtype=torch.uint8)
    assert_close(multiclass_accuracy_within_k(preds, target, 4), torch.tensor(0.5))


def test_all_targets_ignored():
    """An empty denominator yields zero."""
    metric = MulticlassAccuracyWithinK(3, ignore_index=-1)
    assert_close(metric(torch.tensor([0]), torch.tensor([-1])), torch.tensor(0.0))


@pytest.mark.parametrize("k", [-1, 3, 0.5, True])
def test_invalid_tolerance(k):
    """Reject invalid class distances."""
    with pytest.raises(ValueError, match="k"):
        MulticlassAccuracyWithinK(3, k=k)


@pytest.mark.parametrize(
    ("preds", "target"),
    [
        (torch.tensor([-1]), torch.tensor([0])),
        (torch.tensor([1]), torch.tensor([3])),
        (torch.tensor([0.5]), torch.tensor([1])),
        (torch.tensor([0]), torch.tensor([1.0])),
        (torch.zeros(2, 3), torch.tensor([1])),
        (torch.zeros(1, 2), torch.tensor([1])),
    ],
)
def test_invalid_ordinal_inputs(preds, target):
    """Reject invalid labels and incompatible score shapes."""
    with pytest.raises(ValueError, match="Expected|preds.shape"):
        multiclass_accuracy_within_k(preds, target, 3)


def test_ordinal_distance_differs_from_top_k():
    """A close second by score can be far away in the class order."""
    scores = torch.tensor([[0.6, 0.1, 0.0, 0.3]])
    target = torch.tensor([3])
    assert_close(multiclass_accuracy_within_k(scores, target, 4, k=2), torch.tensor(0.0))
    assert_close(multiclass_accuracy(scores, target, 4, average="micro", top_k=2), torch.tensor(1.0))
