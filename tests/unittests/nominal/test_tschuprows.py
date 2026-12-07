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
import itertools

import pandas as pd
import pytest
import torch

from torchmetrics.functional.nominal.tschuprows import tschuprows_t, tschuprows_t_matrix
from torchmetrics.functional.nominal.utils import _compute_chi_squared
from torchmetrics.nominal.tschuprows import TschuprowsT
from unittests import BATCH_SIZE, NUM_BATCHES, _Input
from unittests._helpers.testers import MetricTester

NUM_CLASSES = 4

_input_default = _Input(
    preds=torch.randint(high=NUM_CLASSES, size=(NUM_BATCHES, BATCH_SIZE)),
    target=torch.randint(high=NUM_CLASSES, size=(NUM_BATCHES, BATCH_SIZE)),
)

_input_logits = _Input(
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES), target=torch.rand(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES)
)

# No testing with replacing NaN's values is done as not supported in SciPy


@pytest.fixture
def tschuprows_matrix_input():
    """Define input in matrix format for the metric."""
    return torch.cat(
        [
            torch.randint(high=NUM_CLASSES, size=(NUM_BATCHES * BATCH_SIZE, 1), dtype=torch.float),
            torch.randint(high=NUM_CLASSES + 2, size=(NUM_BATCHES * BATCH_SIZE, 1), dtype=torch.float),
            torch.randint(high=2, size=(NUM_BATCHES * BATCH_SIZE, 1), dtype=torch.float),
        ],
        dim=-1,
    )


def _reference_pd_tschuprows_t(preds, target):
    try:
        from scipy.stats.contingency import association
    except ImportError:
        pytest.skip("test requires scipy package to be installed")
    preds = preds.argmax(1) if preds.ndim == 2 else preds
    target = target.argmax(1) if target.ndim == 2 else target
    preds, target = preds.numpy().astype(int), target.numpy().astype(int)
    observed_values = pd.crosstab(preds, target)

    t = association(observed=observed_values, method="tschuprow")
    return torch.tensor(t)


def _reference_pd_tschuprows_t_matrix(matrix):
    num_variables = matrix.shape[1]
    tschuprows_t_matrix_value = torch.ones(num_variables, num_variables)
    for i, j in itertools.combinations(range(num_variables), 2):
        x, y = matrix[:, i], matrix[:, j]
        tschuprows_t_matrix_value[i, j] = tschuprows_t_matrix_value[j, i] = _reference_pd_tschuprows_t(x, y)
    return tschuprows_t_matrix_value


@pytest.mark.parametrize(
    ("preds", "target"),
    [
        (_input_default.preds, _input_default.target),
        (_input_logits.preds, _input_logits.target),
    ],
)
class TestTschuprowsT(MetricTester):
    """Test class for `TschuprowsT` metric."""

    atol = 1e-5

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_tschuprows_ta(self, ddp, preds, target):
        """Test class implementation of metric."""
        metric_args = {"bias_correction": False, "num_classes": NUM_CLASSES}
        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            target=target,
            metric_class=TschuprowsT,
            reference_metric=_reference_pd_tschuprows_t,
            metric_args=metric_args,
        )

    def test_tschuprows_t_functional(self, preds, target):
        """Test functional implementation of metric."""
        metric_args = {"bias_correction": False}
        self.run_functional_metric_test(
            preds,
            target,
            metric_functional=tschuprows_t,
            reference_metric=_reference_pd_tschuprows_t,
            metric_args=metric_args,
        )

    def test_tschuprows_t_differentiability(self, preds, target):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        metric_args = {"bias_correction": False, "num_classes": NUM_CLASSES}
        self.run_differentiability_test(
            preds,
            target,
            metric_module=TschuprowsT,
            metric_functional=tschuprows_t,
            metric_args=metric_args,
        )


def test_tschuprows_t_matrix(tschuprows_matrix_input):
    """Test matrix version of metric works as expected."""
    tm_score = tschuprows_t_matrix(tschuprows_matrix_input, bias_correction=False)
    reference_score = _reference_pd_tschuprows_t_matrix(tschuprows_matrix_input)
    assert torch.allclose(tm_score, reference_score)


@pytest.mark.parametrize(
    "table",
    [
        [[26, 3], [1, 0]],  # |expected - observed| = 0.1 < 0.5
        [[10, 10], [10, 11]],  # |expected - observed| ~ 0.24 < 0.5
        [[20, 5], [3, 7]],  # |expected - observed| > 0.5
    ],
)
def test_compute_chi_squared_yates_correction(table):
    """Check the Yates-corrected chi-squared statistic for 2x2 tables against SciPy."""
    try:
        from scipy.stats import chi2_contingency
    except ImportError:
        pytest.skip("test requires scipy package to be installed")
    table = torch.tensor(table, dtype=torch.float)
    tm_chi_squared = _compute_chi_squared(table.clone(), bias_correction=True)
    reference_chi_squared = chi2_contingency(table.numpy(), correction=True)[0]
    assert torch.allclose(tm_chi_squared, torch.tensor(reference_chi_squared, dtype=torch.float), atol=1e-5)


def test_tschuprows_t_yates_correction_at_independence():
    """Check that a 2x2 table whose Yates-corrected chi-squared is zero gives no association."""
    preds = torch.tensor([1] + [0] * 29)
    target = torch.tensor([0] * 27 + [1] * 3)
    assert TschuprowsT(num_classes=2, bias_correction=True)(preds, target) == 0
