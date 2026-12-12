# Copyright The Lightning team.
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
"""Regression checks for signed custom MiFID embeddings."""

import pytest
import torch

from torchmetrics.image.mifid import MemorizationInformedFrechetInceptionDistance, _compute_cosine_distance


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_centered_first_features():
    """A nonzero first vector remains eligible even when its sum is zero."""
    first = tensor([[1, -1]])
    second = tensor([[2, -1]])
    expected = 1 - 3 / (10**0.5)
    assert _compute_cosine_distance(first, second).item() == pytest.approx(expected)


def test_centered_second_features():
    """A nonzero second vector remains eligible even when its sum is zero."""
    first = tensor([[2, -1]])
    second = tensor([[1, -1]])
    expected = 1 - 3 / (10**0.5)
    assert _compute_cosine_distance(first, second).item() == pytest.approx(expected)


def test_both_centered_features():
    """Identical centered vectors have zero cosine distance."""
    first = tensor([[1, -1]])
    assert _compute_cosine_distance(first, first).item() == pytest.approx(0.0, abs=1e-12)


def test_zero_rows_are_excluded():
    """True zero vectors are still excluded on both sides."""
    first = tensor([[0, 0], [1, 1]])
    second = tensor([[1, 1], [0, 0]])
    assert _compute_cosine_distance(first, second).item() == pytest.approx(0.0, abs=1e-12)


def test_positive_features():
    """Non-centered features keep the original cosine distance."""
    first = tensor([[1, 1]])
    second = tensor([[2, 1]])
    assert _compute_cosine_distance(first, second).item() == pytest.approx(1 - 3 / (10**0.5))


def test_distance_threshold():
    """Orthogonal vectors retain the existing distance threshold behavior."""
    assert _compute_cosine_distance(tensor([[1, 0]]), tensor([[0, 1]])).item() == 1.0


def test_public_metric_centered_encoder():
    """The public metric accepts signed custom embeddings without downloads."""
    real = tensor([[1, 2, -3], [3, -1, -2], [2, -3, 1], [-2, 1, 1]])
    fake = real[[0, 0, 1, 2]] + tensor([0.03125, -0.015625, -0.015625])
    metric = MemorizationInformedFrechetInceptionDistance(feature=torch.nn.Identity())
    metric.update(real, real=True)
    metric.update(fake, real=False)
    result = metric.compute()
    assert result.ndim == 0
    assert torch.isfinite(result)
    assert result >= 0


def test_cosine_distance_orthogonal_invariance():
    """Changing the sign of one coordinate does not alter cosine distances."""
    first = tensor([[1, -1], [2, 1]])
    second = tensor([[1, -1], [2, 1]])
    transform = tensor([1, -1])
    before = _compute_cosine_distance(first, second)
    after = _compute_cosine_distance(first * transform, second * transform)
    assert before.item() == pytest.approx(after.item(), abs=1e-12)
