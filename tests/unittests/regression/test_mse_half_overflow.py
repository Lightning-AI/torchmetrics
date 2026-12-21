"""Regression tests for low-precision mean squared error arithmetic."""

import pytest
import torch

from torchmetrics import MeanSquaredError
from torchmetrics.functional import mean_squared_error


@pytest.mark.parametrize("squared", [True, False])
@pytest.mark.parametrize("chunks", [1, 2])
def test_half_mse_large_batch_does_not_overflow(squared: bool, chunks: int) -> None:
    """The batch sum must fit even when a half-precision sum would overflow."""
    preds = torch.ones(65536, dtype=torch.float16)
    target = torch.zeros_like(preds)

    result = mean_squared_error(preds, target, squared=squared)
    assert result.dtype == torch.float32
    assert result.item() == 1.0

    metric = MeanSquaredError(squared=squared)
    for pred_chunk, target_chunk in zip(preds.chunk(chunks), target.chunk(chunks)):
        metric.update(pred_chunk, target_chunk)
    assert metric.compute().item() == 1.0


@pytest.mark.parametrize("squared", [True, False])
def test_half_mse_square_does_not_overflow(squared: bool) -> None:
    """Squaring in float32 preserves a finite mean for large half inputs."""
    preds = torch.tensor([256, 0], dtype=torch.float16)
    target = torch.zeros_like(preds)

    result = mean_squared_error(preds, target, squared=squared)
    expected = 32768.0 if squared else 32768.0**0.5
    assert torch.isclose(result, torch.tensor(expected))

    metric = MeanSquaredError(squared=squared)
    metric.update(preds, target)
    assert torch.isclose(metric.compute(), torch.tensor(expected))


def test_half_mse_subtraction_and_multiple_outputs() -> None:
    """Promote before subtraction and retain independent output columns."""
    preds = torch.tensor([[65504, 1], [0, 1]], dtype=torch.float16)
    target = torch.tensor([[-65504, 0], [0, 0]], dtype=torch.float16)
    expected = torch.tensor([65504.0**2 * 2, 1.0])

    result = mean_squared_error(preds, target, num_outputs=2)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected)

    metric = MeanSquaredError(num_outputs=2)
    metric.update(preds, target)
    torch.testing.assert_close(metric.compute(), expected)
