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
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import tensor

from torchmetrics.regression import MeanSquaredError, PearsonCorrCoef
from torchmetrics.utilities import check_forward_full_state_property, rank_zero_debug, rank_zero_info, rank_zero_warn
from torchmetrics.utilities.checks import _allclose_recursive
from torchmetrics.utilities.data import (
    _bincount,
    _flatten,
    _flatten_dict,
    select_topk,
    to_categorical,
    to_onehot,
)
from torchmetrics.utilities.distributed import class_reduce, reduce
from torchmetrics.utilities.imports import _MATPLOTLIB_AVAILABLE
from torchmetrics.utilities.plot import style_change, trim_axs


def test_prints():
    """Test that the different rank zero only functions works as expected."""
    rank_zero_debug("DEBUG")
    rank_zero_info("INFO")
    rank_zero_warn("WARN")


def test_reduce():
    """Test that reduction function works as expected and also raises error on wrong input."""
    start_tensor = torch.rand(50, 40, 30)

    assert torch.allclose(reduce(start_tensor, "elementwise_mean"), torch.mean(start_tensor))
    assert torch.allclose(reduce(start_tensor, "sum"), torch.sum(start_tensor))
    assert torch.allclose(reduce(start_tensor, "none"), start_tensor)

    with pytest.raises(ValueError, match="Reduction parameter unknown."):
        reduce(start_tensor, "error_reduction")


def test_class_reduce():
    """Test that class reduce function works as expected."""
    num = torch.randint(1, 10, (100,)).float()
    denom = torch.randint(10, 20, (100,)).float()
    weights = torch.randint(1, 100, (100,)).float()

    assert torch.allclose(class_reduce(num, denom, weights, "micro"), torch.sum(num) / torch.sum(denom))
    assert torch.allclose(class_reduce(num, denom, weights, "macro"), torch.mean(num / denom))
    assert torch.allclose(
        class_reduce(num, denom, weights, "weighted"), torch.sum(num / denom * (weights / torch.sum(weights)))
    )
    assert torch.allclose(class_reduce(num, denom, weights, "none"), num / denom)


def test_onehot():
    """Test that casting to onehot works as expected."""
    test_tensor = tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    expected = torch.stack([
        torch.cat([torch.eye(5, dtype=int), torch.zeros((5, 5), dtype=int)]),
        torch.cat([torch.zeros((5, 5), dtype=int), torch.eye(5, dtype=int)]),
    ])

    assert test_tensor.shape == (2, 5)
    assert expected.shape == (2, 10, 5)

    onehot_classes = to_onehot(test_tensor, num_classes=10)
    onehot_no_classes = to_onehot(test_tensor)

    assert torch.allclose(onehot_classes, onehot_no_classes)

    assert onehot_classes.shape == expected.shape
    assert onehot_no_classes.shape == expected.shape

    assert torch.allclose(expected.to(onehot_no_classes), onehot_no_classes)
    assert torch.allclose(expected.to(onehot_classes), onehot_classes)


def test_to_categorical():
    """Test that casting to categorical works as expected."""
    test_tensor = torch.stack([
        torch.cat([torch.eye(5, dtype=int), torch.zeros((5, 5), dtype=int)]),
        torch.cat([torch.zeros((5, 5), dtype=int), torch.eye(5, dtype=int)]),
    ]).to(torch.float)

    expected = tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    assert expected.shape == (2, 5)
    assert test_tensor.shape == (2, 10, 5)

    result = to_categorical(test_tensor)

    assert result.shape == expected.shape
    assert torch.allclose(result, expected.to(result.dtype))


def test_flatten_list():
    """Check that _flatten utility function works as expected."""
    inp = [[1, 2, 3], [4, 5], [6]]
    out = _flatten(inp)
    assert out == [1, 2, 3, 4, 5, 6]


def test_flatten_dict():
    """Check that _flatten_dict utility function works as expected."""
    inp = {"a": {"b": 1, "c": 2}, "d": 3}
    out_dict, out_dup = _flatten_dict(inp)
    assert out_dict == {"b": 1, "c": 2, "d": 3}
    assert out_dup is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="test requires gpu")
def test_bincount(use_deterministic_algorithms):
    """Test that bincount works in deterministic setting on GPU."""
    x = torch.randint(10, size=(100,))
    # uses custom implementation
    res1 = _bincount(x, minlength=10)

    # uses torch.bincount
    res2 = _bincount(x, minlength=10)

    # explicit call to make sure, that res2 is not by accident using our manual implementation
    res3 = torch.bincount(x, minlength=10)

    # check for correctness
    assert torch.allclose(res1, res2)
    assert torch.allclose(res1, res3)


@pytest.mark.parametrize(("metric_class", "expected"), [(MeanSquaredError, False), (PearsonCorrCoef, True)])
def test_check_full_state_update_fn(capsys, metric_class, expected):
    """Test that the check function works as it should."""
    check_forward_full_state_property(
        metric_class=metric_class,
        input_args={"preds": torch.randn(1000), "target": torch.randn(1000)},
        num_update_to_compare=[10000],
        reps=5,
    )
    captured = capsys.readouterr()
    assert f"Recommended setting `full_state_update={expected}`" in captured.out


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ((torch.ones(2), torch.ones(2)), True),
        ((torch.rand(2), torch.rand(2)), False),
        (([torch.ones(2) for _ in range(2)], [torch.ones(2) for _ in range(2)]), True),
        (([torch.rand(2) for _ in range(2)], [torch.rand(2) for _ in range(2)]), False),
        (({f"{i}": torch.ones(2) for i in range(2)}, {f"{i}": torch.ones(2) for i in range(2)}), True),
        (({f"{i}": torch.rand(2) for i in range(2)}, {f"{i}": torch.rand(2) for i in range(2)}), False),
    ],
)
def test_recursive_allclose(inputs, expected):
    """Test the recursive allclose works as expected."""
    res = _allclose_recursive(*inputs)
    assert res == expected


def _reference_topk(x, dim, k):
    x = x.cpu().numpy()
    one_hot = np.zeros((x.shape[0], x.shape[1]), dtype=int)
    if dim == 1:
        for i in range(x.shape[0]):
            one_hot[i, np.argsort(x[i, :], kind="stable")[::-1][:k]] = 1
        return one_hot
    for i in range(x.shape[1]):
        one_hot[np.argsort(x[:, i], kind="stable")[::-1][:k], i] = 1
    return one_hot


@pytest.mark.parametrize("dtype", [torch.half, torch.float, torch.double])
@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("dim", [0, 1])
def test_custom_topk(dtype, k, dim):
    """Test custom topk implementation."""
    x = torch.randn(100, 10, dtype=dtype)
    top_k = select_topk(x, dim=dim, topk=k)
    assert top_k.shape == (100, 10)
    assert top_k.dtype == torch.int
    ref = _reference_topk(x, dim=dim, k=k)
    assert torch.allclose(top_k, torch.from_numpy(ref).to(torch.int))


def test_safe_divide():
    """Test that _safe_divide works correctly and doesn't have race conditions."""
    from torchmetrics.utilities.compute import _safe_divide

    # Test basic functionality
    num = torch.tensor([1.0, 2.0, 3.0])
    denom = torch.tensor([0.0, 1.0, 2.0])
    result = _safe_divide(num, denom)
    expected = torch.tensor([0.0, 2.0, 1.5])
    assert torch.allclose(result, expected)

    # Test custom zero_division value
    result = _safe_divide(num, denom, zero_division=99.0)
    expected_custom = torch.tensor([99.0, 2.0, 1.5])
    assert torch.allclose(result, expected_custom)

    # Test that result is on the same device as input
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        num_dev = torch.tensor([1.0, 2.0, 3.0], device=device)
        denom_dev = torch.tensor([0.0, 1.0, 2.0], device=device)
        result = _safe_divide(num_dev, denom_dev)
        assert result.device.type == device, f"Result not on correct device: {result.device}"
        expected_dev = torch.tensor([0.0, 2.0, 1.5], device=device)
        assert torch.allclose(result, expected_dev)


def test_import_torchmetrics_does_not_import_matplotlib():
    """Test that importing torchmetrics does not eagerly import matplotlib or scienceplots."""
    code = (
        "import sys\n"
        "import torch\n"
        "import torchmetrics\n"
        "assert 'torchmetrics.utilities.plot' in sys.modules\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'\n"
        "assert 'scienceplots' not in sys.modules, 'scienceplots was eagerly imported'\n"
    )
    if _MATPLOTLIB_AVAILABLE:
        code += (
            "from torchmetrics.utilities.plot import plot_confusion_matrix, plot_curve, plot_single_or_multi_val\n"
            "fig1, _ = plot_single_or_multi_val(torch.tensor(0.5))\n"
            "assert 'matplotlib.pyplot' in sys.modules\n"
            "fig2, _ = plot_confusion_matrix(torch.tensor([[2, 1], [0, 3]]))\n"
            "fig3, _ = plot_curve((torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])))\n"
            "import matplotlib.pyplot as plt\n"
            "for fig in (fig1, fig2, fig3):\n"
            "    plt.close(fig)\n"
        )
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)  # noqa: S603
    assert result.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


@pytest.mark.skipif(not _MATPLOTLIB_AVAILABLE, reason="matplotlib not available")
def test_trim_axs():
    """Test that trim_axs trims extra axes from arrays and keeps single Axes intact."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2)
    trimmed = trim_axs(axs, 3)
    assert len(trimmed) == 3
    assert len(fig.axes) == 3
    plt.close(fig)

    fig_single, ax_single = plt.subplots(1, 1)
    assert trim_axs(ax_single, 1) is ax_single
    plt.close(fig_single)


@pytest.mark.skipif(not _MATPLOTLIB_AVAILABLE, reason="matplotlib not available")
def test_style_change_reusable():
    """Test that style_change works both as a reusable decorator and as a context manager."""
    import matplotlib.pyplot as plt

    original_linewidth = plt.rcParams["lines.linewidth"]

    @style_change({"lines.linewidth": 4.25})
    def _get_linewidth():
        return plt.rcParams["lines.linewidth"]

    assert _get_linewidth() == 4.25
    assert plt.rcParams["lines.linewidth"] == original_linewidth
    assert _get_linewidth() == 4.25
    assert plt.rcParams["lines.linewidth"] == original_linewidth

    with style_change({"lines.linewidth": 3.5}):
        assert plt.rcParams["lines.linewidth"] == 3.5
    assert plt.rcParams["lines.linewidth"] == original_linewidth


def test_plot_helpers_without_matplotlib(monkeypatch):
    """Test lazy plot helpers fall back cleanly when matplotlib is unavailable."""
    import torchmetrics.utilities.plot as plot_mod

    monkeypatch.setattr(plot_mod, "_MATPLOTLIB_AVAILABLE", False)
    with style_change(["default"]):
        pass
    assert plot_mod._get_ax_type() is object
    sentinel = object()
    assert trim_axs(sentinel, 1) is sentinel
    with pytest.raises(ModuleNotFoundError, match="Plot function expects `matplotlib` to be installed"):
        plot_mod.plot_single_or_multi_val(torch.tensor(0.5))
