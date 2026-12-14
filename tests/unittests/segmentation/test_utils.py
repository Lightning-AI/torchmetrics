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
from monai.metrics.utils import get_code_to_measure_table
from monai.metrics.utils import get_edge_surface_distance as monai_get_edge_surface_distance
from monai.metrics.utils import get_mask_edges as monai_get_mask_edges
from monai.metrics.utils import get_surface_distance as monai_get_surface_distance
from scipy.ndimage import binary_erosion as scibinary_erosion
from scipy.ndimage import distance_transform_cdt as scidistance_transform_cdt
from scipy.ndimage import distance_transform_edt as scidistance_transform_edt
from scipy.ndimage import generate_binary_structure as scigenerate_binary_structure

from torchmetrics.functional.segmentation.utils import (
    binary_erosion,
    distance_transform,
    edge_surface_distance,
    generate_binary_structure,
    get_neighbour_tables,
    mask_edges,
    surface_distance,
)


@pytest.mark.parametrize("rank", [2, 3, 4])
@pytest.mark.parametrize("connectivity", [1, 2, 3])
def test_generate_binary_structure(rank, connectivity):
    """Test the generate binary structure function."""
    structure = generate_binary_structure(rank, connectivity)
    scistucture = scigenerate_binary_structure(rank, connectivity)
    assert torch.allclose(structure, torch.from_numpy(scistucture))


@pytest.mark.parametrize(
    "case",
    [
        torch.ones(3, 1),
        torch.ones(5, 1),
        torch.ones(3, 3),
        torch.tensor([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ]),
        torch.tensor([
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]),
        torch.tensor([
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ]),
        torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 1, 0, 1], [0, 1, 1, 1, 0], [0, 1, 1, 1, 1]]),
        torch.randint(2, (5, 5)),
        torch.randint(2, (20, 20)),
        torch.ones(5, 5, 5),
        torch.randint(2, (5, 5, 5)),
        torch.randint(2, (20, 20, 20)),
    ],
)
@pytest.mark.parametrize("border_value", [0, 1])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_binary_erosion(case, border_value, device):
    """Test the binary erosion function.

    Cases taken from:
    https://github.com/scipy/scipy/blob/v1.11.1/scipy/ndimage/tests/test_morphology.py

    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available.")
    scierosion = scibinary_erosion(case, border_value=border_value)
    erosion = binary_erosion(case.unsqueeze(0).unsqueeze(0).to(device), border_value=border_value)
    assert torch.allclose(erosion.cpu(), torch.from_numpy(scierosion).byte())


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        (([0, 1, 2, 3],), TypeError, "Expected argument `image` to be of type Tensor.*"),
        ((torch.ones(3, 3),), ValueError, "Expected argument `image` to be of rank 4 or 5 but.*"),
        ((torch.randint(3, (1, 1, 5, 5)),), ValueError, "Input x should be binarized"),
    ],
)
def test_binary_erosion_error(arguments, error, match):
    """Test that binary erosion raises an error when the input is not binary."""
    with pytest.raises(error, match=match):
        binary_erosion(*arguments)


@pytest.mark.parametrize(
    "case",
    [
        torch.tensor([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ]),
        torch.tensor([
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]),
        torch.tensor([
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ]),
    ],
)
@pytest.mark.parametrize("metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_distance_transform(case, metric, device):
    """Test the distance transform function.

    Cases taken from:
    https://github.com/scipy/scipy/blob/v1.11.1/scipy/ndimage/tests/test_morphology.py

    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available.")
    distance = distance_transform(case.to(device), metric=metric)
    if metric == "euclidean":
        scidistance = scidistance_transform_edt(case)
    else:
        scidistance = scidistance_transform_cdt(case, metric=metric)
    assert torch.allclose(distance.cpu(), torch.from_numpy(scidistance).to(distance.dtype))


@pytest.mark.parametrize("metric", ["euclidean", "chessboard", "taxicab"])
def test_distance_transform_non_square_input(metric):
    """Check that non-square inputs with height > width are handled correctly."""
    case = torch.randint(0, 2, (11, 10))

    distance = distance_transform(case, metric=metric)
    if metric == "euclidean":
        scidistance = scidistance_transform_edt(case)
    else:
        scidistance = scidistance_transform_cdt(case, metric=metric)

    assert torch.allclose(distance, torch.from_numpy(scidistance).to(distance.dtype))


@pytest.mark.parametrize("metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("engine", ["pytorch", "scipy"])
def test_distance_transform_3d(metric, engine):
    """Check that 3D binary inputs are supported across both engines."""
    torch.manual_seed(0)
    case = torch.randint(0, 2, (10, 8, 6))
    distance = distance_transform(case, metric=metric, engine=engine)
    assert isinstance(distance, torch.Tensor)
    assert distance.dtype == torch.float32
    assert distance.shape == case.shape

    if metric == "euclidean":
        scidistance = scidistance_transform_edt(case)
    else:
        scidistance = scidistance_transform_cdt(case, metric=metric)
    assert torch.allclose(distance, torch.from_numpy(scidistance).to(distance.dtype))

    if metric == "euclidean":
        spacing = [1.0, 2.0, 0.5]
        distance_sp = distance_transform(case, sampling=spacing, metric=metric, engine=engine)
        distance_sp_tensor = distance_transform(case, sampling=torch.tensor(spacing), metric=metric, engine=engine)
        scidistance_sp = scidistance_transform_edt(case, sampling=spacing)
        assert torch.allclose(distance_sp, torch.from_numpy(scidistance_sp).to(distance_sp.dtype))
        assert torch.allclose(distance_sp_tensor, torch.from_numpy(scidistance_sp).to(distance_sp_tensor.dtype))


@pytest.mark.parametrize("metric", ["euclidean", "chessboard", "taxicab"])
def test_distance_transform_scipy_engine_and_errors(metric):
    """Check that the scipy engine returns a tensor and validates non-unit sampling."""
    res = distance_transform(torch.ones(5, 5), metric=metric, engine="scipy")
    assert isinstance(res, torch.Tensor)
    assert res.shape == (5, 5)
    assert res.dtype == torch.float32

    if metric != "euclidean":
        with pytest.raises(ValueError, match="does not support non-unit `sampling`"):
            distance_transform(torch.ones(5, 5), sampling=[1.0, 2.0], metric=metric, engine="scipy")

    with pytest.raises(ValueError, match="Expected argument `sampling` to have length 2"):
        distance_transform(torch.ones(5, 5), sampling=[1.0, 2.0, 3.0], metric=metric)

    with pytest.raises(ValueError, match="Expected all elements of `sampling` to be positive"):
        distance_transform(torch.ones(5, 5), sampling=[1.0, 0.0], metric=metric)


def test_distance_transform_large_2d_memory_safe():
    """Check large 2D inputs run without quadratic foreground-background allocation."""
    yy, xx = torch.meshgrid(torch.arange(512), torch.arange(512), indexing="ij")
    disk = ((yy - 256) ** 2 + (xx - 256) ** 2) <= 180**2
    distance = distance_transform(disk, metric="euclidean", engine="pytorch")
    scidistance = scidistance_transform_edt(disk)
    assert torch.allclose(distance, torch.from_numpy(scidistance).to(distance.dtype), atol=1e-4)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("spacing", [1, 2])
def test_neighbour_table(dim, spacing):
    """Test the table for surface score function."""
    spacing = dim * (spacing,)
    ref_table, ref_kernel = get_code_to_measure_table(spacing)
    table, kernel = get_neighbour_tables(spacing)

    assert torch.allclose(ref_table.float(), table)
    assert torch.allclose(ref_kernel, kernel)


@pytest.mark.parametrize(
    "cases",
    [
        (
            torch.tensor(
                [[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]], dtype=torch.bool
            ),
            torch.tensor(
                [[1, 1, 1, 1, 0], [1, 0, 0, 1, 0], [1, 0, 0, 1, 0], [1, 0, 0, 1, 0], [1, 1, 1, 1, 0]], dtype=torch.bool
            ),
        ),
        (torch.randint(0, 2, (5, 5), dtype=torch.bool), torch.randint(0, 2, (5, 5), dtype=torch.bool)),
        (torch.randint(0, 2, (50, 50), dtype=torch.bool), torch.randint(0, 2, (50, 50), dtype=torch.bool)),
    ],
)
@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("spacing", [1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_surface_distance(cases, distance_metric, spacing, device):
    """Test the surface distance function."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available.")
    if spacing != 1 and distance_metric != "euclidean":
        pytest.skip("Only euclidean distance is supported for spacing != 1 in reference")
    preds, target = cases
    spacing = 2 * [spacing]
    res = surface_distance(preds.to(device), target.to(device), distance_metric=distance_metric, spacing=spacing)
    reference_res = monai_get_surface_distance(
        preds.numpy(), target.numpy(), distance_metric=distance_metric, spacing=spacing
    )
    assert torch.allclose(res.cpu(), torch.from_numpy(reference_res).to(res.dtype))


@pytest.mark.parametrize(
    "cases",
    [
        (torch.randint(0, 2, (5, 5), dtype=torch.bool), torch.randint(0, 2, (5, 5), dtype=torch.bool)),
        (torch.randint(0, 2, (50, 50), dtype=torch.bool), torch.randint(0, 2, (50, 50), dtype=torch.bool)),
        (torch.randint(0, 2, (50, 50, 50), dtype=torch.bool), torch.randint(0, 2, (50, 50, 50), dtype=torch.bool)),
    ],
)
@pytest.mark.parametrize("spacing", [None, 1, 2])
@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mask_edges(cases, spacing, crop, device):
    """Test the mask edges function."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available.")
    preds, target = cases
    if spacing is not None:
        spacing = preds.ndim * (spacing,)
    res = mask_edges(preds.to(device), target.to(device), spacing=spacing, crop=crop)
    reference_res = monai_get_mask_edges(preds, target, spacing=spacing, crop=crop)

    for r1, r2 in zip(res, reference_res):
        # monai>=1.5 returns tensors for tensor inputs, older versions return numpy arrays
        assert torch.allclose(r1.cpu().float(), torch.as_tensor(r2).float())


@pytest.mark.parametrize(
    "cases",
    [
        (
            torch.tensor(
                [[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]], dtype=torch.bool
            ),
            torch.tensor(
                [[1, 1, 1, 1, 0], [1, 0, 0, 1, 0], [1, 0, 0, 1, 0], [1, 0, 0, 1, 0], [1, 1, 1, 1, 0]], dtype=torch.bool
            ),
        ),
        (torch.randint(0, 2, (5, 5), dtype=torch.bool), torch.randint(0, 2, (5, 5), dtype=torch.bool)),
        (torch.randint(0, 2, (50, 50), dtype=torch.bool), torch.randint(0, 2, (50, 50), dtype=torch.bool)),
    ],
)
@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("spacing", [None, 1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_edge_surface_distance(cases, distance_metric, symmetric, spacing, device):
    """Test the edge surface distance function."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available.")
    if spacing == 2 and distance_metric != "euclidean":
        pytest.skip("Only euclidean distance is supported for spacing != 1 in reference")
    preds, target = cases
    if spacing is not None:
        spacing = preds.ndim * [spacing]

    res = edge_surface_distance(
        preds.to(device), target.to(device), spacing=spacing, distance_metric=distance_metric, symmetric=symmetric
    )
    _, reference_res, _ = monai_get_edge_surface_distance(
        preds,
        target,
        spacing=tuple(spacing) if spacing is not None else spacing,
        distance_metric=distance_metric,
        symmetric=symmetric,
    )

    if symmetric:
        assert torch.allclose(res[0].cpu(), reference_res[0].to(res[0].dtype))
        assert torch.allclose(res[1].cpu(), reference_res[1].to(res[1].dtype))
    else:
        assert torch.allclose(res.cpu(), reference_res[0].to(res.dtype))


@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_surface_and_edge_distance_3d(distance_metric, symmetric):
    """Check surface_distance and edge_surface_distance on 3D binary volumes."""
    torch.manual_seed(0)
    preds = torch.randint(0, 2, (12, 10, 8), dtype=torch.bool)
    target = torch.randint(0, 2, (12, 10, 8), dtype=torch.bool)
    spacing = [1.0, 2.0, 0.5] if distance_metric == "euclidean" else None

    res = edge_surface_distance(preds, target, spacing=spacing, distance_metric=distance_metric, symmetric=symmetric)
    _, reference_res, _ = monai_get_edge_surface_distance(
        preds,
        target,
        spacing=tuple(spacing) if spacing is not None else None,
        distance_metric=distance_metric,
        symmetric=symmetric,
    )

    if symmetric:
        assert torch.allclose(res[0], reference_res[0].to(res[0].dtype))
        assert torch.allclose(res[1], reference_res[1].to(res[1].dtype))
    else:
        assert torch.allclose(res, reference_res[0].to(res.dtype))

    s_res = surface_distance(preds, target, distance_metric=distance_metric, spacing=spacing)
    s_ref = monai_get_surface_distance(preds.numpy(), target.numpy(), distance_metric=distance_metric, spacing=spacing)
    assert torch.allclose(s_res, torch.from_numpy(s_ref).to(s_res.dtype))
