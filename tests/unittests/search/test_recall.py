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
from typing import Optional

import numpy as np
import pytest
import torch
from torch import Tensor

from torchmetrics.functional.search import search_recall
from torchmetrics.search import SearchRecall
from unittests import BATCH_SIZE, NUM_BATCHES
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)

_NUM_ITEMS = 300
_NUM_RESULTS = 12  # columns returned per query, more than the largest k tested


def _make_search_inputs(num_items: int = _NUM_ITEMS, dim: int = 6, noise: float = 0.3) -> dict:
    """Simulate an approximate search by searching a noisy copy of the database.

    The ids of the approximate results are found with the noisy vectors, but their scores are the exact distances, as
    ANN-Benchmarks recomputes them. Rows are shuffled so that the metric has to order them by score.

    """
    database = torch.randn(num_items, dim)
    noisy_database = database + noise * torch.randn(num_items, dim)
    queries = torch.randn(NUM_BATCHES * BATCH_SIZE, dim)
    dist = torch.cdist(queries, database)
    target = dist.topk(_NUM_RESULTS, dim=-1, largest=False).indices
    preds = torch.cdist(queries, noisy_database).topk(_NUM_RESULTS, dim=-1, largest=False).indices

    shuffle = torch.rand(preds.shape).argsort(dim=-1)
    preds = preds.gather(-1, shuffle)
    target = target.gather(-1, torch.rand(target.shape).argsort(dim=-1))
    # round distances so that some items tie with the k-th neighbour
    preds_scores = dist.gather(-1, preds).mul(10).round().div(10)
    target_scores = dist.gather(-1, target).mul(10).round().div(10)

    def _batched(x: Tensor) -> Tensor:
        return x.reshape(NUM_BATCHES, BATCH_SIZE, _NUM_RESULTS)

    return {
        "preds": _batched(preds),
        "target": _batched(target),
        "preds_scores": _batched(preds_scores),
        "target_scores": _batched(target_scores),
    }


_inputs = _make_search_inputs()


def _sort_rows(ids: np.ndarray, scores: Optional[np.ndarray], similarity: bool) -> np.ndarray:
    if scores is None:
        return ids
    order = np.argsort(-scores if similarity else scores, axis=-1, kind="stable")
    return np.take_along_axis(ids, order, axis=-1)


def _reference_search_recall(
    preds: Tensor,
    target: Tensor,
    preds_scores: Optional[Tensor] = None,
    target_scores: Optional[Tensor] = None,
    k: int = 10,
    epsilon: Optional[float] = None,
    tolerance: float = 0.0,
    score_type: str = "distance",
) -> np.ndarray:
    """Reference recall@k.

    Id matching follows ``faiss.contrib.evaluation.knn_intersection_measure``. The score-based recall follows
    ``get_recall_values`` from ``ann_benchmarks/plotting/metrics.py`` (https://github.com/erikbern/ann-benchmarks),
    whose ``epsilon_threshold`` is ``d_k * (1 + epsilon)`` and ``knn_threshold`` is ``d_k + 1e-3``. For similarities
    the threshold is ``s_k - epsilon * |s_k| - tolerance``, so it relaxes for negative similarities as well.

    """
    similarity = score_type == "similarity"
    preds, target = preds.numpy(), target.numpy()
    preds_scores = preds_scores.numpy() if preds_scores is not None else None
    target_scores = target_scores.numpy() if target_scores is not None else None
    run_ids = _sort_rows(preds, preds_scores, similarity)[:, :k]
    dataset_ids = _sort_rows(target, target_scores, similarity)[:, :k]

    if epsilon is None:
        ninter = sum(np.intersect1d(run_ids[i], dataset_ids[i]).size for i in range(len(run_ids)))
        return np.asarray(ninter / dataset_ids.size)

    if similarity:
        # the same rule on similarities: s >= s_k - epsilon * |s_k| - tolerance, which also relaxes for s_k < 0
        run_scores = -np.sort(-preds_scores, axis=-1)
        dataset_scores = -np.sort(-target_scores, axis=-1)
    else:
        run_scores = np.sort(preds_scores, axis=-1)
        dataset_scores = np.sort(target_scores, axis=-1)
    recalls = np.zeros(len(run_scores))
    for i in range(len(run_scores)):
        kth = dataset_scores[i][k - 1]
        if similarity:
            t = kth - epsilon * abs(kth) - tolerance
            recalls[i] = sum(1 for s in run_scores[i][:k] if s >= t)
        else:
            t = kth * (1 + epsilon) + tolerance
            recalls[i] = sum(1 for d in run_scores[i][:k] if d <= t)
    return np.asarray(np.mean(recalls) / float(k))


class TestSearchRecall(MetricTester):
    """Test class for `SearchRecall` metric."""

    atol = 1e-6

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    @pytest.mark.parametrize("k", [1, 5, 10])
    @pytest.mark.parametrize(("epsilon", "tolerance"), [(None, 0.0), (0.0, 0.0), (0.05, 0.0), (0.0, 0.15)])
    @pytest.mark.parametrize("score_type", ["distance", "similarity"])
    def test_search_recall_class(self, ddp: bool, k: int, epsilon: Optional[float], tolerance: float, score_type: str):
        """Test class implementation of metric."""
        sign = 1 if score_type == "distance" else -1
        self.run_class_metric_test(
            ddp=ddp,
            preds=_inputs["preds"],
            target=_inputs["target"],
            metric_class=SearchRecall,
            reference_metric=partial(
                _reference_search_recall, k=k, epsilon=epsilon, tolerance=tolerance, score_type=score_type
            ),
            metric_args={"k": k, "epsilon": epsilon, "tolerance": tolerance, "score_type": score_type},
            fragment_kwargs=True,
            preds_scores=sign * _inputs["preds_scores"],
            target_scores=sign * _inputs["target_scores"],
        )

    @pytest.mark.parametrize("k", [1, 5, 10])
    @pytest.mark.parametrize(("epsilon", "tolerance"), [(None, 0.0), (0.0, 0.0), (0.05, 0.0), (0.0, 0.15)])
    @pytest.mark.parametrize("score_type", ["distance", "similarity"])
    def test_search_recall_functional(self, k: int, epsilon: Optional[float], tolerance: float, score_type: str):
        """Test functional implementation of metric."""
        sign = 1 if score_type == "distance" else -1
        self.run_functional_metric_test(
            preds=_inputs["preds"],
            target=_inputs["target"],
            metric_functional=search_recall,
            reference_metric=partial(
                _reference_search_recall, k=k, epsilon=epsilon, tolerance=tolerance, score_type=score_type
            ),
            metric_args={"k": k, "epsilon": epsilon, "tolerance": tolerance, "score_type": score_type},
            fragment_kwargs=True,
            preds_scores=sign * _inputs["preds_scores"],
            target_scores=sign * _inputs["target_scores"],
        )

    @pytest.mark.parametrize("k", [1, 5, 10])
    def test_search_recall_presorted_ids(self, k: int):
        """Without scores the rows are taken as already ordered from the closest to the farthest item."""
        self.run_functional_metric_test(
            preds=_inputs["preds"],
            target=_inputs["target"],
            metric_functional=search_recall,
            reference_metric=partial(_reference_search_recall, k=k),
            metric_args={"k": k},
        )


def test_search_recall_hand_computed():
    """Check small cases by hand, including ties, padding and duplicates."""
    target = torch.tensor([[0, 1, 2]])
    target_dist = torch.tensor([[1.0, 2.0, 3.0]])
    # item 9 ties with the 3rd exact neighbour: it is a miss by id, but a hit for the distance recall
    preds = torch.tensor([[0, 1, 9]])
    preds_dist = torch.tensor([[1.0, 2.0, 3.0]])
    assert search_recall(preds, target, k=3) == pytest.approx(2 / 3)
    assert search_recall(preds, target, k=3, preds_scores=preds_dist, target_scores=target_dist, epsilon=0) == 1
    # an item 2% beyond the 3rd neighbour needs epsilon >= 0.02
    preds_dist = torch.tensor([[1.0, 2.0, 3.06]])
    assert search_recall(preds, target, k=3, preds_scores=preds_dist, target_scores=target_dist, epsilon=0.01) == (
        pytest.approx(2 / 3)
    )
    assert search_recall(preds, target, k=3, preds_scores=preds_dist, target_scores=target_dist, epsilon=0.03) == 1
    # an absolute tolerance, as in the knn recall of ANN-Benchmarks
    preds_dist = torch.tensor([[1.0, 2.0, 3.0005]])
    assert search_recall(preds, target, k=3, preds_scores=preds_dist, target_scores=target_dist, epsilon=0) == (
        pytest.approx(2 / 3)
    )
    assert search_recall(
        preds, target, k=3, preds_scores=preds_dist, target_scores=target_dist, epsilon=0, tolerance=1e-3
    ) == pytest.approx(1)
    # -1 padding never counts, also not for the distance recall, and fewer than k results count as misses
    assert search_recall(torch.tensor([[0, -1, -1]]), target, k=3) == pytest.approx(1 / 3)
    assert search_recall(torch.tensor([[0]]), target, k=3) == pytest.approx(1 / 3)
    padded_dist = torch.tensor([[1.0, float("inf"), float("inf")]])
    assert search_recall(
        torch.tensor([[0, -1, -1]]), target, k=3, preds_scores=padded_dist, target_scores=target_dist, epsilon=0.5
    ) == pytest.approx(1 / 3)
    # a duplicated id is only counted once
    assert search_recall(torch.tensor([[0, 0, 0]]), target, k=3) == pytest.approx(1 / 3)
    # also for the distance recall, where a repeated id would otherwise pass the threshold again
    dup_kwargs = {"k": 2, "target_scores": torch.tensor([[0.1, 0.2]]), "epsilon": 0}
    dup_target = torch.tensor([[10, 20]])
    dup_preds = torch.tensor([[10, 10]])
    assert search_recall(dup_preds, dup_target, k=2) == pytest.approx(1 / 2)
    assert search_recall(dup_preds, dup_target, preds_scores=torch.tensor([[0.1, 0.1]]), **dup_kwargs) == (
        pytest.approx(1 / 2)
    )
    # only the first k results are considered, after ordering by score when scores are given
    assert search_recall(torch.tensor([[5, 0, 1]]), target, k=2) == pytest.approx(1 / 2)
    assert search_recall(
        torch.tensor([[5, 0, 1]]), target, k=2, preds_scores=torch.tensor([[9.0, 1.0, 2.0]]), target_scores=target_dist
    ) == pytest.approx(1)
    # similarities: the epsilon threshold relaxes by epsilon * |s_k|, also when s_k is negative (e.g. cosine)
    sims = torch.tensor([[-0.2, -0.5]])
    ids = torch.tensor([[0, 1]])
    kwargs = {"k": 2, "preds_scores": sims, "target_scores": sims, "score_type": "similarity"}
    assert search_recall(ids, ids, epsilon=0.05, **kwargs) == pytest.approx(1)
    # -0.52 is within 5% of |s_k| = 0.5 below s_k = -0.5, -0.53 is not
    for found, expected in [(-0.52, 1.0), (-0.53, 0.5)]:
        assert search_recall(
            torch.tensor([[0, 9]]),
            ids,
            k=2,
            preds_scores=torch.tensor([[-0.2, found]]),
            target_scores=sims,
            epsilon=0.05,
            score_type="similarity",
        ) == pytest.approx(expected)
    # positive similarities are unchanged: s >= (1 - epsilon) * s_k
    pos = torch.tensor([[0.9, 0.5]])
    for found, expected in [(0.48, 1.0), (0.47, 0.5)]:
        assert search_recall(
            torch.tensor([[0, 9]]),
            ids,
            k=2,
            preds_scores=torch.tensor([[0.9, found]]),
            target_scores=pos,
            epsilon=0.05,
            score_type="similarity",
        ) == pytest.approx(expected)
    # a 1D input is a single query
    assert search_recall(torch.tensor([0, 2, 7]), torch.tensor([0, 1, 2]), k=3) == pytest.approx(2 / 3)


def test_search_recall_class_accumulates_queries():
    """The module averages over all queries, not over batches."""
    metric = SearchRecall(k=2)
    metric.update(torch.tensor([[0, 1]]), torch.tensor([[0, 1]]))
    metric.update(torch.tensor([[0, 9], [8, 9], [8, 9]]), torch.tensor([[0, 1], [0, 1], [0, 1]]))
    assert metric.compute() == pytest.approx((2 + 1 + 0 + 0) / 8)
    assert SearchRecall(k=2).compute() == 0


@pytest.mark.parametrize(
    ("metric_args", "match"),
    [
        ({"k": 0}, "Argument `k` has to be a positive integer"),
        ({"k": 2.0}, "Argument `k` has to be a positive integer"),
        ({"k": 2, "epsilon": -0.1}, "Argument `epsilon` has to be a non-negative float"),
        ({"k": 2, "epsilon": 0.0, "tolerance": -1e-3}, "Argument `tolerance` has to be a non-negative float"),
        ({"k": 2, "tolerance": 1e-3}, "Argument `tolerance` is only used together with `epsilon`"),
        ({"k": 2, "score_type": "angular"}, "Argument `score_type` has to be either"),
    ],
)
def test_search_recall_invalid_args(metric_args: dict, match: str):
    """Test that wrong arguments raise errors."""
    with pytest.raises(ValueError, match=match):
        SearchRecall(**metric_args)
    with pytest.raises(ValueError, match=match):
        search_recall(torch.tensor([[0, 1]]), torch.tensor([[0, 1]]), **metric_args)


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        ({"preds": torch.tensor([[0.0, 1.0]])}, "Argument `preds` should be an integer tensor"),
        ({"target": torch.zeros(1, 2, 1, dtype=torch.long)}, "Argument `target` should be a 1D or 2D tensor"),
        ({"preds": torch.tensor([[0, 1], [0, 1]])}, "should have the same number of queries"),
        ({"target": torch.tensor([[0]])}, "should hold at least `k=2` exact neighbours"),
        ({"preds_scores": torch.tensor([[1.0]])}, "Argument `preds_scores` should have the same shape"),
        ({"target_scores": torch.tensor([[1, 2]])}, "Argument `target_scores` should be a floating point tensor"),
        ({"epsilon": 0.1}, "Arguments `preds_scores` and `target_scores` are required"),
    ],
)
def test_search_recall_invalid_inputs(inputs: dict, match: str):
    """Test that wrong inputs raise errors."""
    kwargs = {"preds": torch.tensor([[0, 1]]), "target": torch.tensor([[0, 1]]), "k": 2, **inputs}
    with pytest.raises(ValueError, match=match):
        search_recall(**kwargs)
