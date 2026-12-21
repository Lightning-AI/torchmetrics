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
import torch

from torchmetrics.functional.retrieval import (
    retrieval_auroc,
    retrieval_average_precision,
    retrieval_fall_out,
    retrieval_hit_rate,
    retrieval_normalized_dcg,
    retrieval_precision,
    retrieval_precision_recall_curve,
    retrieval_r_precision,
    retrieval_recall,
    retrieval_reciprocal_rank,
)


def test_retrieval_metrics_ignore_order_of_tied_scores():
    """See issue: https://github.com/Lightning-AI/torchmetrics/issues/3799."""
    preds = torch.tensor([0.5, 0.5, 0.5, 0.2])
    target = torch.tensor([0, 0, 1, 1])
    permutations = ([0, 1, 2, 3], [2, 0, 1, 3], [1, 2, 0, 3], [2, 1, 0, 3])

    reference = None
    for perm in permutations:
        ranked_preds, ranked_target = preds[perm], target[perm]
        precision, recall, _ = retrieval_precision_recall_curve(ranked_preds, ranked_target, max_k=3)
        values = torch.stack([
            retrieval_average_precision(ranked_preds, ranked_target),
            retrieval_reciprocal_rank(ranked_preds, ranked_target),
            retrieval_precision(ranked_preds, ranked_target, top_k=1),
            retrieval_recall(ranked_preds, ranked_target, top_k=2),
            retrieval_hit_rate(ranked_preds, ranked_target, top_k=1),
            retrieval_fall_out(ranked_preds, ranked_target, top_k=1),
            retrieval_r_precision(ranked_preds, ranked_target),
            retrieval_auroc(ranked_preds, ranked_target, top_k=2),
            retrieval_normalized_dcg(ranked_preds, ranked_target),
            precision[0],
            recall[1],
        ])
        if reference is None:
            reference = values
        else:
            assert torch.allclose(values, reference)

    assert reference is not None
    assert torch.allclose(reference[0], torch.tensor(5.0 / 9.0))
    assert torch.allclose(reference[1], torch.tensor(11.0 / 18.0))
    assert torch.allclose(reference[2], torch.tensor(1.0 / 3.0))
