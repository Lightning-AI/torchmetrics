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
import math
from typing import Optional

import torch
from torch import Tensor

from torchmetrics.functional.classification.auroc import binary_auroc


def _score_tie_groups(preds: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Group documents by score, from highest score to lowest.

    Returns:
        Unique scores in descending order, document counts per score, and relevant-document counts per score.

    """
    scores, inverse, counts = torch.unique(-preds, return_inverse=True, return_counts=True)
    relevant = torch.zeros_like(counts, dtype=torch.float32)
    relevant.scatter_add_(0, inverse, target.to(dtype=torch.float32))
    return -scores, counts, relevant


def _log_comb(n: int, k: int) -> float:
    """Return ``log(C(n, k))``, or ``-inf`` when the combination is empty."""
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _hypergeom_prob(n: int, successes: int, draws: int, observed: int) -> float:
    """Probability of drawing ``observed`` successes in ``draws`` items from ``n`` documents."""
    failures = n - successes
    if observed < 0 or observed > successes or (draws - observed) < 0 or (draws - observed) > failures:
        return 0.0
    log_prob = _log_comb(successes, observed) + _log_comb(failures, draws - observed) - _log_comb(n, draws)
    return math.exp(log_prob)


def _expected_relevant_at_k(counts: Tensor, relevant: Tensor, k: int) -> float:
    """Expected number of relevant documents in the top ``k`` under a random order of tied scores."""
    taken = 0
    total = 0.0
    for group_size, group_relevant in zip(counts.tolist(), relevant.tolist()):
        if taken >= k:
            break
        size = int(group_size)
        need = min(size, k - taken)
        total += float(group_relevant) * (need / size)
        taken += need
    return total


def _expected_hit_rate_at_k(counts: Tensor, relevant: Tensor, k: int) -> float:
    """Expected hit rate at ``k`` under a random order of tied scores."""
    miss = 1.0
    taken = 0
    for group_size, group_relevant in zip(counts.tolist(), relevant.tolist()):
        if taken >= k:
            break
        size = int(group_size)
        hits = round(float(group_relevant))
        need = min(size, k - taken)
        misses = size - hits
        if misses < need:
            return 1.0
        miss *= math.exp(_log_comb(misses, need) - _log_comb(size, need))
        taken += need
        if need < size:
            break
    return 1.0 - miss


def _expected_reciprocal_rank(counts: Tensor, relevant: Tensor, k: int) -> float:
    """Expected reciprocal rank under a random order of tied scores."""
    start = 0
    survival = 1.0
    expected = 0.0
    for group_size, group_relevant in zip(counts.tolist(), relevant.tolist()):
        if start >= k or survival == 0.0:
            break
        size = int(group_size)
        hits = round(float(group_relevant))
        misses = size - hits
        limit = min(size, k - start)
        for offset in range(1, limit + 1):
            if misses < offset - 1:
                break
            prefix = 1.0
            for step in range(offset - 1):
                prefix *= (misses - step) / (size - step)
            expected += survival * prefix * (hits / (size - (offset - 1))) * (1.0 / (start + offset))
        if misses < limit:
            survival = 0.0
        else:
            survival *= math.exp(_log_comb(misses, limit) - _log_comb(size, limit))
        start += limit
    return expected


def _precision_sum_for_group(size: int, hits: float, relevant_before: float, rank_before: int) -> float:
    """Expected sum of precision values at relevant ranks inside one tie group."""
    total = 0.0
    for offset in range(1, size + 1):
        if size == 1:
            expected_hits_and_rank = (hits / size) * (relevant_before + 1.0)
        else:
            expected_hits_and_rank = (hits / size) * (relevant_before + 1.0 + (offset - 1) * (hits - 1.0) / (size - 1))
        total += expected_hits_and_rank / (rank_before + offset)
    return total


def _expected_average_precision(counts: Tensor, relevant: Tensor, k: int) -> float:
    """Expected average precision under a random order of tied scores.

    Matches the existing definition: the mean of precision values at ranks of relevant documents inside the top ``k``,
    or ``0`` when that slice contains no relevant document.

    """
    ranked = min(k, int(counts.sum().item()))
    relevant_before = 0.0
    rank_before = 0
    precision_sum = 0.0
    for group_size, group_relevant in zip(counts.tolist(), relevant.tolist()):
        if rank_before >= ranked:
            break
        size = int(group_size)
        hits = float(group_relevant)
        if rank_before + size <= ranked:
            precision_sum += _precision_sum_for_group(size, hits, relevant_before, rank_before)
            relevant_before += hits
            rank_before += size
            continue
        draw = ranked - rank_before
        expected = 0.0
        hits_int = round(hits)
        for observed in range(draw + 1):
            prob = _hypergeom_prob(size, hits_int, draw, observed)
            retrieved = relevant_before + observed
            if prob == 0.0 or retrieved == 0.0:
                continue
            cut_sum = _precision_sum_for_group(draw, float(observed), relevant_before, rank_before)
            expected += prob * (precision_sum + cut_sum) / retrieved
        return expected
    if relevant_before == 0.0:
        return 0.0
    return precision_sum / relevant_before


def _labels_for_group(size: int, hits: int, device: torch.device) -> Tensor:
    """Build a binary label vector with ``hits`` relevant documents."""
    labels = torch.zeros(size, dtype=torch.long, device=device)
    if hits:
        labels[:hits] = 1
    return labels


def _auroc_or_zero(preds: Tensor, target: Tensor, max_fpr: Optional[float]) -> Tensor:
    """Compute binary AUROC, or ``0`` when the slice does not contain both classes."""
    if (0 not in target) or (1 not in target):
        return preds.new_zeros(())
    return binary_auroc(preds, target.int(), max_fpr=max_fpr)


def _expected_auroc_at_k(preds: Tensor, target: Tensor, top_k: int, max_fpr: Optional[float]) -> Tensor:
    """Expected retrieval AUROC at ``k`` under a random selection from a tied cutoff group."""
    scores, counts, relevant = _score_tie_groups(preds, target)
    limit = min(top_k, preds.shape[-1])
    prefix_preds: list[Tensor] = []
    prefix_target: list[Tensor] = []
    taken = 0
    for score, group_size, group_relevant in zip(scores, counts.tolist(), relevant.tolist()):
        size = int(group_size)
        hits = round(float(group_relevant))
        if taken + size <= limit:
            prefix_preds.append(score.repeat(size))
            prefix_target.append(_labels_for_group(size, hits, preds.device))
            taken += size
            continue
        draw = limit - taken
        expected = preds.new_zeros(())
        for observed in range(draw + 1):
            prob = _hypergeom_prob(size, hits, draw, observed)
            if prob == 0.0:
                continue
            slice_preds = torch.cat([*prefix_preds, score.repeat(draw)])
            slice_target = torch.cat([*prefix_target, _labels_for_group(draw, observed, preds.device)])
            expected = expected + prob * _auroc_or_zero(slice_preds, slice_target, max_fpr)
        return expected
    slice_preds = torch.cat(prefix_preds)
    slice_target = torch.cat(prefix_target)
    return _auroc_or_zero(slice_preds, slice_target, max_fpr)
