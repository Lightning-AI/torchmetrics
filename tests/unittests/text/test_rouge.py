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

import random
import re
from collections.abc import Sequence
from functools import partial
from typing import Callable, Union

import pytest
import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.text.rouge import _backtracked_lcs, _lcs, _lcs_masks, _lcs_rows, _union_lcs, rouge_score
from torchmetrics.text.rouge import ROUGEScore
from torchmetrics.utilities.imports import _NLTK_AVAILABLE, _ROUGE_SCORE_AVAILABLE
from unittests._helpers import skip_on_connection_issues
from unittests.text._helpers import TextTester
from unittests.text._inputs import _Input, _inputs_multiple_references, _inputs_single_sentence_single_reference

if _ROUGE_SCORE_AVAILABLE:
    from rouge_score.rouge_scorer import RougeScorer
    from rouge_score.scoring import BootstrapAggregator
else:
    RougeScorer, BootstrapAggregator = object, object

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL", "rougeLsum")


# Some randomly adjusted input from CNN/DailyMail dataset which brakes the test
_preds = "A lawyer says him .\nMoschetto, 54 and prosecutors say .\nAuthority abc Moschetto  ."
_target = "A trainer said her and Moschetto, 54s or weapons say . \nAuthorities Moschetto of ."
_inputs_summarization = _Input(preds=_preds, target=_target)


def _reference_rouge_score(
    preds: Union[str, Sequence[str]],
    target: Union[str, Sequence[Union[str, Sequence[str]]]],
    use_stemmer: bool,
    rouge_level: str,
    metric: str,
    accumulate: Literal["avg", "best", None],
) -> Tensor:
    """Evaluate rouge scores from rouge-score package for baseline evaluation."""
    if isinstance(target, list) and all(isinstance(tgt, str) for tgt in target):
        target = [target] if isinstance(preds, str) else [[tgt] for tgt in target]

    if isinstance(preds, str) and accumulate:
        preds = [preds]

    if isinstance(target, str) and accumulate:
        target = [[target]]

    scorer = RougeScorer(ROUGE_KEYS, use_stemmer=use_stemmer)
    if not accumulate:
        rs_scores = scorer.score(target, preds)
        rs_result = getattr(rs_scores[rouge_level], metric)
        return torch.tensor(rs_result, dtype=torch.float)

    aggregator = BootstrapAggregator()

    for target_raw, pred_raw in zip(target, preds):
        list_results = [scorer.score(tgt, pred_raw) for tgt in target_raw]
        aggregator_avg = BootstrapAggregator()

        if accumulate == "best":
            scores = {}
            for rouge_key in list_results[0]:
                all_fmeasure = torch.tensor([v[rouge_key].fmeasure for v in list_results])
                highest_idx = torch.argmax(all_fmeasure).item()
                scores[rouge_key] = list_results[highest_idx][rouge_key]
            aggregator.add_scores(scores)
        elif accumulate == "avg":
            for _score in list_results:
                aggregator_avg.add_scores(_score)
            _score = {rouge_key: scores.mid for rouge_key, scores in aggregator_avg.aggregate().items()}
            aggregator.add_scores(_score)
        else:
            raise ValueError(f"Got unknown accumulate value {accumulate}. Expected to be one of ['best', 'avg']")

    rs_scores = aggregator.aggregate()
    rs_result = getattr(rs_scores[rouge_level].mid, metric)
    return torch.tensor(rs_result, dtype=torch.float)


@pytest.mark.skipif(not _NLTK_AVAILABLE, reason="metric requires nltk")
@pytest.mark.parametrize(
    ("pl_rouge_metric_key", "use_stemmer"),
    [
        ("rouge1_precision", True),
        ("rouge1_recall", True),
        ("rouge1_fmeasure", False),
        ("rouge2_precision", False),
        ("rouge2_recall", True),
        ("rouge2_fmeasure", True),
        ("rougeL_precision", False),
        ("rougeL_recall", False),
        ("rougeL_fmeasure", True),
        ("rougeLsum_precision", True),
        ("rougeLsum_recall", False),
        ("rougeLsum_fmeasure", False),
    ],
)
@pytest.mark.parametrize(
    ("preds", "targets"),
    [
        (_inputs_multiple_references.preds, _inputs_multiple_references.target),
    ],
)
@pytest.mark.parametrize("accumulate", ["avg", "best"])
class TestROUGEScore(TextTester):
    """Test class for `ROUGEScore` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    @skip_on_connection_issues(reason="could not download nltk relevant data")
    def test_rouge_score_class(self, ddp, preds, targets, pl_rouge_metric_key, use_stemmer, accumulate):
        """Test class implementation of metric."""
        metric_args = {"use_stemmer": use_stemmer, "accumulate": accumulate}
        rouge_level, metric = pl_rouge_metric_key.split("_")
        rouge_metric = partial(
            _reference_rouge_score,
            use_stemmer=use_stemmer,
            rouge_level=rouge_level,
            metric=metric,
            accumulate=accumulate,
        )
        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            targets=targets,
            metric_class=ROUGEScore,
            reference_metric=rouge_metric,
            metric_args=metric_args,
            key=pl_rouge_metric_key,
        )

    @skip_on_connection_issues(reason="could not download nltk relevant data")
    def test_rouge_score_functional(self, preds, targets, pl_rouge_metric_key, use_stemmer, accumulate):
        """Test functional implementation of metric."""
        metric_args = {"use_stemmer": use_stemmer, "accumulate": accumulate}

        rouge_level, metric = pl_rouge_metric_key.split("_")
        rouge_metric = partial(
            _reference_rouge_score,
            use_stemmer=use_stemmer,
            rouge_level=rouge_level,
            metric=metric,
            accumulate=accumulate,
        )
        self.run_functional_metric_test(
            preds,
            targets,
            metric_functional=rouge_score,
            reference_metric=rouge_metric,
            metric_args=metric_args,
            key=pl_rouge_metric_key,
        )


@pytest.mark.parametrize(
    ("pred", "target", "expected"),
    [
        ([], [], 0),
        ([], ["a"], 0),
        (["a", "b"], ["a", "b"], 2),
        (["ab", "c"], ["a", "bc"], 0),
        (["a", "b", "c"], ["c", "b", "a"], 1),
        (["a", "a", "a"], ["a"], 1),
        (("red", "blue", "green"), ("red", "green"), 2),
        (["a", "b"] * 65, ["b", "a"] * 65, 129),
    ],
)
def test_lcs_length(pred, target, expected):
    """Check the LCS length in both input orders."""
    assert _lcs(pred, target) == expected
    assert _lcs(target, pred) == expected


def test_lcs_full_table():
    """Check that rows represent target prefixes and columns represent prediction prefixes."""
    table = _lcs(["a", "b", "a"], ["b", "a"], return_full_table=True)
    assert table == [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 2]]


@pytest.mark.skipif(not _ROUGE_SCORE_AVAILABLE, reason="requires the rouge-score reference implementation")
def test_lcs_matches_reference():
    """Compare lengths and exact target indices with full-table DP across bit boundaries and ties."""
    from rouge_score.rouge_scorer import lcs_ind

    rng = random.Random(42)  # noqa: S311
    sizes = (0, 1, 2, 29, 30, 31, 63, 64, 65, 129)
    for m in sizes:
        for n in sizes:
            pred = rng.choices(["a", "b", "c"], k=m)
            target = rng.choices(["a", "b", "c"], k=n)
            expected = lcs_ind(target, pred)
            columns = list(_lcs_rows(_lcs_masks(target), pred))
            assert _lcs(pred, target) == len(expected)
            assert _backtracked_lcs(columns, pred, target) == expected


def test_lcs_sparse_matches():
    """Keep the original target positions when skipping masks for tokens absent from short predictions."""
    target = [str(i) for i in range(4096)]
    preds = [["4095", "3"], ["2048"]]
    assert _union_lcs(preds, target) == ["3", "2048"]


@pytest.mark.parametrize(
    ("preds", "target", "expected"),
    [
        ([], ["a"], []),
        ([["a"]], [], []),
        ([[], ["b"]], ["a"], []),
        # The first prediction can match either token. Both predictions must select the same "a".
        ([["b", "a"], ["a"]], ["a", "b"], ["a"]),
        # The first prediction matches the last "a", while the second matches the first "a".
        ([["a"], ["a", "b"]], ["a", "b", "a"], ["a", "b", "a"]),
        # Skipping the trailing prediction requires inspecting a bit beyond the first 64 positions.
        ([["a", "b", "c"]], ["x"] * 65 + ["a", "b"], ["a", "b"]),
    ],
)
def test_lcs_union_backtracking(preds, target, expected):
    """Check which target positions contribute to ROUGE-Lsum when several LCS alignments are valid."""
    assert _union_lcs(preds, target) == expected


def test_rouge_metric_raises_errors_and_warnings():
    """Test that expected warnings and errors are raised."""
    if not _NLTK_AVAILABLE:
        with pytest.raises(
            ModuleNotFoundError,
            match="ROUGE metric requires that `nltk` is installed."
            " Either as `pip install torchmetrics[text]` or `pip install nltk`.",
        ):
            ROUGEScore()


def test_rouge_metric_wrong_key_value_error():
    """Test errors are raised on wrongly provided keys."""
    key = ("rouge1", "rouge")

    with pytest.raises(ValueError, match="Got unknown rouge key rouge. Expected to be one of"):
        ROUGEScore(rouge_keys=key)

    with pytest.raises(ValueError, match="Got unknown rouge key rouge. Expected to be one of"):
        rouge_score(
            _inputs_single_sentence_single_reference.preds,
            _inputs_single_sentence_single_reference.target,
            rouge_keys=key,
            accumulate="best",
        )


@pytest.mark.parametrize(
    "pl_rouge_metric_key",
    [
        "rouge1_precision",
        "rouge1_recall",
        "rouge1_fmeasure",
        "rouge2_precision",
        "rouge2_recall",
        "rouge2_fmeasure",
        "rougeL_precision",
        "rougeL_recall",
        "rougeL_fmeasure",
        "rougeLsum_precision",
        "rougeLsum_recall",
        "rougeLsum_fmeasure",
    ],
)
@skip_on_connection_issues(reason="could not download nltk relevant data")
def test_rouge_metric_normalizer_tokenizer(pl_rouge_metric_key):
    """Test that rouge metric works for different rouge levels."""
    normalizer: Callable[[str], str] = lambda text: re.sub(r"[^a-z0-9]+", " ", text.lower())
    tokenizer: Callable[[str], Sequence[str]] = lambda text: re.split(r"\s+", text)

    rouge_level, metric = pl_rouge_metric_key.split("_")
    original_score = _reference_rouge_score(
        preds=_inputs_single_sentence_single_reference.preds,
        target=_inputs_single_sentence_single_reference.target,
        rouge_level=rouge_level,
        metric=metric,
        accumulate="best",
        use_stemmer=False,
    )

    scorer = ROUGEScore(
        normalizer=normalizer, tokenizer=tokenizer, rouge_keys=rouge_level, accumulate="best", use_stemmer=False
    )
    scorer.update(
        _inputs_single_sentence_single_reference.preds,
        _inputs_single_sentence_single_reference.target,
    )
    metrics_score = scorer.compute()

    assert torch.isclose(metrics_score[rouge_level + "_" + metric], original_score)


@pytest.mark.parametrize(
    "pl_rouge_metric_key",
    [
        "rougeL_precision",
        "rougeL_recall",
        "rougeL_fmeasure",
        "rougeLsum_precision",
        "rougeLsum_recall",
        "rougeLsum_fmeasure",
    ],
)
@pytest.mark.parametrize("use_stemmer", [False, True])
@skip_on_connection_issues(reason="could not download nltk relevant data")
def test_rouge_lsum_score(pl_rouge_metric_key, use_stemmer):
    """Specific tests to verify the correctness of Rouge-L and Rouge-LSum metric."""
    rouge_level, metric = pl_rouge_metric_key.split("_")
    original_score = _reference_rouge_score(
        preds=_inputs_summarization.preds,
        target=_inputs_summarization.target,
        rouge_level=rouge_level,
        metric=metric,
        accumulate=None,
        use_stemmer=use_stemmer,
    )

    metrics_score = rouge_score(
        _inputs_summarization.preds,
        _inputs_summarization.target,
        rouge_keys=rouge_level,
        use_stemmer=use_stemmer,
    )
    assert torch.isclose(metrics_score[rouge_level + "_" + metric], original_score)


@pytest.mark.parametrize(
    ("preds", "references", "expected_scores"),
    [
        (
            "a b c",
            ["a b c", "c b a"],
            {
                "rouge1_fmeasure": 1.0,
                "rouge1_precision": 1.0,
                "rouge1_recall": 1.0,
                "rouge2_fmeasure": 1.0,
                "rouge2_precision": 1.0,
                "rouge2_recall": 1.0,
                "rougeL_fmeasure": 1.0,
                "rougeL_precision": 1.0,
                "rougeL_recall": 1.0,
                "rougeLsum_fmeasure": 1.0,
                "rougeLsum_precision": 1.0,
                "rougeLsum_recall": 1.0,
            },
        ),
        (
            "a b c",
            ["c b a", "a b c"],
            {
                "rouge1_fmeasure": 1.0,
                "rouge1_precision": 1.0,
                "rouge1_recall": 1.0,
                "rouge2_fmeasure": 1.0,
                "rouge2_precision": 1.0,
                "rouge2_recall": 1.0,
                "rougeL_fmeasure": 1.0,
                "rougeL_precision": 1.0,
                "rougeL_recall": 1.0,
                "rougeLsum_fmeasure": 1.0,
                "rougeLsum_precision": 1.0,
                "rougeLsum_recall": 1.0,
            },
        ),
    ],
)
def test_rouge_score_accumulate_best(preds, references, expected_scores):
    """Issue: https://github.com/Lightning-AI/torchmetrics/issues/2148."""
    # Calculate ROUGE scores
    result = rouge_score(preds, references, accumulate="best")

    # Assert each expected score
    for key in expected_scores:
        assert torch.isclose(result[key], torch.tensor(expected_scores[key])), (
            f"Expected {expected_scores[key]} for {key}, but got {result[key]}"
        )
