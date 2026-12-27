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
import string
from collections.abc import Sequence
from functools import partial
from typing import Callable, Union

import pytest
import torch
from torch import Tensor
from typing_extensions import Literal

from torchmetrics.functional.text.rouge import _default_normalizer, rouge_score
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


_NON_LATIN_TEXTS = [
    "आपका खाता आज बंद हो जाएगा",  # Hindi
    "നിങ്ങളുടെ അക്കൗണ്ട് ഇന്ന് ബ്ലോക്ക് ആകും",  # Malayalam
    "سيتم حظر حسابك اليوم",  # Arabic
    "\u0412\u0430\u0448 \u0430\u043a\u043a\u0430\u0443\u043d\u0442",  # Russian
    "您的账户今天将被冻结",  # Chinese
    "アカウントは今日ロックされます",  # Japanese
]


@pytest.mark.parametrize("text", _NON_LATIN_TEXTS)
def test_rouge_non_latin_identical_texts(text):
    """Identical texts in non-Latin scripts used to score 0, because only ``[a-z0-9]`` survived normalization."""
    result = rouge_score(text, text, rouge_keys=("rouge1", "rouge2", "rougeL"))
    for key in ("rouge1_fmeasure", "rouge2_fmeasure", "rougeL_fmeasure"):
        assert result[key] == pytest.approx(1.0), key


def test_rouge_non_latin_shared_english_word():
    """Two different texts that share only an embedded English word used to score 1."""
    result = rouge_score("आपका KYC आज बंद", "मौसम KYC अच्छा रहेगा", rouge_keys=("rouge1", "rougeL"))
    assert result["rouge1_fmeasure"] < 0.5
    assert result["rougeL_fmeasure"] < 0.5


def test_rouge_non_latin_partial_overlap():
    """Partial overlap in Devanagari gets a score between 0 and 1."""
    result = rouge_score("आपका खाता आज बंद हो जाएगा", "आपका खाता कल बंद होगा", rouge_keys="rouge1")
    assert 0.0 < result["rouge1_fmeasure"] < 1.0


def test_rouge_non_latin_class_interface():
    """The module interface uses the same default normalizer."""
    result = ROUGEScore(rouge_keys="rouge1")("您的账户今天将被冻结", "您的账户今天将被冻结")
    assert result["rouge1_fmeasure"] == pytest.approx(1.0)


def test_rouge_custom_tokenizer_receives_non_latin_text():
    """A custom tokenizer is applied after the default normalizer, which used to remove all non-Latin text."""
    result = rouge_score(
        "您的账户今天将被冻结",
        "您的账户今天将被冻结",
        rouge_keys="rouge1",
        tokenizer=lambda text: list(text.replace(" ", "")),
    )
    assert result["rouge1_fmeasure"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("composed", "decomposed"),
    [
        ("caf\u00e9 au lait", "cafe\u0301 au lait"),
        ("\u0d15\u0d4a\u0d32\u0d4d\u0d32\u0d02", "\u0d15\u0d46\u0d3e\u0d32\u0d4d\u0d32\u0d02"),
    ],
)
def test_rouge_composed_and_decomposed_text_match(composed, decomposed):
    """Text is normalized to NFC, so composed and decomposed spellings of the same word match."""
    assert rouge_score(composed, decomposed, rouge_keys="rouge1")["rouge1_fmeasure"] == pytest.approx(1.0)


def test_rouge_default_normalizer_scripts():
    """Combining marks and ZWNJ/ZWJ stay inside words, and Han characters and kana are separated by spaces."""
    assert _default_normalizer("मुझे क्या").split() == ["मुझे", "क्या"]
    # "I want to go" in Persian, with a ZWNJ inside the first word
    persian = [
        "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",
        "\u0628\u0631\u0648\u0645",
    ]
    assert _default_normalizer(" ".join(persian)).split() == persian
    assert _default_normalizer("您的账户").split() == ["您", "的", "账", "户"]
    assert _default_normalizer("\u200c a").split() == ["a"]


def test_rouge_emoji_are_not_words():
    """Different emoji used to match, because the invisible variation selector after them was kept as a word."""
    result = rouge_score("rain \u2600\ufe0f", "train \u2708\ufe0f", rouge_keys="rouge1")
    assert result["rouge1_fmeasure"] == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\u2600\ufe0f", []),  # sun
        ("\u2600\ufe0fhello\u2600\ufe0f", ["hello"]),
        ("press 1\ufe0f\u20e3 now", ["press", "1", "now"]),  # keycap digit
        ("\u2764\ufe0f\u200d\U0001f525 hot", ["hot"]),  # emoji joined with a ZWJ
        ("a \u25cc\u0301 b", ["a", "b"]),  # accent on a symbol
        ("\u845b\U000e0100\u57ce", ["\u845b", "\u57ce"]),  # Han character with a variation selector
        ("\u30c8\u309a\u30c8a", ["\u30c8\u309a", "\u30c8", "a"]),  # Ainu kana, which has no composed form
    ],
)
def test_rouge_default_normalizer_drops_marks_without_a_letter(text, expected):
    """Marks and joiners that do not follow a letter or digit are not words and do not change the next word."""
    assert _default_normalizer(text).split() == expected


def test_rouge_default_normalizer_matches_ascii_regex():
    """For ASCII text the default normalizer gives the same tokens as rouge-score's ``[a-z0-9]`` normalization."""
    rng = random.Random(0)  # noqa: S311
    alphabet = string.ascii_letters + string.digits + string.punctuation + " \t\n" * 4
    texts = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60))) for _ in range(2000)]
    texts += [*_inputs_single_sentence_single_reference.preds, *_inputs_single_sentence_single_reference.target]
    for text in texts:
        assert _default_normalizer(text).split() == re.sub(r"[^a-z0-9]+", " ", text.lower()).split(), repr(text)
