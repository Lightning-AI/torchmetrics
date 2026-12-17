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
from collections.abc import Sequence
from functools import partial

import pytest
from torch import Tensor, tensor

from torchmetrics.functional.text.ter import translation_edit_rate
from torchmetrics.text.ter import TranslationEditRate
from unittests.text._helpers import TextTester
from unittests.text._inputs import _inputs_multiple_references, _inputs_single_sentence_multiple_references


def _reference_sacrebleu_ter(
    preds: Sequence[str],
    target: Sequence[Sequence[str]],
    normalized: bool,
    no_punct: bool,
    asian_support: bool,
    case_sensitive: bool,
) -> Tensor:
    try:
        from sacrebleu.metrics import TER
    except ImportError:
        pytest.skip("test requires sacrebleu package to be installed")

    sacrebleu_ter = TER(
        normalized=normalized, no_punct=no_punct, asian_support=asian_support, case_sensitive=case_sensitive
    )
    # Sacrebleu CHRF expects different format of input
    target = [[tgt[i] for tgt in target] for i in range(len(target[0]))]
    sacrebleu_ter = sacrebleu_ter.corpus_score(preds, target).score / 100
    return tensor(sacrebleu_ter)


@pytest.mark.parametrize(
    ("normalize", "no_punctuation", "asian_support", "lowercase"),
    [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, True, True, True),
    ],
)
@pytest.mark.parametrize(
    ("preds", "targets"),
    [(_inputs_multiple_references.preds, _inputs_multiple_references.target)],
)
class TestTER(TextTester):
    """Test class for `TranslationEditRate` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_ter_class(self, ddp, preds, targets, normalize, no_punctuation, asian_support, lowercase):
        """Test class implementation of metric."""
        metric_args = {
            "normalize": normalize,
            "no_punctuation": no_punctuation,
            "asian_support": asian_support,
            "lowercase": lowercase,
        }
        nltk_metric = partial(
            _reference_sacrebleu_ter,
            normalized=normalize,
            no_punct=no_punctuation,
            asian_support=asian_support,
            case_sensitive=not lowercase,
        )

        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            targets=targets,
            metric_class=TranslationEditRate,
            reference_metric=nltk_metric,
            metric_args=metric_args,
        )

    def test_ter_score_functional(self, preds, targets, normalize, no_punctuation, asian_support, lowercase):
        """Test functional implementation of metric."""
        metric_args = {
            "normalize": normalize,
            "no_punctuation": no_punctuation,
            "asian_support": asian_support,
            "lowercase": lowercase,
        }
        nltk_metric = partial(
            _reference_sacrebleu_ter,
            normalized=normalize,
            no_punct=no_punctuation,
            asian_support=asian_support,
            case_sensitive=not lowercase,
        )

        self.run_functional_metric_test(
            preds,
            targets,
            metric_functional=translation_edit_rate,
            reference_metric=nltk_metric,
            metric_args=metric_args,
        )

    def test_ter_differentiability(self, preds, targets, normalize, no_punctuation, asian_support, lowercase):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        metric_args = {
            "normalize": normalize,
            "no_punctuation": no_punctuation,
            "asian_support": asian_support,
            "lowercase": lowercase,
        }

        self.run_differentiability_test(
            preds=preds,
            targets=targets,
            metric_module=TranslationEditRate,
            metric_functional=translation_edit_rate,
            metric_args=metric_args,
        )


def test_ter_empty_functional():
    """Test that zero is returned on empty input for functional metric."""
    preds = []
    targets = [[]]
    assert translation_edit_rate(preds, targets) == tensor(0.0)


def test_ter_empty_class():
    """Test that zero is returned on empty input for modular metric."""
    ter_metric = TranslationEditRate()
    preds = []
    targets = [[]]
    assert ter_metric(preds, targets) == tensor(0.0)


@pytest.mark.parametrize("targets", [[[]], []])
def test_ter_empty_return_sentence_level_score_functional(targets):
    """Test that empty input with return_sentence_level_score=True still returns a 2-tuple."""
    result = translation_edit_rate([], targets, return_sentence_level_score=True)
    assert isinstance(result, tuple)
    score, sentence_ter = result
    assert score == tensor(0.0)
    assert len(sentence_ter) == 0


@pytest.mark.parametrize("targets", [[[]], []])
def test_ter_empty_return_sentence_level_score_class(targets):
    """Test that empty input with return_sentence_level_score=True does not crash in compute."""
    ter_metric = TranslationEditRate(return_sentence_level_score=True)
    ter_metric.update([], targets)
    score, sentence_ter = ter_metric.compute()
    assert score == tensor(0.0)
    assert sentence_ter.numel() == 0


def test_ter_empty_with_non_empty_hyp_functional():
    """Test that zero is returned on empty target input for functional metric."""
    preds = ["python"]
    targets = [[]]
    assert translation_edit_rate(preds, targets) == tensor(0.0)


def test_ter_empty_with_non_empty_hyp_class():
    """Test that zero is returned on empty target input for modular metric."""
    ter_metric = TranslationEditRate()
    preds = ["python"]
    targets = [[]]
    assert ter_metric(preds, targets) == tensor(0.0)


def test_ter_return_sentence_level_score_functional():
    """Test that functional metric can return sentence level scores."""
    preds = _inputs_single_sentence_multiple_references.preds
    targets = _inputs_single_sentence_multiple_references.target
    _, sentence_ter = translation_edit_rate(preds, targets, return_sentence_level_score=True)
    isinstance(sentence_ter, Tensor)


def test_ter_return_sentence_level_class():
    """Test that modular metric can return sentence level scores."""
    ter_metric = TranslationEditRate(return_sentence_level_score=True)
    preds = _inputs_single_sentence_multiple_references.preds
    targets = _inputs_single_sentence_multiple_references.target
    _, sentence_ter = ter_metric(preds, targets)
    isinstance(sentence_ter, Tensor)


def test_ter_empty_hypothesis_is_not_a_perfect_score():
    """Test that a hypothesis producing nothing is charged one deletion per reference word."""
    assert translation_edit_rate([""], [["hello world foo"]]) == tensor(1.0)


def test_ter_matches_reference_when_shifts_are_asymmetric():
    """Test that edits are counted from hypothesis to reference, not the other way around.

    The shift search is not symmetric, so swapping the two sides changes the number of edits found.

    """
    preds = ["hello hello the a dog"]
    targets = [["jumps dog lazy the"]]
    expected = _reference_sacrebleu_ter(
        preds, targets, normalized=False, no_punct=False, asian_support=False, case_sensitive=True
    )
    assert translation_edit_rate(preds, targets, lowercase=False) == expected


def test_ter_shifts_a_block_of_ten_words_at_once():
    """Test that a block of ``_MAX_SHIFT_SIZE`` (10) words can be moved with a single shift, as in Tercom."""
    first = "one two three four five six seven eight nine ten"
    second = "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
    preds = [f"{second} {first}"]
    targets = [[f"{first} {second}"]]
    expected = _reference_sacrebleu_ter(
        preds, targets, normalized=False, no_punct=False, asian_support=False, case_sensitive=False
    )
    assert translation_edit_rate(preds, targets) == expected
