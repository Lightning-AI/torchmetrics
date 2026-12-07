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
import torch
from torch import Tensor, tensor

from torchmetrics.functional.text.chrf import chrf_score
from torchmetrics.text.chrf import CHRFScore
from unittests.text._helpers import TextTester
from unittests.text._inputs import _inputs_multiple_references, _inputs_single_sentence_multiple_references


def _reference_sacrebleu_chrf(
    preds: Sequence[str],
    targets: Sequence[Sequence[str]],
    char_order: int,
    word_order: int,
    lowercase: bool,
    whitespace: bool,
) -> Tensor:
    try:
        from sacrebleu import CHRF
    except ImportError:
        pytest.skip("test requires sacrebleu package to be installed")

    sacrebleu_chrf = CHRF(
        char_order=char_order, word_order=word_order, lowercase=lowercase, whitespace=whitespace, eps_smoothing=True
    )
    # Sacrebleu CHRF expects different format of input
    targets = [[target[i] for target in targets] for i in range(len(targets[0]))]
    sacrebleu_chrf = sacrebleu_chrf.corpus_score(preds, targets).score / 100
    return tensor(sacrebleu_chrf)


@pytest.mark.parametrize(
    ("char_order", "word_order", "lowercase", "whitespace"),
    [
        (6, 2, False, False),
        (6, 2, False, True),
        (4, 2, True, False),
        (6, 0, True, False),
        (6, 0, True, True),
        (4, 0, False, True),
    ],
)
@pytest.mark.parametrize(
    ("preds", "targets"),
    [(_inputs_multiple_references.preds, _inputs_multiple_references.target)],
)
class TestCHRFScore(TextTester):
    """Test class for `CHRFScore` metric."""

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_chrf_score_class(self, ddp, preds, targets, char_order, word_order, lowercase, whitespace):
        """Test class implementation of metric."""
        metric_args = {
            "n_char_order": char_order,
            "n_word_order": word_order,
            "lowercase": lowercase,
            "whitespace": whitespace,
        }
        nltk_metric = partial(
            _reference_sacrebleu_chrf,
            char_order=char_order,
            word_order=word_order,
            lowercase=lowercase,
            whitespace=whitespace,
        )

        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            targets=targets,
            metric_class=CHRFScore,
            reference_metric=nltk_metric,
            metric_args=metric_args,
        )

    def test_chrf_score_functional(self, preds, targets, char_order, word_order, lowercase, whitespace):
        """Test functional implementation of metric."""
        metric_args = {
            "n_char_order": char_order,
            "n_word_order": word_order,
            "lowercase": lowercase,
            "whitespace": whitespace,
        }
        nltk_metric = partial(
            _reference_sacrebleu_chrf,
            char_order=char_order,
            word_order=word_order,
            lowercase=lowercase,
            whitespace=whitespace,
        )

        self.run_functional_metric_test(
            preds,
            targets,
            metric_functional=chrf_score,
            reference_metric=nltk_metric,
            metric_args=metric_args,
        )

    def test_chrf_score_differentiability(self, preds, targets, char_order, word_order, lowercase, whitespace):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        metric_args = {
            "n_char_order": char_order,
            "n_word_order": word_order,
            "lowercase": lowercase,
            "whitespace": whitespace,
        }

        self.run_differentiability_test(
            preds=preds,
            targets=targets,
            metric_module=CHRFScore,
            metric_functional=chrf_score,
            metric_args=metric_args,
        )


def test_chrf_empty_functional():
    """Test that eed returns 0 when no input is provided."""
    preds = []
    targets = [[]]
    assert chrf_score(preds, targets) == tensor(0.0)


def test_chrf_empty_class():
    """Test that eed returns 0 when no input is provided."""
    chrf = CHRFScore()
    preds = []
    targets = [[]]
    assert chrf(preds, targets) == tensor(0.0)


def test_chrf_return_sentence_level_score_functional():
    """Test that chrf can return sentence level scores."""
    preds = _inputs_single_sentence_multiple_references.preds
    targets = _inputs_single_sentence_multiple_references.target
    _, chrf_sentence_score = chrf_score(preds, targets, return_sentence_level_score=True)
    isinstance(chrf_sentence_score, Tensor)


def test_chrf_return_sentence_level_class():
    """Test that chrf can return sentence level scores."""
    chrf = CHRFScore(return_sentence_level_score=True)
    preds = _inputs_single_sentence_multiple_references.preds
    targets = _inputs_single_sentence_multiple_references.target
    _, chrf_sentence_score = chrf(preds, targets)
    isinstance(chrf_sentence_score, Tensor)


def test_chrf_keeps_reference_n_grams_of_a_zero_scoring_sentence():
    """Test that a hypothesis sharing no n-gram with its reference still contributes the reference n-grams.

    Dropping them shrinks the corpus-level recall denominator and inflates the score.

    """
    preds = ["the cat sat on the mat", "zzz"]
    targets = [["the cat sat on a mat"], ["supercalifragilistic"]]
    expected = _reference_sacrebleu_chrf(preds, targets, char_order=6, word_order=2, lowercase=False, whitespace=False)
    assert torch.allclose(chrf_score(preds, targets), expected, atol=1e-6)


def test_chrf_does_not_reward_a_degraded_hypothesis():
    """Test that replacing one hypothesis with a worse one cannot raise the corpus-level score."""
    targets = [["the cat sat on a mat"], ["hello there my friend"]]
    preds = ["hello there my friend", "hello there", "hello", "zzzz"]
    scores = torch.stack([chrf_score(["the cat sat on the mat", pred], targets) for pred in preds])
    assert torch.all(scores[:-1] >= scores[1:]).item(), scores


@pytest.mark.parametrize("word_order", [0, 2])
def test_chrf_skips_hypothesis_n_grams_of_orders_missing_from_a_short_reference(word_order):
    """Test that hypothesis n-grams are not counted for orders the reference has no n-grams of.

    A reference such as ``"OK"`` has no character 3- to 6-grams and no word bigrams. Like chrF++.py and sacreBLEU, those
    orders must not add hypothesis n-grams to the corpus-level precision denominator.

    """
    preds = ["Thank you very much.", "Yes, of course", "No, thanks.", "Good morning", "Okay then", "Hi there"]
    targets = [["Thanks a lot."], ["Sure"], ["No"], ["Morning"], ["OK"], ["Hello"]]
    expected = _reference_sacrebleu_chrf(
        preds, targets, char_order=6, word_order=word_order, lowercase=False, whitespace=False
    )
    assert torch.allclose(chrf_score(preds, targets, n_word_order=word_order), expected, atol=1e-6)

    metric = CHRFScore(n_word_order=word_order)
    for pred, target in zip(preds, targets):
        metric.update([pred], [target])
    assert torch.allclose(metric.compute(), expected, atol=1e-6)
