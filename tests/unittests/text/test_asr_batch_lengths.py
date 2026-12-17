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

from torchmetrics.functional.text import (
    char_error_rate,
    match_error_rate,
    word_error_rate,
    word_information_lost,
    word_information_preserved,
)
from torchmetrics.text import CharErrorRate, MatchErrorRate, WordErrorRate, WordInfoLost, WordInfoPreserved


@pytest.mark.parametrize(
    ("functional", "metric_class"),
    [
        (char_error_rate, CharErrorRate),
        (match_error_rate, MatchErrorRate),
        (word_error_rate, WordErrorRate),
        (word_information_lost, WordInfoLost),
        (word_information_preserved, WordInfoPreserved),
    ],
)
@pytest.mark.parametrize(
    ("preds", "target"),
    [
        ("cancel my booking", ["cancel my booking", "please call tomorrow"]),
        (["cancel my booking", "please call tomorrow"], ["cancel my booking"]),
    ],
)
def test_unpaired_transcriptions(functional, metric_class, preds, target):
    """Reject the entire batch if a recording is missing a prediction or reference."""
    with pytest.raises(ValueError, match="(shorter|longer) than argument"):
        functional(preds, target)

    metric = metric_class()
    metric.update("one", ["one two"])
    expected = metric.compute()
    with pytest.raises(ValueError, match="(shorter|longer) than argument"):
        metric.update(preds, target)
    assert metric.compute() == expected
