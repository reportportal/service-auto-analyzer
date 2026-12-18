#  Copyright 2026 EPAM Systems
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest

from app.commons.model.test_item_index import TestItemIndexData
from app.ml.training import TrainingEntry
from app.ml.training.train_defect_type_model import (
    build_entries_from_item,
    prefer_manual_labels,
    remove_conflicting_entries,
)
from test.unit.ml.training.test_defect_type_model_training import TEST_ITEM


def _entry(message: str, issue_type: str, is_positive: bool, is_auto_analyzed: bool) -> TrainingEntry[str]:
    return TrainingEntry(
        data=message,
        project_id=None,
        issue_type=issue_type,
        is_positive=is_positive,
        is_auto_analyzed=is_auto_analyzed,
    )


MANUAL_AB = _entry("msg-a", "ab", True, False)
UNRELATED_AUTO = _entry("msg-unrelated", "si", True, True)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param([], [], id="empty-data"),
        pytest.param(
            [MANUAL_AB, _entry("msg-a", "pb", True, True), UNRELATED_AUTO],
            [MANUAL_AB, UNRELATED_AUTO],
            id="auto-positive-for-other-label",
        ),
        pytest.param(
            [MANUAL_AB, _entry("msg-a", "ab", True, True)],
            [MANUAL_AB, _entry("msg-a", "ab", True, True)],
            id="auto-positive-for-same-label",
        ),
        pytest.param(
            [MANUAL_AB, _entry("msg-a", "ab", False, True), _entry("msg-a", "pb", False, True)],
            [MANUAL_AB, _entry("msg-a", "pb", False, True)],
            id="auto-negative-for-manual-label",
        ),
        pytest.param(
            [
                _entry("msg-a", "pb", False, False),
                _entry("msg-a", "pb", True, True),
                _entry("msg-a", "si", True, True),
            ],
            [_entry("msg-a", "pb", False, False), _entry("msg-a", "si", True, True)],
            id="auto-positive-for-manually-negative-label",
        ),
        pytest.param(
            [MANUAL_AB, _entry("msg-a", "pb", True, False)],
            [MANUAL_AB, _entry("msg-a", "pb", True, False)],
            id="manual-conflicts-are-kept",
        ),
        pytest.param(
            [_entry("msg-a", "ab", True, True), _entry("msg-a", "pb", True, True)],
            [_entry("msg-a", "ab", True, True), _entry("msg-a", "pb", True, True)],
            id="auto-only-conflicts-are-kept",
        ),
    ],
)
def test_prefer_manual_labels(data: list[TrainingEntry[str]], expected: list[TrainingEntry[str]]) -> None:
    assert prefer_manual_labels(data) == expected


def test_manual_entries_survive_conflict_removal() -> None:
    data = [MANUAL_AB, _entry("msg-a", "pb", True, True), UNRELATED_AUTO]

    assert remove_conflicting_entries(data) == [UNRELATED_AUTO]
    assert remove_conflicting_entries(prefer_manual_labels(data)) == [MANUAL_AB, UNRELATED_AUTO]


@pytest.mark.parametrize("is_auto_analyzed", [True, False])
def test_build_entries_from_item_takes_flag_of_current_issue(is_auto_analyzed: bool) -> None:
    history = list(TEST_ITEM.issue_history or [])
    current = history[-1].model_copy(update={"is_auto_analyzed": is_auto_analyzed})
    test_item: TestItemIndexData = TEST_ITEM.model_copy(update={"issue_history": history[:-1] + [current]})

    entries = build_entries_from_item(test_item)

    assert {(entry.issue_type, entry.is_positive) for entry in entries} == {("pb", True), ("ab", False)}
    assert all(entry.is_auto_analyzed is is_auto_analyzed for entry in entries)
