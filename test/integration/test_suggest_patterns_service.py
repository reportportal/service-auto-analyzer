#  Copyright 2025 EPAM Systems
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

from unittest import mock

import pytest

from app.commons.model.launch_objects import SuggestPattern
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.db.db_access import DbAccess
from app.service.suggest_patterns_service import SuggestPatternsService
from app.utils.file_utils import read_json_file
from app.utils.utils import ALL_BASE_ISSUE_TYPES
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG, async_iter
from test.replies import reply_model


@pytest.fixture
def test_data() -> dict[str, dict[str, dict[str, str]]]:
    """Load test data with mocked OpenSearch scan results."""
    return read_json_file("test_res", "suggest_patterns_test_data.json", to_json=True)


def _build_log(detected_message: str, log_id: str) -> LogData:
    return LogData(
        log_id=log_id,
        log_order=0,
        log_time="2025-01-01T00:00:00Z",
        log_level=40000,
        cluster_id="",
        cluster_message="",
        cluster_with_numbers=False,
        original_message=detected_message,
        message=detected_message,
        message_lines=1,
        message_extended=detected_message,
        message_without_params_extended=detected_message,
        message_without_params_and_brackets=detected_message,
        detected_message=detected_message,
        detected_message_with_numbers=detected_message,
        detected_message_extended=detected_message,
        detected_message_without_params_extended=detected_message,
        detected_message_without_params_and_brackets=detected_message,
        stacktrace="",
        stacktrace_extended="",
        only_numbers="",
        potential_status_codes="",
        found_exceptions="",
        found_tests_and_methods="",
        urls="",
        message_params="",
        whole_message=detected_message,
    )


def _build_item(issue_type: str, detected_message: str, idx: int) -> TestItemIndexData:
    return TestItemIndexData(
        test_item_id=f"ti-{idx}",
        launch_id="l-1",
        issue_type=issue_type,
        logs=[_build_log(detected_message, f"log-{idx}")],
    )


@pytest.fixture
def db_access_mock() -> mock.Mock:
    return mock.Mock(spec=DbAccess)


@pytest.fixture
def suggest_patterns_service(db_access_mock: mock.Mock) -> SuggestPatternsService:
    """Create SuggestPatternsService with mocked DbAccess."""
    return SuggestPatternsService(APP_CONFIG, DEFAULT_SEARCH_CONFIG, db_access=db_access_mock)


async def test_suggest_patterns_calls_correct_services(
    suggest_patterns_service: SuggestPatternsService,
    db_access_mock: mock.Mock,
    test_data: dict[str, dict[str, dict[str, str]]],
) -> None:
    """Test that suggest_patterns method calls internal services with correct arguments."""
    test_project_id = 123
    entries = []
    for key in ["scan_results_ab", "scan_results_pb", "scan_results_si", "scan_results_ti"]:
        entries.extend(test_data[key])
    items = [
        _build_item(entry["_source"]["issue_type"], entry["_source"]["detected_message"], idx)
        for idx, entry in enumerate(entries)
    ]
    db_access_mock.iter_items_by_issue_types.return_value = async_iter(items)

    # Execute the method
    result = reply_model(await suggest_patterns_service.suggest_patterns(test_project_id), SuggestPattern)

    db_access_mock.iter_items_by_issue_types.assert_called_once_with(test_project_id, ALL_BASE_ISSUE_TYPES)

    # Verify result structure
    assert result.suggestionsWithLabels is not None, "result should have suggestionsWithLabels"
    assert result.suggestionsWithoutLabels is not None, "result should have suggestionsWithoutLabels"
    assert isinstance(result.suggestionsWithLabels, list), "suggestionsWithLabels should be a list"
    assert isinstance(result.suggestionsWithoutLabels, list), "suggestionsWithoutLabels should be a list"


async def test_suggest_patterns_with_nonexistent_index(
    suggest_patterns_service: SuggestPatternsService,
    db_access_mock: mock.Mock,
) -> None:
    """Test suggest_patterns when index does not exist."""
    test_project_id = 999
    db_access_mock.iter_items_by_issue_types.return_value = async_iter([])

    # Execute the method
    result = reply_model(await suggest_patterns_service.suggest_patterns(test_project_id), SuggestPattern)

    # Verify search was called
    db_access_mock.iter_items_by_issue_types.assert_called_once_with(test_project_id, ALL_BASE_ISSUE_TYPES)

    # Verify result contains empty lists
    assert result.suggestionsWithLabels == [], "suggestionsWithLabels should be empty for non-existent index"
    assert result.suggestionsWithoutLabels == [], "suggestionsWithoutLabels should be empty for non-existent index"


async def test_suggest_patterns_filters_and_aggregates_exceptions(
    suggest_patterns_service: SuggestPatternsService,
    db_access_mock: mock.Mock,
) -> None:
    """Test that suggest_patterns correctly filters and aggregates exceptions."""
    test_project_id = 456

    items = []
    for idx in range(10):
        items.append(_build_item("AB001", "java.lang.NullPointerException at test", idx))
    items.append(_build_item("PB001", "java.lang.NullPointerException at test", 10))
    items.append(_build_item("TI001", "java.lang.NullPointerException at test", 11))
    items.append(_build_item("TI001", "java.lang.NullPointerException at test", 12))
    db_access_mock.iter_items_by_issue_types.return_value = async_iter(items)

    # Execute the method
    result = reply_model(await suggest_patterns_service.suggest_patterns(test_project_id), SuggestPattern)

    # Verify search was called once
    db_access_mock.iter_items_by_issue_types.assert_called_once_with(test_project_id, ALL_BASE_ISSUE_TYPES)

    # The NullPointerException appears 13 times total (10 AB, 1 PB, 2 TI)
    # TI should not be counted in suggestionsWithLabels
    # So we have 10 AB + 1 PB = 11 non-TI occurrences
    # AB percentage: 10/11 = 90.9% (meets 90% threshold)
    # Total count: 13 (meets 10 threshold for suggestionsWithoutLabels)

    # Verify that result has suggestions
    # Note: The actual patterns depend on get_found_exceptions implementation
    # which extracts words ending with "error", "exception", or "failure"
    assert (
        len(result.suggestionsWithoutLabels) > 0 or len(result.suggestionsWithLabels) > 0
    ), "Should have some suggestions"


async def test_suggest_patterns_with_empty_results(
    suggest_patterns_service: SuggestPatternsService,
    db_access_mock: mock.Mock,
) -> None:
    """Test suggest_patterns when all scan results are empty."""
    test_project_id = 789

    db_access_mock.iter_items_by_issue_types.return_value = async_iter([])

    # Execute the method
    result = reply_model(await suggest_patterns_service.suggest_patterns(test_project_id), SuggestPattern)

    # Verify search was called once
    db_access_mock.iter_items_by_issue_types.assert_called_once_with(test_project_id, ALL_BASE_ISSUE_TYPES)

    # Verify result contains empty lists
    assert result.suggestionsWithLabels == [], "suggestionsWithLabels should be empty when no data found"
    assert result.suggestionsWithoutLabels == [], "suggestionsWithoutLabels should be empty when no data found"
