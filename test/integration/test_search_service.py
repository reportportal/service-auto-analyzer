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

from app.commons.model.db import Hit
from app.commons.model.launch_objects import AnalyzerConf, SearchLogInfo, SearchLogs
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.db.db_access import DbAccess
from app.service.search_service import SearchService
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG
from test.replies import reply_models


def _make_log_data(log_id: str, log_order: int, message: str, potential_status_codes: str = "") -> LogData:
    return LogData(
        log_id=log_id,
        log_order=log_order,
        log_time="2025-01-01 00:00:00",
        log_level=40000,
        cluster_id="",
        cluster_message="",
        cluster_with_numbers=False,
        original_message=message,
        message=message,
        message_lines=1,
        message_extended=message,
        message_without_params_extended=message,
        message_without_params_and_brackets=message,
        detected_message=message,
        detected_message_with_numbers=message,
        detected_message_extended=message,
        detected_message_without_params_extended=message,
        detected_message_without_params_and_brackets=message,
        stacktrace="",
        stacktrace_extended="",
        only_numbers="",
        potential_status_codes=potential_status_codes,
        found_exceptions="",
        found_tests_and_methods="",
        urls="",
        message_params="",
        whole_message=message,
    )


@pytest.fixture
def mocked_db_access() -> mock.Mock:
    return mock.Mock(spec=DbAccess)


@pytest.fixture
def search_service(mocked_db_access: mock.Mock) -> SearchService:
    return SearchService(APP_CONFIG, DEFAULT_SEARCH_CONFIG, db_access=mocked_db_access)


async def test_search_logs_passes_prepared_messages(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    search_request = SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001, 1002],
        logMessages=["login failed error", " ", "database timeout error"],
        analyzerConfig=AnalyzerConf(searchScoreMode="sum"),
        logLines=5,
    )

    mocked_db_access.search_for_similar_logs.return_value = []

    result = reply_models(await search_service.search_logs(search_request), SearchLogInfo)

    mocked_db_access.search_for_similar_logs.assert_called_once_with(
        search_request, ["login failed error", "database timeout error"]
    )
    assert result == []


async def test_search_logs_does_not_search_without_messages(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    search_request = SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001],
        logMessages=["", "  "],
        analyzerConfig=AnalyzerConf(),
        logLines=5,
    )

    result = reply_models(await search_service.search_logs(search_request), SearchLogInfo)

    mocked_db_access.search_for_similar_logs.assert_not_called()
    assert result == []


async def test_search_logs_filters_and_returns_best_log(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    analyzer_config = AnalyzerConf(searchLogsMinShouldMatch=30)
    search_request = SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001],
        logMessages=["login failed error", "user authentication failure"],
        analyzerConfig=analyzer_config,
        logLines=5,
    )

    item_one_logs = [
        _make_log_data("501", 0, "login failed error"),
        _make_log_data("502", 1, "database timeout error"),
    ]
    item_two_logs = [_make_log_data("601", 0, "unrelated content")]

    item_one = TestItemIndexData(
        test_item_id="3001",
        launch_id="1001",
        logs=item_one_logs,
        issue_type="ti001",
    )
    item_two = TestItemIndexData(
        test_item_id="3002",
        launch_id="1001",
        logs=item_two_logs,
        issue_type="ti001",
    )

    mocked_db_access.search_for_similar_logs.return_value = list(
        [
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3001", "_source": item_one.model_dump()}),
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3002", "_source": item_two.model_dump()}),
        ]
    )

    result = reply_models(await search_service.search_logs(search_request), SearchLogInfo)

    assert len(result) == 1
    assert result[0].testItemId == 3001
    assert result[0].logId == 501
    assert result[0].matchScore == 100


async def test_search_logs_filters_by_potential_status_codes(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    analyzer_config = AnalyzerConf(searchLogsMinShouldMatch=30)
    search_request = SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001],
        logMessages=["request failed with status 404", "request failed with status 500"],
        analyzerConfig=analyzer_config,
        logLines=5,
    )

    item_one = TestItemIndexData(
        test_item_id="3001",
        launch_id="1001",
        logs=[_make_log_data("701", 0, "request failed with status 404", potential_status_codes="404")],
        issue_type="ti001",
    )
    item_two = TestItemIndexData(
        test_item_id="3002",
        launch_id="1001",
        logs=[_make_log_data("702", 0, "request failed with status 500", potential_status_codes="500")],
        issue_type="ti001",
    )
    item_three = TestItemIndexData(
        test_item_id="3003",
        launch_id="1001",
        logs=[_make_log_data("703", 0, "request failed with status 403", potential_status_codes="403")],
        issue_type="ti001",
    )

    mocked_db_access.search_for_similar_logs.return_value = list(
        [
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3001", "_source": item_one.model_dump()}),
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3002", "_source": item_two.model_dump()}),
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3003", "_source": item_three.model_dump()}),
        ]
    )

    result = reply_models(await search_service.search_logs(search_request), SearchLogInfo)

    assert {item.testItemId for item in result} == {3001, 3002}
    assert {item.logId for item in result} == {701, 702}


def _search_request(messages: list[str]) -> SearchLogs:
    return SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001],
        logMessages=messages,
        analyzerConfig=AnalyzerConf(searchLogsMinShouldMatch=30),
        logLines=5,
    )


def _hit(test_item_id: str, log_id: str, message: str, codes: str) -> "Hit[TestItemIndexData]":
    item = TestItemIndexData(
        test_item_id=test_item_id,
        launch_id="1001",
        logs=[_make_log_data(log_id, 0, message, potential_status_codes=codes)],
        issue_type="ti001",
    )
    return Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": test_item_id, "_source": item.model_dump()})


async def test_search_logs_rejects_inverted_status_codes(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    """'expected 400, but was 401' is a different failure from its inverse, despite equal codes."""
    request = _search_request(["expected status code 400, but was 401"])
    mocked_db_access.search_for_similar_logs.return_value = list(
        [
            _hit("3001", "701", "expected status code 400, but was 401", "400 401"),
            _hit("3002", "702", "expected status code 401, but was 400", "401 400"),
        ]
    )

    result = reply_models(await search_service.search_logs(request), SearchLogInfo)

    assert {item.testItemId for item in result} == {3001}


async def test_search_logs_keeps_repeated_status_codes_distinct(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    """'expected 400, but was 400' stores two codes and must not match a single one."""
    request = _search_request(["expected status code 400, but was 400"])
    mocked_db_access.search_for_similar_logs.return_value = list(
        [
            _hit("3001", "701", "expected status code 400, but was 400", "400 400"),
            _hit("3002", "702", "request failed with status 400", "400"),
        ]
    )

    result = reply_models(await search_service.search_logs(request), SearchLogInfo)

    assert {item.testItemId for item in result} == {3001}


async def test_search_logs_all_messages_should_match(
    search_service: SearchService, mocked_db_access: mock.Mock
) -> None:
    analyzer_config = AnalyzerConf(searchLogsMinShouldMatch=30, allMessagesShouldMatch=True)
    search_request = SearchLogs(
        launchId=1001,
        launchName="Test Launch",
        itemId=2001,
        projectId=123,
        filteredLaunchIds=[1001],
        logMessages=["login failed error", "database timeout error"],
        analyzerConfig=analyzer_config,
        logLines=5,
    )

    item_one = TestItemIndexData(
        test_item_id="3001",
        launch_id="1001",
        logs=[
            _make_log_data("801", 0, "login failed error"),
            _make_log_data("802", 1, "database timeout error"),
        ],
        issue_type="ti001",
    )
    item_two = TestItemIndexData(
        test_item_id="3002",
        launch_id="1001",
        logs=[_make_log_data("803", 0, "login failed error")],
        issue_type="ti001",
    )

    mocked_db_access.search_for_similar_logs.return_value = list(
        [
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3001", "_source": item_one.model_dump()}),
            Hit[TestItemIndexData].from_dict({"_index": "rp_123", "_id": "3002", "_source": item_two.model_dump()}),
        ]
    )

    result = reply_models(await search_service.search_logs(search_request), SearchLogInfo)

    assert len(result) == 1
    assert result[0].testItemId == 3001
