from typing import Any
from unittest import mock

import pytest
from opensearchpy import ConnectionError as OsConnectionError
from opensearchpy import TransportError

from app.commons.model.db import Hit
from app.commons.model.test_item_index import (
    LogClusterData,
    LogData,
    MergedLogData,
    MergedLogsClusterData,
    TestItemHistoryData,
    TestItemIndexData,
)
from app.db.os_client import (
    HEALTH_CHECK_TIMEOUT,
    REMOVE_LOGS_SCRIPT,
    TEST_ITEM_INDEX_MAPPINGS_FILE,
    OsClient,
    build_log_removal_body,
    get_test_item_index_name,
)
from app.utils import file_utils
from test import APP_CONFIG, collect

PROJECT_ID = "42"


@pytest.fixture
def app_config():
    return APP_CONFIG.model_copy()


@pytest.fixture
def os_client_mock():
    client = mock.AsyncMock()
    client.indices.exists.return_value = True
    return client


@pytest.fixture
def test_item():
    log = LogData(
        log_id="1",
        log_order=0,
        log_time="2025-01-01T00:00:00Z",
        log_level=40000,
        cluster_id="",
        cluster_message="",
        cluster_with_numbers=False,
        original_message="original",
        message="clean",
        message_lines=1,
        message_extended="clean",
        message_without_params_extended="clean",
        message_without_params_and_brackets="clean",
        detected_message="clean",
        detected_message_with_numbers="clean",
        detected_message_extended="clean",
        detected_message_without_params_extended="clean",
        detected_message_without_params_and_brackets="clean",
        stacktrace="trace",
        stacktrace_extended="trace",
        only_numbers="",
        potential_status_codes="",
        found_exceptions="",
        found_tests_and_methods="",
        urls="",
        message_params="",
        whole_message="whole",
    )
    return TestItemIndexData(
        test_item_id="ti-1",
        test_item_name="name",
        test_case_hash=123,
        launch_id="l-1",
        launch_name="launch",
        launch_number="1",
        launch_start_time="2025-01-01T00:00:00Z",
        is_auto_analyzed=True,
        issue_type="ab001",
        start_time="2025-01-01T00:00:00Z",
        log_count=1,
        logs=[log],
        issue_history=[],
    )


async def test_bulk_index_creates_index_and_calls_bulk(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.exists.return_value = False
    os_client_mock.indices.get.side_effect = Exception("missing index")
    os_client_mock.indices.create.return_value = {"acknowledged": True}

    captured: dict[str, Any] = {}

    monkeypatch.setattr("app.db.os_client.file_utils.read_resource_file", lambda *args, **kwargs: {})

    # noinspection PyUnusedLocal
    async def fake_bulk(
        self: Any, request: list, chunk_size: int, request_timeout: int, refresh: bool, raise_on_error: bool
    ):
        captured["client"] = self
        captured["bodies"] = request
        captured["chunk_size"] = chunk_size
        captured["refresh"] = refresh
        return len(request), []

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", fake_bulk)

    client = OsClient(app_config, os_client=os_client_mock)
    response = await client.bulk_index(PROJECT_ID, [test_item], refresh=False, chunk_size=5)

    os_client_mock.indices.create.assert_called_once()
    assert captured["client"] is os_client_mock
    assert captured["chunk_size"] == 5
    assert captured["refresh"] is False

    bodies: list = captured["bodies"]
    assert len(bodies) == 1
    assert bodies[0]["_index"] == get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    assert bodies[0]["_id"] == test_item.test_item_id
    assert bodies[0]["_source"] == test_item.to_index_dict()
    assert response.errors is False


async def test_bulk_update_issue_history_not_creates_index_and_return_error(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.exists.return_value = False
    os_client_mock.indices.get.side_effect = Exception("missing index")
    scan_mock = mock.Mock()
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", scan_mock)

    client = OsClient(app_config, os_client=os_client_mock)
    updates = [
        TestItemHistoryData(
            test_item_id="ti-1",
            is_auto_analyzed=True,
            issue_type="pb001",
            timestamp="2025-01-02T00:00:00Z",
            issue_comment="comment",
        )
    ]

    response = await client.bulk_update_issue_history(PROJECT_ID, updates)

    os_client_mock.indices.create.assert_not_called()
    scan_mock.assert_not_called()

    assert response.errors is True
    assert not response.items


async def test_bulk_update_issue_history_success(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}

    captured: dict[str, Any] = {}

    # noinspection PyUnusedLocal
    async def fake_bulk(
        os_client: Any, request: list, chunk_size: int, request_timeout: int, refresh: bool, raise_on_error: bool
    ):
        captured["client"] = os_client
        captured["bodies"] = request
        captured["chunk_size"] = chunk_size
        captured["refresh"] = refresh
        return len(request), []

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", fake_bulk)
    monkeypatch.setattr("app.db.os_client.file_utils.read_resource_file", lambda *args, **kwargs: {})

    client = OsClient(app_config, os_client=os_client_mock)
    updates = [
        TestItemHistoryData(
            test_item_id="ti-1",
            is_auto_analyzed=True,
            issue_type="pb001",
            timestamp="2025-01-02T00:00:00Z",
            issue_comment="comment",
        )
    ]

    response = await client.bulk_update_issue_history(PROJECT_ID, updates)

    os_client_mock.indices.create.assert_not_called()
    assert response.errors is False

    bodies: list = captured["bodies"]
    assert len(bodies) == 1
    body = bodies[0]
    assert body["_op_type"] == "update"
    assert body["_index"] == get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    assert body["_id"] == "ti-1"
    assert body["script"]["params"]["entry"]["issue_type"] == "pb001"
    assert body["script"]["params"]["entry"]["timestamp"] == "2025-01-02T00:00:00Z"
    assert body["script"]["params"]["entry"]["issue_comment"] == "comment"


async def test_bulk_update_issue_history_reports_missing_documents(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    missing_error = {
        "update": {
            "_index": PROJECT_ID,
            "_id": "ti-2",
            "status": 404,
            "error": {"type": "document_missing_exception", "reason": "[ti-2]: document missing"},
        }
    }
    bulk_mock = mock.AsyncMock(return_value=(1, [missing_error]))
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)

    client = OsClient(app_config, os_client=os_client_mock)
    updates = [
        TestItemHistoryData(test_item_id=item_id, is_auto_analyzed=True, issue_type="pb001", timestamp="2025-01-02")
        for item_id in ["ti-1", "ti-2"]
    ]

    response = await client.bulk_update_issue_history(PROJECT_ID, updates)

    bulk_mock.assert_called_once()
    assert bulk_mock.call_args.kwargs["raise_on_error"] is False
    assert response.errors is True
    assert response.took == 1
    assert response.failed_ids == ["ti-2"]


async def test_search_returns_empty_when_index_missing(os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = Exception("missing index")
    client = OsClient(app_config, os_client=os_client_mock)

    results = await collect(client.search(PROJECT_ID, {"query": {"match_all": {}}}))

    assert results == []
    os_client_mock.search.assert_not_called()


async def test_msearch_grouped_returns_empty_when_index_missing(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = Exception("missing index")
    scan_mock = mock.Mock()
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", scan_mock)
    client = OsClient(app_config, os_client=os_client_mock)

    results = await collect(client.msearch_grouped(PROJECT_ID, [{"query": {"match_all": {}}}]))

    assert results == []
    os_client_mock.msearch.assert_not_called()
    scan_mock.assert_not_called()


async def test_delete_test_items_builds_terms_query(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.delete_by_query.return_value = {"deleted": 2}
    client = OsClient(app_config, os_client=os_client_mock)

    deleted = await client.delete_test_items(PROJECT_ID, ["t1", "t2"])

    os_client_mock.delete_by_query.assert_called_once_with(
        index=get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix),
        body={"query": {"terms": {"test_item_id": ["t1", "t2"]}}},
        refresh=True,
        conflicts="proceed",
    )
    assert deleted == 2


async def test_delete_by_launch_start_time_range_builds_range_query(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.delete_by_query.return_value = {"deleted": 3}
    client = OsClient(app_config, os_client=os_client_mock)

    deleted = await client.delete_by_launch_start_time_range(PROJECT_ID, "2025-01-01", "2025-01-02")

    os_client_mock.delete_by_query.assert_called_once_with(
        index=get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix),
        body={"query": {"range": {"launch_start_time": {"gte": "2025-01-01", "lte": "2025-01-02"}}}},
        refresh=True,
        conflicts="proceed",
    )
    assert deleted == 3


async def test_delete_test_items_retries_on_version_conflicts(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.delete_by_query.side_effect = [
        {"deleted": 1, "version_conflicts": 1},
        {"deleted": 1, "version_conflicts": 0},
    ]
    client = OsClient(app_config, os_client=os_client_mock)

    deleted = await client.delete_test_items(PROJECT_ID, ["t1", "t2"])

    expected_call = mock.call(
        index=get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix),
        body={"query": {"terms": {"test_item_id": ["t1", "t2"]}}},
        refresh=True,
        conflicts="proceed",
    )
    assert os_client_mock.delete_by_query.call_args_list == [expected_call, expected_call]
    assert deleted == 2


async def test_delete_by_launch_ids_builds_terms_query(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.delete_by_query.return_value = {"deleted": 2}
    client = OsClient(app_config, os_client=os_client_mock)

    deleted = await client.delete_by_launch_ids(PROJECT_ID, ["l1", "l2"])

    os_client_mock.delete_by_query.assert_called_once_with(
        index=get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix),
        body={"query": {"terms": {"launch_id": ["l1", "l2"]}}},
        refresh=True,
        conflicts="proceed",
    )
    assert deleted == 2


async def test_search_without_scroll_calls_scan(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {}
    captured: dict[str, object] = {}

    async def fake_scan(self, query, index):
        captured["client"] = self
        captured["query"] = query
        captured["index"] = index
        yield {
            "_index": index,
            "_id": test_item.test_item_id,
            "_score": 1.0,
            "_source": test_item.to_index_dict(),
        }

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", fake_scan)
    client = OsClient(app_config, os_client=os_client_mock)
    request = {"query": {"match": {"test_item_id": test_item.test_item_id}}}

    results = await collect(client.search(PROJECT_ID, request))

    assert len(results) == 1
    assert results[0].source.test_item_id == test_item.test_item_id
    assert captured["client"] is os_client_mock
    assert captured["index"] == get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    assert captured["query"] == request


async def test_search_calls_scan_when_size_provided(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {}
    captured: dict[str, object] = {}

    async def fake_scan(self, query, index, size):
        captured["client"] = self
        captured["query"] = query
        captured["index"] = index
        captured["size"] = size
        yield {
            "_index": index,
            "_id": test_item.test_item_id,
            "_score": 1.0,
            "_source": test_item.to_index_dict(),
        }

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", fake_scan)

    client = OsClient(app_config, os_client=os_client_mock)
    request = {"query": {"match": {"test_item_id": test_item.test_item_id}}}
    results = await collect(client.search(PROJECT_ID, request, size=100))

    assert len(results) == 1
    assert results[0].source.test_item_id == test_item.test_item_id
    assert captured["client"] is os_client_mock
    assert captured["index"] == get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    assert captured["query"] == request
    assert captured["size"] == 100


def _hit(index_name, test_item):
    return {
        "_index": index_name,
        "_id": test_item.test_item_id,
        "_score": 1.0,
        "_source": test_item.to_index_dict(),
    }


async def test_msearch_grouped_calls_opensearch_msearch(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {}
    scan_mock = mock.Mock()
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", scan_mock)
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    queries = [{"query": {"match": {"test_item_id": test_item.test_item_id}}}]
    os_client_mock.msearch.return_value = {"responses": [{"hits": {"hits": [_hit(index_name, test_item)]}}]}

    results = await collect(client.msearch_grouped(PROJECT_ID, queries))

    assert len(results) == 1
    assert len(results[0]) == 1
    assert results[0][0].source.test_item_id == test_item.test_item_id
    os_client_mock.msearch.assert_called_once_with(body=queries, index=index_name)
    scan_mock.assert_not_called()


async def test_msearch_grouped_keeps_alignment_when_one_query_fails(os_client_mock, app_config, test_item):
    """A query that fails mid-batch must cost its own group only, not the ones after it."""
    os_client_mock.indices.get.return_value = {}
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    os_client_mock.msearch.return_value = {
        "responses": [
            {"hits": {"hits": [_hit(index_name, test_item)]}},
            {"status": 400, "error": {"type": "search_phase_execution_exception", "reason": "boom"}},
            {"hits": {"hits": [_hit(index_name, test_item)]}},
        ]
    }

    results = await collect(client.msearch_grouped(PROJECT_ID, [{}, {}, {}]))

    assert len(results) == 3, "a failed query must still occupy its position"
    assert len(results[0]) == 1
    assert results[1] == []
    assert len(results[2]) == 1


async def test_msearch_grouped_keeps_alignment_when_a_hit_is_malformed(os_client_mock, app_config, test_item):
    """An unreadable response must not abort the responses that follow it."""
    os_client_mock.indices.get.return_value = {}
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    os_client_mock.msearch.return_value = {
        "responses": [
            {"hits": {"hits": [{"_id": "1", "_score": 1.0}]}},  # no _source -> validation error
            {"hits": {"hits": [_hit(index_name, test_item)]}},
        ]
    }

    results = await collect(client.msearch_grouped(PROJECT_ID, [{}, {}]))

    assert len(results) == 2
    assert results[0] == []
    assert len(results[1]) == 1
    assert results[1][0].source.test_item_id == test_item.test_item_id


async def test_msearch_grouped_returns_nothing_when_the_request_fails(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.msearch.side_effect = Exception("transport blew up")
    client = OsClient(app_config, os_client=os_client_mock)

    assert await collect(client.msearch_grouped(PROJECT_ID, [{}, {}])) == []


def _respond_per_query(test_item: TestItemIndexData):
    """Build a multi search response function, which responds to every query with one hit of the given Test Item.

    The hit gets the ID from the `test_item_id` value of the query, so groups can be matched to queries.
    """

    def respond(body, index):
        responses = []
        for query in body[1::2]:
            found_item = test_item.model_copy(update={"test_item_id": query["test_item_id"]})
            responses.append({"hits": {"hits": [_hit(index, found_item)]}})
        return {"responses": responses}

    return respond


async def test_msearch_batched_splits_queries_into_batches(os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.msearch.side_effect = _respond_per_query(test_item)
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    queries = [{"test_item_id": str(i)} for i in range(5)]

    results = await collect(client.msearch_batched(PROJECT_ID, queries, 2))

    assert [[hit.source.test_item_id for hit in group] for group in results] == [["0"], ["1"], ["2"], ["3"], ["4"]]
    assert os_client_mock.msearch.call_count == 3
    assert [msearch_call.kwargs["body"] for msearch_call in os_client_mock.msearch.call_args_list] == [
        [{}, queries[0], {}, queries[1]],
        [{}, queries[2], {}, queries[3]],
        [{}, queries[4]],
    ]
    assert all(msearch_call.kwargs["index"] == index_name for msearch_call in os_client_mock.msearch.call_args_list)
    os_client_mock.search.assert_not_called()
    os_client_mock.scroll.assert_not_called()


async def test_msearch_batched_yields_empty_group_per_query_when_index_missing(os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = Exception("missing index")
    client = OsClient(app_config, os_client=os_client_mock)

    results = await collect(client.msearch_batched(PROJECT_ID, [{"test_item_id": "0"}, {"test_item_id": "1"}], 20))

    assert results == [[], []]
    os_client_mock.msearch.assert_not_called()


async def test_msearch_batched_keeps_alignment_when_a_batch_fails(os_client_mock, app_config, test_item):
    """A failed batch must cost its own queries only, not the batches after it."""
    os_client_mock.indices.get.return_value = {}
    os_client_mock.msearch.side_effect = [
        Exception("transport blew up"),
        _respond_per_query(test_item)([{}, {"test_item_id": "2"}], "rp_42"),
    ]
    client = OsClient(app_config, os_client=os_client_mock)

    results = await collect(client.msearch_batched(PROJECT_ID, [{"test_item_id": str(i)} for i in range(3)], 2))

    assert len(results) == 3, "every query must occupy its position"
    assert results[0] == []
    assert results[1] == []
    assert [hit.source.test_item_id for hit in results[2]] == ["2"]
    assert os_client_mock.msearch.call_count == 2


async def test_msearch_batched_builds_hits_of_given_type(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    merged_log = {"log_ids": ["10", "11"], "log_level": 40000}
    os_client_mock.msearch.return_value = {
        "responses": [
            {
                "hits": {
                    "hits": [
                        {
                            "_id": "1",
                            "_score": 1.0,
                            "_source": {"test_item_id": "1", "launch_id": "2"},
                            "inner_hits": {"merged_small_logs": {"hits": {"hits": [{"_source": merged_log}]}}},
                        }
                    ]
                }
            }
        ]
    }
    client = OsClient(app_config, os_client=os_client_mock)

    results = await collect(client.msearch_batched(PROJECT_ID, [{}], 20, Hit[TestItemIndexData, MergedLogData]))

    assert len(results) == 1
    assert len(results[0]) == 1
    found_logs = [log_hit.source for log_hit in results[0][0].inner_hits["merged_small_logs"]]
    assert found_logs == [MergedLogData(log_ids=["10", "11"], log_level=40000)]


async def test_msearch_batched_does_nothing_without_queries(os_client_mock, app_config):
    client = OsClient(app_config, os_client=os_client_mock)

    assert await collect(client.msearch_batched(PROJECT_ID, [], 20)) == []
    os_client_mock.msearch.assert_not_called()


async def test_delete_index_calls_opensearch_delete(os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = lambda idx: None if idx.endswith("_suggest") else {}
    client = OsClient(app_config, os_client=os_client_mock)

    result = await client.delete_index(PROJECT_ID)

    os_client_mock.indices.delete.assert_called_once_with(
        index=get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    )
    assert result is True


async def test_delete_index_returns_false_on_exception(os_client_mock, app_config):
    os_client_mock.indices.delete.side_effect = Exception("boom")
    client = OsClient(app_config, os_client=os_client_mock)

    result = await client.delete_index(PROJECT_ID)

    assert result is False


@pytest.mark.parametrize(
    "cluster_status, expected",
    [
        ("green", True),
        ("yellow", True),
        ("red", False),
    ],
)
async def test_is_healthy_uses_os_client(os_client_mock, app_config, cluster_status, expected):
    os_client_mock.cluster.health.return_value = {"status": cluster_status}
    client = OsClient(app_config, os_client=os_client_mock)

    assert await client.is_healthy() is expected
    os_client_mock.cluster.health.assert_called_once_with(params={"request_timeout": HEALTH_CHECK_TIMEOUT})


async def test_is_healthy_returns_false_on_os_client_error(os_client_mock, app_config):
    os_client_mock.cluster.health.side_effect = OsConnectionError("N/A", "certificate verify failed", Exception())
    client = OsClient(app_config, os_client=os_client_mock)

    assert await client.is_healthy() is False
    os_client_mock.cluster.health.assert_called_once()


async def test_is_healthy_returns_false_without_host(os_client_mock, app_config):
    app_config.esHost = ""
    client = OsClient(app_config, os_client=os_client_mock)

    assert await client.is_healthy() is False


async def test_delete_by_launch_ids_returns_zero_when_index_missing(os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = Exception("missing")
    client = OsClient(app_config, os_client=os_client_mock)

    deleted = await client.delete_by_launch_ids(PROJECT_ID, ["l1", "l2"])

    assert deleted == 0
    os_client_mock.delete_by_query.assert_not_called()


async def test_delete_logs_by_ids_removes_logs_with_one_update_by_query(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.update_by_query.return_value = {"updated": 1, "deleted": 2, "noops": 0}
    client = OsClient(app_config, os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, ["remove_me", 7, "remove_me"])

    assert changed == 3
    os_client_mock.search.assert_not_called()
    os_client_mock.update_by_query.assert_called_once()
    kwargs = os_client_mock.update_by_query.call_args.kwargs
    assert kwargs["index"] == get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    assert kwargs["refresh"] is True
    assert kwargs["conflicts"] == "proceed"
    body = kwargs["body"]
    assert body["query"] == {"nested": {"path": "logs", "query": {"terms": {"logs.log_id": ["remove_me", "7"]}}}}
    assert body["script"]["source"] == REMOVE_LOGS_SCRIPT
    assert body["script"]["params"] == {"log_ids": ["remove_me", "7"]}


async def test_delete_logs_by_ids_sends_log_ids_in_chunks(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.update_by_query.side_effect = [{"updated": 2}, {"deleted": 1}]
    client = OsClient(app_config.model_copy(update={"esChunkNumber": 2}), os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, ["1", "2", "3"])

    assert changed == 3
    assert os_client_mock.update_by_query.call_count == 2
    sent_ids = [
        call.kwargs["body"]["script"]["params"]["log_ids"] for call in os_client_mock.update_by_query.call_args_list
    ]
    assert sent_ids == [["1", "2"], ["3"]]


async def test_delete_logs_by_ids_retries_on_version_conflicts(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.update_by_query.side_effect = [{"updated": 1, "version_conflicts": 1}, {"deleted": 1}]
    client = OsClient(app_config, os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, ["1", "2"])

    assert changed == 2
    assert os_client_mock.update_by_query.call_count == 2
    first_call, second_call = os_client_mock.update_by_query.call_args_list
    assert first_call.kwargs["body"] == second_call.kwargs["body"]


async def test_delete_logs_by_ids_skips_missing_index(os_client_mock, app_config):
    os_client_mock.indices.get.side_effect = Exception("missing")
    client = OsClient(app_config, os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, ["1"])

    assert changed == 0
    os_client_mock.update_by_query.assert_not_called()


async def test_delete_logs_by_ids_skips_empty_request(os_client_mock, app_config):
    client = OsClient(app_config, os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, [])

    assert changed == 0
    os_client_mock.indices.get.assert_not_called()
    os_client_mock.update_by_query.assert_not_called()


async def test_delete_logs_by_ids_counts_nothing_when_the_request_fails(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    os_client_mock.update_by_query.side_effect = [TransportError(500, "failure"), {"updated": 1}]
    client = OsClient(app_config.model_copy(update={"esChunkNumber": 1}), os_client=os_client_mock)

    changed = await client.delete_logs_by_ids(PROJECT_ID, ["1", "2"])

    assert changed == 1, "the failed chunk should not stop the next one"
    assert os_client_mock.update_by_query.call_count == 2


async def test_bulk_update_cluster_info_updates_logs_and_merged_small_logs(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    captured: dict[str, Any] = {}

    # noinspection PyUnusedLocal
    async def fake_bulk(
        os_client: Any, request: list, chunk_size: int, request_timeout: int, refresh: bool, raise_on_error: bool
    ):
        captured["bodies"] = request
        captured["chunk_size"] = chunk_size
        return len(request), []

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", fake_bulk)

    client = OsClient(app_config, os_client=os_client_mock)
    log_update = LogClusterData(
        log_id="1", test_item_id="ti-1", cluster_id="123", cluster_message="first\nsecond", cluster_with_numbers=True
    )
    merged_log = MergedLogData(
        log_ids=["1", "2"],
        log_level=40000,
        whole_message="first\nsecond",
        cluster_id="123",
        cluster_message="first\nsecond",
        cluster_with_numbers=True,
    )
    merged_update = MergedLogsClusterData(test_item_id="ti-1", merged_small_logs=[merged_log])

    response = await client.bulk_update_cluster_info(
        PROJECT_ID, [log_update], merged_updates=[merged_update], chunk_size=7
    )

    assert response.errors is False
    assert captured["chunk_size"] == 7
    bodies: list = captured["bodies"]
    assert len(bodies) == 2
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    for body in bodies:
        assert body["_op_type"] == "update"
        assert body["_index"] == index_name
        assert body["_id"] == "ti-1"
    assert bodies[0]["script"]["params"] == log_update.to_update_params()
    assert "ctx._source.merged_small_logs = params.merged_small_logs" in bodies[1]["script"]["source"]
    assert bodies[1]["script"]["params"]["merged_small_logs"] == [merged_log.model_dump()]


async def test_bulk_update_cluster_info_skips_empty_updates(monkeypatch, os_client_mock, app_config):
    bulk_mock = mock.AsyncMock()
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)

    client = OsClient(app_config, os_client=os_client_mock)
    response = await client.bulk_update_cluster_info(PROJECT_ID, [], merged_updates=[])

    assert response.errors is False
    bulk_mock.assert_not_called()
    os_client_mock.indices.get.assert_not_called()


async def test_delete_by_log_time_range_deletes_empty_items(monkeypatch, os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {}
    captured: dict[str, Any] = {}

    # noinspection PyUnusedLocal
    async def fake_bulk(
        client: Any, bodies, chunk_size: int, request_timeout: int, refresh: bool, raise_on_error: bool
    ):
        captured["client"] = client
        captured["bodies"] = bodies
        captured["chunk_size"] = chunk_size
        captured["refresh"] = refresh
        return len(bodies), []

    log_one = LogData(
        log_id="log-1",
        log_order=0,
        log_time="2025-03-01T00:00:00Z",
        log_level=40000,
        cluster_id="",
        cluster_message="",
        cluster_with_numbers=False,
        original_message="original",
        message="clean",
        message_lines=1,
        message_extended="clean",
        message_without_params_extended="clean",
        message_without_params_and_brackets="clean",
        detected_message="clean",
        detected_message_with_numbers="clean",
        detected_message_extended="clean",
        detected_message_without_params_extended="clean",
        detected_message_without_params_and_brackets="clean",
        stacktrace="trace",
        stacktrace_extended="trace",
        only_numbers="",
        potential_status_codes="",
        found_exceptions="",
        found_tests_and_methods="",
        urls="",
        message_params="",
        whole_message="whole",
    )
    log_two = log_one.model_copy(update={"log_id": "log-2", "log_time": "2025-03-02T00:00:00Z"})
    test_item = TestItemIndexData(
        test_item_id="ti-2",
        test_item_name="name",
        test_case_hash=321,
        launch_id="l-2",
        launch_name="launch",
        launch_number="2",
        launch_start_time="2025-03-01T00:00:00Z",
        is_auto_analyzed=False,
        issue_type="pb001",
        start_time="2025-03-01T00:00:00Z",
        log_count=2,
        logs=[log_one, log_two],
        issue_history=[],
    )

    # noinspection PyUnusedLocal
    async def fake_scan(client, query, index, **kwargs):
        yield {"_index": index, "_id": test_item.test_item_id, "_source": test_item.to_index_dict()}

    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_scan", fake_scan)
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", fake_bulk)

    os_client = OsClient(app_config, os_client=os_client_mock)
    removed = await os_client.delete_by_log_time_range(PROJECT_ID, "2025-03-01", "2025-03-03")

    assert removed == 2
    captured_bodies = captured["bodies"]
    assert len(captured_bodies) == 1
    assert captured_bodies[0]["_op_type"] == "delete"
    assert captured_bodies[0]["_id"] == test_item.test_item_id


def test_build_log_removal_body_skips_item_without_matching_logs(test_item):
    assert build_log_removal_body("index", test_item, lambda _: False) == (0, None)


def test_build_log_removal_body_deletes_item_without_remaining_logs(test_item):
    removed, body = build_log_removal_body("index", test_item, lambda _: True)

    assert removed == 1
    assert body == {"_op_type": "delete", "_index": "index", "_id": "ti-1"}


def test_build_log_removal_body_updates_logs_and_drops_merged_logs_with_removed_ones(test_item):
    kept_log = test_item.logs[0].model_copy(update={"log_id": "2"})
    removed_log = test_item.logs[0].model_copy(update={"log_id": "3"})
    kept_merged_log = MergedLogData(log_ids=["1", "2"], log_level=40000)
    item = test_item.model_copy(
        update={
            "logs": [test_item.logs[0], kept_log, removed_log],
            "merged_small_logs": [kept_merged_log, MergedLogData(log_ids=["2", "3"], log_level=40000)],
        }
    )

    removed, body = build_log_removal_body("index", item, lambda log: log.log_id == "3")

    assert removed == 1
    assert body == {
        "_op_type": "update",
        "_index": "index",
        "_id": "ti-1",
        "doc": {
            "logs": [test_item.logs[0].model_dump(), kept_log.model_dump()],
            "log_count": 2,
            "merged_small_logs": [kept_merged_log.model_dump()],
        },
    }


def test_create_os_client_passes_tls_settings(monkeypatch, app_config):
    app_config.esUseSsl = True
    app_config.esVerifyCerts = True
    app_config.esSslShowWarn = True
    app_config.esCAcert = "/certs/ca.pem"
    app_config.esClientCert = "/certs/client.pem"
    app_config.esClientKey = "/certs/client.key"
    app_config.esUser = "admin"
    app_config.esPassword = "secret"
    app_config.turnOffSslVerification = False
    opensearch_mock = mock.Mock()
    monkeypatch.setattr("app.db.os_client.AsyncOpenSearch", opensearch_mock)

    OsClient(app_config)

    opensearch_mock.assert_called_once()
    args, kwargs = opensearch_mock.call_args
    assert args == ([app_config.esHost],)
    assert kwargs["use_ssl"] is True
    assert kwargs["verify_certs"] is True
    assert kwargs["ssl_show_warn"] is True
    assert kwargs["ca_certs"] == "/certs/ca.pem"
    assert kwargs["client_cert"] == "/certs/client.pem"
    assert kwargs["client_key"] == "/certs/client.key"
    assert kwargs["http_auth"] == ("admin", "secret")
    assert "connection_class" not in kwargs
    assert kwargs["max_retries"] == 5
    assert kwargs["retry_on_timeout"] is True
    assert kwargs["timeout"] == 30


def test_create_os_client_turns_off_ssl_verification_and_skips_empty_paths(monkeypatch, app_config):
    app_config.esUseSsl = True
    app_config.esVerifyCerts = True
    app_config.esSslShowWarn = True
    app_config.esCAcert = ""
    app_config.esClientCert = ""
    app_config.esClientKey = ""
    app_config.turnOffSslVerification = True
    opensearch_mock = mock.Mock()
    monkeypatch.setattr("app.db.os_client.AsyncOpenSearch", opensearch_mock)

    OsClient(app_config, max_retries=0)

    opensearch_mock.assert_called_once()
    _, kwargs = opensearch_mock.call_args
    assert kwargs["verify_certs"] is False
    assert kwargs["ssl_show_warn"] is False
    assert kwargs["max_retries"] == 0
    assert "ca_certs" not in kwargs
    assert "client_cert" not in kwargs
    assert "client_key" not in kwargs


async def test_aclose_closes_the_http_session(os_client_mock, app_config):
    client = OsClient(app_config, os_client=os_client_mock)

    await client.aclose()

    os_client_mock.close.assert_awaited_once_with()


async def test_bulk_index_resets_read_only_settings_with_os_client(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {"index": {}}
    bulk_mock = mock.AsyncMock(side_effect=[TransportError(403, "cluster_block_exception"), (1, [])])
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)

    client = OsClient(app_config, os_client=os_client_mock)
    response = await client.bulk_index(PROJECT_ID, [test_item])

    assert bulk_mock.call_count == 2
    os_client_mock.indices.put_settings.assert_called_once_with(
        index="_all", body={"index.blocks.read_only_allow_delete": None}
    )
    assert response.took == 1
    assert response.errors is False


async def test_bulk_index_retries_when_read_only_reset_fails(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.return_value = {"index": {}}
    os_client_mock.indices.put_settings.side_effect = OsConnectionError(
        "N/A", "certificate verify failed", Exception()
    )
    bulk_mock = mock.AsyncMock(side_effect=[TransportError(403, "cluster_block_exception"), (1, [])])
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)

    client = OsClient(app_config, os_client=os_client_mock)
    response = await client.bulk_index(PROJECT_ID, [test_item])

    os_client_mock.indices.put_settings.assert_called_once()
    assert bulk_mock.call_count == 2
    assert response.took == 1


def _index_metadata(index_name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {index_name: {"mappings": {"properties": properties}}}


def _current_mapping_properties() -> dict[str, Any]:
    return file_utils.read_resource_file(TEST_ITEM_INDEX_MAPPINGS_FILE, to_json=True)["properties"]


async def test_existing_index_gets_missing_mapping_fields_once(os_client_mock, app_config):
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    old_properties = {name: value for name, value in _current_mapping_properties().items() if name != "error_hash"}
    os_client_mock.indices.get.return_value = _index_metadata(index_name, old_properties)
    os_client_mock.msearch.return_value = {"responses": []}
    client = OsClient(app_config, os_client=os_client_mock)

    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))
    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))

    os_client_mock.indices.get.assert_called_once()
    os_client_mock.indices.put_mapping.assert_called_once_with(
        index=index_name, body={"properties": {"error_hash": {"type": "keyword"}}}
    )
    assert os_client_mock.msearch.call_count == 2


async def test_index_with_current_mappings_is_not_updated(os_client_mock, app_config):
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    os_client_mock.indices.get.return_value = _index_metadata(index_name, _current_mapping_properties())
    os_client_mock.msearch.return_value = {"responses": []}
    client = OsClient(app_config, os_client=os_client_mock)

    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))

    os_client_mock.indices.put_mapping.assert_not_called()
    os_client_mock.msearch.assert_called_once()


async def test_index_metadata_without_the_index_skips_mapping_update(os_client_mock, app_config):
    os_client_mock.indices.get.return_value = {"some_alias_target": {"mappings": {"properties": {}}}}
    os_client_mock.msearch.return_value = {"responses": []}
    client = OsClient(app_config, os_client=os_client_mock)

    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))

    os_client_mock.indices.put_mapping.assert_not_called()
    os_client_mock.msearch.assert_called_once()


async def test_failed_mapping_update_does_not_block_requests(os_client_mock, app_config):
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    os_client_mock.indices.get.return_value = _index_metadata(index_name, {})
    os_client_mock.indices.put_mapping.side_effect = TransportError(400, "illegal_argument_exception")
    os_client_mock.msearch.return_value = {"responses": []}
    client = OsClient(app_config, os_client=os_client_mock)

    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))
    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))

    os_client_mock.indices.put_mapping.assert_called_once()
    assert os_client_mock.msearch.call_count == 2


async def test_new_index_is_created_with_error_hash_mapping(monkeypatch, os_client_mock, app_config, test_item):
    os_client_mock.indices.get.side_effect = Exception("missing index")
    os_client_mock.indices.create.return_value = {"acknowledged": True}
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", mock.AsyncMock(return_value=(1, [])))
    client = OsClient(app_config, os_client=os_client_mock)

    await client.bulk_index(PROJECT_ID, [test_item])

    os_client_mock.indices.create.assert_called_once()
    body = os_client_mock.indices.create.call_args.kwargs["body"]
    assert body["mappings"]["properties"]["error_hash"] == {"type": "keyword"}
    os_client_mock.indices.put_mapping.assert_not_called()


async def test_bulk_index_recreates_index_deleted_by_another_process(
    monkeypatch, os_client_mock, app_config, test_item
):
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    os_client_mock.indices.get.return_value = _index_metadata(index_name, _current_mapping_properties())
    os_client_mock.indices.create.return_value = {"acknowledged": True}
    bulk_mock = mock.AsyncMock(return_value=(1, []))
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)
    client = OsClient(app_config, os_client=os_client_mock)
    await client.bulk_index(PROJECT_ID, [test_item])  # The index exists and is cached
    os_client_mock.indices.create.assert_not_called()

    # Another worker process deletes the index, this client still has it cached
    os_client_mock.indices.exists.return_value = False
    response = await client.bulk_index(PROJECT_ID, [test_item])

    # Without the creation OpenSearch would create the index itself, with dynamic mappings
    os_client_mock.indices.create.assert_called_once()
    assert os_client_mock.indices.create.call_args.kwargs["index"] == index_name
    assert bulk_mock.call_count == 2
    assert response.errors is False


async def _cached_index_deleted_by_another_process(
    os_client_mock: mock.Mock, client: OsClient, index_name: str
) -> None:
    os_client_mock.indices.get.return_value = _index_metadata(index_name, _current_mapping_properties())
    os_client_mock.msearch.return_value = {"responses": []}
    await collect(client.msearch_grouped(PROJECT_ID, [{}, {"query": {"match_all": {}}}]))  # A read caches the index
    os_client_mock.indices.exists.return_value = False


async def test_bulk_update_issue_history_skips_index_deleted_by_another_process(
    monkeypatch, os_client_mock, app_config
):
    bulk_mock = mock.AsyncMock(return_value=(1, []))
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    await _cached_index_deleted_by_another_process(os_client_mock, client, index_name)
    update = TestItemHistoryData(
        test_item_id="ti-1", is_auto_analyzed=True, issue_type="pb001", timestamp="2025-01-02T00:00:00Z"
    )

    response = await client.bulk_update_issue_history(PROJECT_ID, [update])

    # A bulk update to a missing index would make OpenSearch create it with dynamic mappings
    bulk_mock.assert_not_called()
    os_client_mock.indices.create.assert_not_called()
    assert response.errors is True


async def test_bulk_update_cluster_info_skips_index_deleted_by_another_process(
    monkeypatch, os_client_mock, app_config
):
    bulk_mock = mock.AsyncMock(return_value=(1, []))
    monkeypatch.setattr("app.db.os_client.opensearchpy.helpers.async_bulk", bulk_mock)
    client = OsClient(app_config, os_client=os_client_mock)
    index_name = get_test_item_index_name(PROJECT_ID, app_config.esProjectIndexPrefix)
    await _cached_index_deleted_by_another_process(os_client_mock, client, index_name)
    log_update = LogClusterData(
        log_id="1", test_item_id="ti-1", cluster_id="123", cluster_message="message", cluster_with_numbers=False
    )

    response = await client.bulk_update_cluster_info(PROJECT_ID, [log_update])

    bulk_mock.assert_not_called()
    os_client_mock.indices.create.assert_not_called()
    assert response.errors is True
