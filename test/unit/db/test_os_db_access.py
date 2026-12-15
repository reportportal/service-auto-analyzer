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

import json
from typing import Any, AsyncIterator
from unittest import mock

import pytest

from app.commons.model.clustering import ClusterLog, LaunchInfoForClustering
from app.commons.model.db import Hit
from app.commons.model.launch_objects import AnalyzerConf, BulkResponse, Launch, SearchLogs, TestItemInfo
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import LogData, TestItemHistoryData, TestItemIndexData
from app.db.db_access import ClusterHit
from app.db.os_client import OsClient
from app.db.os_db_access import OsDbAccess
from app.db.query_builder import ANALYSIS_QUERY_SIZE, AutoAnalysisQueryBuilder
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG, async_iter, collect

PROJECT_ID = 42
LAUNCH_ID = 7
HISTORY_UPDATE = TestItemHistoryData(
    test_item_id="1", issue_type="pb001", is_auto_analyzed=False, timestamp="2025-01-01 00:00:00"
)


@pytest.fixture
def os_client() -> mock.Mock:
    return mock.Mock(spec=OsClient)


@pytest.fixture
def db_access(os_client: mock.Mock) -> OsDbAccess:
    return OsDbAccess(APP_CONFIG, DEFAULT_SEARCH_CONFIG, os_client=os_client)


def build_log(log_id: str, message: str, **kwargs: Any) -> LogData:
    return LogData(
        log_id=log_id,
        log_level=40000,
        message=message,
        message_extended=message,
        detected_message_extended=message,
        detected_message_without_params_extended=message,
        whole_message=message,
        **kwargs,
    )


def build_item(test_item_id: str, *, with_logs: bool = True, **kwargs: Any) -> TestItemIndexData:
    logs = [build_log(f"{test_item_id}1", f"error message of test item {test_item_id}")] if with_logs else []
    return TestItemIndexData(
        test_item_id=test_item_id, launch_id=str(LAUNCH_ID), launch_name="Launch", logs=logs, **kwargs
    )


def build_hit(test_item_id: str) -> Hit[TestItemIndexData]:
    return Hit[TestItemIndexData].from_dict({"_source": {"test_item_id": test_item_id, "launch_id": str(LAUNCH_ID)}})


def build_launch(**analyzer_config: Any) -> Launch:
    return Launch(
        launchId=LAUNCH_ID,
        launchName="Launch",
        project=PROJECT_ID,
        analyzerConfig=AnalyzerConf(**analyzer_config),
    )


def batched_side_effect(groups_per_query: dict[int, list[Hit[TestItemIndexData]]]):
    """Make `msearch_batched` answer every query with the hits of the Test Item the query excludes as itself."""

    async def side_effect(_project_id, queries, _batch_size, *_args) -> AsyncIterator[list[Hit[TestItemIndexData]]]:
        for query in queries:
            yield groups_per_query.get(get_request_item_id(query), [])

    return side_effect


def get_request_item_id(query: dict[str, Any]) -> int:
    inner_query = query["query"].get("function_score", {}).get("query", query["query"])
    for clause in inner_query["bool"]["must_not"]:
        test_item_id = clause.get("term", {}).get("test_item_id")
        if test_item_id is not None:
            return int(test_item_id)
    raise AssertionError("The query does not exclude the request Test Item")


def get_bool_query(query: dict[str, Any]) -> dict[str, Any]:
    if "function_score" in query["query"]:
        return query["query"]["function_score"]["query"]["bool"]
    return query["query"]["bool"]


# Writes and deletes


@pytest.mark.parametrize(
    "method, args, client_method, client_args, client_kwargs, result",
    [
        ("index_test_items", (PROJECT_ID, []), "bulk_index", (PROJECT_ID, []), {}, BulkResponse(took=1, errors=False)),
        (
            "update_issue_history",
            (PROJECT_ID, [HISTORY_UPDATE]),
            "bulk_update_issue_history",
            (PROJECT_ID, [HISTORY_UPDATE]),
            {},
            BulkResponse(took=1, errors=False),
        ),
        (
            "update_cluster_info",
            (PROJECT_ID, [], [], True, 100),
            "bulk_update_cluster_info",
            (PROJECT_ID, []),
            {"merged_updates": [], "refresh": True, "chunk_size": 100},
            BulkResponse(took=1, errors=False),
        ),
        ("delete_index", (PROJECT_ID,), "delete_index", (PROJECT_ID,), {}, True),
        ("delete_logs_by_ids", (PROJECT_ID, ["1"]), "delete_logs_by_ids", (PROJECT_ID, ["1"]), {}, 1),
        ("delete_test_items", (PROJECT_ID, ["2"]), "delete_test_items", (PROJECT_ID, ["2"]), {}, 2),
        ("delete_by_launch_ids", (PROJECT_ID, ["3"]), "delete_by_launch_ids", (PROJECT_ID, ["3"]), {}, 3),
        (
            "delete_by_launch_start_time_range",
            (PROJECT_ID, "2025-01-01", "2025-02-01"),
            "delete_by_launch_start_time_range",
            (PROJECT_ID, "2025-01-01", "2025-02-01"),
            {},
            4,
        ),
        (
            "delete_by_log_time_range",
            (PROJECT_ID, "2025-01-01", "2025-02-01"),
            "delete_by_log_time_range",
            (PROJECT_ID, "2025-01-01", "2025-02-01"),
            {},
            5,
        ),
    ],
)
async def test_writes_and_deletes_are_delegated(
    db_access, os_client, method, args, client_method, client_args, client_kwargs, result
):
    getattr(os_client, client_method).return_value = result

    assert await getattr(db_access, method)(*args) == result

    getattr(os_client, client_method).assert_awaited_once_with(*client_args, **client_kwargs)


def test_default_search_config_is_used_for_writes_only_access(os_client):
    db_access = OsDbAccess(APP_CONFIG, os_client=os_client)

    assert db_access.search_cfg.BoostLaunch == 2.0


# Log search


async def test_search_for_similar_logs(db_access, os_client):
    os_client.search.return_value = async_iter([build_hit("1"), build_hit("2")])
    search_req = SearchLogs(
        launchId=LAUNCH_ID,
        launchName="Launch",
        itemId=3,
        projectId=PROJECT_ID,
        filteredLaunchIds=[1, 2],
        logMessages=["first error", "second error"],
        analyzerConfig=AnalyzerConf(searchScoreMode="sum"),
        logLines=-1,
    )

    result = await db_access.search_for_similar_logs(search_req, ["first error", "second error"])

    assert [hit.source.test_item_id for hit in result] == ["1", "2"]
    os_client.search.assert_called_once()
    project_id, query = os_client.search.call_args.args
    assert project_id == PROJECT_ID
    assert query["size"] == APP_CONFIG.esChunkNumber
    bool_query = query["query"]["bool"]
    assert {"terms": {"launch_id": [1, 2]}} in bool_query["filter"]
    assert bool_query["must_not"] == [{"term": {"test_item_id": "3"}}]
    nested = bool_query["must"][1]["nested"]
    assert nested["path"] == "logs"
    assert nested["score_mode"] == "sum"
    assert {clause["more_like_this"]["fields"][0] for clause in nested["query"]["bool"]["should"]} == {"logs.message"}
    assert [clause["more_like_this"]["like"] for clause in nested["query"]["bool"]["should"]] == [
        "first error",
        "second error",
    ]


# Suggestions


def build_test_item_info(**analyzer_config: Any) -> TestItemInfo:
    return TestItemInfo(
        testItemId=3,
        launchId=LAUNCH_ID,
        launchName="Launch",
        project=PROJECT_ID,
        analyzerConfig=AnalyzerConf(**analyzer_config),
    )


def get_primary_min_should_match(query: dict[str, Any]) -> str:
    log_clause = get_bool_query(query)["must"][0]["bool"]["should"][0]
    return log_clause["nested"]["query"]["bool"]["must"][0]["more_like_this"]["minimum_should_match"]


@pytest.mark.parametrize("min_should_match, expected", [(0, "5<80%"), (95, "5<95%")])
async def test_find_similar_items_for_suggest(db_access, os_client, min_should_match, expected):
    hits = [build_hit("1")]
    os_client.msearch_grouped.return_value = async_iter([hits])

    result = await db_access.find_similar_items_for_suggest(
        build_test_item_info(minShouldMatch=min_should_match), build_item("3", start_time="2025-01-01 00:00:00")
    )

    assert result == hits
    os_client.msearch_grouped.assert_called_once()
    project_id, body = os_client.msearch_grouped.call_args.args
    assert project_id == PROJECT_ID
    assert len(body) == 2
    assert body[0] == {}
    query = body[1]
    assert "function_score" in query["query"]
    assert get_primary_min_should_match(query) == expected
    # Suggestions boost the same launch name instead of filtering by it
    assert {
        "term": {"launch_name": {"value": "Launch", "boost": DEFAULT_SEARCH_CONFIG.BoostLaunch}}
    } in get_bool_query(query)["should"]
    assert "nd*" not in json.dumps(query)


async def test_find_similar_items_for_suggest_without_logs(db_access, os_client):
    assert (
        await db_access.find_similar_items_for_suggest(build_test_item_info(), build_item("3", with_logs=False)) == []
    )

    os_client.msearch_grouped.assert_not_called()


async def test_find_similar_items_for_suggest_without_response(db_access, os_client):
    os_client.msearch_grouped.return_value = async_iter([])

    assert await db_access.find_similar_items_for_suggest(build_test_item_info(), build_item("3")) == []


async def test_find_cluster_item(db_access, os_client):
    item = build_item("5")
    os_client.msearch_grouped.return_value = async_iter([[Hit[TestItemIndexData](source=item)]])

    result = await db_access.find_cluster_item(PROJECT_ID, LAUNCH_ID, 99)

    assert result == item
    os_client.search.assert_not_called()
    os_client.msearch_grouped.assert_called_once()
    project_id, body = os_client.msearch_grouped.call_args.args
    assert project_id == PROJECT_ID
    assert body[0] == {}
    query = body[1]
    assert query["size"] == 1
    must = query["query"]["bool"]["must"]
    assert {"term": {"launch_id": str(LAUNCH_ID)}} in must
    assert must[1]["nested"]["query"] == {"term": {"logs.cluster_id": "99"}}


@pytest.mark.parametrize("groups", [[], [[]]])
async def test_find_cluster_item_not_found(db_access, os_client, groups):
    os_client.msearch_grouped.return_value = async_iter(groups)

    assert await db_access.find_cluster_item(PROJECT_ID, LAUNCH_ID, 99) is None


# Scrolls


async def test_iter_items_by_issue_types(db_access, os_client):
    os_client.search.return_value = async_iter([build_hit("1"), build_hit("2")])

    result = await collect(db_access.iter_items_by_issue_types(PROJECT_ID, ["pb", "ab"]))

    assert [item.test_item_id for item in result] == ["1", "2"]
    os_client.search.assert_called_once()
    project_id, query = os_client.search.call_args.args
    assert project_id == PROJECT_ID
    assert query["size"] == APP_CONFIG.esChunkNumber
    assert query["query"]["bool"]["filter"][0]["bool"]["should"] == [
        {"wildcard": {"issue_type": {"value": "pb*", "case_insensitive": True}}},
        {"wildcard": {"issue_type": {"value": "ab*", "case_insensitive": True}}},
    ]
    assert query["_source"] == ["launch_id", "test_item_id", "logs", "issue_type"]
    assert query["sort"] == {"start_time": "desc"}
    assert "should" not in query["query"]["bool"]


async def test_iter_items_with_issue_history(db_access, os_client):
    os_client.search.return_value = async_iter([build_hit("1")])

    result = await collect(db_access.iter_items_with_issue_history(PROJECT_ID, ("test_item_id", "issue_history")))

    assert [item.test_item_id for item in result] == ["1"]
    os_client.search.assert_called_once()
    project_id, query = os_client.search.call_args.args
    assert project_id == PROJECT_ID
    assert query["_source"] == ["test_item_id", "issue_history"]
    assert query["size"] == APP_CONFIG.esChunkNumber
    assert query["query"]["nested"]["path"] == "issue_history"


@pytest.mark.parametrize(
    "read",
    [
        lambda dba: dba.search_for_similar_logs(
            SearchLogs(
                launchId=LAUNCH_ID,
                launchName="Launch",
                itemId=3,
                projectId=PROJECT_ID,
                filteredLaunchIds=[1],
                logMessages=["error"],
                analyzerConfig=AnalyzerConf(),
                logLines=-1,
            ),
            ["error"],
        ),
        lambda dba: collect(dba.iter_items_by_issue_types(PROJECT_ID, ["pb"])),
        lambda dba: collect(dba.iter_items_with_issue_history(PROJECT_ID, ("test_item_id",))),
    ],
    ids=["search_for_similar_logs", "iter_items_by_issue_types", "iter_items_with_issue_history"],
)
async def test_scroll_size_is_taken_from_app_config(os_client, read):
    es_chunk_number = 500
    app_config = APP_CONFIG.model_copy(update={"esChunkNumber": es_chunk_number})
    os_client.search.return_value = async_iter([])

    await read(OsDbAccess(app_config, DEFAULT_SEARCH_CONFIG, os_client=os_client))

    os_client.search.assert_called_once()
    assert os_client.search.call_args.args[1]["size"] == es_chunk_number


# Clustering


async def test_find_cluster_candidates(db_access, os_client):
    hits = [[], []]
    os_client.msearch_batched.return_value = async_iter(hits)
    launch_info = LaunchInfoForClustering(
        launch=build_launch(), project=PROJECT_ID, numberOfLogLines=-1, forUpdate=False
    )
    first = ClusterLog.create("1", "first error message", build_log("11", "first error message"))
    second = ClusterLog.create("2", "second error message", build_log("21", "second error message"))

    result = await collect(db_access.find_cluster_candidates(launch_info, [(first, 0.9), (second, 0.95)]))

    assert result == hits
    os_client.msearch_batched.assert_called_once()
    project_id, queries, batch_size, hit_type = os_client.msearch_batched.call_args.args
    assert project_id == PROJECT_ID
    assert batch_size == DEFAULT_SEARCH_CONFIG.AnalysisQueryBatchSize
    assert hit_type is ClusterHit
    assert len(queries) == 2
    min_should_match = []
    for query in queries:
        nested = get_bool_query(query)["must"][0]["nested"]
        min_should_match.append(nested["query"]["bool"]["must"][1]["more_like_this"]["minimum_should_match"])
    assert min_should_match == ["5<90%", "5<95%"]


# Error hash


@pytest.mark.parametrize("same_test_case", [True, False])
async def test_find_items_by_error_hash(db_access, os_client, same_test_case):
    items = [
        build_item("1", error_hash="hash1", test_case_hash=11),
        build_item("2"),
        build_item("3", error_hash="hash3", test_case_hash=33),
    ]
    found = {1: [build_hit("10")], 3: [build_hit("30"), build_hit("31")]}

    async def side_effect(_project_id, hash_queries, _batch_size, *_args):
        for hash_query in hash_queries:
            error_hash = hash_query["query"]["bool"]["filter"][0]["term"]["error_hash"]
            yield found[int(error_hash[len("hash") :])]

    os_client.msearch_batched.side_effect = side_effect

    result = await db_access.find_items_by_error_hash(
        build_launch(), items, size=3, same_test_case=same_test_case, batch_size=200
    )

    assert result == [found[1], [], found[3]]
    os_client.msearch_batched.assert_called_once()
    project_id, queries, batch_size = os_client.msearch_batched.call_args.args
    assert project_id == PROJECT_ID
    assert batch_size == 200
    assert len(queries) == 2
    for query in queries:
        assert query["size"] == 3
        test_case_filters = [
            clause for clause in query["query"]["bool"]["filter"] if "test_case_hash" in clause["term"]
        ]
        assert len(test_case_filters) == (1 if same_test_case else 0)


@pytest.mark.parametrize(
    "items, same_test_case",
    [
        ([build_item("1"), build_item("2")], False),
        ([build_item("1", error_hash="hash1"), build_item("2", error_hash="hash2")], True),
    ],
    ids=["without_error_hash", "without_test_case_hash"],
)
async def test_find_items_by_error_hash_without_queries(db_access, os_client, items, same_test_case):
    result = await db_access.find_items_by_error_hash(
        build_launch(), items, size=3, same_test_case=same_test_case, batch_size=200
    )

    assert result == [[], []]
    os_client.msearch_batched.assert_not_called()


async def test_find_items_by_error_hash_query(db_access, os_client):
    os_client.msearch_batched.return_value = async_iter([[]])

    await db_access.find_items_by_error_hash(
        build_launch(),
        [build_item("1", error_hash="hash1", test_case_hash=11)],
        size=3,
        same_test_case=True,
        batch_size=2,
    )

    queries = os_client.msearch_batched.call_args.args[1]
    assert len(queries) == 1
    assert queries[0]["query"]["bool"]["filter"] == [
        {"term": {"error_hash": "hash1"}},
        {"term": {"test_case_hash": 11}},
    ]


async def test_find_items_by_error_hash_keeps_alignment_without_responses(db_access, os_client):
    hit = build_hit("10")
    os_client.msearch_batched.return_value = async_iter([[hit]])
    items = [build_item("1", error_hash="hash1"), build_item("2", error_hash="hash2")]

    result = await db_access.find_items_by_error_hash(
        build_launch(), items, size=20, same_test_case=False, batch_size=2
    )

    assert result == [[hit], []]


# Auto-analysis


async def test_iter_analysis_candidates(db_access, os_client):
    items = [build_item("1"), build_item("2", with_logs=False), build_item("3")]
    found = {1: [build_hit("10")], 3: [build_hit("30")]}
    os_client.msearch_batched.side_effect = batched_side_effect(found)

    candidates = db_access.iter_analysis_candidates(build_launch(analyzerMode="ALL"), items, 5)

    os_client.msearch_batched.assert_not_called()
    assert await collect(candidates) == [(0, found[1]), (2, found[3])]
    os_client.msearch_batched.assert_called_once()
    project_id, queries, batch_size = os_client.msearch_batched.call_args.args
    assert project_id == PROJECT_ID
    assert batch_size == 5
    assert len(queries) == 2
    for query in queries:
        assert query["size"] == ANALYSIS_QUERY_SIZE
        query_json = json.dumps(query)
        assert "ti*" in query_json
        assert "nd*" not in query_json
        # The "ALL" analyzer mode excludes the current launch
        assert {"term": {"launch_id": LAUNCH_ID}} in get_bool_query(query)["must_not"]


def test_analysis_query_size():
    assert ANALYSIS_QUERY_SIZE == 30


@pytest.mark.parametrize(
    "analyzer_config, expected_min_should_match, expected_min_logs_to_match",
    [
        ({}, "5<80%", "1"),
        ({"minShouldMatch": 90, "allMessagesShouldMatch": True}, "5<90%", "100%"),
    ],
)
async def test_iter_analysis_candidates_options(
    db_access, os_client, analyzer_config, expected_min_should_match, expected_min_logs_to_match
):
    os_client.msearch_batched.side_effect = batched_side_effect({})

    await collect(db_access.iter_analysis_candidates(build_launch(**analyzer_config), [build_item("1")], 5))

    queries = os_client.msearch_batched.call_args.args[1]
    assert len(queries) == 1
    assert get_primary_min_should_match(queries[0]) == expected_min_should_match
    assert get_bool_query(queries[0])["must"][0]["bool"]["minimum_should_match"] == expected_min_logs_to_match


async def test_iter_analysis_candidates_without_queries(db_access, os_client):
    assert (
        await collect(db_access.iter_analysis_candidates(build_launch(), [build_item("1", with_logs=False)], 5)) == []
    )

    os_client.msearch_batched.assert_not_called()


@pytest.mark.parametrize("number_of_log_lines", [-1, 2])
def test_get_searched_log_indices(db_access, number_of_log_lines):
    logs = [build_log(str(log_id), f"error {log_id}") for log_id in range(3)] + [build_log("4", "")]
    item = TestItemIndexData(test_item_id="1", launch_id=str(LAUNCH_ID), logs=logs)
    launch = build_launch(numberOfLogLines=number_of_log_lines)

    result = db_access.get_searched_log_indices(launch, item)

    assert result == AutoAnalysisQueryBuilder(DEFAULT_SEARCH_CONFIG).select_log_indices(item, number_of_log_lines)
    assert result == [0, 1, 2]


# Model training


@pytest.mark.parametrize(
    "model_type, filters_no_defect, expected_launch_boosts",
    [
        (
            ModelType.suggestion,
            False,
            [
                {"term": {"launch_name": {"value": "Launch", "boost": DEFAULT_SEARCH_CONFIG.BoostLaunch}}},
                {"term": {"launch_id": {"value": str(LAUNCH_ID), "boost": 1 / DEFAULT_SEARCH_CONFIG.BoostLaunch}}},
            ],
        ),
        (
            ModelType.auto_analysis,
            True,
            [
                {"term": {"launch_id": {"value": str(LAUNCH_ID), "boost": DEFAULT_SEARCH_CONFIG.BoostLaunch}}},
                {"term": {"launch_name": {"value": "Launch", "boost": DEFAULT_SEARCH_CONFIG.BoostLaunch}}},
            ],
        ),
    ],
)
async def test_find_similar_items_for_training(
    db_access, os_client, model_type, filters_no_defect, expected_launch_boosts
):
    found = {1: [build_hit("10")], 3: [build_hit("30")]}
    os_client.msearch_batched.side_effect = batched_side_effect(found)
    requests = [
        (build_item("1", start_time="2025-01-01 00:00:00"), ""),
        (build_item("2", with_logs=False), ""),
        (build_item("3"), "pb001"),
    ]

    result = await db_access.find_similar_items_for_training(PROJECT_ID, model_type, requests)

    assert result == [found[1], [], found[3]]
    os_client.msearch_batched.assert_called_once()
    project_id, queries, batch_size = os_client.msearch_batched.call_args.args
    assert project_id == PROJECT_ID
    assert batch_size == DEFAULT_SEARCH_CONFIG.AnalysisQueryBatchSize
    assert len(queries) == 2
    first_query, second_query = queries
    assert "function_score" in first_query["query"]
    assert "function_score" not in second_query["query"]
    for query in queries:
        bool_query = get_bool_query(query)
        assert ("nd*" in json.dumps(bool_query["must_not"])) is filters_no_defect
        for launch_boost in expected_launch_boosts:
            assert launch_boost in bool_query["should"]
        # Training does not filter by launches
        assert not [clause for clause in bool_query["must"] if "launch_name" in json.dumps(clause.get("term", {}))]
    assert {"term": {"issue_type": "pb001"}} in get_bool_query(second_query)["must_not"]
    assert {"term": {"issue_type": "pb001"}} not in get_bool_query(first_query)["must_not"]


async def test_find_similar_items_for_training_with_incorrect_model_type(db_access):
    with pytest.raises(ValueError):
        await db_access.find_similar_items_for_training(PROJECT_ID, ModelType.defect_type, [(build_item("1"), "")])
