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

"""Tests of `PgDbAccess` against a live PostgreSQL, configured with `RP_DB_*` variables.

Every test works in its own schema, which is dropped after it. Tests are skipped if the database is not reachable.
"""

import asyncio
import os
import uuid
from datetime import datetime, timedelta
from typing import AsyncIterator, Optional
from unittest import mock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.commons.model.clustering import ClusterLog, LaunchInfoForClustering
from app.commons.model.launch_objects import (
    AnalyzerConf,
    ApplicationConfig,
    DbType,
    Launch,
    SearchConfig,
    SearchLogs,
    TestItemInfo,
)
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import (
    LogClusterData,
    LogData,
    MergedLogData,
    MergedLogsClusterData,
    TestItemHistoryData,
    TestItemIndexData,
)
from app.db import pg_client
from app.db.pg_db_access import ALL_FIELDS, FieldSelection, PgDbAccess
from app.db.query_builder import ANALYSIS_QUERY_SIZE
from test import collect

PROJECT_ID = 1
OTHER_PROJECT_ID = 2
LAUNCH_ID = 100
LAUNCH_NAME = "Regression"
ALL_TERMS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"


def _app_config(schema: str) -> ApplicationConfig:
    return ApplicationConfig(
        dbType=DbType.POSTGRESQL,
        dbHost=os.getenv("RP_DB_HOST", "localhost"),
        dbPort=int(os.getenv("RP_DB_PORT", "5432")),
        dbUser=os.getenv("RP_DB_USER", "rpuser"),
        dbPassword=os.getenv("RP_DB_PASS", "rppass"),
        dbName=os.getenv("RP_DB_NAME", "reportportal"),
        dbSchema=schema,
        esChunkNumber=2,
    )


@pytest.fixture(scope="module")
def database_available() -> None:
    async def check() -> bool:
        engine = pg_client.create_pg_engine(_app_config("public"), timeout=5, pool_size=1)
        try:
            return await pg_client.PgHealthChecker(_app_config("public"), engine=engine).is_healthy()
        finally:
            await engine.dispose()

    # A loop of its own: the check runs once per module, tests run on loops of their own
    if not asyncio.run(check()):
        pytest.skip("PostgreSQL is not reachable")


@pytest.fixture
def app_config(database_available: None) -> ApplicationConfig:
    return _app_config(f"analyzer_test_{uuid.uuid4().hex[:12]}")


@pytest.fixture
async def engine(app_config: ApplicationConfig) -> AsyncIterator[AsyncEngine]:
    engine = pg_client.create_pg_engine(app_config)
    await pg_client.create_schema(engine, app_config.dbSchema)
    yield engine
    async with engine.begin() as connection:
        await connection.execute(text(f'DROP SCHEMA "{app_config.dbSchema}" CASCADE'))
    await engine.dispose()


@pytest.fixture
def db(app_config: ApplicationConfig, engine: AsyncEngine) -> PgDbAccess:
    return PgDbAccess(app_config, SearchConfig(BoostLaunch=2.0), engine=engine)


def make_log(
    log_id: str,
    message: str,
    *,
    status_codes: str = "",
    found_exceptions: str = "",
    log_level: int = 40000,
    log_time: str = "2025-01-10 10:00:00",
    cluster_id: str = "",
    cluster_message: str = "",
    cluster_with_numbers: bool = False,
) -> LogData:
    return LogData(
        log_id=log_id,
        log_level=log_level,
        log_time=log_time,
        original_message=message,
        message=message,
        message_extended=message,
        detected_message_extended=message,
        detected_message_without_params_extended=message,
        whole_message=message,
        potential_status_codes=status_codes,
        found_exceptions=found_exceptions,
        cluster_id=cluster_id,
        cluster_message=cluster_message,
        cluster_with_numbers=cluster_with_numbers,
    )


def make_item(
    test_item_id: str,
    logs: list[LogData],
    *,
    issue_type: Optional[str] = "pb001",
    launch_id: int = LAUNCH_ID - 1,
    launch_name: str = LAUNCH_NAME,
    start_time: str = "2025-01-10 10:00:00",
    launch_start_time: str = "2025-01-10 09:00:00",
    error_hash: Optional[str] = None,
    test_case_hash: Optional[int] = None,
    merged_small_logs: Optional[list[MergedLogData]] = None,
    is_auto_analyzed: bool = False,
) -> TestItemIndexData:
    return TestItemIndexData(
        test_item_id=test_item_id,
        test_item_name=f"test {test_item_id}",
        launch_id=str(launch_id),
        launch_name=launch_name,
        launch_start_time=launch_start_time,
        start_time=start_time,
        issue_type=issue_type,
        is_auto_analyzed=is_auto_analyzed,
        error_hash=error_hash,
        test_case_hash=test_case_hash,
        log_count=len(logs),
        logs=logs,
        merged_small_logs=merged_small_logs,
    )


def make_launch(analyzer_mode: str = "ALL", **config: object) -> Launch:
    return Launch(
        launchId=LAUNCH_ID,
        project=PROJECT_ID,
        launchName=LAUNCH_NAME,
        previousLaunchId=LAUNCH_ID - 1,
        analyzerConfig=AnalyzerConf(analyzerMode=analyzer_mode, **config),
    )


def request_item(*logs: LogData, start_time: Optional[str] = None, **kwargs: object) -> TestItemIndexData:
    return TestItemIndexData(
        test_item_id="request",
        launch_id=str(LAUNCH_ID),
        launch_name=LAUNCH_NAME,
        start_time=start_time,
        logs=list(logs),
        **kwargs,
    )


async def analysis_ids(db: PgDbAccess, launch: Launch, item: TestItemIndexData) -> list[str]:
    results = await collect(db.iter_analysis_candidates(launch, [item], 10))
    assert [position for position, _ in results] == [0]
    return [hit.source.test_item_id for hit in results[0][1]]


def terms(count: int) -> str:
    return " ".join(ALL_TERMS.split()[:count])


# Schema


async def test_sessions_have_no_jit(engine: AsyncEngine):
    async with engine.connect() as connection:
        assert (await connection.execute(text("SHOW jit"))).scalar_one() == "off"


async def test_schema_creation_is_idempotent(app_config: ApplicationConfig, engine: AsyncEngine):
    await pg_client.create_schema(engine, app_config.dbSchema)

    async with engine.connect() as connection:
        tables = (
            await connection.execute(
                text("SELECT table_name FROM information_schema.tables WHERE table_schema = :schema ORDER BY 1"),
                {"schema": app_config.dbSchema},
            )
        ).scalars()
        assert list(tables) == [
            "issue_history",
            "log",
            "log_content",
            "merged_log",
            "signature",
            "term_stat",
            "test_item",
        ]


# Writes


async def test_index_replaces_test_items(db: PgDbAccess):
    first = make_item("1", [make_log("11", "first message"), make_log("12", "second message")])
    replaced = make_item("1", [make_log("13", "replaced message")], issue_type="ab001")
    other = make_item("2", [make_log("21", "other message")])

    assert (await db.index_test_items(PROJECT_ID, [first, other])).took == 2
    response = await db.index_test_items(PROJECT_ID, [replaced])

    assert response.took == 1
    assert response.errors is False
    stored = {item.test_item_id: item async for item in db.iter_items_by_issue_types(PROJECT_ID, ["pb", "ab"])}
    assert sorted(stored) == ["1", "2"]
    assert stored["1"].issue_type == "ab001"
    assert [log.log_id for log in stored["1"].logs or []] == ["13"]


async def test_index_keeps_the_last_test_item_with_the_same_id(db: PgDbAccess):
    response = await db.index_test_items(
        PROJECT_ID,
        [make_item("1", [make_log("11", "first")]), make_item("1", [make_log("12", "second")], issue_type="si001")],
    )

    assert response.took == 1
    stored = await collect(db.iter_items_by_issue_types(PROJECT_ID, ["si"]))
    assert [(item.test_item_id, [log.log_id for log in item.logs or []]) for item in stored] == [("1", ["12"])]


async def test_index_round_trips_all_fields(db: PgDbAccess):
    item = make_item(
        "1",
        [make_log("11", "message", status_codes="404", found_exceptions="java.lang.Error", cluster_id="5")],
        error_hash="hash",
        test_case_hash=-12345,
        merged_small_logs=[MergedLogData(log_ids=["11"], log_level=40000, whole_message="message")],
    )
    await db.index_test_items(PROJECT_ID, [item])
    await db.update_issue_history(
        PROJECT_ID,
        [TestItemHistoryData(test_item_id="1", is_auto_analyzed=True, issue_type="pb001", timestamp="2025-02-01")],
    )

    stored = await collect(db._iter_items(PROJECT_ID, text("true"), ALL_FIELDS))

    expected = item.model_copy(
        update={
            "is_auto_analyzed": True,
            "issue_history": [TestItemHistoryData(is_auto_analyzed=True, issue_type="pb001", timestamp="2025-02-01")],
        }
    )
    assert len(stored) == 1
    assert stored[0].model_dump(exclude={"test_item_name", "launch_number"}) == expected.model_dump(
        exclude={"test_item_name", "launch_number"}
    )


async def test_projects_are_isolated(db: PgDbAccess):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("11", "message")])])
    await db.index_test_items(OTHER_PROJECT_ID, [make_item("1", [make_log("11", "message")], issue_type="ab001")])

    assert await db.delete_index(PROJECT_ID) is True

    assert await collect(db.iter_items_by_issue_types(PROJECT_ID, ["pb", "ab"])) == []
    assert [item.issue_type async for item in db.iter_items_by_issue_types(OTHER_PROJECT_ID, ["ab"])] == ["ab001"]


async def test_delete_index_of_project_without_data(db: PgDbAccess):
    assert await db.delete_index(PROJECT_ID) is False


async def test_update_issue_history_appends_entries(db: PgDbAccess):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("11", "message")])])
    updates = [
        TestItemHistoryData(test_item_id="1", is_auto_analyzed=True, issue_type="ab001", timestamp="t1"),
        TestItemHistoryData(test_item_id="missing", is_auto_analyzed=True, issue_type="ab001", timestamp="t1"),
        TestItemHistoryData(test_item_id="1", is_auto_analyzed=False, issue_type="si001", timestamp="t2"),
    ]

    response = await db.update_issue_history(PROJECT_ID, updates)

    assert response.took == 2
    assert response.failed_ids == ["missing"]
    stored = await collect(
        db.iter_items_with_issue_history(PROJECT_ID, ["issue_type", "is_auto_analyzed", "issue_history"])
    )
    assert len(stored) == 1
    assert stored[0].issue_type == "si001"
    assert stored[0].is_auto_analyzed is False
    assert [(entry.issue_type, entry.timestamp) for entry in stored[0].issue_history or []] == [
        ("ab001", "t1"),
        ("si001", "t2"),
    ]
    assert stored[0].logs is None


async def test_update_cluster_info(db: PgDbAccess):
    merged = [MergedLogData(log_ids=["11", "12"], log_level=40000, whole_message="a\nb")]
    await db.index_test_items(
        PROJECT_ID,
        [make_item("1", [make_log("11", "a"), make_log("12", "b")], merged_small_logs=merged)],
    )
    new_merged = [MergedLogData(log_ids=["12"], log_level=40000, whole_message="b", cluster_id="9")]

    response = await db.update_cluster_info(
        PROJECT_ID,
        [
            LogClusterData(
                log_id="11", test_item_id="1", cluster_id="7", cluster_message="a", cluster_with_numbers=True
            ),
            LogClusterData(
                log_id="11", test_item_id="2", cluster_id="7", cluster_message="a", cluster_with_numbers=True
            ),
        ],
        [MergedLogsClusterData(test_item_id="1", merged_small_logs=new_merged)],
    )

    assert response.took == 2
    assert response.failed_ids == ["2"]
    item = await db.find_cluster_item(PROJECT_ID, LAUNCH_ID - 1, 7)
    assert item is not None
    assert [(log.log_id, log.cluster_id, log.cluster_with_numbers) for log in item.logs or []] == [
        ("11", "7", True),
        ("12", "", False),
    ]
    stored = await collect(db._iter_items(PROJECT_ID, text("true"), FieldSelection.parse(["merged_small_logs"])))
    assert [log.model_dump() for log in stored[0].merged_small_logs or []] == [log.model_dump() for log in new_merged]


# Deletes


async def test_delete_logs_by_ids(db: PgDbAccess):
    merged = [
        MergedLogData(log_ids=["11"], log_level=40000, whole_message="a"),
        MergedLogData(log_ids=["12"], log_level=40000, whole_message="b"),
    ]
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "a"), make_log("12", "b")], merged_small_logs=merged),
            make_item("2", [make_log("21", "c")]),
            make_item("3", [make_log("31", "d")]),
        ],
    )

    assert await db.delete_logs_by_ids(PROJECT_ID, ["11", "21", "missing"]) == 2

    stored = {
        item.test_item_id: item
        async for item in db._iter_items(
            PROJECT_ID, text("true"), FieldSelection.parse(["log_count", "logs", "merged_small_logs"])
        )
    }
    assert sorted(stored) == ["1", "3"]
    assert stored["1"].log_count == 1
    assert [log.log_id for log in stored["1"].logs or []] == ["12"]
    assert [log.log_ids for log in stored["1"].merged_small_logs or []] == [["12"]]


async def test_delete_test_items_and_launches(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "a")], launch_id=1),
            make_item("2", [make_log("21", "b")], launch_id=1),
            make_item("3", [make_log("31", "c")], launch_id=2),
            make_item("4", [make_log("41", "d")], launch_id=3),
        ],
    )

    assert await db.delete_test_items(PROJECT_ID, ["1", "missing"]) == 1
    assert await db.delete_by_launch_ids(PROJECT_ID, ["1", "2"]) == 2
    assert [item.test_item_id async for item in db.iter_items_by_issue_types(PROJECT_ID, ["pb"])] == ["4"]


async def test_delete_by_launch_start_time_range_includes_the_whole_end_day(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "a")], launch_start_time="2024-12-31 23:59:59"),
            make_item("2", [make_log("21", "b")], launch_start_time="2025-01-01 00:00:00"),
            make_item("3", [make_log("31", "c")], launch_start_time="2025-01-02 23:59:59"),
            make_item("4", [make_log("41", "d")], launch_start_time="2025-01-03 00:00:00"),
        ],
    )

    assert await db.delete_by_launch_start_time_range(PROJECT_ID, "2025-01-01", "2025-01-02") == 2
    assert sorted([item.test_item_id async for item in db.iter_items_by_issue_types(PROJECT_ID, ["pb"])]) == ["1", "4"]


async def test_delete_by_log_time_range(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item(
                "1",
                [
                    make_log("11", "a", log_time="2025-01-01 00:00:00"),
                    make_log("12", "b", log_time="2025-01-05 00:00:00"),
                ],
            ),
            make_item("2", [make_log("21", "c", log_time="2025-01-02 12:00:00")]),
        ],
    )

    assert await db.delete_by_log_time_range(PROJECT_ID, "2025-01-01 00:00:00", "2025-01-03 00:00:00") == 2

    stored = await collect(db.iter_items_by_issue_types(PROJECT_ID, ["pb"]))
    assert [(item.test_item_id, [log.log_id for log in item.logs or []]) for item in stored] == [("1", ["12"])]


# Reads


async def test_iter_items_by_issue_types_pages_through_all_items(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item(str(i), [make_log(f"{i}1", "a")], issue_type=issue)
            for i, issue in enumerate(["PB001", "ab001", "si001", "pb_x", "ti001"])
        ],
    )

    found = await collect(db.iter_items_by_issue_types(PROJECT_ID, ["pb", "ab"]))

    assert sorted(item.test_item_id for item in found) == ["0", "1", "3"]


async def test_find_cluster_item(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "a", cluster_id="5")], issue_type=None),
            make_item("2", [make_log("21", "a", cluster_id="5")], launch_id=7),
            make_item("3", [make_log("31", "a", cluster_id="6"), make_log("32", "b", cluster_id="5")]),
        ],
    )

    item = await db.find_cluster_item(PROJECT_ID, LAUNCH_ID - 1, 5)

    assert item is not None
    assert item.test_item_id == "3"
    assert [log.log_id for log in item.logs or []] == ["31", "32"]
    assert await db.find_cluster_item(PROJECT_ID, LAUNCH_ID - 1, 8) is None


async def test_search_for_similar_logs_finds_to_investigate_items_with_error_logs(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "a")], issue_type="ti001", launch_id=1),
            make_item("2", [make_log("21", "a")], issue_type="pb001", launch_id=1),
            make_item("3", [make_log("31", "a", log_level=20000)], issue_type="ti001", launch_id=1),
            make_item("4", [make_log("41", "a")], issue_type="ti001", launch_id=2),
            make_item("5", [make_log("51", "a")], issue_type="TI001", launch_id=1),
            make_item("6", [make_log("61", "a")], issue_type="ti001", launch_id=3),
        ],
    )
    search_request = SearchLogs(
        launchId=1,
        launchName=LAUNCH_NAME,
        itemId=5,
        projectId=PROJECT_ID,
        filteredLaunchIds=[1, 3],
        logMessages=["a"],
        logLines=-1,
    )

    hits = await db.search_for_similar_logs(search_request, ["a"])

    assert sorted(hit.source.test_item_id for hit in hits) == ["1", "6"]


# Similar Test Item searches


async def test_analysis_min_should_match_boundary(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("all", [make_log("1", terms(10))]),
            make_item("eight", [make_log("2", terms(8))]),
            make_item("seven", [make_log("3", terms(7))]),
        ],
    )

    found = await analysis_ids(db, make_launch(), request_item(make_log("r", terms(10))))

    assert sorted(found) == ["all", "eight"]


async def test_analysis_ignores_terms_not_stored(db: PgDbAccess):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("1", terms(4))])])

    # Unknown terms do not count, as `more_like_this` drops terms without document frequency
    found = await analysis_ids(
        db, make_launch(), request_item(make_log("r", f"{terms(4)} unknown1 unknown2 unknown3"))
    )

    assert found == ["1"]


async def test_analysis_filters_by_status_codes(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("same", [make_log("1", terms(5), status_codes="400 401")]),
            make_item("reversed", [make_log("2", terms(5), status_codes="401 400")]),
            make_item("none", [make_log("3", terms(5))]),
        ],
    )

    assert await analysis_ids(db, make_launch(), request_item(make_log("r", terms(5), status_codes="400 401"))) == [
        "same"
    ]
    assert await analysis_ids(db, make_launch(), request_item(make_log("r", terms(5)))) == ["none"]


async def test_analysis_excludes_to_investigate_and_request_items(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("ti", [make_log("1", terms(5))], issue_type="ti001"),
            make_item("request", [make_log("2", terms(5))]),
            make_item("no_issue", [make_log("3", terms(5))], issue_type=None),
            make_item("nd", [make_log("4", terms(5))], issue_type="nd001"),
        ],
    )

    assert await analysis_ids(db, make_launch(), request_item(make_log("r", terms(5)))) == ["nd"]


@pytest.mark.parametrize(
    "analyzer_mode, expected",
    [
        ("ALL", ["other_name", "previous"]),
        ("LAUNCH_NAME", ["previous"]),
        ("CURRENT_LAUNCH", ["current"]),
        ("PREVIOUS_LAUNCH", ["previous"]),
        ("CURRENT_AND_THE_SAME_NAME", ["current", "previous"]),
    ],
)
async def test_analysis_launch_constraints(db: PgDbAccess, analyzer_mode: str, expected: list[str]):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("current", [make_log("1", terms(5))], launch_id=LAUNCH_ID),
            make_item("previous", [make_log("2", terms(5))], launch_id=LAUNCH_ID - 1),
            make_item("other_name", [make_log("3", terms(5))], launch_id=LAUNCH_ID - 2, launch_name="Smoke"),
        ],
    )

    found = await analysis_ids(db, make_launch(analyzer_mode), request_item(make_log("r", terms(5))))

    assert sorted(found) == expected


async def test_analysis_orders_by_score_then_newest(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("old", [make_log("1", terms(10))], start_time="2025-01-01 00:00:00"),
            make_item("new", [make_log("2", terms(10))], start_time="2025-01-02 00:00:00"),
            make_item("partial", [make_log("3", terms(9))], start_time="2025-01-03 00:00:00"),
        ],
    )

    found = await analysis_ids(db, make_launch(), request_item(make_log("r", terms(10))))

    assert found == ["new", "old", "partial"]


async def test_analysis_time_decay_prefers_closer_items(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("far", [make_log("1", terms(10))], start_time="2024-01-01 00:00:00"),
            make_item("close", [make_log("2", terms(9))], start_time="2025-01-09 00:00:00"),
        ],
    )

    item = request_item(make_log("r", terms(10)), start_time="2025-01-10 00:00:00")

    assert await analysis_ids(db, make_launch(), item) == ["close", "far"]


async def test_analysis_inner_hits(db: PgDbAccess):
    logs = [make_log(str(i), terms(10 - i)) for i in range(5)] + [make_log("timeout", "database timeout reached")]
    await db.index_test_items(PROJECT_ID, [make_item("1", logs)])
    item = request_item(make_log("r0", terms(10)), make_log("r1", "database timeout reached"))

    results = await collect(db.iter_analysis_candidates(make_launch(), [item], 10))

    hits = results[0][1]
    assert len(hits) == 1
    inner_hits = hits[0].inner_hits or {}
    assert {name: [log.source.log_id for log in group] for name, group in inner_hits.items()} == {
        "log_0": ["0", "1", "2"],
        "log_1": ["timeout"],
    }
    assert hits[0].source.logs is not None
    assert len(hits[0].source.logs) == 6


async def test_analysis_all_messages_should_match(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("both", [make_log("1", terms(5)), make_log("2", "database timeout reached")]),
            make_item("one", [make_log("3", terms(5))]),
        ],
    )
    item = request_item(make_log("r0", terms(5)), make_log("r1", "database timeout reached"))

    assert sorted(await analysis_ids(db, make_launch(), item)) == ["both", "one"]
    assert await analysis_ids(db, make_launch(allMessagesShouldMatch=True), item) == ["both"]


async def test_analysis_skips_request_items_without_logs(db: PgDbAccess):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("1", terms(5))])])
    items = [request_item(), request_item(make_log("r", terms(5)))]

    results = [
        (position, [hit.source.test_item_id for hit in hits])
        async for position, hits in db.iter_analysis_candidates(make_launch(), items, 1)
    ]

    assert results == [(1, ["1"])]


async def test_find_items_by_error_hash(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("a", [make_log("1", "x")], error_hash="h", test_case_hash=1, start_time="2025-01-01 00:00:00"),
            make_item("b", [make_log("2", "x")], error_hash="h", test_case_hash=1, start_time="2025-01-02 00:00:00"),
            make_item("c", [make_log("3", "x")], error_hash="h", test_case_hash=1, start_time="2025-01-02 00:00:00"),
            make_item("d", [make_log("4", "x")], error_hash="h", test_case_hash=2, start_time="2025-01-03 00:00:00"),
            make_item("ti", [make_log("5", "x")], error_hash="h", test_case_hash=1, issue_type="ti001"),
            make_item("other", [make_log("6", "x")], error_hash="g", test_case_hash=1),
        ],
    )
    items = [
        request_item(error_hash="h", test_case_hash=1),
        request_item(error_hash="h"),
        request_item(),
    ]

    same_test = await db.find_items_by_error_hash(make_launch(), items, size=2, same_test_case=True, batch_size=10)
    any_test = await db.find_items_by_error_hash(make_launch(), items, size=10, same_test_case=False, batch_size=10)

    assert [[hit.source.test_item_id for hit in hits] for hits in same_test] == [["c", "b"], [], []]
    assert [[hit.source.test_item_id for hit in hits] for hits in any_test] == [
        ["d", "c", "b", "a"],
        ["d", "c", "b", "a"],
        [],
    ]
    assert same_test[0][0].source.logs is None


async def test_find_similar_items_for_suggest_boosts_but_does_not_filter_launches(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("same_name", [make_log("1", terms(5))], start_time="2025-01-01 00:00:00"),
            make_item("other_name", [make_log("2", terms(5))], launch_name="Smoke", start_time="2025-01-02 00:00:00"),
        ],
    )
    test_item_info = TestItemInfo(launchId=LAUNCH_ID, project=PROJECT_ID, launchName=LAUNCH_NAME)

    hits = await db.find_similar_items_for_suggest(test_item_info, request_item(make_log("r", terms(5))))

    assert [hit.source.test_item_id for hit in hits] == ["same_name", "other_name"]


async def test_find_similar_items_for_training(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("pb", [make_log("1", terms(5))], issue_type="pb001"),
            make_item("ab", [make_log("2", terms(5))], issue_type="ab001"),
            make_item("nd", [make_log("3", terms(5))], issue_type="nd001"),
        ],
    )
    requests = [(request_item(make_log("r", terms(5))), "ab001"), (request_item(), "")]

    suggestion = await db.find_similar_items_for_training(PROJECT_ID, ModelType.suggestion, requests)
    analysis = await db.find_similar_items_for_training(PROJECT_ID, ModelType.auto_analysis, requests)

    assert [sorted(hit.source.test_item_id for hit in hits) for hits in suggestion] == [["nd", "pb"], []]
    assert [sorted(hit.source.test_item_id for hit in hits) for hits in analysis] == [["pb"], []]


@pytest.mark.parametrize("model_type", [ModelType.suggestion, ModelType.auto_analysis])
async def test_find_similar_items_for_training_searches_requests_of_a_launch_together(
    db: PgDbAccess, model_type: ModelType
):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("pb", [make_log("1", terms(5))], issue_type="pb001", launch_id=LAUNCH_ID),
            make_item("ab", [make_log("2", terms(5))], issue_type="ab001", launch_id=LAUNCH_ID + 1),
            make_item("si", [make_log("3", terms(5))], issue_type="si001", launch_id=LAUNCH_ID + 2),
        ],
    )
    log = make_log("r", terms(5))
    requests = [
        (request_item(log), "ab001"),
        (request_item(log).model_copy(update={"launch_id": str(LAUNCH_ID + 1)}), "ab001"),
        (request_item(log), "ab001"),
        (request_item(log), "pb001"),
    ]
    expected = [await db.find_similar_items_for_training(PROJECT_ID, model_type, [request]) for request in requests]

    with mock.patch.object(db, "_run_item_searches", wraps=db._run_item_searches) as run_mock:
        found = await db.find_similar_items_for_training(PROJECT_ID, model_type, requests)

    # One group per launch and excluded issue type
    assert [[position for position, _ in call.args[2]] for call in run_mock.call_args_list] == [[0, 2], [1], [3]]
    assert [[hit.source.test_item_id for hit in hits] for hits in found] == [
        [hit.source.test_item_id for hit in hits[0]] for hits in expected
    ]


# Clustering


def _cluster_ids(hits_groups: list[list]) -> list[list[tuple[str, list[str]]]]:
    return [
        [
            (
                hit.source.test_item_id,
                [
                    getattr(log.source, "log_id", None) or ",".join(log.source.log_ids)
                    for logs in (hit.inner_hits or {}).values()
                    for log in logs
                ],
            )
            for hit in hits
        ]
        for hits in hits_groups
    ]


async def test_cluster_queries_are_planned_with_their_values(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID, [make_item("1", [make_log("11", terms(10), cluster_message="c", cluster_with_numbers=True)])]
    )
    plan_cache_modes = []
    original_run = db._run_cluster_query

    async def run_cluster_query(connection, query, merged):
        plan_cache_modes.append((await connection.execute(text("SHOW plan_cache_mode"))).scalar_one())
        return await original_run(connection, query, merged)

    launch_info = LaunchInfoForClustering(launch=make_launch(), project=PROJECT_ID, numberOfLogLines=-1)
    # More requests than connections a batch runs its queries on
    requests_number = pg_client.CLUSTER_CONNECTIONS + 2
    requests = [
        (ClusterLog.create("request", terms(10), make_log(f"r{i}", terms(10))), 0.95) for i in range(requests_number)
    ]
    with mock.patch.object(db, "_run_cluster_query", run_cluster_query):
        hits = await collect(db.find_cluster_candidates(launch_info, requests))

    assert [[hit.source.test_item_id for hit in batch] for batch in hits] == [["1"]] * requests_number
    assert plan_cache_modes == ["force_custom_plan"] * requests_number
    async with db._connect() as connection:
        assert (await connection.execute(text("SHOW plan_cache_mode"))).scalar_one() == "auto"


async def test_failed_cluster_query_cancels_the_other_ones(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID, [make_item("1", [make_log("11", terms(10), cluster_message="c", cluster_with_numbers=True)])]
    )
    cancelled = []
    waiting = []
    all_waiting = asyncio.Event()

    async def run_cluster_query(connection, query, merged):
        if query[1]["item_id"] == "failing":
            await all_waiting.wait()
            raise RuntimeError("cluster query failed")
        waiting.append(query[1]["item_id"])
        if len(waiting) == pg_client.CLUSTER_CONNECTIONS - 1:
            all_waiting.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(query[1]["item_id"])
            raise
        return []

    launch_info = LaunchInfoForClustering(launch=make_launch(), project=PROJECT_ID, numberOfLogLines=-1)
    requests = [
        (ClusterLog.create("failing" if i == 0 else f"waiting{i}", terms(10), make_log(f"r{i}", terms(10))), 0.95)
        for i in range(pg_client.CLUSTER_CONNECTIONS)
    ]
    candidates = db.find_cluster_candidates(launch_info, requests)
    with mock.patch.object(db, "_run_cluster_query", run_cluster_query):
        with pytest.raises(ExceptionGroup) as error:
            await collect(candidates)

    assert [str(exception) for exception in error.value.exceptions] == ["cluster query failed"]
    assert sorted(cancelled) == [f"waiting{i}" for i in range(1, pg_client.CLUSTER_CONNECTIONS)]


async def test_find_cluster_candidates(db: PgDbAccess):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", terms(10), cluster_message="c", cluster_with_numbers=True)]),
            make_item("2", [make_log("21", terms(10), cluster_message="c", cluster_with_numbers=False)]),
            make_item("3", [make_log("31", terms(10))]),
            make_item(
                "4", [make_log("41", terms(10), cluster_message="c", cluster_with_numbers=True)], launch_id=LAUNCH_ID
            ),
            make_item(
                "5",
                [make_log("51", "x")],
                merged_small_logs=[
                    MergedLogData(log_ids=["51", "52"], log_level=40000, whole_message=terms(3), cluster_message="c")
                ],
            ),
        ],
    )
    launch = make_launch()
    log = ClusterLog.create("request", terms(10), make_log("r", terms(10)))
    merged_log = ClusterLog.create(
        "request", terms(3), MergedLogData(log_ids=["r"], log_level=40000, whole_message=terms(3))
    )

    with_numbers = LaunchInfoForClustering(launch=launch, project=PROJECT_ID, numberOfLogLines=-1)
    clean_numbers = LaunchInfoForClustering(launch=launch, project=PROJECT_ID, numberOfLogLines=-1, cleanNumbers=True)
    for_update = LaunchInfoForClustering(launch=launch, project=PROJECT_ID, numberOfLogLines=-1, forUpdate=True)

    assert _cluster_ids(
        await collect(db.find_cluster_candidates(with_numbers, [(log, 0.95), (merged_log, 0.95)]))
    ) == [
        [("1", ["11"])],
        [],
    ]
    assert _cluster_ids(
        await collect(db.find_cluster_candidates(clean_numbers, [(merged_log, 0.95), (log, 0.95)]))
    ) == [
        [("5", ["51,52"])],
        [("2", ["21"])],
    ]
    assert sorted(_cluster_ids(await collect(db.find_cluster_candidates(for_update, [(log, 0.95)])))[0]) == [
        ("1", ["11"]),
        ("4", ["41"]),
    ]


# Contents, signatures and term statistics


async def count_rows(engine: AsyncEngine, app_config: ApplicationConfig, table: str) -> int:
    async with engine.connect() as connection:
        result = await connection.execute(text(f'SELECT count(*) FROM "{app_config.dbSchema}".{table}'))
        return int(result.scalar_one())


async def term_counts(engine: AsyncEngine, app_config: ApplicationConfig, field: str) -> dict[str, int]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(f'SELECT term, doc_count FROM "{app_config.dbSchema}".term_stat WHERE field = :field'),
            {"field": field},
        )
        return {str(term): int(doc_count) for term, doc_count in rows}


def same_test(item: TestItemIndexData, name: str = "same test") -> TestItemIndexData:
    item.test_item_name = name
    return item


async def test_logs_differing_by_not_searched_fields_share_a_content(
    db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig
):
    def log_with_numbers(log_id: str, number: int) -> LogData:
        return make_log(log_id, "alpha bravo").model_copy(
            update={"message": f"alpha bravo {number}", "detected_message_extended": f"alpha bravo {number}"}
        )

    await db.index_test_items(
        PROJECT_ID, [make_item("1", [log_with_numbers("11", 1)]), make_item("2", [log_with_numbers("21", 2)])]
    )

    assert await count_rows(engine, app_config, "log_content") == 1
    stored = {item.test_item_id: item async for item in db._iter_items(PROJECT_ID, text("true"), ALL_FIELDS)}
    assert [(log.message, log.detected_message_extended) for log in stored["1"].logs] == [
        ("alpha bravo 1", "alpha bravo 1")
    ]
    assert [(log.message, log.detected_message_extended) for log in stored["2"].logs] == [
        ("alpha bravo 2", "alpha bravo 2")
    ]


async def test_index_stores_contents_once(db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "alpha bravo")]),
            make_item("2", [make_log("21", "alpha bravo"), make_log("22", "charlie")]),
            same_test(make_item("3", [make_log("31", "alpha bravo")])),
            same_test(make_item("4", [make_log("41", "alpha bravo")])),
        ],
    )

    assert await count_rows(engine, app_config, "log") == 5
    assert await count_rows(engine, app_config, "log_content") == 2
    assert await count_rows(engine, app_config, "signature") == 3
    assert await term_counts(engine, app_config, "log.message_extended") == {
        "": 2,
        "alpha": 1,
        "bravo": 1,
        "charlie": 1,
    }
    # "same" is a stopword
    assert await term_counts(engine, app_config, "test_item.test_item_name") == {"": 3, "test": 3, "1": 1, "2": 1}
    stored = await collect(db.iter_items_by_issue_types(PROJECT_ID, ["pb"]))
    assert {item.test_item_id: [log.message for log in item.logs or []] for item in stored} == {
        "1": ["alpha bravo"],
        "2": ["alpha bravo", "charlie"],
        "3": ["alpha bravo"],
        "4": ["alpha bravo"],
    }


async def test_deletes_remove_contents_and_signatures_nothing_refers_to(
    db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig
):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item("1", [make_log("11", "alpha bravo")]),
            same_test(make_item("2", [make_log("21", "alpha bravo")])),
            same_test(make_item("3", [make_log("31", "alpha bravo")])),
            make_item("4", [make_log("41", "charlie delta")], launch_id=7),
        ],
    )

    assert await db.delete_by_launch_ids(PROJECT_ID, ["7"]) == 1
    assert await count_rows(engine, app_config, "log_content") == 1
    assert await term_counts(engine, app_config, "log.message_extended") == {"": 1, "alpha": 1, "bravo": 1}

    assert await db.delete_test_items(PROJECT_ID, ["2"]) == 1
    assert await count_rows(engine, app_config, "signature") == 2

    assert await db.delete_test_items(PROJECT_ID, ["1", "3"]) == 2
    assert await count_rows(engine, app_config, "signature") == 0
    assert await count_rows(engine, app_config, "log_content") == 0
    assert await count_rows(engine, app_config, "term_stat") == 0


async def test_replaced_test_items_release_old_contents(
    db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig
):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("11", "alpha bravo")])])

    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("12", "charlie")])])

    assert await count_rows(engine, app_config, "log_content") == 1
    assert await count_rows(engine, app_config, "signature") == 1
    assert await term_counts(engine, app_config, "log.message_extended") == {"": 1, "charlie": 1}


async def test_delete_index_removes_contents_of_the_project_only(
    db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig
):
    await db.index_test_items(PROJECT_ID, [make_item("1", [make_log("11", "alpha bravo")])])
    await db.index_test_items(OTHER_PROJECT_ID, [make_item("1", [make_log("11", "alpha bravo")])])

    assert await db.delete_index(PROJECT_ID)

    assert await count_rows(engine, app_config, "log_content") == 1
    assert await count_rows(engine, app_config, "signature") == 1
    assert await term_counts(engine, app_config, "log.message_extended") == {"": 1, "alpha": 1, "bravo": 1}


async def test_deleted_logs_change_the_signature(db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig):
    await db.index_test_items(
        PROJECT_ID, [make_item("1", [make_log("11", terms(5)), make_log("12", "database timeout reached")])]
    )

    assert await db.delete_logs_by_ids(PROJECT_ID, ["12"]) == 1

    assert await count_rows(engine, app_config, "log_content") == 1
    assert await analysis_ids(db, make_launch(), request_item(make_log("r", "database timeout reached"))) == []
    assert await analysis_ids(db, make_launch(), request_item(make_log("r", terms(5)))) == ["1"]


@pytest.mark.parametrize("deletion", ["log_ids", "log_time"])
async def test_deleting_the_last_logs_releases_merged_log_contents(
    db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig, deletion: str
):
    await db.index_test_items(
        PROJECT_ID,
        [
            make_item(
                "1",
                [make_log("11", "alpha bravo", log_time="2025-01-01 00:00:00")],
                merged_small_logs=[MergedLogData(log_ids=["11"], log_level=40000, whole_message="charlie delta")],
            ),
            make_item(
                "2",
                [make_log("21", "echo", log_time="2025-01-05 00:00:00")],
                merged_small_logs=[MergedLogData(log_ids=["21"], log_level=40000, whole_message="foxtrot")],
            ),
        ],
    )

    if deletion == "log_ids":
        assert await db.delete_logs_by_ids(PROJECT_ID, ["11"]) == 1
    else:
        assert await db.delete_by_log_time_range(PROJECT_ID, "2025-01-01 00:00:00", "2025-01-03 00:00:00") == 1

    # Deleting Test Item 1 deletes its merged log too, the contents of both are released
    assert await count_rows(engine, app_config, "test_item") == 1
    assert await count_rows(engine, app_config, "merged_log") == 1
    assert await count_rows(engine, app_config, "log_content") == 2
    assert await term_counts(engine, app_config, "log.message_extended") == {"": 1, "echo": 1}
    assert await term_counts(engine, app_config, "merged_log.whole_message") == {"": 1, "foxtrot": 1}


async def test_merged_logs_are_stored_as_contents(db: PgDbAccess, engine: AsyncEngine, app_config: ApplicationConfig):
    merged = MergedLogData(log_ids=["11"], log_level=40000, whole_message="alpha bravo", potential_status_codes="404")
    await db.index_test_items(
        PROJECT_ID, [make_item("1", [make_log("11", "alpha bravo")], merged_small_logs=[merged])]
    )

    assert await count_rows(engine, app_config, "log_content") == 2
    assert await term_counts(engine, app_config, "merged_log.whole_message") == {"": 1, "alpha": 1, "bravo": 1}
    replaced = MergedLogData(log_ids=["11"], log_level=40000, whole_message="charlie")
    response = await db.update_cluster_info(
        PROJECT_ID, [], [MergedLogsClusterData(test_item_id="1", merged_small_logs=[replaced])]
    )
    assert response.took == 1
    assert await term_counts(engine, app_config, "merged_log.whole_message") == {"": 1, "charlie": 1}


# Searches of many Test Items with the same signature


async def test_suggest_finds_the_best_test_items_of_a_signature(db: PgDbAccess):
    recent = [
        same_test(make_item(f"r{i:02d}", [make_log(f"r{i}", terms(5))], launch_name="Other", is_auto_analyzed=True))
        for i in range(25)
    ]
    for i, item in enumerate(recent):
        item.start_time = f"2025-01-{i + 1:02d} 00:00:00"
    manual = [
        same_test(
            make_item(f"m{i}", [make_log(f"m{i}", terms(5))], launch_name="Other", start_time=f"2024-06-0{i + 1}")
        )
        for i in range(3)
    ]
    same_launch = [
        same_test(
            make_item(
                f"n{i}",
                [make_log(f"n{i}", terms(5))],
                start_time=f"2024-05-0{i + 1}",
                is_auto_analyzed=True,
            )
        )
        for i in range(3)
    ]
    await db.index_test_items(PROJECT_ID, recent + manual + same_launch)
    test_item_info = TestItemInfo(launchId=LAUNCH_ID, project=PROJECT_ID, launchName=LAUNCH_NAME)

    hits = await db.find_similar_items_for_suggest(test_item_info, request_item(make_log("r", terms(5))))

    # Manually analyzed Test Items are boosted the most, then ones of the same launch name, then the latest
    assert [hit.source.test_item_id for hit in hits] == [
        "m2",
        "m1",
        "m0",
        "n2",
        "n1",
        "n0",
        *[f"r{i:02d}" for i in range(24, 10, -1)],
    ]


async def test_analysis_time_decay_on_both_sides_of_the_request_time(db: PgDbAccess):
    later = [
        same_test(
            make_item(
                f"later{i:02d}",
                [make_log(f"l{i}", terms(5))],
                start_time=(datetime(2025, 3, 1) + timedelta(days=i)).strftime("%Y-%m-%d %H:%M:%S"),
            )
        )
        for i in range(40)
    ]
    earlier = same_test(make_item("earlier", [make_log("e", terms(5))], start_time="2025-01-31 00:00:00"))
    await db.index_test_items(PROJECT_ID, later + [earlier])

    found = await analysis_ids(
        db, make_launch(), request_item(make_log("r", terms(5)), start_time="2025-02-01 00:00:00")
    )

    # Test Items after the request time decay as ones before it, the closest ones are the best
    assert found == ["earlier", *[f"later{i:02d}" for i in range(29)]]


REQUEST_START_TIME = datetime(2025, 2, 1)


def later_item(test_item_id: str, after_request: timedelta) -> TestItemIndexData:
    start_time = (REQUEST_START_TIME + after_request).strftime("%Y-%m-%d %H:%M:%S")
    return same_test(make_item(test_item_id, [make_log(f"{test_item_id}-log", terms(5))], start_time=start_time))


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        # Time decay starts after a day, Test Items of the first day have the same score: the latest ones are the best
        (
            [later_item(f"m{i:02d}", timedelta(minutes=i)) for i in range(1, ANALYSIS_QUERY_SIZE + 2)],
            [f"m{i:02d}" for i in range(ANALYSIS_QUERY_SIZE + 1, 1, -1)],
        ),
        # Time decay does not go below its lowest multiplier, reached after about 71 days with the default decay
        (
            [later_item(f"d{i:03d}", timedelta(days=100 + i)) for i in range(1, ANALYSIS_QUERY_SIZE + 2)],
            [f"d{i:03d}" for i in range(ANALYSIS_QUERY_SIZE + 1, 1, -1)],
        ),
        # Decayed Test Items with the same start time are ordered by the identifier, the greatest first
        (
            [later_item(f"d{i:02d}", timedelta(days=i)) for i in range(2, ANALYSIS_QUERY_SIZE + 1)]
            + [later_item(test_item_id, timedelta(days=40)) for test_item_id in ("same-a", "same-b")],
            [f"d{i:02d}" for i in range(2, ANALYSIS_QUERY_SIZE + 1)] + ["same-b"],
        ),
    ],
    ids=["first-day", "lowest-decay", "same-start-time"],
)
async def test_analysis_later_test_items_with_the_same_score_are_the_latest_ones(
    db: PgDbAccess, items: list[TestItemIndexData], expected: list[str]
):
    await db.index_test_items(PROJECT_ID, items)

    found = await analysis_ids(
        db,
        make_launch(),
        request_item(make_log("r", terms(5)), start_time=REQUEST_START_TIME.strftime("%Y-%m-%d %H:%M:%S")),
    )

    # The order of found Test Items: the score, then the latest start time, then the greatest identifier
    assert found == expected


async def test_search_reads_signatures_until_none_can_beat_found_items(
    db: PgDbAccess, monkeypatch: pytest.MonkeyPatch
):
    items = [
        make_item(f"{matched}_{i}", [make_log(f"{matched}_{i}", terms(matched))], start_time=f"2025-01-{i + 1:02d}")
        for matched in range(6, 11)
        for i in range(8)
    ]
    await db.index_test_items(PROJECT_ID, items)
    item = request_item(make_log("r", terms(10)), start_time="2025-01-20 00:00:00")
    expected = await analysis_ids(db, make_launch(), item)

    monkeypatch.setattr("app.db.pg_db_access.SIGNATURE_BATCH_SIZE", 1)

    assert await analysis_ids(db, make_launch(), item) == expected
    # 8 of 10 terms are required: Test Items with 6 and 7 terms do not match
    assert sorted(expected) == sorted(f"{matched}_{i}" for matched in (8, 9, 10) for i in range(8))
    assert expected[0] == "10_7"


async def test_search_looks_up_signatures_by_chunks_of_contents(db: PgDbAccess, monkeypatch: pytest.MonkeyPatch):
    # Every Test Item has two matching logs, so its signature has contents of different chunks
    items = [
        make_item(
            f"item{i}",
            [make_log(f"a{i}", f"{terms(9)} first{i}"), make_log(f"b{i}", f"{terms(9)} second{i}")],
            start_time=f"2025-01-{i + 1:02d}",
        )
        for i in range(12)
    ]
    await db.index_test_items(PROJECT_ID, items)
    item = request_item(make_log("r", terms(10)), start_time="2025-01-20 00:00:00")
    expected = await analysis_ids(db, make_launch(), item)

    monkeypatch.setattr("app.db.pg_db_access.SIGNATURE_LOOKUP_CHUNK_SIZE", 1)

    assert await analysis_ids(db, make_launch(), item) == expected
    assert sorted(expected) == sorted(f"item{i}" for i in range(12))


async def test_search_finds_test_items_without_start_time_or_auto_analysis_flag(db: PgDbAccess):
    dated = [
        same_test(make_item(f"dated{i:02d}", [make_log(f"d{i}", terms(5))], start_time=f"2025-01-{i + 1:02d}"))
        for i in range(25)
    ]
    undated = same_test(make_item("undated", [make_log("u", terms(5))]))
    undated.start_time = None
    unflagged = same_test(make_item("unflagged", [make_log("f", terms(5))], start_time="2024-01-01 00:00:00"))
    unflagged.is_auto_analyzed = None
    await db.index_test_items(PROJECT_ID, [*dated, undated, unflagged])

    found = await analysis_ids(
        db, make_launch(), request_item(make_log("r", terms(5)), start_time="2025-02-01 00:00:00")
    )

    # A Test Item without the start time is not decayed, one without the flag is not boosted as a manually analyzed
    assert found[0] == "undated"
    assert "unflagged" not in found[:26]
    assert len(found) == 27
