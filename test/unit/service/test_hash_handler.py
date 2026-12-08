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

"""Unit tests for the error hash handlers of the auto-analysis chain."""

import json
from typing import Optional
from unittest import mock

from app.commons.model.db import Hit
from app.commons.model.handler import AnalysisContext
from app.commons.model.launch_objects import AnalyzerConf, Launch, LaunchAnalysisStats, Log, TestItem
from app.commons.model.ml import ModelType
from app.commons.model.processing import ReplyType
from app.commons.model.test_item_index import TestItemIndexData
from app.db.db_access import DbAccess
from app.service.analysis import (
    AnyTestHashHandler,
    BoostingHandler,
    SameTestHashHandler,
)
from app.service.auto_analyzer_service import AutoAnalyzerService, prepare_request_items_for_launch
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG, async_iter
from test.replies import payload

LAUNCH_ID = 10
PROJECT_ID = 1


def build_launch(item_ids: list[int], test_case_hash: Optional[int] = None) -> Launch:
    return Launch(
        launchId=LAUNCH_ID,
        project=PROJECT_ID,
        launchName="Launch",
        analyzerConfig=AnalyzerConf(analyzerMode="ALL"),
        testItems=[
            TestItem(
                testItemId=item_id,
                isAutoAnalyzed=False,
                testCaseHash=item_id if test_case_hash is None else test_case_hash,
                logs=[Log(logId=item_id * 10, logLevel=40000, message=f"Unable to create user\nerror code {item_id}")],
            )
            for item_id in item_ids
        ],
    )


def build_context(launch: Launch) -> AnalysisContext:
    stats = LaunchAnalysisStats(
        launch_id=launch.launchId,
        launch_name=launch.launchName,
        project_id=launch.project,
        number_of_log_lines=-1,
        min_should_match=80,
        module_version=["test"],
    )
    return AnalysisContext(launch=launch, stats=stats, chosen_namespaces={})


def build_hit(
    test_item_id: int, issue_type: Optional[str], start_time: str = "2026-10-01 10:00:00", test_case_hash: int = 1
) -> Hit:
    source = {
        "test_item_id": str(test_item_id),
        "launch_id": "5",
        "issue_type": issue_type,
        "test_case_hash": test_case_hash,
        "start_time": start_time,
    }
    return Hit[TestItemIndexData].from_dict({"_id": str(test_item_id), "_score": None, "_source": source})


def build_db_access(*lookups: list[list[Hit]]) -> mock.Mock:
    """Build a data access mock returning the given error hash lookups, one per call, and no boosting candidates.

    :param lookups: Found Test Items aligned with the request Test Items, one list of them per lookup
    """
    db_access = mock.Mock(spec=DbAccess)
    db_access.find_items_by_error_hash.side_effect = list(lookups)
    db_access.iter_analysis_candidates.side_effect = lambda *_args, **_kwargs: async_iter([])
    return db_access


def build_handler(db_access: mock.Mock, lookup_batch_size: int = 200) -> SameTestHashHandler:
    return SameTestHashHandler(DEFAULT_SEARCH_CONFIG, db_access, lookup_batch_size=lookup_batch_size)


def get_ids(items: list[TestItemIndexData]) -> list[int]:
    return [int(item.test_item_id) for item in items]


def get_looked_up_ids(db_access: mock.Mock) -> list[list[int]]:
    return [get_ids(call.args[1]) for call in db_access.find_items_by_error_hash.call_args_list]


def get_analyzed_ids(db_access: mock.Mock) -> list[list[int]]:
    return [get_ids(call.args[1]) for call in db_access.iter_analysis_candidates.call_args_list]


async def test_single_earlier_run_is_enough() -> None:
    launch = build_launch([1])
    handler = build_handler(build_db_access([[build_hit(7, "pb001")]]))

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert [(r.result.testItem, r.result.issueType, r.result.relevantItem, r.handler) for r in results] == [
        (1, "pb001", 7, "hash_same_test")
    ]
    assert remaining == []


async def test_agreeing_runs_take_the_newest_as_relevant_item() -> None:
    launch = build_launch([1])
    hits = [
        build_hit(9, "ab_custom", "2026-10-03 10:00:00"),
        build_hit(8, "ab_custom", "2026-10-02 10:00:00"),
        build_hit(7, "ab_custom", "2026-10-01 10:00:00"),
    ]
    handler = build_handler(build_db_access([hits]))

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert [(r.result.issueType, r.result.relevantItem) for r in results] == [("ab_custom", 9)]
    assert remaining == []


async def test_conflicting_runs_are_passed_on() -> None:
    launch = build_launch([1])
    handler = build_handler(build_db_access([[build_hit(9, "pb001"), build_hit(8, "ab001")]]))

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert results == []
    assert get_ids(remaining) == [1]


async def test_items_without_earlier_runs_are_passed_on() -> None:
    launch = build_launch([1, 2])
    handler = build_handler(build_db_access([[build_hit(7, "si001")], []]))

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert [r.result.testItem for r in results] == [1]
    assert get_ids(remaining) == [2]


async def test_runs_without_issue_type_are_passed_on() -> None:
    launch = build_launch([1])
    handler = build_handler(build_db_access([[build_hit(7, "")]]))

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert results == []
    assert get_ids(remaining) == [1]


async def test_lookup_asks_for_the_latest_runs_of_the_same_test_case() -> None:
    launch = build_launch([1])
    items = prepare_request_items_for_launch(launch)
    db_access = build_db_access([[]])

    await build_handler(db_access).handle(build_context(launch), items)

    db_access.find_items_by_error_hash.assert_called_once_with(
        launch, items, size=3, same_test_case=True, batch_size=200
    )


async def test_lookup_batch_size_is_passed_to_data_access() -> None:
    launch = build_launch([1, 2, 3, 4, 5])
    items = prepare_request_items_for_launch(launch)
    db_access = build_db_access([[], [], [], [], [build_hit(7, "pb001")]])

    results, remaining = await build_handler(db_access, lookup_batch_size=2).handle(build_context(launch), items)

    db_access.find_items_by_error_hash.assert_called_once_with(
        launch, items, size=3, same_test_case=True, batch_size=2
    )
    assert [r.result.testItem for r in results] == [5]
    assert get_ids(remaining) == [1, 2, 3, 4]


def build_service(hash_match_same_test: bool, db_access: mock.Mock) -> AutoAnalyzerService:
    boosting_model = mock.Mock()
    boosting_model.feature_ids = [2, 3]
    boosting_model.is_custom = False
    boosting_model.get_model_info.return_value = ["global boosting model"]
    defect_type_model = mock.Mock()
    defect_type_model.get_model_info.return_value = ["global defect type model"]
    model_chooser = mock.AsyncMock()
    model_chooser.choose_model.side_effect = lambda project_id, model_type, **_: (
        boosting_model if model_type is ModelType.auto_analysis else defect_type_model
    )
    namespace_finder = mock.AsyncMock()
    namespace_finder.get_chosen_namespaces.return_value = {}
    search_config = DEFAULT_SEARCH_CONFIG.model_copy(update={"HashMatchSameTest": hash_match_same_test})
    service = AutoAnalyzerService(
        model_chooser, APP_CONFIG, search_config, db_access=db_access, namespace_finder=namespace_finder
    )
    return service


def test_chain_starts_with_boosting_when_hash_match_is_disabled() -> None:
    service = build_service(False, build_db_access())

    assert isinstance(service.chain, BoostingHandler)


def test_chain_starts_with_same_test_hash_match_when_enabled() -> None:
    service = build_service(True, build_db_access())

    assert isinstance(service.chain, SameTestHashHandler)
    assert isinstance(service.chain._next, BoostingHandler)


async def test_hash_matched_items_are_not_searched_by_boosting() -> None:
    db_access = build_db_access([[build_hit(7, "pb001")], []])
    service = build_service(True, db_access)

    replies = await service.analyze_logs([build_launch([1, 2])])

    assert get_looked_up_ids(db_access) == [[1, 2]]
    assert get_analyzed_ids(db_access) == [[2]]
    assert json.loads(payload(replies, ReplyType.ASYNC_REPLY)) == [
        {"testItem": 1, "issueType": "pb001", "relevantItem": 7}
    ]


OTHER_TEST = 2


def build_any_test_handler(db_access: mock.Mock) -> AnyTestHashHandler:
    return AnyTestHashHandler(DEFAULT_SEARCH_CONFIG, db_access)


async def analyze_by_any_test(hits: list[Hit]) -> tuple[list, list[TestItemIndexData]]:
    launch = build_launch([1])
    handler = build_any_test_handler(build_db_access([hits]))
    return await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))


async def test_any_test_takes_the_issue_type_all_test_cases_agree_on() -> None:
    results, remaining = await analyze_by_any_test(
        [
            build_hit(9, "pb001", "2026-10-03 10:00:00", test_case_hash=OTHER_TEST),
            build_hit(8, "pb001", "2026-10-02 10:00:00", test_case_hash=3),
        ]
    )

    assert [(r.result.testItem, r.result.issueType, r.result.relevantItem, r.handler) for r in results] == [
        (1, "pb001", 9, "hash_any_test")
    ]
    assert remaining == []


async def test_any_test_passes_on_conflicting_test_cases() -> None:
    results, remaining = await analyze_by_any_test(
        [build_hit(9, "pb001", test_case_hash=OTHER_TEST), build_hit(8, "ab001", test_case_hash=3)]
    )

    assert results == []
    assert get_ids(remaining) == [1]


async def test_any_test_takes_no_defect_of_the_newest_run_of_the_same_test_case() -> None:
    results, _ = await analyze_by_any_test(
        [
            build_hit(9, "pb001", "2026-10-03 10:00:00", test_case_hash=OTHER_TEST),
            build_hit(8, "nd_flaky", "2026-10-02 10:00:00", test_case_hash=1),
            build_hit(7, "pb001", "2026-10-01 10:00:00", test_case_hash=1),
        ]
    )

    assert [(r.result.issueType, r.result.relevantItem) for r in results] == [("nd_flaky", 8)]


async def test_any_test_skips_no_defect_when_the_newest_run_of_the_same_test_case_is_not_one() -> None:
    results, _ = await analyze_by_any_test(
        [
            build_hit(9, "pb001", "2026-10-03 10:00:00", test_case_hash=1),
            build_hit(8, "nd001", "2026-10-02 10:00:00", test_case_hash=1),
            build_hit(7, "nd001", "2026-10-01 10:00:00", test_case_hash=OTHER_TEST),
            build_hit(6, "pb001", "2026-09-30 10:00:00", test_case_hash=OTHER_TEST),
        ]
    )

    assert [(r.result.issueType, r.result.relevantItem) for r in results] == [("pb001", 9)]


async def test_any_test_ignores_no_defect_of_other_test_cases() -> None:
    results, _ = await analyze_by_any_test(
        [
            build_hit(9, "nd001", "2026-10-03 10:00:00", test_case_hash=OTHER_TEST),
            build_hit(8, "si001", "2026-10-02 10:00:00", test_case_hash=3),
        ]
    )

    assert [(r.result.issueType, r.result.relevantItem) for r in results] == [("si001", 8)]


async def test_any_test_passes_on_only_no_defect_of_other_test_cases() -> None:
    results, remaining = await analyze_by_any_test([build_hit(9, "nd001", test_case_hash=OTHER_TEST)])

    assert results == []
    assert get_ids(remaining) == [1]


async def test_any_test_looks_up_items_without_test_case_hash() -> None:
    launch = build_launch([1], test_case_hash=0)
    items = prepare_request_items_for_launch(launch)
    db_access = build_db_access([[build_hit(9, "nd001", test_case_hash=0), build_hit(8, "ab001", test_case_hash=0)]])

    results, remaining = await build_any_test_handler(db_access).handle(build_context(launch), items)

    db_access.find_items_by_error_hash.assert_called_once_with(
        launch, items, size=20, same_test_case=False, batch_size=200
    )
    assert [(r.result.issueType, r.result.relevantItem) for r in results] == [("ab001", 8)]
    assert remaining == []


def build_service_with_flags(same_test: bool, any_test: bool, db_access: mock.Mock) -> AutoAnalyzerService:
    service = build_service(same_test, db_access)
    search_config = service.search_cfg.model_copy(update={"HashMatchAnyTest": any_test})
    service = AutoAnalyzerService(
        service.model_chooser,
        APP_CONFIG,
        search_config,
        db_access=db_access,
        namespace_finder=service.namespace_finder,
    )
    return service


def test_chain_order_with_both_hash_matches_enabled() -> None:
    service = build_service_with_flags(True, True, build_db_access())

    assert isinstance(service.chain, SameTestHashHandler)
    assert isinstance(service.chain._next, AnyTestHashHandler)
    assert isinstance(service.chain._next._next, BoostingHandler)


def test_chain_with_only_any_test_hash_match_enabled() -> None:
    service = build_service_with_flags(False, True, build_db_access())

    assert isinstance(service.chain, AnyTestHashHandler)
    assert isinstance(service.chain._next, BoostingHandler)


async def test_each_link_gets_only_the_items_previous_links_did_not_analyze() -> None:
    db_access = build_db_access(
        [[build_hit(7, "pb001")], [], []],
        [[build_hit(8, "ab001", test_case_hash=OTHER_TEST)], []],
    )
    service = build_service_with_flags(True, True, db_access)

    replies = await service.analyze_logs([build_launch([1, 2, 3])])

    assert get_looked_up_ids(db_access) == [[1, 2, 3], [2, 3]]
    assert [call.kwargs["same_test_case"] for call in db_access.find_items_by_error_hash.call_args_list] == [
        True,
        False,
    ]
    assert get_analyzed_ids(db_access) == [[3]]
    assert json.loads(payload(replies, ReplyType.ASYNC_REPLY)) == [
        {"testItem": 1, "issueType": "pb001", "relevantItem": 7},
        {"testItem": 2, "issueType": "ab001", "relevantItem": 8},
    ]
