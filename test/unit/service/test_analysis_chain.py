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

"""Unit tests for the auto-analysis handler chain and its orchestration by AutoAnalyzerService."""

import json
import logging
from datetime import datetime
from typing import Optional
from unittest import mock

import pytest

from app.commons.model.handler import AnalysisContext, AnalysisHandler, HandlerResult
from app.commons.model.launch_objects import AnalysisResult, AnalyzerConf, Launch, LaunchAnalysisStats, Log, TestItem
from app.commons.model.processing import Reply, ReplyType
from app.commons.model.test_item_index import TestItemIndexData
from app.db.db_access import DbAccess
from app.service.auto_analyzer_service import AutoAnalyzerService, prepare_request_items_for_launch
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG
from test.replies import payload


class ResolvingHandler(AnalysisHandler):
    """Resolve the Test Items with the given IDs and record every batch it receives."""

    def __init__(self, name: str, resolved_ids: set[int], next_handler: Optional[AnalysisHandler] = None) -> None:
        super().__init__(next_handler)
        self.name = name
        self.resolved_ids = resolved_ids
        self.received: list[list[int]] = []

    async def _analyze(
        self, context: AnalysisContext, items: list[TestItemIndexData]
    ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
        self.received.append([int(item.test_item_id) for item in items])
        results = [
            HandlerResult(
                result=AnalysisResult(testItem=int(item.test_item_id), issueType=f"{self.name}001", relevantItem=1),
                handler=self.name,
            )
            for item in items
            if int(item.test_item_id) in self.resolved_ids
        ]
        remaining = [item for item in items if int(item.test_item_id) not in self.resolved_ids]
        return results, remaining


class FailingHandler(AnalysisHandler):
    name = "failing"

    async def _analyze(
        self, context: AnalysisContext, items: list[TestItemIndexData]
    ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
        raise RuntimeError("handler failure")


def build_launch(launch_id: int, item_ids: list[int], with_logs: bool = True) -> Launch:
    return Launch(
        launchId=launch_id,
        project=1,
        launchName="Launch",
        analyzerConfig=AnalyzerConf(),
        testItems=[
            TestItem(
                testItemId=item_id,
                isAutoAnalyzed=False,
                testCaseHash=item_id,
                logs=(
                    [Log(logId=item_id * 10, logLevel=40000, message=f"Unable to create user {item_id}")]
                    if with_logs
                    else []
                ),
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


def get_ids(items: list[TestItemIndexData]) -> list[int]:
    return [int(item.test_item_id) for item in items]


def build_service(chain: AnalysisHandler, max_items: Optional[int] = None) -> AutoAnalyzerService:
    search_config = DEFAULT_SEARCH_CONFIG.model_copy()
    if max_items is not None:
        search_config.MaxAutoAnalysisItemsToProcess = max_items
    service = AutoAnalyzerService(
        mock.Mock(), APP_CONFIG, search_config, db_access=mock.Mock(spec=DbAccess), namespace_finder=mock.Mock()
    )
    service.chain = chain
    return service


def get_published_item_ids(replies: Optional[list[Reply]]) -> list[int]:
    return [result["testItem"] for result in json.loads(payload(replies, ReplyType.ASYNC_REPLY))]


async def test_chain_passes_only_remaining_items_to_the_next_handler() -> None:
    last = ResolvingHandler("last", {3})
    first = ResolvingHandler("first", {1}, next_handler=last)
    launch = build_launch(1, [1, 2, 3])

    results, remaining = await first.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert first.received == [[1, 2, 3]]
    assert last.received == [[2, 3]]
    assert [(result.result.testItem, result.handler) for result in results] == [(1, "first"), (3, "last")]
    assert get_ids(remaining) == [2]


async def test_chain_does_not_call_the_next_handler_when_nothing_remains() -> None:
    last = ResolvingHandler("last", set())
    first = ResolvingHandler("first", {1, 2}, next_handler=last)
    launch = build_launch(1, [1, 2])

    results, remaining = await first.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert len(results) == 2
    assert remaining == []
    assert last.received == []


async def test_last_handler_returns_its_remaining_items() -> None:
    handler = ResolvingHandler("only", {2})
    launch = build_launch(1, [1, 2])

    results, remaining = await handler.handle(build_context(launch), prepare_request_items_for_launch(launch))

    assert [result.result.testItem for result in results] == [2]
    assert get_ids(remaining) == [1]


async def test_service_publishes_results_of_all_handlers_once() -> None:
    chain = ResolvingHandler("first", {1}, next_handler=ResolvingHandler("last", {3}))
    service = build_service(chain)

    replies = await service.analyze_logs([build_launch(1, [1, 2]), build_launch(2, [3, 4])])

    assert get_published_item_ids(replies) == [1, 3]
    assert chain.received == [[1, 2], [3, 4]]


async def test_service_skips_chain_for_launch_without_logs() -> None:
    chain = ResolvingHandler("only", {1})
    service = build_service(chain)

    replies = await service.analyze_logs([build_launch(1, [5], with_logs=False), build_launch(2, [1])])

    assert chain.received == [[1]]
    assert get_published_item_ids(replies) == [1]


async def test_service_caps_items_to_process_across_launches() -> None:
    chain = ResolvingHandler("only", {1, 2, 3, 4})
    service = build_service(chain, max_items=3)

    replies = await service.analyze_logs([build_launch(1, [1, 2]), build_launch(2, [3, 4]), build_launch(3, [5])])

    assert chain.received == [[1, 2], [3]]
    assert get_published_item_ids(replies) == [1, 2, 3]


async def test_service_publishes_empty_results_when_chain_fails() -> None:
    service = build_service(FailingHandler())

    replies = await service.analyze_logs([build_launch(1, [1])])

    assert get_published_item_ids(replies) == []


async def test_service_shares_chosen_namespaces_cache_between_launches() -> None:
    contexts: list[AnalysisContext] = []

    class RecordingHandler(ResolvingHandler):
        async def _analyze(
            self, context: AnalysisContext, items: list[TestItemIndexData]
        ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
            contexts.append(context)
            return await super()._analyze(context, items)

    service = build_service(RecordingHandler("only", set()))

    await service.analyze_logs([build_launch(1, [1]), build_launch(2, [2])])

    assert len(contexts) == 2
    assert contexts[0].chosen_namespaces is contexts[1].chosen_namespaces
    assert contexts[0].stats is not contexts[1].stats
    assert contexts[0].stats.items_to_process == 1
    assert contexts[0].stats.not_found == 1


def test_launch_stats_report() -> None:
    stats = LaunchAnalysisStats(
        launch_id=1,
        launch_name="Launch",
        project_id=2,
        number_of_log_lines=-1,
        min_should_match=80,
        module_version=["test"],
        gathered_at=datetime(2026, 10, 31, 9, 5, 7),
    )
    stats.model_info.update({"global boosting model", "global boosting model", "global defect type model"})
    stats.errors.append("RuntimeError: failure\n")
    stats.handler_results["hash_same_test"] += 2

    report = stats.model_dump(mode="json")

    assert set(report) == {
        "not_found",
        "items_to_process",
        "processed_time",
        "launch_id",
        "launch_name",
        "project_id",
        "method",
        "gather_date",
        "gather_datetime",
        "number_of_log_lines",
        "min_should_match",
        "model_info",
        "module_version",
        "errors",
        "errors_count",
        "handler_results",
    }
    assert sorted(report["model_info"]) == ["global boosting model", "global defect type model"]
    assert report["errors_count"] == 1
    assert report["handler_results"] == {"hash_same_test": 2}
    assert report["gather_date"] == "2026-10-31"
    assert report["gather_datetime"] == "2026-10-31 09:05:07"
    assert report["method"] == "auto_analysis"
    assert json.loads(json.dumps(report)) == report


async def test_service_counts_results_by_handler(caplog: pytest.LogCaptureFixture) -> None:
    contexts: list[AnalysisContext] = []

    class RecordingHandler(ResolvingHandler):
        async def _analyze(
            self, context: AnalysisContext, items: list[TestItemIndexData]
        ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
            contexts.append(context)
            return await super()._analyze(context, items)

    chain = RecordingHandler("first", {1, 3}, next_handler=ResolvingHandler("last", {2}))
    service = build_service(chain)

    with caplog.at_level(logging.INFO, logger="analyzerApp.autoAnalyzerService"):
        await service.analyze_logs([build_launch(1, [1, 2]), build_launch(2, [3, 4])])

    assert [dict(context.stats.handler_results) for context in contexts] == [{"first": 1, "last": 1}, {"first": 1}]
    assert [context.stats.not_found for context in contexts] == [0, 1]
    assert "Finished analysis for 2 launches with 3 results: first 2, last 1" in caplog.messages


async def test_service_summary_without_results(caplog: pytest.LogCaptureFixture) -> None:
    service = build_service(ResolvingHandler("only", set()))

    with caplog.at_level(logging.INFO, logger="analyzerApp.autoAnalyzerService"):
        await service.analyze_logs([build_launch(1, [1])])

    assert "Finished analysis for 1 launches with 0 results." in caplog.messages
