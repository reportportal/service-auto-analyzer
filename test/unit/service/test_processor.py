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

from typing import Any
from unittest import mock

import pytest

from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.processing import Reply, ReplyType
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.db.os_client import OsClient
from app.db.os_db_access import OsDbAccess
from app.service.processor import ServiceProcessor
from app.utils import file_utils

PROJECT_ID = 2


@pytest.fixture
def opensearch_mock() -> mock.AsyncMock:
    client = mock.AsyncMock()
    client.indices.get.return_value = {}
    client.indices.create.return_value = {"acknowledged": True}
    return client


@pytest.fixture
def processor(monkeypatch, tmp_path, opensearch_mock) -> ServiceProcessor:
    app_config = ApplicationConfig(esHost="http://localhost:9200", filesystemDefaultPath=str(tmp_path))
    model_settings = file_utils.read_json_file("res", "model_settings.json", to_json=True)
    search_config = SearchConfig(
        BoostModelFolder=file_utils.strip_path(model_settings["BOOST_MODEL_FOLDER"]),
        SuggestBoostModelFolder=file_utils.strip_path(model_settings["SUGGEST_BOOST_MODEL_FOLDER"]),
        GlobalDefectTypeModelFolder=file_utils.strip_path(model_settings["GLOBAL_DEFECT_TYPE_MODEL_FOLDER"]),
    )
    monkeypatch.setattr(
        "app.service.processor.create_db_access",
        lambda config, search_cfg: OsDbAccess(
            config, search_cfg, os_client=OsClient(config, os_client=opensearch_mock)
        ),
    )
    monkeypatch.setattr("app.db.os_client.file_utils.read_resource_file", lambda *args, **kwargs: {})
    monkeypatch.setattr("opensearchpy.helpers.async_bulk", mock.AsyncMock(return_value=(1, [])))
    return ServiceProcessor(app_config, search_config)


def _handler_services(processor: ServiceProcessor) -> list[Any]:
    services = []
    for config in processor._routing_config.values():
        service = getattr(config["handler"], "__self__", None)
        if service is not None and hasattr(service, "db_access"):
            services.append(service)
    return services


async def test_services_share_one_db_access(processor: ServiceProcessor) -> None:
    services = _handler_services(processor)
    assert {type(service).__name__ for service in services} == {
        "AutoAnalyzerService",
        "CleanIndexService",
        "ClusterService",
        "IndexService",
        "SearchService",
        "SuggestPatternsService",
        "SuggestService",
    }
    for service in services:
        assert service.db_access is processor.db_access

    retraining = processor._routing_config["train_models"]["handler"].__self__
    for trigger_manager in (retraining.trigger_manager, processor.clean_index_service.trigger_manager):
        for model_type in trigger_manager._triggers:
            _, training = await trigger_manager.get_trigger_info(model_type)
            assert training.db_access is processor.db_access


async def test_index_deleted_by_clean_service_is_recreated_by_index_service(
    processor: ServiceProcessor, opensearch_mock: mock.AsyncMock
) -> None:
    item = TestItemIndexData(
        test_item_id="1", launch_id="1", logs=[LogData(log_id="1", log_level=40000, message="error")]
    )
    assert (await processor.index_service.db_access.index_test_items(PROJECT_ID, [item])).errors is False
    opensearch_mock.indices.create.assert_not_called()

    await processor.clean_index_service.delete_index(PROJECT_ID)
    opensearch_mock.indices.get.side_effect = Exception("missing index")

    assert (await processor.index_service.db_access.index_test_items(PROJECT_ID, [item])).errors is False
    opensearch_mock.indices.create.assert_called_once()


@pytest.fixture
def test_processor() -> ServiceProcessor:
    routes = {"noop_echo", "noop_sleep", "index_suggest_info", "remove_suggest_info", "update_suggest_info"}
    return ServiceProcessor(ApplicationConfig(), SearchConfig(), services_to_init=routes)


@pytest.mark.parametrize(
    "routing_key, body, expected",
    [
        ("noop_echo", "A:1", [Reply("A:1")]),
        ("noop_sleep", 0, None),
        ("index_suggest_info", [], [Reply("{}")]),
        ("remove_suggest_info", 5, [Reply("5")]),
        ("update_suggest_info", {"project": 1}, [Reply("1")]),
    ],
)
async def test_route_replies(test_processor: ServiceProcessor, routing_key: str, body: Any, expected: Any) -> None:
    assert await test_processor.process(routing_key, body) == expected


async def test_replies_of_the_handler_are_returned_as_is(test_processor: ServiceProcessor) -> None:
    replies = [Reply("[]", ReplyType.ASYNC_REPLY), Reply("{}", ReplyType.QUEUE_SEND, "train_models")]
    test_processor._routing_config["noop_echo"]["handler"] = mock.AsyncMock(return_value=replies)

    assert await test_processor.process("noop_echo", "A:1") is replies
