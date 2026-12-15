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

import asyncio
import json
from typing import Any, Optional

from app.commons import logging, model_chooser
from app.commons.model import launch_objects, ml
from app.commons.model.clustering import LaunchInfoForClustering
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig, SuggestAnalysisResult
from app.commons.model.processing import Reply, to_json_list
from app.db.db_access import DbAccess
from app.db.db_access_factory import create_db_access
from app.service.auto_analyzer_service import AutoAnalyzerService
from app.service.clean_index_service import CleanIndexService
from app.service.cluster_service import ClusterService
from app.service.index_service import IndexService
from app.service.namespace_finder_service import NamespaceFinderService
from app.service.retraining_service import RetrainingService
from app.service.search_service import SearchService
from app.service.suggest_patterns_service import SuggestPatternsService
from app.service.suggest_service import SuggestService
from app.storage.object_saver import close_storages

LOGGER = logging.getLogger("analyzerApp.processor")


# Helper functions for data preparation and response formatting
def prepare_launches(launches: list) -> list[launch_objects.Launch]:
    """Function for deserializing array of launches"""
    return [launch_objects.Launch(**launch) for launch in launches]


def prepare_update(update_data: dict) -> launch_objects.DefectUpdate:
    return launch_objects.DefectUpdate(**update_data)


def prepare_suggest_info_list(suggest_info_list: list) -> list[launch_objects.SuggestAnalysisResult]:
    """Function for deserializing array of suggest info results"""
    return [launch_objects.SuggestAnalysisResult(**res) for res in suggest_info_list]


def prepare_search_logs(search_data: dict) -> launch_objects.SearchLogs:
    """Function for deserializing search logs object"""
    return launch_objects.SearchLogs(**search_data)


def prepare_launch_info(launch_info: dict) -> LaunchInfoForClustering:
    """Function for deserializing search logs object"""
    return LaunchInfoForClustering(**launch_info)


def prepare_clean_index(clean_index: dict) -> launch_objects.DeleteLogsRequest:
    """Function for deserializing clean index object"""
    return launch_objects.DeleteLogsRequest(**clean_index)


def prepare_delete_test_items(remove_items_info: dict) -> launch_objects.DeleteTestItemsRequest:
    """Function for deserializing delete test items payload"""
    return launch_objects.DeleteTestItemsRequest(**remove_items_info)


def prepare_delete_launches(launch_remove_info: dict) -> launch_objects.DeleteLaunchesRequest:
    """Function for deserializing delete launches payload"""
    return launch_objects.DeleteLaunchesRequest(**launch_remove_info)


def prepare_remove_by_dates(
    remove_by_dates: dict,
) -> launch_objects.RemoveByDatesRequest:
    """Function for deserializing remove by launch start time payload"""
    return launch_objects.RemoveByDatesRequest(**remove_by_dates)


def to_int(body: Any) -> int:
    """Function for deserializing index id object"""
    return int(body)


def prepare_test_item_info(test_item_info: Any) -> launch_objects.TestItemInfo:
    """Function for deserializing test item info for suggestions"""
    return launch_objects.TestItemInfo(**test_item_info)


def prepare_train_info(train_info: dict) -> ml.TrainInfo:
    """Function for deserializing train info object"""
    return ml.TrainInfo(**train_info)


def same_data(data: Any) -> Any:
    """Function for returning data without changes"""
    return data


async def fail(data: Any) -> None:
    """Test route: fail with the request body in the message."""
    raise RuntimeError(f"Intentional failure for testing purposes: {data}")


async def sleep(seconds: Any) -> None:
    """Test route: wait for the given number of seconds."""
    await asyncio.sleep(seconds)


# Route handlers are awaited by `ServiceProcessor.process`, so the ones without I/O are async too


async def log_remove_models_warning(data: Any) -> None:  # NOSONAR
    LOGGER.warning(f"Deprecated 'remove_models' route called with {json.dumps(data)}")


async def log_get_model_info_warning(data: Any) -> None:  # NOSONAR
    LOGGER.warning(f"Deprecated 'get_model_info' route called with {json.dumps(data)}")


async def log_suggest_info_index_warning(s: list[SuggestAnalysisResult]) -> list[Reply]:  # NOSONAR
    json_str = to_json_list(s)
    LOGGER.warning(f"Deprecated 'index_suggest_info' route called with: {json_str}")
    return [Reply(json.dumps({}))]


async def log_suggest_info_remove_warning(s: int) -> list[Reply]:  # NOSONAR
    LOGGER.warning(f"Deprecated 'remove_suggest_info' route called with: {s}")
    return [Reply(str(s))]


async def log_suggest_info_update_warning(s: Any) -> list[Reply]:  # NOSONAR
    LOGGER.warning(f"Deprecated 'update_suggest_info' route called with: {json.dumps(s)}")
    return [Reply(json.dumps(1))]


async def echo(data: Any) -> list[Reply]:  # NOSONAR
    """Test route: reply with the request body."""
    return [Reply(str(data))]


class ServiceProcessor:
    """Class for processing requests based on routing key and routing configuration"""

    _model_chooser: Optional[model_chooser.ModelChooser] = None
    _db_access: Optional[DbAccess] = None
    _index_service: Optional[IndexService] = None
    _clean_index_service: Optional[CleanIndexService] = None

    __configs: dict[str, dict[str, Any]] = {
        "train_models": {
            "handler": lambda s: RetrainingService(
                s.model_chooser, s.app_config, s.search_config, db_access=s.db_access
            ).train_models,
            "prepare_data_func": prepare_train_info,
        },
        "index": {
            "handler": lambda s: s.index_service.index_logs,
            "prepare_data_func": prepare_launches,
        },
        "defect_update": {
            "handler": lambda s: s.index_service.defect_update,
            "prepare_data_func": prepare_update,
        },
        "analyze": {
            "handler": lambda s: AutoAnalyzerService(
                s.model_chooser, s.app_config, s.search_config, db_access=s.db_access
            ).analyze_logs,
            "prepare_data_func": prepare_launches,
        },
        "delete": {
            "handler": lambda s: s.clean_index_service.delete_index,
            "prepare_data_func": to_int,
        },
        "clean": {
            "handler": lambda s: s.clean_index_service.delete_logs,
            "prepare_data_func": prepare_clean_index,
        },
        "item_remove": {
            "handler": lambda s: s.clean_index_service.delete_test_items,
            "prepare_data_func": prepare_delete_test_items,
        },
        "launch_remove": {
            "handler": lambda s: s.clean_index_service.delete_launches,
            "prepare_data_func": prepare_delete_launches,
        },
        "remove_by_launch_start_time": {
            "handler": lambda s: s.clean_index_service.remove_by_launch_start_time,
            "prepare_data_func": prepare_remove_by_dates,
        },
        "remove_by_log_time": {
            "handler": lambda s: s.clean_index_service.remove_by_log_time,
            "prepare_data_func": prepare_remove_by_dates,
        },
        "search": {
            "handler": lambda s: SearchService(s.app_config, s.search_config, db_access=s.db_access).search_logs,
            "prepare_data_func": prepare_search_logs,
        },
        "suggest": {
            "handler": lambda s: SuggestService(
                s.model_chooser, s.app_config, s.search_config, db_access=s.db_access
            ).suggest_items,
            "prepare_data_func": prepare_test_item_info,
        },
        "cluster": {
            "handler": lambda s: ClusterService(s.app_config, s.search_config, db_access=s.db_access).find_clusters,
            "prepare_data_func": prepare_launch_info,
        },
        "namespace_finder": {
            "handler": lambda s: NamespaceFinderService(s.app_config).update_chosen_namespaces,
            "prepare_data_func": prepare_launches,
        },
        "suggest_patterns": {
            "handler": lambda s: SuggestPatternsService(
                s.app_config, s.search_config, db_access=s.db_access
            ).suggest_patterns,
            "prepare_data_func": to_int,
        },
        "index_suggest_info": {
            "handler": lambda _: log_suggest_info_index_warning,
            "prepare_data_func": prepare_suggest_info_list,
        },
        "remove_suggest_info": {
            "handler": lambda _: log_suggest_info_remove_warning,
            "prepare_data_func": to_int,
        },
        "update_suggest_info": {
            "handler": lambda _: log_suggest_info_update_warning,
            "prepare_data_func": same_data,
        },
        "remove_models": {
            "handler": lambda _: log_remove_models_warning,
            "prepare_data_func": same_data,
        },
        "get_model_info": {
            "handler": lambda _: log_get_model_info_warning,
            "prepare_data_func": same_data,
        },
        "noop_sleep": {
            "handler": lambda _: sleep,
            "prepare_data_func": same_data,
        },
        "noop_echo": {
            "handler": lambda _: echo,
            "prepare_data_func": same_data,
        },
        "noop_fail": {
            "handler": lambda _: fail,
            "prepare_data_func": same_data,
        },
    }

    def __init__(
        self, app_config: ApplicationConfig, search_config: SearchConfig, services_to_init: Optional[set[str]] = None
    ):
        """Initialize all services based on instance task type.

        :param app_config: Application configuration object
        :param search_config: Search configuration object
        :param services_to_init: Set of service names to initialize. If None, all services are initialized.
        """
        self.app_config = app_config
        self.search_config = search_config

        # Define routing configuration for different queue types
        self._routing_config = self._build_routing_config(services_to_init)

    @classmethod
    async def create(
        cls, app_config: ApplicationConfig, search_config: SearchConfig, services_to_init: Optional[set[str]] = None
    ) -> "ServiceProcessor":
        """Create the processor with its services, on the event loop the processor will run on.

        :param app_config: Application configuration object
        :param search_config: Search configuration object
        :param services_to_init: Set of service names to initialize. If None, all services are initialized.
        :return: The processor
        """
        return cls(app_config, search_config, services_to_init=services_to_init)

    async def aclose(self) -> None:
        """Release the connections of the data access and of the storages."""
        if self._db_access is not None:
            await self._db_access.aclose()
        await close_storages()

    @property
    def model_chooser(self) -> model_chooser.ModelChooser:
        chooser = self._model_chooser
        if chooser is None:
            chooser = model_chooser.ModelChooser(self.app_config, self.search_config)
            self._model_chooser = chooser
        return chooser

    @property
    def db_access(self) -> DbAccess:
        """Data access shared by all services, so storage deleted by one service drops out of the storage existence
        cache for all of them."""
        db_access = self._db_access
        if db_access is None:
            db_access = create_db_access(self.app_config, self.search_config)
            self._db_access = db_access
        return db_access

    @property
    def clean_index_service(self) -> CleanIndexService:
        service = self._clean_index_service
        if service is None:
            service = CleanIndexService(
                self.model_chooser, self.app_config, self.search_config, db_access=self.db_access
            )
            self._clean_index_service = service
        return service

    @property
    def index_service(self) -> IndexService:
        service = self._index_service
        if service is None:
            service = IndexService(self.app_config, db_access=self.db_access)
            self._index_service = service
        return service

    def _build_routing_config(self, routing_keys: Optional[set[str]]) -> dict:
        """Build routing configuration for different routing keys"""

        config = {}
        for key, config_builder in self.__configs.items():
            if routing_keys is None or key in routing_keys:
                config_def = config_builder.copy()
                if "handler" in config_def:
                    handler_func = config_def["handler"]
                    config_def["handler"] = handler_func(self)
                config[key] = config_def

        LOGGER.debug(f"Routing configuration built: {config.keys()}")
        return config

    async def process(self, routing_key: str, body: Any) -> Optional[list[Reply]]:
        """Process request based on routing key and body data.

        :param routing_key: Routing key of the request
        :param body: Parsed JSON body of the request
        :return: The replies of the service, or None if there is nothing to send
        """
        config = self._routing_config[routing_key]
        request_processor = config["handler"]
        prepare_data_func = config.get("prepare_data_func", None)

        # Prepare message body if needed
        message = body
        if prepare_data_func:
            try:
                message = prepare_data_func(message)
            except Exception as exc:
                LOGGER.exception("Failed to prepare message body", exc_info=exc)
                return None

        replies: Optional[list[Reply]] = await request_processor(message)
        LOGGER.debug("Finished processing request")
        return replies
