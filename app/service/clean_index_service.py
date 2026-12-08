#  Copyright 2023 EPAM Systems
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from time import monotonic
from typing import Optional

from app.commons import logging
from app.commons.model.launch_objects import (
    ApplicationConfig,
    DeleteLaunchesRequest,
    DeleteLogsRequest,
    DeleteTestItemsRequest,
    RemoveByDatesRequest,
    SearchConfig,
)
from app.commons.model.processing import Reply
from app.commons.model_chooser import ModelChooser
from app.commons.namespace_finder import NamespaceFinder
from app.commons.trigger_manager import TriggerManager
from app.db.db_access import DbAccess
from app.db.db_access_factory import create_db_access

LOGGER = logging.getLogger("analyzerApp.cleanIndexService")


class CleanIndexService:
    db_access: DbAccess
    namespace_finder: NamespaceFinder
    trigger_manager: TriggerManager
    model_chooser: ModelChooser
    search_cfg: SearchConfig

    def __init__(
        self,
        model_chooser: ModelChooser,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        *,
        db_access: Optional[DbAccess] = None,
        namespace_finder: Optional[NamespaceFinder] = None,
        trigger_manager: Optional[TriggerManager] = None,
    ):
        """Initialize CleanIndexService

        :param app_config: Application configuration object
        :param search_cfg: Optional search configuration object required for delete_index
        :param db_access: Optional data access. If not provided, one of the configured database is created.
        :param namespace_finder: Optional NamespaceFinder instance for namespace cleanup.
        :param trigger_manager: Optional TriggerManager instance for trigger cleanup.
        :param model_chooser: Optional ModelChooser instance for model cleanup.
        """
        self.model_chooser = model_chooser
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.db_access = db_access or create_db_access(self.app_config, self.search_cfg)
        self.namespace_finder = namespace_finder or NamespaceFinder(self.app_config)
        self.trigger_manager = trigger_manager or TriggerManager(
            model_chooser, app_config=self.app_config, search_cfg=self.search_cfg, db_access=self.db_access
        )

    async def delete_logs(self, clean_index: DeleteLogsRequest) -> list[Reply]:
        LOGGER.info("Started cleaning index")
        t_start = monotonic()
        log_ids = [str(log_id) for log_id in clean_index.ids]
        deleted_logs_cnt = await self.db_access.delete_logs_by_ids(clean_index.project, log_ids)
        LOGGER.info("Finished cleaning index %.2f s", monotonic() - t_start)
        return [Reply(str(deleted_logs_cnt))]

    async def delete_test_items(self, remove_items_info: DeleteTestItemsRequest) -> list[Reply]:
        LOGGER.info("Started removing test items")
        t_start = monotonic()
        test_item_ids = [str(test_item_id) for test_item_id in remove_items_info.itemsToDelete]
        deleted_logs_cnt = await self.db_access.delete_test_items(remove_items_info.project, test_item_ids)
        LOGGER.info("Finished removing test items %.2f s", monotonic() - t_start)
        return [Reply(str(deleted_logs_cnt))]

    async def delete_launches(self, launch_remove_info: DeleteLaunchesRequest) -> list[Reply]:
        LOGGER.info("Started removing launches")
        t_start = monotonic()
        launch_ids = [str(launch_id) for launch_id in launch_remove_info.launch_ids]
        deleted_logs_cnt = await self.db_access.delete_by_launch_ids(launch_remove_info.project, launch_ids)
        LOGGER.info("Finished removing launches %.2f s", monotonic() - t_start)
        return [Reply(str(deleted_logs_cnt))]

    async def remove_by_launch_start_time(self, remove_by_launch_start_time_info: RemoveByDatesRequest) -> list[Reply]:
        project: int | str = remove_by_launch_start_time_info.project
        start_date: str = remove_by_launch_start_time_info.interval_start_date
        end_date: str = remove_by_launch_start_time_info.interval_end_date
        LOGGER.info("Started removing logs by launch start time")
        t_start = monotonic()
        deleted_logs_cnt = await self.db_access.delete_by_launch_start_time_range(project, start_date, end_date)
        LOGGER.info("Finished removing logs by launch start time %.2f s", monotonic() - t_start)
        return [Reply(str(deleted_logs_cnt))]

    async def remove_by_log_time(self, remove_by_log_time_info: RemoveByDatesRequest) -> list[Reply]:
        project: int | str = remove_by_log_time_info.project
        start_date: str = remove_by_log_time_info.interval_start_date
        end_date: str = remove_by_log_time_info.interval_end_date
        LOGGER.info("Started removing logs by log time range")
        t_start = monotonic()
        deleted_logs_cnt = await self.db_access.delete_by_log_time_range(project, start_date, end_date)
        LOGGER.info("Finished removing logs by log time range %.2f s", monotonic() - t_start)
        return [Reply(str(deleted_logs_cnt))]

    async def delete_index(self, project_id: int | str) -> list[Reply]:
        LOGGER.info("Started deleting index")
        t_start = monotonic()
        is_index_deleted = await self.db_access.delete_index(project_id)
        await self.namespace_finder.remove_namespaces(int(project_id))
        await self.trigger_manager.delete_triggers(int(project_id))
        await self.model_chooser.delete_all_custom_models(int(project_id))
        LOGGER.info("Finished deleting index %.2f s", monotonic() - t_start)
        return [Reply(str(int(is_index_deleted)))]
