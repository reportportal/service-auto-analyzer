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

"""Storage-neutral data access interface of the analyzer.

Services, analysis handlers and model trainings access stored Test Items only through `DbAccess`: they pass domain
objects in and get typed models back, and every storage specific detail, such as queries, request batching and paging,
stays inside an implementation.

Similarity searches return `Hit` objects. Their contract, which every implementation must follow:

* Found Test Items come in relevance order, best first; equally relevant ones newest first. Callers rely on the order,
  not on scores, which are not returned.
* Logs of a found Test Item matched to the request log at position `i` in `TestItemIndexData.logs` are put into inner
  hits named `log_{i}`, best matching first, see `app.db.query_builder.get_log_inner_hits_name`.
* Logs found for clustering are put into inner hits named by the log path: `logs` for single log entries and
  `merged_small_logs` for merged ones.

The module must stay light: it imports only models, so it may be imported anywhere.
"""

from abc import ABCMeta, abstractmethod
from typing import AsyncIterator, Iterable, Optional, Sequence, Union

from app.commons.model.clustering import ClusterLog, LaunchInfoForClustering
from app.commons.model.db import Hit
from app.commons.model.launch_objects import BulkResponse, Launch, SearchLogs, TestItemInfo
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import (
    LogClusterData,
    LogData,
    MergedLogData,
    MergedLogsClusterData,
    TestItemHistoryData,
    TestItemIndexData,
)

# Single and merged logs are searched together, a found log is read as the type it validates against: `LogData` has
# `log_id`, `MergedLogData` has `log_ids`
ClusterHit = Hit[TestItemIndexData, Union[LogData, MergedLogData]]


class DbAccess(metaclass=ABCMeta):
    """Data access interface: stores Test Items of projects and finds them by domain criteria."""

    async def aclose(self) -> None:
        """Release the connections of the data access, it may not be used afterwards."""

    # Writes

    @abstractmethod
    async def index_test_items(self, project_id: str | int, test_items: list[TestItemIndexData]) -> BulkResponse:
        """Store Test Items, replacing the stored ones with the same IDs. Project storage is created if missing.

        :param project_id: The project identifier
        :param test_items: Test Items to store
        :return: Result of the operation
        """
        ...

    @abstractmethod
    async def update_issue_history(self, project_id: str | int, updates: list[TestItemHistoryData]) -> BulkResponse:
        """Set the current issue type of Test Items and append it to their issue history.

        :param project_id: The project identifier
        :param updates: Issue history entries of Test Items
        :return: Result of the operation
        """
        ...

    @abstractmethod
    async def update_cluster_info(
        self,
        project_id: str | int,
        updates: list[LogClusterData],
        merged_updates: Optional[list[MergedLogsClusterData]] = None,
        refresh: bool = False,
        chunk_size: Optional[int] = None,
    ) -> BulkResponse:
        """Update cluster information of logs and replace merged small log entries of Test Items.

        :param project_id: The project identifier
        :param updates: Cluster information of single logs
        :param merged_updates: Merged small log entries of Test Items with their cluster information
        :param refresh: Whether the changes must be visible to searches right after the call
        :param chunk_size: Optional number of updates sent at once
        :return: Result of the operation
        """
        ...

    # Deletes

    @abstractmethod
    async def delete_index(self, project_id: str | int) -> bool:
        """Delete all stored data of a project.

        :param project_id: The project identifier
        :return: True if the data was deleted
        """
        ...

    @abstractmethod
    async def delete_logs_by_ids(self, project_id: str | int, log_ids: list[str]) -> int:
        """Delete logs from Test Items; Test Items left without logs are deleted.

        :param project_id: The project identifier
        :param log_ids: Log identifiers
        :return: Number of changed Test Items, updated and deleted ones together
        """
        ...

    @abstractmethod
    async def delete_test_items(self, project_id: str | int, test_item_ids: list[str]) -> int:
        """Delete Test Items.

        :param project_id: The project identifier
        :param test_item_ids: Test Item identifiers
        :return: Number of deleted Test Items
        """
        ...

    @abstractmethod
    async def delete_by_launch_ids(self, project_id: str | int, launch_ids: list[str]) -> int:
        """Delete all Test Items of Launches.

        :param project_id: The project identifier
        :param launch_ids: Launch identifiers
        :return: Number of deleted Test Items
        """
        ...

    @abstractmethod
    async def delete_by_launch_start_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        """Delete Test Items of Launches started in the given interval.

        :param project_id: The project identifier
        :param start_date: Start of the interval in 'yyyy-MM-dd HH:mm:ss' or 'yyyy-MM-dd' format
        :param end_date: End of the interval in 'yyyy-MM-dd HH:mm:ss' or 'yyyy-MM-dd' format
        :return: Number of deleted Test Items
        """
        ...

    @abstractmethod
    async def delete_by_log_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        """Delete logs written in the given interval; Test Items left without logs are deleted.

        :param project_id: The project identifier
        :param start_date: Start of the interval
        :param end_date: End of the interval
        :return: Number of deleted logs
        """
        ...

    # Reads

    @abstractmethod
    async def search_for_similar_logs(
        self, search_req: SearchLogs, log_messages: list[str]
    ) -> list[Hit[TestItemIndexData]]:
        """Find "To Investigate" Test Items of the requested Launches with logs similar to the given messages.

        :param search_req: Search request
        :param log_messages: Prepared log messages to search by
        :return: Found Test Items, in no particular order
        """
        ...

    @abstractmethod
    async def find_similar_items_for_suggest(
        self, test_item_info: TestItemInfo, request_item: TestItemIndexData
    ) -> list[Hit[TestItemIndexData]]:
        """Find analyzed Test Items similar to the request one by all its logs, to suggest an issue type.

        :param test_item_info: Suggestion request
        :param request_item: Prepared request Test Item
        :return: Found Test Items, see the module docstring for the order and inner hits; empty if the request Test
                 Item has no logs to search by
        """
        ...

    @abstractmethod
    async def find_cluster_item(
        self, project_id: str | int, launch_id: str | int, cluster_id: str | int
    ) -> Optional[TestItemIndexData]:
        """Find any analyzed Test Item of a Launch which has a log in the given cluster.

        :param project_id: The project identifier
        :param launch_id: The Launch identifier
        :param cluster_id: The cluster identifier
        :return: Found Test Item with its logs, or None
        """
        ...

    @abstractmethod
    def iter_items_by_issue_types(
        self, project_id: str | int, issue_types: Iterable[str]
    ) -> AsyncIterator[TestItemIndexData]:
        """Iterate over all Test Items of any of the given base issue types.

        :param project_id: The project identifier
        :param issue_types: Base issue types, e.g. "pb", "ab"; a Test Item matches if its issue type starts with one
        :return: Async iterator of Test Items with their Launch ID, ID, issue type and logs, in no particular order
        """
        ...

    @abstractmethod
    def iter_items_with_issue_history(
        self, project_id: str | int, fields: Sequence[str]
    ) -> AsyncIterator[TestItemIndexData]:
        """Iterate over all Test Items which have issue history.

        :param project_id: The project identifier
        :param fields: `TestItemIndexData` fields to read, others are left with default values
        :return: Async iterator of Test Items, in no particular order
        """
        ...

    @abstractmethod
    def find_cluster_candidates(
        self, launch_info: LaunchInfoForClustering, requests: Sequence[tuple[ClusterLog, float]]
    ) -> AsyncIterator[list[ClusterHit]]:
        """Find Test Items with logs which can join the cluster of each given log.

        :param launch_info: Clustering request
        :param requests: Logs of the Launch, each the first one in its cluster, with the minimum similarity of the
                         message of a found log to it in the range [0.0, 1.0]
        :return: Async iterator of found Test Items, exactly one list per request in the order of requests; found
                 logs are in inner hits named by the log path, see the module docstring
        """
        ...

    @abstractmethod
    async def find_items_by_error_hash(
        self,
        launch: Launch,
        request_items: Sequence[TestItemIndexData],
        *,
        size: int,
        same_test_case: bool,
        batch_size: int,
    ) -> list[list[Hit[TestItemIndexData]]]:
        """Find the latest analyzed Test Items failed with exactly the same error as each request Test Item.

        Launches are restricted by the analyzer mode of the Launch.

        :param launch: Launch being analyzed
        :param request_items: Prepared request Test Items
        :param size: Number of the latest Test Items to find per request Test Item
        :param same_test_case: Whether to find only runs of the same test case
        :param batch_size: Maximum number of request Test Items looked up at once
        :return: Found Test Items newest first, one list per request Test Item in the order of request Test Items;
                 empty for request Test Items without an error hash, or a test case hash if `same_test_case` is set
        """
        ...

    @abstractmethod
    def iter_analysis_candidates(
        self, launch: Launch, request_items: Sequence[TestItemIndexData], batch_size: int
    ) -> AsyncIterator[tuple[int, list[Hit[TestItemIndexData]]]]:
        """Find analyzed Test Items similar to each request Test Item by all its logs, for Auto-analysis.

        Results are produced lazily, `batch_size` request Test Items at a time, so a caller which processes each
        result before taking the next one holds only one batch of found Test Items.

        :param launch: Launch being analyzed, its analyzer config sets the search options and restricts Launches
        :param request_items: Prepared request Test Items
        :param batch_size: Maximum number of request Test Items searched at once
        :return: Async iterator of positions of request Test Items with the Test Items found for them, see the module
                 docstring for the order and inner hits; request Test Items without logs to search by are skipped
        """
        ...

    @abstractmethod
    def get_searched_log_indices(self, launch: Launch, request_item: TestItemIndexData) -> list[int]:
        """Get positions of the request logs `iter_analysis_candidates` searches by.

        :param launch: Launch being analyzed
        :param request_item: Prepared request Test Item
        :return: Positions of the logs in `TestItemIndexData.logs`
        """
        ...

    @abstractmethod
    async def find_similar_items_for_training(
        self, project_id: str | int, model_type: ModelType, requests: Sequence[tuple[TestItemIndexData, str]]
    ) -> list[list[Hit[TestItemIndexData]]]:
        """Find analyzed Test Items similar to each request Test Item by all its logs, for model training.

        Launches are not restricted, only boosted the same way as for the model type in production.

        :param project_id: The project identifier
        :param model_type: Type of the model trained, `ModelType.suggestion` or `ModelType.auto_analysis`
        :param requests: Request Test Items with an issue type to exclude from results, an empty string excludes
                         nothing
        :return: Found Test Items, see the module docstring for the order and inner hits, one list per request in the
                 order of requests; empty for request Test Items without logs to search by
        """
        ...
