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

"""OpenSearch implementation of the data access interface: builds queries and runs them with `OsClient`."""

from contextlib import aclosing
from typing import Any, AsyncGenerator, AsyncIterator, Iterable, Optional, Sequence

from app.commons.model.clustering import ClusterLog, LaunchInfoForClustering
from app.commons.model.db import Hit
from app.commons.model.launch_objects import (
    ApplicationConfig,
    BulkResponse,
    Launch,
    SearchConfig,
    SearchLogs,
    TestItemInfo,
)
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import (
    LogClusterData,
    MergedLogsClusterData,
    TestItemHistoryData,
    TestItemIndexData,
)
from app.db.db_access import ClusterHit, DbAccess
from app.db.os_client import OsClient
from app.db.query_builder import (
    ANALYSIS_QUERY_SIZE,
    AutoAnalysisQueryBuilder,
    ErrorHashQueryBuilder,
    ItemQueryBuilder,
    SuggestQueryBuilder,
    add_constraints_for_launches_into_query,
    add_constraints_for_launches_into_query_suggest,
    add_start_time_decay,
    add_training_launch_boosts,
    build_cluster_item_query,
    build_cluster_similar_items_query,
    build_issue_history_query,
    build_items_by_issue_types_query,
    build_search_logs_query,
    get_min_should_match,
)
from app.utils import text_processing


class OsDbAccess(DbAccess):
    """Data access over OpenSearch Test Item indices."""

    app_config: ApplicationConfig
    search_cfg: SearchConfig
    os_client: OsClient
    launch_boost: float
    analysis_query_builder: AutoAnalysisQueryBuilder
    suggest_query_builder: SuggestQueryBuilder
    error_hash_query_builder: ErrorHashQueryBuilder

    def __init__(
        self,
        app_config: ApplicationConfig,
        search_cfg: Optional[SearchConfig] = None,
        *,
        os_client: Optional[OsClient] = None,
    ) -> None:
        """Initialize the data access.

        :param app_config: Application configuration
        :param search_cfg: Search configuration; defaults are used if not provided, which is enough for writes and
                           deletes only
        :param os_client: Optional OsClient instance. If not provided, a new one will be created.
        """
        self.app_config = app_config
        self.search_cfg = search_cfg or SearchConfig()
        self.os_client = os_client or OsClient(app_config=app_config)
        self.launch_boost = abs(self.search_cfg.BoostLaunch)
        self.analysis_query_builder = AutoAnalysisQueryBuilder(self.search_cfg)
        self.suggest_query_builder = SuggestQueryBuilder(self.search_cfg)
        self.error_hash_query_builder = ErrorHashQueryBuilder(self.search_cfg)

    async def aclose(self) -> None:
        await self.os_client.aclose()

    # Writes

    async def index_test_items(self, project_id: str | int, test_items: list[TestItemIndexData]) -> BulkResponse:
        return await self.os_client.bulk_index(project_id, test_items)

    async def update_issue_history(self, project_id: str | int, updates: list[TestItemHistoryData]) -> BulkResponse:
        return await self.os_client.bulk_update_issue_history(project_id, updates)

    async def update_cluster_info(
        self,
        project_id: str | int,
        updates: list[LogClusterData],
        merged_updates: Optional[list[MergedLogsClusterData]] = None,
        refresh: bool = False,
        chunk_size: Optional[int] = None,
    ) -> BulkResponse:
        return await self.os_client.bulk_update_cluster_info(
            project_id, updates, merged_updates=merged_updates, refresh=refresh, chunk_size=chunk_size
        )

    # Deletes

    async def delete_index(self, project_id: str | int) -> bool:
        return await self.os_client.delete_index(project_id)

    async def delete_logs_by_ids(self, project_id: str | int, log_ids: list[str]) -> int:
        return await self.os_client.delete_logs_by_ids(project_id, log_ids)

    async def delete_test_items(self, project_id: str | int, test_item_ids: list[str]) -> int:
        return await self.os_client.delete_test_items(project_id, test_item_ids)

    async def delete_by_launch_ids(self, project_id: str | int, launch_ids: list[str]) -> int:
        return await self.os_client.delete_by_launch_ids(project_id, launch_ids)

    async def delete_by_launch_start_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        return await self.os_client.delete_by_launch_start_time_range(project_id, start_date, end_date)

    async def delete_by_log_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        return await self.os_client.delete_by_log_time_range(project_id, start_date, end_date)

    # Reads

    async def _search_batched(
        self, project_id: str | int, queries: Sequence[dict[str, Any]], batch_size: int
    ) -> AsyncGenerator[tuple[int, list[Hit[TestItemIndexData]]], None]:
        """Run queries in batches of multi searches, skipping empty ones.

        :param project_id: The project identifier
        :param queries: Queries, an empty query means there is nothing to search by
        :param batch_size: Maximum number of queries in one multi search
        :return: Async iterator of positions of non-empty queries with their hits, in the order of queries
        """
        positions = [position for position, query in enumerate(queries) if query]
        if not positions:
            return
        found_hits = self.os_client.msearch_batched(
            project_id, [queries[position] for position in positions], batch_size
        )
        async with aclosing(found_hits):
            position_iterator = iter(positions)
            async for hits in found_hits:
                position = next(position_iterator, None)
                if position is None:
                    break
                yield position, hits

    async def _search_aligned(
        self, project_id: str | int, queries: Sequence[dict[str, Any]], batch_size: int
    ) -> list[list[Hit[TestItemIndexData]]]:
        """Run queries in batches of multi searches and align results with the queries.

        :param project_id: The project identifier
        :param queries: Queries, an empty query means there is nothing to search by
        :param batch_size: Maximum number of queries in one multi search
        :return: Hits, one list per query in the order of queries, empty for empty queries
        """
        results: list[list[Hit[TestItemIndexData]]] = [[] for _ in queries]
        async for position, hits in self._search_batched(project_id, queries, batch_size):
            results[position] = hits
        return results

    async def _search_one(self, project_id: str | int, query: dict[str, Any]) -> list[Hit[TestItemIndexData]]:
        """Run one query, which returns the best scored documents, unlike a scroll.

        :param project_id: The project identifier
        :param query: OpenSearch query
        :return: Found hits
        """
        async with aclosing(self.os_client.msearch_grouped(project_id, [{}, query])) as groups:
            async for hits in groups:
                return hits
        return []

    async def search_for_similar_logs(
        self, search_req: SearchLogs, log_messages: list[str]
    ) -> list[Hit[TestItemIndexData]]:
        query = build_search_logs_query(search_req, log_messages, self.app_config.esChunkNumber, self.search_cfg)
        return [hit async for hit in self.os_client.search(search_req.projectId, query)]

    def _build_suggest_query(self, test_item_info: TestItemInfo, request_item: TestItemIndexData) -> dict[str, Any]:
        """Build a query to search for Test Items similar to the request one by all its logs, for suggestions.

        :param test_item_info: Suggestion request
        :param request_item: Prepared request Test Item
        :return: OpenSearch query, or an empty dict if the request Test Item has no logs to search by
        """
        query = self.suggest_query_builder.build(
            request_item,
            number_of_log_lines=test_item_info.analyzerConfig.numberOfLogLines,
            min_should_match=get_min_should_match(test_item_info.analyzerConfig, self.search_cfg.MinShouldMatch),
            min_logs_to_match="1",
            filter_no_defect=False,
        )
        if not query:
            return {}
        query = add_constraints_for_launches_into_query_suggest(query, test_item_info, self.launch_boost)
        return add_start_time_decay(query, request_item.start_time, self.search_cfg.TimeWeightDecay)

    async def find_similar_items_for_suggest(
        self, test_item_info: TestItemInfo, request_item: TestItemIndexData
    ) -> list[Hit[TestItemIndexData]]:
        query = self._build_suggest_query(test_item_info, request_item)
        if not query:
            return []
        return await self._search_one(test_item_info.project, query)

    async def find_cluster_item(
        self, project_id: str | int, launch_id: str | int, cluster_id: str | int
    ) -> Optional[TestItemIndexData]:
        # A plain search, not a scroll: only the first found Test Item is needed
        hits = await self._search_one(project_id, build_cluster_item_query(launch_id, cluster_id))
        return hits[0].source if hits else None

    async def iter_items_by_issue_types(
        self, project_id: str | int, issue_types: Iterable[str]
    ) -> AsyncIterator[TestItemIndexData]:
        query = build_items_by_issue_types_query(issue_types, self.app_config.esChunkNumber)
        async with aclosing(self.os_client.search(project_id, query)) as hits:
            async for hit in hits:
                yield hit.source

    async def iter_items_with_issue_history(
        self, project_id: str | int, fields: Sequence[str]
    ) -> AsyncIterator[TestItemIndexData]:
        query = build_issue_history_query(self.app_config.esChunkNumber, list(fields))
        async with aclosing(self.os_client.search(project_id, query)) as hits:
            async for hit in hits:
                yield hit.source

    async def find_cluster_candidates(
        self, launch_info: LaunchInfoForClustering, requests: Sequence[tuple[ClusterLog, float]]
    ) -> AsyncIterator[list[ClusterHit]]:
        queries = [
            build_cluster_similar_items_query(
                log,
                launch_info,
                self.search_cfg,
                min_should_match=text_processing.prepare_es_min_should_match(min_similarity),
            )
            for log, min_similarity in requests
        ]
        async with aclosing(
            self.os_client.msearch_batched(
                launch_info.project, queries, self.search_cfg.AnalysisQueryBatchSize, ClusterHit
            )
        ) as groups:
            async for group in groups:
                yield group

    async def find_items_by_error_hash(
        self,
        launch: Launch,
        request_items: Sequence[TestItemIndexData],
        *,
        size: int,
        same_test_case: bool,
        batch_size: int,
    ) -> list[list[Hit[TestItemIndexData]]]:
        queries = [
            self.error_hash_query_builder.build(launch, request_item, size=size, same_test_case=same_test_case)
            for request_item in request_items
        ]
        return await self._search_aligned(launch.project, queries, batch_size)

    def _build_analysis_query(self, launch: Launch, request_item: TestItemIndexData) -> dict[str, Any]:
        """Build a query to search for Test Items similar to the request one by all its logs, for Auto-analysis.

        :param launch: Launch being analyzed
        :param request_item: Prepared request Test Item
        :return: OpenSearch query, or an empty dict if the request Test Item has no logs to search by
        """
        analyzer_config = launch.analyzerConfig
        query = self.analysis_query_builder.build(
            request_item,
            number_of_log_lines=analyzer_config.numberOfLogLines,
            min_should_match=get_min_should_match(analyzer_config, self.search_cfg.MinShouldMatch),
            min_logs_to_match="100%" if analyzer_config.allMessagesShouldMatch else "1",
            filter_no_defect=False,
            size=ANALYSIS_QUERY_SIZE,
        )
        if not query:
            return {}
        query = add_constraints_for_launches_into_query(query, launch, self.launch_boost)
        return add_start_time_decay(query, request_item.start_time, self.search_cfg.TimeWeightDecay)

    async def iter_analysis_candidates(
        self, launch: Launch, request_items: Sequence[TestItemIndexData], batch_size: int
    ) -> AsyncIterator[tuple[int, list[Hit[TestItemIndexData]]]]:
        queries = [self._build_analysis_query(launch, request_item) for request_item in request_items]
        async with aclosing(self._search_batched(launch.project, queries, batch_size)) as found:
            async for position, hits in found:
                yield position, hits

    def get_searched_log_indices(self, launch: Launch, request_item: TestItemIndexData) -> list[int]:
        return self.analysis_query_builder.select_log_indices(request_item, launch.analyzerConfig.numberOfLogLines)

    def _get_training_query_builder(self, model_type: ModelType) -> ItemQueryBuilder:
        if model_type is ModelType.suggestion:
            return self.suggest_query_builder
        if model_type is ModelType.auto_analysis:
            return self.analysis_query_builder
        raise ValueError(f"Incorrect model type {model_type}")

    def _build_training_query(
        self, model_type: ModelType, request_item: TestItemIndexData, exclude_issue_type: str
    ) -> dict[str, Any]:
        """Build a query to search for Test Items similar to the request one by all its logs, for model training.

        :param model_type: Type of the model trained
        :param request_item: Request Test Item
        :param exclude_issue_type: Issue type to exclude from results, an empty string excludes nothing
        :return: OpenSearch query, or an empty dict if the request Test Item has no logs to search by
        """
        query = self._get_training_query_builder(model_type).build(
            request_item,
            number_of_log_lines=-1,
            min_should_match=self.search_cfg.MinShouldMatch,
            min_logs_to_match="1",
            filter_no_defect=model_type is ModelType.auto_analysis,
            exclude_issue_type=exclude_issue_type,
        )
        if not query:
            return {}
        add_training_launch_boosts(query, model_type, request_item, self.launch_boost)
        return add_start_time_decay(query, request_item.start_time, self.search_cfg.TimeWeightDecay)

    async def find_similar_items_for_training(
        self, project_id: str | int, model_type: ModelType, requests: Sequence[tuple[TestItemIndexData, str]]
    ) -> list[list[Hit[TestItemIndexData]]]:
        queries = [
            self._build_training_query(model_type, request_item, exclude_issue_type)
            for request_item, exclude_issue_type in requests
        ]
        return await self._search_aligned(project_id, queries, self.search_cfg.AnalysisQueryBatchSize)
