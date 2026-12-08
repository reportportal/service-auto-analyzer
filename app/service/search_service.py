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
    SearchConfig,
    SearchLogInfo,
    SearchLogs,
)
from app.commons.model.processing import Reply, to_json_list
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.db.db_access import DbAccess
from app.db.db_access_factory import create_db_access
from app.utils import text_processing, utils

LOGGER = logging.getLogger("analyzerApp.searchService")


def prepare_log_messages_for_search(search_req: SearchLogs) -> list[str]:
    """Prepare and deduplicate log messages for search."""
    log_messages = [message for message in search_req.logMessages if message.strip()]
    if not log_messages:
        return []

    try:
        logs_to_take = text_processing.find_last_unique_texts(
            search_req.analyzerConfig.similarityThresholdToDrop, log_messages
        )
    except ValueError:
        return []

    number_of_logs_to_index = search_req.analyzerConfig.numberOfLogsToIndex
    if number_of_logs_to_index > 0:
        logs_to_take = logs_to_take[-number_of_logs_to_index:]

    return [log_messages[idx] for idx in logs_to_take]


class SearchService:
    app_config: ApplicationConfig
    search_cfg: SearchConfig
    db_access: DbAccess

    def __init__(
        self, app_config: ApplicationConfig, search_cfg: SearchConfig, *, db_access: Optional[DbAccess] = None
    ):
        """Initialize SearchService

        :param app_config: Application configuration object
        :param search_cfg: Search configuration object
        :param db_access: Optional data access. If not provided, one of the configured database is created.
        """
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.db_access = db_access or create_db_access(self.app_config, self.search_cfg)

    async def search_logs(self, search_req: SearchLogs) -> list[Reply]:
        """Search for logs similar to the given logs.

        :param search_req: The search request
        :return: The reply with the found logs
        """
        return [Reply(to_json_list(await self._search_logs(search_req)))]

    async def _search_logs(self, search_req: SearchLogs) -> list[SearchLogInfo]:
        """Get all logs similar to given logs"""
        LOGGER.info(f"Started searching for test item with id: {search_req.itemId}")
        LOGGER.debug(f"Started searching by request: {search_req.model_dump_json()}")
        t_start = monotonic()
        log_messages = prepare_log_messages_for_search(search_req)
        if not log_messages:
            return []

        search_results = await self.db_access.search_for_similar_logs(search_req, log_messages)
        if not search_results:
            return []

        joined_request_messages = "\n".join(log_messages)
        min_similarity = search_req.analyzerConfig.searchLogsMinShouldMatch / 100.0
        filtered_results: list[tuple[SearchLogInfo, float]] = []
        # Codes are compared as the stored sequence: in order of appearance and without
        # de-duplication, so "expected 400, but was 401" does not match its inverse and
        # "expected 400, but was 400" does not match a single 400.
        request_status_codes = [
            " ".join(text_processing.get_potential_status_codes(message)) for message in log_messages
        ]

        candidates: list[tuple[TestItemIndexData, list[tuple[LogData, str]], list[str]]] = []
        joined_item_messages_list: list[str] = []
        for hit in search_results:
            source = hit.source
            if not source.logs:
                continue
            logs_sorted = sorted(source.logs, key=lambda log: log.log_order if log.log_order else int(log.log_id))
            logs_with_messages: list[tuple[LogData, str]] = []
            for sorted_log in logs_sorted:
                message = sorted_log.message
                if message and message.strip():
                    logs_with_messages.append((sorted_log, message))
            if not logs_with_messages:
                continue
            log_messages_sorted = [message for _, message in logs_with_messages]
            joined_item_messages = "\n".join(log_messages_sorted)
            candidates.append((source, logs_with_messages, log_messages_sorted))
            joined_item_messages_list.append(joined_item_messages)

        if not candidates:
            return []

        cumulative_similarities = text_processing.calculate_text_similarity(
            joined_request_messages, joined_item_messages_list
        )

        for (source, logs_with_messages, log_messages_sorted), cumulative_similarity in zip(
            candidates, cumulative_similarities, strict=True
        ):
            if cumulative_similarity.similarity < min_similarity:
                continue

            per_log_similarity = text_processing.calculate_text_similarity(
                joined_request_messages, log_messages_sorted
            )
            sim_idx = utils.get_max_similarity_idx(per_log_similarity)
            if sim_idx is None:
                continue
            best_log, best_message = logs_with_messages[sim_idx]

            request_similarity = text_processing.calculate_text_similarity(best_message, log_messages)
            best_request_similarity = 0.0
            best_request_index = None
            if request_similarity:
                best_request_index = utils.get_max_similarity_idx(request_similarity)
                if best_request_index is not None:
                    best_request_similarity = request_similarity[best_request_index].similarity
            if best_request_index is None:
                continue

            request_codes = request_status_codes[best_request_index] if request_status_codes else ""
            log_codes = " ".join((best_log.potential_status_codes or "").split())
            if log_codes != request_codes:
                continue

            if search_req.analyzerConfig.allMessagesShouldMatch:
                all_messages_match = True
                for request_message in log_messages:
                    per_request_similarity = text_processing.calculate_text_similarity(
                        request_message, log_messages_sorted
                    )
                    if not per_request_similarity:
                        all_messages_match = False
                        break
                    if max(result.similarity for result in per_request_similarity) < min_similarity:
                        all_messages_match = False
                        break
                if not all_messages_match:
                    continue

            search_info = SearchLogInfo(
                logId=utils.extract_real_id(best_log.log_id),
                testItemId=int(source.test_item_id),
                matchScore=round(best_request_similarity, 2) * 100,
            )
            filtered_results.append((search_info, cumulative_similarity.similarity))

        filtered_results.sort(key=lambda entry: entry[1], reverse=True)
        final_results = [entry[0] for entry in filtered_results]
        LOGGER.info(
            "Finished searching with %d results. It took %.2f sec.",
            len(final_results),
            monotonic() - t_start,
        )

        LOGGER.debug(
            "Finished searching with the following results: %s",
            to_json_list(res for res in final_results if res),
        )
        return final_results
