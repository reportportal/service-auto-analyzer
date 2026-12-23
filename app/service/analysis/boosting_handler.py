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

"""Auto-analysis handler which searches for similar Test Items and chooses one by the Gradient Boosting model."""

import asyncio
from collections import deque
from contextlib import aclosing
from time import monotonic
from typing import Any, AsyncGenerator, Optional

from app.commons import logging
from app.commons.model.db import Hit
from app.commons.model.handler import AnalysisContext, AnalysisHandler, HandlerResult
from app.commons.model.launch_objects import (
    AnalysisCandidate,
    AnalysisResult,
    AnalyzerConf,
    ApplicationConfig,
    Launch,
    SearchConfig,
)
from app.commons.model.test_item_index import TestItemIndexData
from app.commons.model_chooser import ModelChooser
from app.commons.namespace_finder import NamespaceFinder
from app.commons.similarity_filter import SimilarityFilter, choose_message_fields
from app.db.db_access import DbAccess
from app.ml.predictor import AutoAnalysisPredictor, PredictionResult
from app.utils import utils

LOGGER = logging.getLogger("analyzerApp.boostingHandler")

SearchResults = tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]

SEARCHES_AHEAD = 1
"""Batches searched ahead of the one being processed, each holds its found Test Items until it is processed. More than
one batch ahead did not make analysis faster, neither with OpenSearch nor with PostgreSQL."""


def choose_fields_to_filter_strict(number_of_log_lines: int, min_similarity: float) -> list[str]:
    """Choose log fields every one of which must be similar for a found log to be analyzed by.

    :param number_of_log_lines: Number of log lines to use, -1 means all lines
    :param min_similarity: Minimum similarity in the range [0.0, 1.0]
    :return: Log field names
    """
    fields = choose_message_fields(number_of_log_lines)
    if min_similarity > 0.99:
        fields.append("found_tests_and_methods")
    return fields


def to_analysis_result(candidate: AnalysisCandidate, result: PredictionResult) -> AnalysisResult:
    return AnalysisResult(
        testItem=candidate.testItemId,
        issueType=result.data.mrHit.source.issue_type or "",
        relevantItem=int(result.data.mrHit.source.test_item_id),
    )


def choose_best_prediction(prediction_results: list[PredictionResult]) -> Optional[PredictionResult]:
    """Choose the positive prediction with the highest probability, the first found one on ties.

    :param prediction_results: Predictions for found Test Items
    :return: The best positive prediction, or None if there are no positive predictions
    """
    positive_predictions = [result for result in prediction_results if result.label == 1]
    if not positive_predictions:
        return None
    return max(positive_predictions, key=lambda result: (result.probability[1], -result.original_position))


def split_no_defect_candidates(search_results: SearchResults) -> tuple[SearchResults, Optional[SearchResults]]:
    """Split found Test Items into regular candidates and a "No Defect" candidate.

    Regular candidates never contain "No Defect" Test Items, the same way as the train data of the model. A request
    Test Item has a "No Defect" candidate only if the latest similar run of the same test case is "No Defect".

    :param search_results: Request Test Item and similar Test Items of any issue type except "To Investigate"
    :return: Request Test Item with regular candidates, and with the latest run of the same test case if it is a
             "No Defect" one, otherwise None
    """
    request_item, hits = search_results
    regular_results = (request_item, [hit for hit in hits if not utils.is_no_defect(hit.source.issue_type)])
    if not request_item.test_case_hash:
        return regular_results, None
    same_test_case_hits = [hit for hit in hits if hit.source.test_case_hash == request_item.test_case_hash]
    if not same_test_case_hits:
        return regular_results, None
    # Start time is stored in "%Y-%m-%d %H:%M:%S" format, so string order is chronological. On ties `max` keeps the
    # first, i.e. the best scored, Test Item.
    latest = max(same_test_case_hits, key=lambda hit: hit.source.start_time or "")
    if not utils.is_no_defect(latest.source.issue_type):
        return regular_results, None
    return regular_results, (request_item, [latest])


class BoostingHandler(AnalysisHandler):
    """Analyze Test Items by similar ones found with a "more like this" query, chosen by the boosting model."""

    name = "boosting"
    app_config: ApplicationConfig
    search_cfg: SearchConfig
    model_chooser: ModelChooser
    db_access: DbAccess
    namespace_finder: NamespaceFinder

    def __init__(
        self,
        model_chooser: ModelChooser,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        db_access: DbAccess,
        namespace_finder: NamespaceFinder,
        next_handler: Optional[AnalysisHandler] = None,
    ) -> None:
        """Initialize the handler.

        :param model_chooser: Chooser of the global or custom boosting model of a project
        :param app_config: Application configuration
        :param search_cfg: Search configuration
        :param db_access: Data access
        :param namespace_finder: Finder of the chosen namespaces of a project
        :param next_handler: Handler to pass the Test Items to which have no positive predictions
        """
        super().__init__(next_handler)
        self.search_cfg = search_cfg
        self.model_chooser = model_chooser
        self.app_config = app_config
        self.db_access = db_access
        self.namespace_finder = namespace_finder

    def _get_config_for_boosting(self, analyzer_config: AnalyzerConf) -> dict[str, Any]:
        return {
            "max_query_terms": self.search_cfg.MaxQueryTerms,
            "min_should_match": utils.find_min_should_match_threshold(analyzer_config, self.search_cfg) / 100,
            "min_word_length": self.search_cfg.MinWordLength,
            "number_of_log_lines": analyzer_config.numberOfLogLines,
            "boosting_model": self.search_cfg.BoostModelFolder,
            "time_weight_decay": self.search_cfg.TimeWeightDecay,
        }

    def _create_similarity_filter(self, analyzer_config: AnalyzerConf) -> SimilarityFilter:
        min_similarity = utils.find_min_should_match_threshold(analyzer_config, self.search_cfg) / 100
        return SimilarityFilter(
            choose_fields_to_filter_strict(analyzer_config.numberOfLogLines, min_similarity),
            min_similarity,
            all_fields=True,
        )

    def _filter_by_similarity(
        self,
        launch: Launch,
        similarity_filter: SimilarityFilter,
        request_item: TestItemIndexData,
        hits: list[Hit[TestItemIndexData]],
    ) -> list[Hit[TestItemIndexData]]:
        """Remove found Test Items which logs are not similar enough to the request logs by every message field.

        :param launch: Launch being analyzed
        :param similarity_filter: Filter configured for the launch
        :param request_item: Request Test Item
        :param hits: Found Test Items
        :return: Found Test Items with similar logs
        """
        required_log_indices = None
        if launch.analyzerConfig.allMessagesShouldMatch:
            required_log_indices = self.db_access.get_searched_log_indices(launch, request_item)
        similar_hits = similarity_filter.filter(request_item, hits, required_log_indices)
        removed = len(hits) - len(similar_hits)
        if removed:
            LOGGER.debug(
                f"Filtering by similarity removed {removed} of {len(hits)} found items for test item "
                f"{request_item.test_item_id}"
            )
        return similar_hits

    async def _search_batches(
        self, launch: Launch, request_items: list[TestItemIndexData], batch_size: int
    ) -> AsyncGenerator[tuple[list[SearchResults], float], None]:
        """Search for Test Items similar to the request ones, batch by batch, `SEARCHES_AHEAD` batches ahead.

        The searches of the next batches run while the caller processes a batch, if the caller lets the event loop
        run, e.g. by processing it in a thread. The found Test Items of at most `SEARCHES_AHEAD + 1` batches are held
        at a time.

        :param launch: Launch being analyzed
        :param request_items: Prepared request Test Items
        :param batch_size: Request Test Items searched at once, at least one
        :return: Async iterator of request Test Items with the Test Items found for them, a list per batch aligned
                 with `request_items`, and the time of the batch search in seconds
        """
        batch_size = max(batch_size, 1)

        async def search(offset: int) -> tuple[list[SearchResults], float]:
            start = monotonic()
            batch = request_items[offset : offset + batch_size]
            results: list[SearchResults] = [(request_item, []) for request_item in batch]
            async for position, hits in self.db_access.iter_analysis_candidates(launch, batch, batch_size):
                results[position] = (batch[position], hits)
            return results, monotonic() - start

        offsets = list(range(0, len(request_items), batch_size))
        pending: deque[asyncio.Task[tuple[list[SearchResults], float]]] = deque()
        next_offset = 0
        try:
            while next_offset < len(offsets) or pending:
                while next_offset < len(offsets) and len(pending) < SEARCHES_AHEAD + 1:
                    pending.append(asyncio.create_task(search(offsets[next_offset])))
                    next_offset += 1
                found = await pending.popleft()
                yield found
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _filter_batch(
        self, launch: Launch, similarity_filter: SimilarityFilter, batch: list[SearchResults]
    ) -> list[SearchResults]:
        return [
            (request_item, self._filter_by_similarity(launch, similarity_filter, request_item, hits))
            for request_item, hits in batch
        ]

    async def _query_candidates_for_launch(
        self,
        launch: Launch,
        request_items: list[TestItemIndexData],
        max_batch_size: Optional[int] = None,
    ) -> list[SearchResults]:
        """Query candidates for a whole launch, searching for several request Test Items at once.

        Batching keeps the request count to the storage proportional to the number of batches instead of the number
        of Test Items.

        Batch size is a memory trade, not just a round-trip one: every request Test Item in a batch holds its found
        Test Items until the batch is consumed, and a found Test Item carries its matched logs. Past roughly 20 Test
        Items the round-trip saving flattens while the memory held per request keeps growing linearly, so
        `AnalysisQueryBatchSize` defaults there.

        :param launch: Launch being analyzed
        :param request_items: Prepared request Test Items
        :param max_batch_size: Request Test Items searched at once; defaults to `AnalysisQueryBatchSize`
        :return: Request Test Items with the Test Items found for them, aligned with `request_items`
        """
        if max_batch_size is None:
            max_batch_size = self.search_cfg.AnalysisQueryBatchSize
        similarity_filter = self._create_similarity_filter(launch.analyzerConfig)
        results: list[SearchResults] = []
        async with aclosing(self._search_batches(launch, request_items, max_batch_size)) as batches:
            async for batch, _ in batches:
                results.extend(self._filter_batch(launch, similarity_filter, batch))
        return results

    @staticmethod
    def _to_candidates(
        launch: Launch, results_per_test_item: list[SearchResults], time_processed: float
    ) -> list[AnalysisCandidate]:
        candidates = []
        for search_results in results_per_test_item:
            regular_results, no_defect_results = split_no_defect_candidates(search_results)
            candidates.append(
                AnalysisCandidate(
                    analyzerConfig=launch.analyzerConfig,
                    testItemId=int(search_results[0].test_item_id),
                    project=launch.project,
                    launchId=launch.launchId,
                    launchName=launch.launchName,
                    launchNumber=launch.launchNumber,
                    timeProcessed=time_processed,
                    candidates=regular_results,
                    candidatesWithNoDefect=no_defect_results,
                )
            )
        return candidates

    @staticmethod
    def _predict_best(
        context: AnalysisContext, predictor: AutoAnalysisPredictor, candidate: AnalysisCandidate
    ) -> Optional[PredictionResult]:
        """Choose the best positive prediction for a request Test Item.

        :param context: Launch analysis context
        :param predictor: Predictor of the launch
        :param candidate: Request Test Item with the Test Items found for it
        :return: The best positive prediction, or None if there are no positive predictions
        """
        # The "No Defect" candidate goes first: it exists only if the latest similar run of the same test case is
        # "No Defect", while regular candidates never contain such Test Items
        candidates_to_check: list[SearchResults] = []
        if candidate.candidatesWithNoDefect:
            candidates_to_check.append(candidate.candidatesWithNoDefect)
        candidates_to_check.append(candidate.candidates)

        for candidates in candidates_to_check:
            prediction_results = predictor.predict(candidates)
            if not prediction_results:
                continue
            context.stats.model_info.update(prediction_results[0].model_info_tags)
            best = choose_best_prediction(prediction_results)
            if best is not None:
                return best
        return None

    def _analyze_batch(
        self,
        context: AnalysisContext,
        predictor: AutoAnalysisPredictor,
        similarity_filter: SimilarityFilter,
        batch: list[SearchResults],
        search_time: float,
    ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
        """Filter the found Test Items of a batch and predict the best ones: CPU work, which runs in a thread.

        :param context: Launch analysis context
        :param predictor: Predictor of the launch
        :param similarity_filter: Filter configured for the launch
        :param batch: Request Test Items of the batch with the Test Items found for them
        :param search_time: Time of the batch search in seconds
        :return: Results for the request Test Items with a positive prediction, and the rest of them
        """
        launch = context.launch
        stats = context.stats
        filtered = self._filter_batch(launch, similarity_filter, batch)
        candidates = self._to_candidates(launch, filtered, search_time / max(len(batch), 1))
        results: list[HandlerResult] = []
        remaining: list[TestItemIndexData] = []
        for (item, _), candidate in zip(batch, candidates):
            try:
                t_start_item = monotonic()
                stats.processed_time += candidate.timeProcessed
                best = self._predict_best(context, predictor, candidate)
                stats.processed_time += monotonic() - t_start_item
                if best is None:
                    LOGGER.debug(f"Test item {candidate.testItemId} has no positive predictions")
                    remaining.append(item)
                    continue

                analysis_result = to_analysis_result(candidate, best)
                LOGGER.debug(analysis_result)
                results.append(HandlerResult(result=analysis_result, handler=self.name))
            except Exception as exc:
                LOGGER.exception(f"Unable to process candidate for analysis {candidate.testItemId}", exc_info=exc)
                stats.errors.append(utils.extract_exception(exc))
        return results, remaining

    async def _analyze(
        self, context: AnalysisContext, items: list[TestItemIndexData]
    ) -> tuple[list[HandlerResult], list[TestItemIndexData]]:
        launch = context.launch
        stats = context.stats
        t_start = monotonic()
        boosting_config = self._get_config_for_boosting(launch.analyzerConfig)
        try:
            if launch.project not in context.chosen_namespaces:
                context.chosen_namespaces[launch.project] = await self.namespace_finder.get_chosen_namespaces(
                    launch.project
                )
        except Exception as exc:
            LOGGER.exception(f"Unable to get chosen namespaces of project {launch.project}", exc_info=exc)
            stats.errors.extend(utils.extract_exception(exc) for _ in items)
            return [], []
        boosting_config["chosen_namespaces"] = context.chosen_namespaces[launch.project]
        predictor = await AutoAnalysisPredictor.create(
            model_chooser=self.model_chooser,
            project_id=launch.project,
            boosting_config=boosting_config,
            custom_model_prob=self.search_cfg.ProbabilityForCustomModelAutoAnalysis,
            hash_source=launch.launchId,
        )
        similarity_filter = self._create_similarity_filter(launch.analyzerConfig)

        results: list[HandlerResult] = []
        remaining: list[TestItemIndexData] = []
        # Found Test Items of a batch are filtered and predicted in a thread, while the event loop searches for the
        # next batch: the database works while the analyzer computes
        batches = self._search_batches(launch, items, self.search_cfg.AnalysisQueryBatchSize)
        async with aclosing(batches):
            async for batch, search_time in batches:
                batch_results, batch_remaining = await asyncio.to_thread(
                    self._analyze_batch, context, predictor, similarity_filter, batch, search_time
                )
                results.extend(batch_results)
                remaining.extend(batch_remaining)
        LOGGER.info("Analyzed %d Test Items, %d results, %.2f s.", len(items), len(results), monotonic() - t_start)
        return results, remaining
