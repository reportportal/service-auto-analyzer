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

import traceback
from time import monotonic
from typing import Any, Optional

from app.commons import logging, request_factory, similarity_calculator
from app.commons.log_match import item_match_score
from app.commons.model.db import Hit
from app.commons.model.launch_objects import (
    AnalyzerConf,
    ApplicationConfig,
    Launch,
    SearchConfig,
    SuggestAnalysisResult,
    TestItem,
    TestItemInfo,
)
from app.commons.model.processing import Reply, to_json_list
from app.commons.model.test_item_index import TestItemIndexData
from app.commons.model_chooser import ModelChooser
from app.commons.namespace_finder import NamespaceFinder
from app.commons.os_client import OsClient
from app.commons.query_builder import (
    TEST_ITEM_SOURCE_FIELDS,
    SuggestQueryBuilder,
    add_constraints_for_launches_into_query_suggest,
    add_start_time_decay,
    best_log_match,
)
from app.commons.similarity_filter import SimilarityFilter, choose_message_fields
from app.ml.predictor import PREDICTION_CLASSES, PredictionResult
from app.utils import utils

LOGGER = logging.getLogger("analyzerApp.suggestService")

SIMILARITY_THRESHOLD = 0.98
SIMILARITY_FIELDS = ["detected_message_with_numbers", "stacktrace", "whole_message"]
MIN_SIMILARITY_TO_SUGGEST = 0.4


def _build_launch_from_test_item_info(test_item_info: TestItemInfo) -> Launch:
    """Build a Launch object from TestItemInfo for use with prepare_test_items.

    :param test_item_info: Source test item info
    :return: Launch object wrapping the test item
    """
    test_item = TestItem(
        testItemId=test_item_info.testItemId,
        isAutoAnalyzed=False,
        uniqueId=test_item_info.uniqueId,
        testCaseHash=test_item_info.testCaseHash,
        testItemName=test_item_info.testItemName,
        logs=test_item_info.logs,
    )
    return Launch(
        launchId=test_item_info.launchId,
        project=test_item_info.project,
        launchName=test_item_info.launchName,
        launchNumber=test_item_info.launchNumber,
        analyzerConfig=test_item_info.analyzerConfig,
        testItems=[test_item],
    )


def _is_similar(first_text: str, second_text: str, calculator: similarity_calculator.SimilarityCalculator) -> bool:
    if not first_text.strip() and not second_text.strip():
        return True
    return calculator.find_similarity(first_text, [second_text])[0].similarity >= SIMILARITY_THRESHOLD


def deduplicate_results(
    prediction_results: list[PredictionResult],
) -> list[PredictionResult]:
    """Deduplicate prediction results by removing found Test Items of the same issue type with highly similar logs.

    :param prediction_results: Ranked predictions
    :return: Predictions without duplicates, in the same order
    """
    calculator = similarity_calculator.SimilarityCalculator()
    texts = [
        [result.data.mrHit.source.join_log_field(field) for field in SIMILARITY_FIELDS]
        for result in prediction_results
    ]
    filtered_results = []
    deleted_indices: set[int] = set()
    for i, result_first in enumerate(prediction_results):
        if i in deleted_indices:
            continue
        for j in range(i + 1, len(prediction_results)):
            if j in deleted_indices:
                continue
            if result_first.data.mrHit.source.issue_type != prediction_results[j].data.mrHit.source.issue_type:
                continue
            if all(
                _is_similar(first_text, second_text, calculator) for first_text, second_text in zip(texts[i], texts[j])
            ):
                deleted_indices.add(j)
        filtered_results.append(result_first)
    return filtered_results


def rank_predictions(prediction_results: list[PredictionResult]) -> list[PredictionResult]:
    """Sort predictions by probability descending, keeping the search order on ties.

    :param prediction_results: Predictions for found Test Items
    :return: Sorted predictions
    """
    return sorted(
        prediction_results, key=lambda result: (result.probability[1], -result.original_position), reverse=True
    )


class SuggestService:
    """The service serves suggestion lists in Make Decision modal."""

    app_config: ApplicationConfig
    search_cfg: SearchConfig
    os_client: OsClient
    namespace_finder: NamespaceFinder
    model_chooser: ModelChooser
    query_builder: SuggestQueryBuilder
    launch_boost: float

    def __init__(
        self,
        model_chooser: ModelChooser,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        os_client: Optional[OsClient] = None,
    ):
        self.model_chooser = model_chooser
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.launch_boost = abs(self.search_cfg.BoostLaunch)
        self.os_client = os_client or OsClient(app_config=self.app_config)
        self.suggest_threshold = 0.4
        self.namespace_finder = NamespaceFinder(app_config)
        self.query_builder = SuggestQueryBuilder(self.search_cfg)

    def _get_config_for_boosting_suggests(self, analyzer_config: AnalyzerConf) -> dict:
        return {
            "max_query_terms": self.search_cfg.MaxQueryTerms,
            "min_should_match": MIN_SIMILARITY_TO_SUGGEST,
            "min_word_length": self.search_cfg.MinWordLength,
            "number_of_log_lines": analyzer_config.numberOfLogLines,
            "boosting_model": self.search_cfg.SuggestBoostModelFolder,
            "time_weight_decay": self.search_cfg.TimeWeightDecay,
        }

    def _build_item_query(self, test_item_info: TestItemInfo, request_item: TestItemIndexData) -> dict[str, Any]:
        """Build a query to search for Test Items similar to the request one by all its logs.

        :param test_item_info: The test item being analyzed
        :param request_item: Request Test Item
        :return: Complete OpenSearch query dictionary, or empty dict if no text to match
        """
        if test_item_info.analyzerConfig.minShouldMatch > 0:
            min_should_match = f"{test_item_info.analyzerConfig.minShouldMatch}%"
        else:
            min_should_match = self.search_cfg.MinShouldMatch
        query = self.query_builder.build(
            request_item,
            number_of_log_lines=test_item_info.analyzerConfig.numberOfLogLines,
            min_should_match=min_should_match,
            min_logs_to_match="1",
            filter_no_defect=False,
        )
        if not query:
            return {}
        query = add_constraints_for_launches_into_query_suggest(query, test_item_info, self.launch_boost)
        return add_start_time_decay(query, request_item.start_time, self.search_cfg.TimeWeightDecay)

    def _query_suggested_items(
        self,
        test_item_info: TestItemInfo,
        request_item: TestItemIndexData,
    ) -> tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]:
        """Query OpenSearch for Test Items similar to the request one by all its logs.

        :param test_item_info: The test item being analyzed
        :param request_item: Request Test Item
        :return: Request Test Item and found Test Items
        """
        query = self._build_item_query(test_item_info, request_item)
        if not query:
            return request_item, []
        for hits in self.os_client.msearch_grouped(test_item_info.project, [{}, query]):
            return request_item, hits
        return request_item, []

    @staticmethod
    def _filter_by_similarity(
        test_item_info: TestItemInfo,
        search_results: tuple[TestItemIndexData, list[Hit[TestItemIndexData]]],
    ) -> tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]:
        """Remove found Test Items which logs are not similar enough to the request logs by any message field.

        :param test_item_info: The test item being analyzed
        :param search_results: Request Test Item and found Test Items
        :return: Request Test Item and found Test Items with similar logs
        """
        similarity_filter = SimilarityFilter(
            choose_message_fields(test_item_info.analyzerConfig.numberOfLogLines),
            MIN_SIMILARITY_TO_SUGGEST,
            all_fields=False,
        )
        return similarity_filter.filter(search_results)

    def _prepare_request_data(self, test_item_info: TestItemInfo) -> tuple[Optional[TestItemIndexData], int]:
        """Prepare request Test Item for suggestion search.

        For normal case: builds a Launch and calls prepare_test_items. For cluster case: queries OpenSearch for the
        test item in the cluster and uses it with identity fields cleared.

        :param test_item_info: The test item to prepare data for
        :return: Tuple of (request Test Item or None if there are no logs to search by, test_item_id_for_suggest)
        """
        test_item_id_for_suggest = test_item_info.testItemId
        if test_item_info.clusterId != 0:
            # Cluster case: find test item in cluster
            query: dict[str, Any] = {
                "_source": TEST_ITEM_SOURCE_FIELDS + ["logs"],
                "size": 1,
                "query": {
                    "bool": {
                        "must": [
                            {"term": {"launch_id": str(test_item_info.launchId)}},
                            {
                                "nested": {
                                    "path": "logs",
                                    "query": {"term": {"logs.cluster_id": str(test_item_info.clusterId)}},
                                }
                            },
                        ],
                        "filter": [
                            {"exists": {"field": "issue_type"}},
                        ],
                    }
                },
            }
            found_test_item: Optional[TestItemIndexData] = None
            # A plain search, not a scroll: only the first found Test Item is needed
            for hits in self.os_client.msearch_grouped(test_item_info.project, [{}, query]):
                if hits:
                    found_test_item = hits[0].source
                    test_item_id_for_suggest = utils.safe_int(found_test_item.test_item_id)
                break
            if found_test_item is None or not found_test_item.logs:
                return None, 0
            # Clear identity fields to prevent boosting
            request_item = found_test_item.model_copy(
                update={
                    "test_item_id": "0",
                    "test_item_name": None,
                    "test_case_hash": None,
                    "unique_id": None,
                    "logs": found_test_item.get_sorted_logs(),
                }
            )
            return request_item, test_item_id_for_suggest
        else:
            # Normal case
            launch = _build_launch_from_test_item_info(test_item_info)
            prepared_items = request_factory.prepare_test_items(launch)
            if not prepared_items or not prepared_items[0].logs:
                return None, test_item_id_for_suggest
            return prepared_items[0], test_item_id_for_suggest

    def suggest_items(self, test_item_info: TestItemInfo) -> list[Reply]:
        """Suggest issue types for a test item based on similar historical items.

        :param test_item_info: The test item to suggest issue types for
        :return: The reply with the suggestion results sorted by probability
        """
        return [Reply(to_json_list(self._suggest_items(test_item_info)))]

    def _suggest_items(self, test_item_info: TestItemInfo) -> list[SuggestAnalysisResult]:
        """Suggest issue types for a test item based on similar historical items.

        :param test_item_info: The test item to suggest issue types for
        :return: List of suggestion results sorted by probability
        """
        LOGGER.info(f"Started suggesting for test item with id: {test_item_info.testItemId}")
        LOGGER.debug(f"Started suggesting items by request: {test_item_info.model_dump_json()}")

        t_start = monotonic()
        results: list[SuggestAnalysisResult] = []
        errors_found: list[str] = []
        errors_count = 0
        feature_names: Optional[str] = None
        try:
            request_item, test_item_id_for_suggest = self._prepare_request_data(test_item_info)
            prediction_results: list[PredictionResult] = []
            if request_item is None:
                LOGGER.info(f"There are no logs to search by for test item {test_item_info.testItemId}")
            else:
                LOGGER.info(f"Number of prepared logs for suggestion search: {len(request_item.logs or [])}")
                LOGGER.debug(f"Test item search request for suggestions: {request_item.model_dump_json()}")
                searched_res = self._query_suggested_items(test_item_info, request_item)
                LOGGER.info(f"Found {len(searched_res[1])} items by FTS (KNN)")
                LOGGER.debug("Items for suggestions by FTS (KNN): " + to_json_list(searched_res[1]))
                searched_res = self._filter_by_similarity(test_item_info, searched_res)
                LOGGER.info(f"{len(searched_res[1])} items left after filtering by similarity")

                boosting_config = self._get_config_for_boosting_suggests(test_item_info.analyzerConfig)
                boosting_config["chosen_namespaces"] = self.namespace_finder.get_chosen_namespaces(
                    test_item_info.project
                )

                predictor_class = PREDICTION_CLASSES[self.search_cfg.MlModelForSuggestions]
                # Create predictor for suggestions
                predictor = predictor_class(
                    model_chooser=self.model_chooser,
                    project_id=test_item_info.project,
                    boosting_config=boosting_config,
                    custom_model_prob=self.search_cfg.ProbabilityForCustomModelSuggestions,
                    hash_source=test_item_info.launchId,
                )

                # Use predictor for the complete prediction workflow
                prediction_results = predictor.predict(searched_res)

            if request_item is not None and prediction_results:
                ranked = rank_predictions(prediction_results)

                # Deduplicate the ranked results
                unique_results = deduplicate_results(ranked)

                LOGGER.debug(f"Found {len(unique_results)} results for test items.")
                for result in unique_results:
                    prob = result.probability[1]
                    identity = result.identity
                    issue_type = result.data.mrHit.source.issue_type
                    LOGGER.debug(f"Test item '{identity}' with issue type '{issue_type}' has probability {prob:.2f}")

                processed_time = monotonic() - t_start

                request_logs = request_item.logs or []
                for pos_idx, result in enumerate(unique_results[: self.search_cfg.MaxSuggestionsNumber]):
                    score = result.probability[1]
                    if score < self.suggest_threshold:
                        continue
                    log_match = best_log_match(request_item, result.data.mrHit)
                    if log_match is None:
                        LOGGER.debug(f"Test item '{result.identity}' has no matched logs")
                        continue
                    request_log_index, relevant_log = log_match
                    feature_values = None
                    if result.feature_info:
                        feature_names = ";".join([str(f_id) for f_id in result.feature_info.feature_ids])
                        feature_values = ";".join([str(f) for f in result.feature_info.feature_data])

                    analysis_result = SuggestAnalysisResult(
                        project=test_item_info.project,
                        testItem=test_item_id_for_suggest,
                        testItemLogId=utils.extract_real_id(request_logs[request_log_index].log_id),
                        launchId=test_item_info.launchId,
                        launchName=test_item_info.launchName,
                        launchNumber=test_item_info.launchNumber,
                        issueType=result.data.mrHit.source.issue_type or "",
                        relevantItem=int(result.data.mrHit.source.test_item_id),
                        relevantLogId=utils.extract_real_id(relevant_log.source.log_id),
                        isMergedLog=False,
                        matchScore=round(score * 100, 2),
                        esScore=item_match_score(request_item, result.data.mrHit.source),
                        esPosition=result.original_position,
                        modelFeatureNames=feature_names,
                        modelFeatureValues=feature_values,
                        modelInfo=";".join(result.model_info_tags),
                        resultPosition=pos_idx,
                        usedLogLines=test_item_info.analyzerConfig.numberOfLogLines,
                        minShouldMatch=utils.find_min_should_match_threshold(
                            test_item_info.analyzerConfig, self.search_cfg
                        ),
                        processedTime=processed_time,
                        clusterId=test_item_info.clusterId,
                        methodName="suggestion",
                    )
                    results.append(analysis_result)
                    LOGGER.debug(analysis_result)
            else:
                LOGGER.debug(f"There are no results for test item {test_item_info.testItemId}")
        except Exception as exc:
            traceback.print_exc()
            LOGGER.exception(exc)
            errors_found.append(utils.extract_exception(exc))
            errors_count += 1
        LOGGER.debug(f"Results: {to_json_list(results, exclude={'modelFeatureNames', 'modelFeatureValues'})}")
        LOGGER.info(f"Processed the test item. It took {monotonic() - t_start:.2f} sec. Errors: {errors_count}")
        LOGGER.info(f"Finished suggesting for test item with {len(results)} results.")
        return results
