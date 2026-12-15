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

import math
import random
from collections import Counter, defaultdict
from datetime import datetime
from time import monotonic
from typing import Any, Optional, Type, cast

import numpy as np
import scipy.stats as stats
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.model_selection import train_test_split

from app import storage
from app.commons import logging, namespace_finder
from app.commons.model.db import Hit
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.ml import ModelType, TrainInfo
from app.commons.model.test_item_index import TestItemIndexData
from app.commons.model_chooser import ModelChooser
from app.db.db_access import DbAccess
from app.db.db_access_factory import create_db_access
from app.db.query_builder import TEST_ITEM_SOURCE_FIELDS, get_log_inner_hits_name
from app.ml.boosting_featurizer import BoostingFeaturizer
from app.ml.models import BoostingDecisionMaker, CustomBoostingDecisionMaker, DefectTypeModel
from app.ml.suggest_boosting_featurizer import SuggestBoostingFeaturizer
from app.ml.training import (
    DEFAULT_RANDOM_SEED,
    NEGATIVE_RATIO_MAX,
    NEGATIVE_RATIO_MIN,
    TRAIN_DATA_RANDOM_STATES,
    TrainingEntry,
    get_model_folder_name,
    select_history_negative_types,
    validate_proportions,
)
from app.utils import text_processing, utils
from app.utils.defaultdict import DefaultDict
from app.utils.utils import is_supported_issue_type, normalize_base_issue_type, normalize_issue_type, safe_int

LOGS_FIELD = "logs."

LOGGER = logging.getLogger("analyzerApp.trainingAnalysisModel")
SMOTE_PROPORTION = 0.4
MIN_POSITIVE_CASES_FOR_SMOTE = 5
MIN_P_VALUE = 0.05
METRIC = "F1"

ITEM_FIELDS_TO_RETRIEVE = [
    "test_item_id",
    "test_item_name",
    "test_case_hash",
    "launch_id",
    "launch_name",
    "launch_number",
    "issue_type",
    "is_auto_analyzed",
    "start_time",
    "log_count",
    "logs",
    "issue_history",
]
HIT_ITEM_FIELDS = {field for field in TEST_ITEM_SOURCE_FIELDS if not field.startswith(LOGS_FIELD)}
HIT_LOG_FIELDS = {field.removeprefix(LOGS_FIELD) for field in TEST_ITEM_SOURCE_FIELDS if field.startswith(LOGS_FIELD)}
CONFLICT_LOG_FIELDS = ["detected_message_with_numbers", "stacktrace"]


def split_data(
    data: list[list[float]], labels: list[int], random_state: int
) -> tuple[list[list[float]], list[list[float]], list[int], list[int]]:
    x_ids: list[int] = list(range(len(data)))
    x_train_ids, x_test_ids, y_train, y_test = train_test_split(
        x_ids, labels, test_size=0.1, random_state=random_state, stratify=labels
    )
    x_train = [data[idx] for idx in x_train_ids]
    x_test = [data[idx] for idx in x_test_ids]
    return x_train, x_test, y_train, y_test


def transform_data_from_feature_lists(
    feature_list: list[list[float]], cur_features: list[int], desired_features: list[int]
) -> list[list[float]]:
    previously_gathered_features = utils.fill_previously_gathered_features(feature_list, cur_features)
    gathered_data = utils.gather_feature_list(previously_gathered_features, desired_features)
    return gathered_data


def get_data_feature_ids(
    new_model: BoostingDecisionMaker, baseline_model: Optional[BoostingDecisionMaker]
) -> list[int]:
    """Get the features to gather train data with: the ones of the new model, then the ones only the baseline model
    has, so both models are evaluated with their own feature values.

    :param new_model: The trained model
    :param baseline_model: The model the new one is compared with
    :return: Feature IDs of the columns of train data
    """
    feature_ids = list(new_model.feature_ids)
    if baseline_model is not None:
        new_features = set(feature_ids)
        feature_ids.extend(feature for feature in baseline_model.feature_ids if feature not in new_features)
    return feature_ids


def select_features(data: list[list[float]], data_feature_ids: list[int], feature_ids: list[int]) -> list[list[float]]:
    """Select columns of the given features from data.

    :param data: Rows of feature values
    :param data_feature_ids: Feature IDs of the columns of data
    :param feature_ids: Feature IDs to select, in the order of the result columns
    :return: Rows of the selected feature values, the data itself if the features are the same
    """
    if feature_ids == data_feature_ids:
        return data
    return transform_data_from_feature_lists(data, data_feature_ids, feature_ids)


def fill_metric_stats(
    baseline_model_metric_result: list[float], new_model_metric_results: list[float], info_dict: dict[str, Any]
) -> None:
    _, p_value = stats.f_oneway(baseline_model_metric_result, new_model_metric_results)
    if p_value is None or math.isnan(p_value):
        p_value = np.float64(1.0)
    info_dict["p_value"] = p_value
    mean_metric = np.mean(new_model_metric_results)
    baseline_mean_metric = np.mean(baseline_model_metric_result)
    info_dict["baseline_mean_metric"] = baseline_mean_metric
    info_dict["new_model_mean_metric"] = mean_metric
    info_dict["gather_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def average_metric_results(model_results: dict[str, list[float]]) -> list[float]:
    """Combine results of every metric into one result per train run, to choose the best run.

    :param model_results: Metric name mapped to its result in each train run
    :return: Combined result of each train run
    """
    mean_metric_results: list[float] = []
    mean_metric_count: dict[int, int] = defaultdict(lambda: 1)
    for metric_results in model_results.values():
        if not mean_metric_results:
            mean_metric_results = metric_results.copy()
            continue
        for i, metric_result in enumerate(metric_results):
            metric_count = mean_metric_count[i] + 1
            mean_metric_result = mean_metric_results[i]
            mean_metric_results[i] = mean_metric_result + ((metric_result - mean_metric_result) / metric_count)
            mean_metric_count[i] = metric_count
    return mean_metric_results


def train_several_times(
    new_model: BoostingDecisionMaker,
    data: list[list[float]],
    labels: list[int],
    random_states: Optional[list[int]] = None,
    baseline_model: Optional[BoostingDecisionMaker] = None,
    data_feature_ids: Optional[list[int]] = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], bool, float]:
    """Train the new model on several splits of train data and validate it, and the baseline model, on each of them.

    :param new_model: The trained model
    :param data: Rows of feature values
    :param labels: Labels of the rows
    :param random_states: Random states of the splits, `TRAIN_DATA_RANDOM_STATES` by default
    :param baseline_model: The model the new one is compared with
    :param data_feature_ids: Feature IDs of the columns of data, see `get_data_feature_ids`; the features of the new
        model by default
    :return: Baseline and new model results per metric, whether data is bad for training, and the label proportion
    """
    if data_feature_ids is None:
        data_feature_ids = new_model.feature_ids
    new_model_results: dict[str, list[float]] = DefaultDict(lambda _, __: [])
    baseline_model_results: dict[str, list[float]] = DefaultDict(lambda _, __: [])
    my_random_states: list[int] = random_states if random_states else TRAIN_DATA_RANDOM_STATES

    bad_data, data_proportion = validate_proportions(labels)
    if not bad_data:
        new_model_data = select_features(data, data_feature_ids, new_model.feature_ids)
        baseline_data = select_features(data, data_feature_ids, baseline_model.feature_ids) if baseline_model else []
        for random_state in my_random_states:
            x_train, x_test, y_train, y_test = split_data(new_model_data, labels, random_state)
            LOGGER.debug(
                f"Train data split with random state {random_state}: train size {len(x_train)}, test size "
                + str(len(x_test))
            )
            proportion_binary_labels = utils.calculate_proportions_for_labels(y_train)
            LOGGER.debug(f"Train data proportion: {proportion_binary_labels:.2f}")
            positives_train = sum(1 for label in y_train if label == 1)
            negatives_train = sum(1 for label in y_train if label == 0)
            if MIN_POSITIVE_CASES_FOR_SMOTE > positives_train > 1 and negatives_train > 1:
                LOGGER.debug(
                    "Applying SMOTE due to low positive count: %d (negatives=%d)",
                    positives_train,
                    negatives_train,
                )
                oversample = BorderlineSMOTE(sampling_strategy=SMOTE_PROPORTION, random_state=random_state)
                x_train, y_train = oversample.fit_resample(x_train, y_train)
            new_model.train_model(x_train, y_train)
            LOGGER.debug("New model results")
            new_model_results[METRIC].append(new_model.validate_model(x_test, y_test))
            LOGGER.debug("Baseline results")
            if baseline_model:
                # The same labels and random state give the same split
                _, x_test_for_baseline, _, _ = split_data(baseline_data, labels, random_state)
                baseline_model_results[METRIC].append(baseline_model.validate_model(x_test_for_baseline, y_test))
    return baseline_model_results, new_model_results, bad_data, data_proportion


def get_info_template(
    project_info: TrainInfo, baseline_model: str, model_name: str, metric_name: str
) -> dict[str, Any]:
    return {
        "method": "training",
        "sub_model_type": "all",
        "model_type": project_info.model_type.name,
        "baseline_model": [baseline_model],
        "new_model": [model_name],
        "project_id": str(project_info.project),
        "model_saved": 0,
        "p_value": 1.0,
        "data_size": 0,
        "data_proportion": 0.0,
        "baseline_mean_metric": 0.0,
        "new_model_mean_metric": 0.0,
        "bad_data_proportion": 0,
        "metric_name": metric_name,
        "errors": [],
        "errors_count": 0,
    }


def get_candidates_by_type(candidate_issue_types: list[str]) -> dict[str, list[int]]:
    candidates_by_type: dict[str, list[int]] = defaultdict(list)
    for idx, issue_type in enumerate(candidate_issue_types):
        candidates_by_type[issue_type].append(idx)
    return candidates_by_type


def select_candidate_entries(
    candidate_issue_types: list[str],
    positive_issue_type: str,
    history_negative_types: list[str],
) -> list[tuple[int, int]]:
    """
    Select candidate entries and assign labels based on issue history.

    :param candidate_issue_types: Issue types aligned with feature rows
    :param positive_issue_type: Issue type treated as positive
    :param history_negative_types: Negative issue types from history (max 2)
    :return: List of (index, label) tuples
    """
    candidates_by_type = get_candidates_by_type(candidate_issue_types)

    positive_indices = candidates_by_type.get(positive_issue_type, [])
    if not positive_indices:
        return []

    history_indices: list[int] = []
    for issue_type in history_negative_types:
        indices = candidates_by_type.get(issue_type, [])
        if indices:
            history_indices.append(indices[0])

    other_negatives: list[int] = []
    for issue_type, indices in candidates_by_type.items():
        if issue_type == positive_issue_type or issue_type in history_negative_types:
            continue
        other_negatives.extend(indices)

    rng = random.Random(DEFAULT_RANDOM_SEED)
    rng.shuffle(other_negatives)
    selected_negatives: list[int] = []
    if other_negatives:
        selected_negatives.append(other_negatives.pop(0))

    selected_negatives.extend(history_indices)

    remaining_negatives = [idx for idx in other_negatives if idx not in selected_negatives]
    max_negatives = len(positive_indices) * NEGATIVE_RATIO_MAX
    rng.shuffle(remaining_negatives)
    for idx in remaining_negatives:
        if len(selected_negatives) >= max_negatives:
            break
        selected_negatives.append(idx)

    selected_positive_indices = list(positive_indices)
    min_negatives = len(positive_indices) * NEGATIVE_RATIO_MIN
    if len(selected_negatives) < min_negatives:
        max_positives = max(1, len(selected_negatives) // NEGATIVE_RATIO_MIN)
        if max_positives < len(selected_positive_indices):
            rng.shuffle(selected_positive_indices)
            selected_positive_indices = selected_positive_indices[:max_positives]

    selected_entries: list[tuple[int, int]] = []
    selected_entries.extend((idx, 1) for idx in selected_positive_indices)
    selected_entries.extend((idx, 0) for idx in selected_negatives)
    return selected_entries


def _make_synthetic_test_item_id(base_id: int, index: int) -> int:
    """
    Build a deterministic synthetic test item ID.

    :param base_id: Base test item identifier
    :param index: Index of the synthetic entry
    :return: Synthetic test item ID
    """
    base = abs(base_id)
    if base == 0:
        base = 1000000
    return base * 10 + index + 1


def build_history_negative_hits(
    request_item: TestItemIndexData,
    history_negative_types: list[str],
) -> list[Hit[TestItemIndexData]]:
    """
    Create synthetic hits for history-negative issue types using the request Test Item.

    Every synthetic hit is a copy of the request Test Item, which logs are matched to themselves.

    :param request_item: Request Test Item
    :param history_negative_types: Issue types from history to label as negatives
    :return: Synthetic Test Item hits labeled with history issue types
    """
    base_id = safe_int(request_item.test_item_id)
    inner_hits = {
        get_log_inner_hits_name(log_index): {"hits": {"hits": [{"_id": log.log_id, "_source": log.model_dump()}]}}
        for log_index, log in enumerate(request_item.logs or [])
    }
    synthetic_hits: list[Hit[TestItemIndexData]] = []
    for idx, issue_type in enumerate(history_negative_types):
        synthetic_test_item_id = str(_make_synthetic_test_item_id(base_id, idx))
        synthetic_item = request_item.model_copy(
            update={
                "test_item_id": synthetic_test_item_id,
                "issue_type": issue_type,
                "issue_history": [],
            },
            deep=True,
        )
        synthetic_hits.append(
            Hit[TestItemIndexData].from_dict(
                {
                    "_id": synthetic_test_item_id,
                    "_source": synthetic_item,
                    "inner_hits": inner_hits,
                }
            )
        )
    return synthetic_hits


def to_hit_source(test_item: TestItemIndexData) -> TestItemIndexData:
    """Leave only the fields a search returns for a found Test Item, so features see no difference with found ones.

    :param test_item: Test Item with all its fields
    :return: Test Item copy with the fields of a found Test Item
    """
    source = test_item.model_dump(include=HIT_ITEM_FIELDS)
    source["logs"] = [log.model_dump(include=HIT_LOG_FIELDS) for log in test_item.logs or []]
    return TestItemIndexData.model_validate(source)


def select_negative_items(
    entries: list[TrainingEntry[TestItemIndexData]], filter_no_defect: bool
) -> dict[str, list[TestItemIndexData]]:
    """Balance train data: choose Test Items of other issue types of the same project as negatives for every entry.

    Every entry gets one random Test Item of every issue type of its project except its positive one, in random order.
    How many of them are needed is known only after the search, see `build_negative_hits`.

    :param entries: Train data, one entry per Test Item
    :param filter_no_defect: Whether "No Defect" Test Items are excluded, as they are from search results
    :return: Test Item ID mapped to its negative candidates with the fields of found Test Items
    """
    items_by_type: dict[Optional[int], dict[str, list[TestItemIndexData]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        issue_type = normalize_issue_type(entry.data.issue_type)
        if not issue_type or (filter_no_defect and issue_type.startswith("nd")):
            continue
        items_by_type[entry.project_id][issue_type].append(to_hit_source(entry.data))

    rng = random.Random(DEFAULT_RANDOM_SEED)
    negative_items: dict[str, list[TestItemIndexData]] = {}
    for entry in entries:
        test_item_id = str(entry.data.test_item_id)
        positive_issue_type = get_positive_issue_type(entry.data)
        project_items = items_by_type[entry.project_id]
        issue_types = sorted(issue_type for issue_type in project_items if issue_type != positive_issue_type)
        rng.shuffle(issue_types)
        candidates = [rng.choice(project_items[issue_type]) for issue_type in issue_types]
        negative_items[test_item_id] = [item for item in candidates if str(item.test_item_id) != test_item_id]
    return negative_items


def build_negative_hits(
    found_issue_types: set[str], positive_issue_type: str, negative_items: list[TestItemIndexData]
) -> list[Hit[TestItemIndexData]]:
    """Create hits of negative candidates, which issue types were not found, as many as found ones lack to reach
    `NEGATIVE_RATIO_MIN`.

    Every hit is a Test Item of its own issue type: the Auto-analysis featurizer gives one row per issue type.

    :param found_issue_types: Issue types of found Test Items
    :param positive_issue_type: Issue type of the request Test Item
    :param negative_items: Negative candidates of the request Test Item, see `select_negative_items`
    :return: Hits to add after the found ones
    """
    if positive_issue_type not in found_issue_types:
        return []
    negatives_number = NEGATIVE_RATIO_MIN - (len(found_issue_types) - 1)
    if negatives_number <= 0:
        return []
    items = [item for item in negative_items if normalize_issue_type(item.issue_type) not in found_issue_types]
    return [
        Hit[TestItemIndexData].from_dict({"_id": item.test_item_id, "_source": item})
        for item in items[:negatives_number]
    ]


def build_entry_from_item(project_id: int, test_item: TestItemIndexData) -> Optional[TrainingEntry[TestItemIndexData]]:
    """
    Build a training entry for a Test Item with a supported current issue type.

    One entry per Test Item is enough: all its rows, including history negatives, come from one search by the Test
    Item during featurization.

    :param project_id: Project of the Test Item
    :param test_item: Test Item with issue history and logs
    :return: Training entry, or None if the Test Item is not suitable for training
    """
    issue_history = test_item.issue_history or []
    if not issue_history:
        return None
    positive_issue_type = normalize_issue_type(issue_history[-1].issue_type)
    if not positive_issue_type or not is_supported_issue_type(positive_issue_type):
        return None
    if not test_item.logs:
        return None
    return TrainingEntry[TestItemIndexData](
        data=test_item,
        project_id=project_id,
        issue_type=normalize_base_issue_type(positive_issue_type),
        is_positive=True,
    )


def get_positive_issue_type(test_item: TestItemIndexData) -> str:
    """Get the issue type a Test Item is a positive case for: the last one in its issue history.

    :param test_item: Test Item with issue history
    :return: Normalized issue type, or an empty string if there is no issue history
    """
    issue_history = test_item.issue_history or []
    if not issue_history:
        return ""
    return normalize_issue_type(issue_history[-1].issue_type or test_item.issue_type)


def get_conflict_key(test_item: TestItemIndexData) -> tuple[Any, ...]:
    """Get the key of Test Items which are identical inputs for the model: the same test with the same logs.

    Numbers are kept in the compared log fields: e.g. "expected HTTP code 400, but was 503" and "expected HTTP code
    401, but was 503" are different failures.

    :param test_item: Test Item
    :return: Test identity and compared fields of every log, in the order of logs
    """
    logs = tuple(
        tuple((getattr(log, field, None) or "").strip() for field in CONFLICT_LOG_FIELDS)
        for log in test_item.get_sorted_logs()
    )
    return test_item.test_case_hash or test_item.test_item_name, logs


def remove_conflicting_entries(
    data: list[TrainingEntry[TestItemIndexData]],
) -> tuple[list[TrainingEntry[TestItemIndexData]], dict[Optional[int], set[str]]]:
    """Remove entries of Test Items which are identical inputs for the model within a project, but positive for
    different issue types.

    A history negative of a Test Item is a positive for another one, so such pairs are removed as well.

    :param data: Train data, one entry per Test Item
    :return: Train data without contradictory entries, in the original order, and IDs of the removed Test Items by
             project, to exclude them from search results too
    """
    positive_types: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    entry_keys: list[tuple[Any, ...]] = []
    for entry in data:
        key = (entry.project_id, get_conflict_key(entry.data))
        entry_keys.append(key)
        positive_issue_type = get_positive_issue_type(entry.data)
        if positive_issue_type:
            positive_types[key].add(positive_issue_type)

    conflicting_keys = {key for key, issue_types in positive_types.items() if len(issue_types) > 1}
    removed_items: dict[Optional[int], set[str]] = defaultdict(set)
    if not conflicting_keys:
        return data, removed_items

    result: list[TrainingEntry[TestItemIndexData]] = []
    removed_by_type: Counter[str] = Counter()
    for entry, key in zip(data, entry_keys):
        if key in conflicting_keys:
            removed_items[entry.project_id].add(str(entry.data.test_item_id))
            removed_by_type[get_positive_issue_type(entry.data)] += 1
        else:
            result.append(entry)
    LOGGER.info(
        f"Removed {len(data) - len(result)} entries of {len(conflicting_keys)} Test Item groups with contradictory "
        f"issue types: {dict(removed_by_type)}"
    )
    return result, removed_items


class AnalysisModelTraining:
    app_config: ApplicationConfig
    search_cfg: SearchConfig
    db_access: DbAccess
    model_type: ModelType
    model_class: Type[BoostingDecisionMaker]
    featurizer_class: Type[BoostingFeaturizer]
    filter_no_defect: bool
    model_chooser: ModelChooser
    configured_features: list[int]
    configured_monotonous_features: list[int]
    configured_n_estimators: int
    configured_max_depth: int

    def __init__(
        self,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        model_type: ModelType,
        model_chooser: ModelChooser,
        model_class: Optional[Type[BoostingDecisionMaker]] = None,
        *,
        db_access: Optional[DbAccess] = None,
    ) -> None:
        """Create the training.

        :param app_config: Application configuration
        :param search_cfg: Search configuration
        :param model_type: Type of the trained model, suggestion or auto-analysis
        :param model_chooser: Chooser of the models the features are built with and of the baseline model: the
            custom model of the project, or the global one
        :param model_class: Class of the trained model, `CustomBoostingDecisionMaker` by default
        :param db_access: Optional data access, the configured one is created by default
        """
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.due_proportion = 0.05
        self.due_proportion_to_smote = 0.4
        self.db_access = db_access or create_db_access(app_config, search_cfg)
        self.model_type = model_type
        if model_type is ModelType.suggestion:
            self.configured_features = text_processing.transform_string_feature_range_into_list(
                self.search_cfg.SuggestBoostModelFeatures
            )
            self.configured_monotonous_features = text_processing.transform_string_feature_range_into_list(
                self.search_cfg.SuggestBoostModelMonotonousFeatures
            )
            self.configured_n_estimators = self.search_cfg.SuggestBoostModelNumEstimators
            self.configured_max_depth = self.search_cfg.SuggestBoostModelMaxDepth
            self.featurizer_class = SuggestBoostingFeaturizer
            self.filter_no_defect = False
        elif model_type is ModelType.auto_analysis:
            self.configured_features = text_processing.transform_string_feature_range_into_list(
                self.search_cfg.AutoBoostModelFeatures
            )
            self.configured_monotonous_features = text_processing.transform_string_feature_range_into_list(
                self.search_cfg.AutoBoostModelMonotonousFeatures
            )
            self.configured_n_estimators = self.search_cfg.AutoBoostModelNumEstimators
            self.configured_max_depth = self.search_cfg.AutoBoostModelMaxDepth
            self.featurizer_class = BoostingFeaturizer
            self.filter_no_defect = True
        else:
            raise ValueError(f"Incorrect model type {model_type}")

        self.model_class = model_class if model_class else CustomBoostingDecisionMaker
        self.namespace_finder = namespace_finder.NamespaceFinder(app_config)
        self.model_chooser = model_chooser

    def _get_config_for_boosting(self, number_of_log_lines: int, namespaces) -> dict[str, Any]:
        return {
            "max_query_terms": self.search_cfg.MaxQueryTerms,
            "min_should_match": 0.4,
            "min_word_length": self.search_cfg.MinWordLength,
            "number_of_log_lines": number_of_log_lines,
            "chosen_namespaces": namespaces,
            "time_weight_decay": self.search_cfg.TimeWeightDecay,
        }

    async def _collect_similar_hits(
        self,
        project_id: int,
        requests: list[tuple[TestItemIndexData, str]],
    ) -> list[list[Hit[TestItemIndexData]]]:
        """Find similar Test Items for several request Test Items.

        If a request Test Item found only Test Items of its positive issue type, or nothing, it is searched once
        more for Test Items of other issue types, to have negative cases. Such searches depend on the results of the
        first ones, so they are sent in the second round.

        :param project_id: The project identifier
        :param requests: Request Test Items with their positive issue types
        :return: Found Test Items, one list per request Test Item, aligned with `requests`
        """
        results = await self.db_access.find_similar_items_for_training(
            project_id, self.model_type, [(request_item, "") for request_item, _ in requests]
        )

        extra_positions: list[int] = []
        extra_requests: list[tuple[TestItemIndexData, str]] = []
        for position, ((request_item, positive_issue_type), hits) in enumerate(zip(requests, results)):
            issue_types = {normalize_issue_type(hit.source.issue_type) for hit in hits if hit.source.issue_type}
            if positive_issue_type and (not issue_types or issue_types == {positive_issue_type}):
                extra_positions.append(position)
                extra_requests.append((request_item, positive_issue_type))

        if extra_requests:
            extra_results = await self.db_access.find_similar_items_for_training(
                project_id, self.model_type, extra_requests
            )
            for position, extra_hits in zip(extra_positions, extra_results):
                hits_by_id: dict[str, Hit[TestItemIndexData]] = {}
                for hit in results[position] + extra_hits:
                    hits_by_id[str(hit.source.test_item_id)] = hit
                results[position] = list(hits_by_id.values())
        return results

    async def _query_data(self, projects: list[int]) -> list[TrainingEntry[TestItemIndexData]]:
        data: list[TrainingEntry[TestItemIndexData]] = []
        for project_id in projects:
            async for test_item in self.db_access.iter_items_with_issue_history(project_id, ITEM_FIELDS_TO_RETRIEVE):
                entry = build_entry_from_item(project_id, test_item)
                if entry:
                    data.append(entry)
        return data

    def _balance_data(self, test_items: list[TrainingEntry[TestItemIndexData]]) -> dict[str, list[TestItemIndexData]]:
        """Choose negative candidates for every entry, see `select_negative_items`.

        Only the Auto-analysis model needs them: its featurizer gives one row per found issue type, so a search
        seldom finds enough negatives. The Suggestion model gives one row per found Test Item.

        :param test_items: Train data, one entry per Test Item
        :return: Test Item ID mapped to its negative candidates
        """
        if self.model_type is not ModelType.auto_analysis:
            return {}
        return select_negative_items(test_items, self.filter_no_defect)

    async def _featurize_data(
        self,
        test_items: list[TrainingEntry[TestItemIndexData]],
        features: list[int],
        excluded_items: Optional[dict[Optional[int], set[str]]] = None,
        negative_items: Optional[dict[str, list[TestItemIndexData]]] = None,
    ) -> tuple[list[list[float]], list[int]]:
        full_data_features: list[list[float]] = []
        labels: list[int] = []
        excluded_items = excluded_items or {}
        negative_items = negative_items or {}
        project_to_entries: dict[int, list[TrainingEntry[TestItemIndexData]]] = defaultdict(list)
        for item in test_items:
            if item.project_id:
                project_to_entries[item.project_id].append(item)

        for project_id, entries in project_to_entries.items():
            project_features, project_labels = await self._featurize_project(
                project_id, entries, features, excluded_items.get(project_id, set()), negative_items
            )
            full_data_features.extend(project_features)
            labels.extend(project_labels)
        return full_data_features, labels

    async def _featurize_project(
        self,
        project_id: int,
        entries: list[TrainingEntry[TestItemIndexData]],
        features: list[int],
        excluded_items: set[str],
        negative_items: dict[str, list[TestItemIndexData]],
    ) -> tuple[list[list[float]], list[int]]:
        """Convert train entries of one project into train rows.

        :param project_id: The project ID
        :param entries: Train data of the project, one entry per Test Item
        :param features: Feature IDs to gather
        :param excluded_items: IDs of the project's Test Items which must not be used as found ones
        :param negative_items: Test Item ID mapped to its negative candidates
        :return: Train rows and their labels
        """
        namespaces = await self.namespace_finder.get_chosen_namespaces(project_id)
        raw_defect_type_model = await self.model_chooser.choose_model(project_id, ModelType.defect_type)
        defect_type_model = cast(DefectTypeModel, raw_defect_type_model) if raw_defect_type_model else None
        requests: list[tuple[TestItemIndexData, str]] = []
        for entry in entries:
            test_item: TestItemIndexData = entry.data
            positive_issue_type = get_positive_issue_type(test_item)
            if positive_issue_type and test_item.logs:
                requests.append((test_item, positive_issue_type))

        project_features: list[list[float]] = []
        project_labels: list[int] = []
        # Similar Test Items are searched for a batch of request Test Items at once, and only one batch of found
        # Test Items is held at a time
        batch_size = max(self.search_cfg.AnalysisQueryBatchSize, 1)
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset : offset + batch_size]
            for (test_item, positive_issue_type), batch_hits in zip(
                batch, await self._collect_similar_hits(project_id, batch)
            ):
                entry_features, entry_labels = self._featurize_entry(
                    test_item,
                    positive_issue_type,
                    [hit for hit in batch_hits if str(hit.source.test_item_id) not in excluded_items],
                    features,
                    namespaces,
                    defect_type_model,
                    negative_items.get(str(test_item.test_item_id), []),
                )
                project_features.extend(entry_features)
                project_labels.extend(entry_labels)
        return project_features, project_labels

    def _featurize_entry(
        self,
        test_item: TestItemIndexData,
        positive_issue_type: str,
        similar_hits: list[Hit[TestItemIndexData]],
        features: list[int],
        namespaces: dict[str, int],
        defect_type_model: Optional[DefectTypeModel],
        item_negative_items: list[TestItemIndexData],
    ) -> tuple[list[list[float]], list[int]]:
        """Convert a request Test Item and Test Items found for it into train rows.

        :param test_item: Request Test Item
        :param positive_issue_type: Issue type of the request Test Item, which is the positive label
        :param similar_hits: Test Items found for the request Test Item, without excluded ones
        :param features: Feature IDs to gather
        :param namespaces: Chosen namespaces of the project
        :param defect_type_model: Defect type model of the project
        :param item_negative_items: Negative candidates chosen for the request Test Item
        :return: Train rows and their labels, empty if the request Test Item gives no rows
        """
        if not similar_hits:
            return [], []
        history_negative_types = select_history_negative_types(
            list(test_item.issue_history or []), positive_issue_type
        )
        found_hits = similar_hits
        if history_negative_types:
            found_hits = [
                hit for hit in found_hits if normalize_issue_type(hit.source.issue_type) not in history_negative_types
            ]
            found_hits.extend(build_history_negative_hits(test_item, history_negative_types))
        found_hits.extend(
            build_negative_hits(
                {normalize_issue_type(hit.source.issue_type) for hit in found_hits},
                positive_issue_type,
                item_negative_items,
            )
        )
        if not found_hits:
            return [], []

        _boosting_data_gatherer: BoostingFeaturizer = self.featurizer_class(
            (test_item, found_hits),
            self._get_config_for_boosting(-1, namespaces),
            feature_ids=features,
            defect_type_model=defect_type_model,
        )
        feature_data, candidate_names = _boosting_data_gatherer.gather_features_info()
        if not feature_data or not candidate_names:
            return [], []

        relevant_items = _boosting_data_gatherer.get_relevant_items()
        candidate_issue_types: list[str] = []
        for candidate_name in candidate_names:
            relevant_item = relevant_items.get(candidate_name)
            if not relevant_item:
                candidate_issue_types.append("")
                continue
            candidate_issue_types.append(normalize_issue_type(relevant_item.mrHit.source.issue_type))

        filtered_features: list[list[float]] = []
        filtered_issue_types: list[str] = []
        for idx, issue_type in enumerate(candidate_issue_types):
            if not issue_type:
                continue
            filtered_features.append(feature_data[idx])
            filtered_issue_types.append(issue_type)

        selected_entries = select_candidate_entries(filtered_issue_types, positive_issue_type, history_negative_types)
        if not selected_entries:
            return [], []
        return [filtered_features[idx] for idx, _ in selected_entries], [label for _, label in selected_entries]

    def _train_several_times(
        self,
        new_model: BoostingDecisionMaker,
        data: list[list[float]],
        labels: list[int],
        random_states: Optional[list[int]] = None,
        baseline_model: Optional[BoostingDecisionMaker] = None,
        data_feature_ids: Optional[list[int]] = None,
    ) -> tuple[dict[str, list[float]], dict[str, list[float]], bool, float]:
        return train_several_times(new_model, data, labels, random_states, baseline_model, data_feature_ids)

    async def _get_model(self, project_id: int, global_model: bool = False) -> Optional[BoostingDecisionMaker]:
        """Get a model of the trained type: the custom model of the project if it has one, or the global one.

        :param project_id: The project ID
        :param global_model: Whether to get the global model even if the project has a custom one
        :return: The model, or None if there is no custom model to use and the global model folder is not configured
        """
        model = await self.model_chooser.choose_model(
            project_id, self.model_type, custom_model_prob=0.0 if global_model else 1.0
        )
        if isinstance(model, BoostingDecisionMaker):
            return model
        return None

    def _choose_features(self, global_model: Optional[BoostingDecisionMaker]) -> tuple[list[int], Optional[list[int]]]:
        """Choose features of the new model: the configured ones, or the ones of the global model.

        :param global_model: The global model of the trained type
        :return: Feature IDs and monotonous feature IDs
        :raises ValueError: If no features are configured and the global model has none
        """
        features: Optional[list[int]] = None
        if self.configured_features:
            features = self.configured_features
        elif global_model:
            features = global_model.feature_ids
        if not features:
            raise ValueError("No feature config found, please correct values in configuration parameter")

        monotonous_features: Optional[list[int]] = None
        if self.configured_monotonous_features:
            monotonous_features = self.configured_monotonous_features
        elif global_model and not self.configured_features:
            monotonous_features = list(global_model.monotonous_features)
        return features, monotonous_features

    @staticmethod
    def _is_new_model_better(
        baseline_model_results: dict[str, list[float]],
        new_model_results: dict[str, list[float]],
        train_log_info: DefaultDict[str, dict[str, Any]],
    ) -> bool:
        """Compare results of the new model with the baseline ones, and put the statistics into the train log.

        :param baseline_model_results: Metric name mapped to its result of the baseline model in each train run
        :param new_model_results: Metric name mapped to its result of the new model in each train run
        :param train_log_info: Train log, metric name mapped to its statistics
        :return: Whether the new model is significantly better than the baseline one by every metric
        """
        LOGGER.debug(f"Baseline test results {baseline_model_results}")
        LOGGER.debug(f"New model test results {new_model_results}")
        p_values: list[float] = []
        new_metrics_better = True
        for metric, metric_results in new_model_results.items():
            info_dict = train_log_info[metric]
            fill_metric_stats(baseline_model_results[metric], metric_results, info_dict)
            p_value = info_dict["p_value"]
            p_values.append(float(p_value))
            mean_metric = info_dict["new_model_mean_metric"]
            baseline_mean_metric = info_dict["baseline_mean_metric"]
            new_metrics_better = new_metrics_better and mean_metric > baseline_mean_metric and mean_metric >= 0.4
            LOGGER.info(
                f"Model training validation results: p-value={p_value:.3f}; mean {metric} metric "
                f"baseline={baseline_mean_metric:.3f}; mean new model={mean_metric:.3f}."
            )
        return max(p_values) < MIN_P_VALUE and new_metrics_better

    async def train(self, project_info: TrainInfo) -> tuple[int, dict[str, Any]]:
        time_training = monotonic()
        model_name = f'{project_info.model_type.name}_model_{datetime.now().strftime("%Y-%m-%d")}'
        baseline_model = await self._get_model(project_info.project)
        baseline_model_folder = get_model_folder_name(baseline_model)
        new_model_folder = f"{project_info.model_type.name}_model/{model_name}/"

        features, monotonous_features = self._choose_features(await self._get_model(project_info.project, True))

        LOGGER.info(f'Train "{self.model_type.name}" model using class: {self.model_class.__name__}')
        new_model = self.model_class(
            storage.create(self.app_config, project_id=project_info.project, path=new_model_folder),
            features=features,
            monotonous_features=monotonous_features,
            n_estimators=self.configured_n_estimators,
            max_depth=self.configured_max_depth,
        )

        train_log_info: DefaultDict[str, dict[str, Any]] = DefaultDict(
            lambda _, k: get_info_template(project_info, baseline_model_folder, model_name, k)
        )

        LOGGER.debug(f"Initialized model training {project_info.model_type.name}")
        projects = [project_info.project]
        if project_info.additional_projects:
            projects.extend(project_info.additional_projects)
        raw_train_data = await self._query_data(projects)
        train_entries, excluded_items = remove_conflicting_entries(raw_train_data)
        negative_items = self._balance_data(train_entries)
        # The baseline model is evaluated with its own features, which the new model may not have
        data_feature_ids = get_data_feature_ids(new_model, baseline_model)
        LOGGER.debug(f"Features of the new model: {new_model.feature_ids}")
        if len(data_feature_ids) > len(new_model.feature_ids):
            LOGGER.debug(f"Features of the baseline model only: {data_feature_ids[len(new_model.feature_ids):]}")
        train_data, labels = await self._featurize_data(
            train_entries, data_feature_ids, excluded_items, negative_items
        )
        LOGGER.debug(f"Loaded data for model training {self.model_type.name}")

        baseline_model_results, new_model_results, bad_data, data_proportion = self._train_several_times(
            new_model, train_data, labels, baseline_model=baseline_model, data_feature_ids=data_feature_ids
        )
        for metric in new_model_results:
            train_log_info[metric]["data_size"] = len(labels)
            train_log_info[metric]["bad_data_proportion"] = int(bad_data)
            train_log_info[metric]["data_proportion"] = data_proportion

        use_custom_model = not bad_data and self._is_new_model_better(
            baseline_model_results, new_model_results, train_log_info
        )
        if use_custom_model:
            LOGGER.debug("Custom model should be saved")
            mean_metric_results = average_metric_results(new_model_results)
            max_train_result_idx = int(np.argmax(mean_metric_results)) if mean_metric_results else 0
            best_random_state = TRAIN_DATA_RANDOM_STATES[max_train_result_idx]

            LOGGER.info(f"Perform final training with random state: {best_random_state}")
            self._train_several_times(
                new_model, train_data, labels, [best_random_state], baseline_model, data_feature_ids
            )
            await self.model_chooser.delete_old_model(project_info.model_type, project_info.project)
            await new_model.save_model()
            train_log_info[METRIC]["model_saved"] = 1
        else:
            train_log_info[METRIC]["model_saved"] = 0

        time_spent = monotonic() - time_training
        train_log_info[METRIC]["time_spent"] = time_spent
        train_log_info[METRIC]["module_version"] = [self.app_config.appVersion]

        LOGGER.info(f"Finished for {time_spent} s")
        return len(train_data), train_log_info
