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
from typing import Any, Optional, Type, TypeVar

import numpy as np
import scipy.stats as stats
from sklearn.model_selection import train_test_split

from app import storage
from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.ml import ModelType, TrainInfo
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.commons.model_chooser import ModelChooser
from app.db.db_access import DbAccess
from app.db.db_access_factory import create_db_access
from app.ml.models import CustomDefectTypeModel, DefectTypeModel
from app.ml.models.defect_type_model import DATA_FIELD
from app.ml.training import (
    DEFAULT_RANDOM_SEED,
    NEGATIVE_RATIO_MIN,
    TRAIN_DATA_RANDOM_STATES,
    TrainingEntry,
    balance_data,
    get_model_folder_name,
    select_history_negative_types,
    validate_proportions,
)
from app.utils.defaultdict import DefaultDict
from app.utils.utils import is_supported_issue_type, normalize_base_issue_type, normalize_issue_type

LOGGER = logging.getLogger("analyzerApp.trainingDefectTypeModel")
MINIMAL_LABEL_PROPORTION = 0.25
TEST_DATA_PROPORTION = 0.1
MINIMAL_DATA_LENGTH_FOR_TRAIN = 50
MIN_LABEL_POSITIVES = 20
"""Labels with fewer positive entries are not trained, their model parts are copied from the baseline model: an
evaluation on project data showed that a label's own model is worse than the global one on average below it."""
MIN_P_VALUE = 0.05

ITEM_FIELDS_TO_RETRIEVE = ["test_item_id", "launch_id", "issue_history", "logs"]

T = TypeVar("T")


def split_train_test(
    train_data: list[str],
    labels_filtered: list[int],
    random_state: int = 1257,
) -> tuple[list[str], list[str], list[int], list[int]]:
    x_train, x_test, y_train, y_test = train_test_split(
        train_data,
        labels_filtered,
        test_size=TEST_DATA_PROPORTION,
        random_state=random_state,
        stratify=labels_filtered,
    )
    return x_train, x_test, y_train, y_test


def build_one_vs_rest_data(label: str, data: list[TrainingEntry[str]]) -> tuple[list[str], list[int]]:
    """Build a one-vs-rest dataset for the label out of its entries (see ``balance_data``).

    If there are fewer than ``NEGATIVE_RATIO_MIN`` negatives per positive, positives of other labels are added as
    negatives up to that ratio, skipping messages already in the dataset.

    :param label: The label to build the dataset for
    :param data: Train data in the format of ``balance_data`` output
    :return: Messages and their binary labels
    """
    messages: list[str] = []
    labels: list[int] = []
    other_label_positives: list[str] = []
    for entry in data:
        if entry.issue_type == label:
            messages.append(entry.data)
            labels.append(1 if entry.is_positive else 0)
        elif entry.is_positive:
            other_label_positives.append(entry.data)

    positives_count = sum(labels)
    missing_negatives = positives_count * NEGATIVE_RATIO_MIN - (len(labels) - positives_count)
    if missing_negatives <= 0:
        return messages, labels

    known_messages = set(messages)
    additional_negatives = list(dict.fromkeys(m for m in other_label_positives if m not in known_messages))
    random.Random(DEFAULT_RANDOM_SEED).shuffle(additional_negatives)
    for message in additional_negatives[:missing_negatives]:
        messages.append(message)
        labels.append(0)
    return messages, labels


def remove_conflicting_entries(data: list[TrainingEntry[str]]) -> list[TrainingEntry[str]]:
    """Remove all entries of messages being positive for several labels, or positive and negative for one label.

    Must be called before ``balance_data``, which makes every message look contradictory.

    :param data: Train data where each entry belongs to the label in its ``issue_type`` field
    :return: Train data without contradictory messages, in the original order
    """
    positive_labels: dict[str, set[str]] = defaultdict(set)
    negative_labels: dict[str, set[str]] = defaultdict(set)
    for entry in data:
        (positive_labels if entry.is_positive else negative_labels)[entry.data].add(entry.issue_type)

    conflicting_messages = {
        message
        for message, labels in positive_labels.items()
        if len(labels) > 1 or labels & negative_labels.get(message, set())
    }
    if not conflicting_messages:
        return data

    result: list[TrainingEntry[str]] = []
    removed_by_label: Counter[str] = Counter()
    for entry in data:
        if entry.data in conflicting_messages:
            removed_by_label[entry.issue_type] += 1
        else:
            result.append(entry)
    LOGGER.info(
        f"Removed {len(data) - len(result)} entries of {len(conflicting_messages)} messages with contradictory "
        f"labels: {dict(removed_by_label)}"
    )
    return result


def _contradicts_manual_labels(
    entry: TrainingEntry[str], manual_positive: dict[str, set[str]], manual_negative: dict[str, set[str]]
) -> bool:
    """Check whether the entry is auto-analyzed and contradicts manual labels of its message.

    :param entry: The entry to check
    :param manual_positive: Labels each message is manually positive for
    :param manual_negative: Labels each message is manually negative for
    :return: True if the entry should be removed
    """
    if not entry.is_auto_analyzed:
        return False
    positive_labels = manual_positive.get(entry.data, set())
    if not entry.is_positive:
        return entry.issue_type in positive_labels
    if positive_labels and entry.issue_type not in positive_labels:
        return True
    return entry.issue_type in manual_negative.get(entry.data, set())


def prefer_manual_labels(data: list[TrainingEntry[str]]) -> list[TrainingEntry[str]]:
    """Remove auto-analyzed entries contradicting manual labels of the same message.

    An auto-analyzed entry is removed if it is positive for a label, while the message is manually positive only for
    other labels or manually negative for this one; or if it is negative for a label the message is manually positive
    for. Must be called before ``remove_conflicting_entries``, which otherwise removes the manually analyzed entries of
    such messages too. An evaluation of the global model showed that this improves the model, see the
    ``docs/defect-type-model-training-data.md`` document of the training data project.

    :param data: Train data where each entry belongs to the label in its ``issue_type`` field
    :return: Train data without auto-analyzed entries contradicting manual labels, in the original order
    """
    manual_positive: dict[str, set[str]] = defaultdict(set)
    manual_negative: dict[str, set[str]] = defaultdict(set)
    for entry in data:
        if not entry.is_auto_analyzed:
            (manual_positive if entry.is_positive else manual_negative)[entry.data].add(entry.issue_type)
    if not manual_positive and not manual_negative:
        return data

    result: list[TrainingEntry[str]] = []
    removed_by_label: Counter[str] = Counter()
    for entry in data:
        if _contradicts_manual_labels(entry, manual_positive, manual_negative):
            removed_by_label[entry.issue_type] += 1
        else:
            result.append(entry)
    if removed_by_label:
        LOGGER.info(
            f"Removed {len(data) - len(result)} auto-analyzed entries contradicting manual labels: "
            f"{dict(removed_by_label)}"
        )
    return result


def _get_log_message(log_data: LogData) -> Optional[str]:
    message = getattr(log_data, DATA_FIELD, None)
    if message is None:
        return None
    if not str(message).strip():
        return None
    return str(message)


def train_several_times(
    new_model: DefectTypeModel,
    label: str,
    data: list[TrainingEntry[str]],
    random_states: Optional[list[int]] = None,
    baseline_model: Optional[DefectTypeModel] = None,
) -> tuple[list[float], list[float], bool, float]:
    my_random_states = random_states if random_states else TRAIN_DATA_RANDOM_STATES
    new_model_results = []
    baseline_model_results = []

    train_data, labels_filtered = build_one_vs_rest_data(label, data)
    bad_data_proportion, data_proportion = validate_proportions(labels_filtered)
    if not bad_data_proportion:
        for random_state in my_random_states:
            x_train, x_test, y_train, y_test = split_train_test(train_data, labels_filtered, random_state=random_state)
            new_model.train_model(label, x_train, y_train, random_state)
            LOGGER.debug("New model results")
            new_model_results.append(new_model.validate_model(label, x_test, y_test))
            if baseline_model:
                LOGGER.debug("Baseline model results")
                baseline_model_results.append(baseline_model.validate_model(label, x_test, y_test))
            else:
                baseline_model_results.append(0.0)
    return baseline_model_results, new_model_results, bad_data_proportion, data_proportion


def copy_model_part_from_baseline(label: str, new_model: DefectTypeModel, baseline_model: DefectTypeModel) -> None:
    if label not in baseline_model.models:
        if label in new_model.models:
            del new_model.models[label]
        if label in new_model.count_vectorizer_models:
            del new_model.count_vectorizer_models[label]
    else:
        new_model.models[label] = baseline_model.models[label]
        _count_vectorizer = baseline_model.count_vectorizer_models[label]
        new_model.count_vectorizer_models[label] = _count_vectorizer


def get_model_labels(model: DefectTypeModel) -> set[str]:
    """Get the labels a model has its own parts for.

    :param model: The model
    :return: Base issue types, like "ab", without the issue type keys cached by predictions, like "ab001"
    """
    return {label for label in model.models.keys() if label.isalpha()}


def get_info_template(project_info: TrainInfo, baseline_model: str, model_name: str, label: str) -> dict[str, Any]:
    return {
        "method": "training",
        "sub_model_type": label,
        "model_type": project_info.model_type.name,
        "baseline_model": [baseline_model],
        "new_model": [model_name],
        "project_id": project_info.project,
        "model_saved": 0,
        "p_value": 1.0,
        "data_size": 0,
        "data_proportion": 0.0,
        "baseline_mean_metric": 0.0,
        "new_model_mean_metric": 0.0,
        "bad_data_proportion": 0,
        "metric_name": "F1",
        "errors": [],
        "errors_count": 0,
        "time_spent": 0.0,
    }


def build_entries_from_item(test_item: TestItemIndexData) -> list[TrainingEntry[str]]:
    issue_history = test_item.issue_history or []
    if not issue_history:
        return []
    positive_issue_type = normalize_issue_type(issue_history[-1].issue_type)
    is_auto_analyzed = issue_history[-1].is_auto_analyzed
    if not positive_issue_type or not is_supported_issue_type(positive_issue_type):
        return []

    negative_issue_types = select_history_negative_types(issue_history, positive_issue_type)
    negative_issue_types = [issue_type for issue_type in negative_issue_types if is_supported_issue_type(issue_type)]

    logs = list(test_item.logs or [])
    if not logs:
        return []

    entries: list[TrainingEntry[str]] = []
    for log_data in logs:
        log_message = _get_log_message(log_data)
        if not log_message:
            continue
        entries.append(
            TrainingEntry[str](
                data=log_message,
                project_id=None,
                issue_type=normalize_base_issue_type(positive_issue_type),
                is_positive=True,
                is_auto_analyzed=is_auto_analyzed,
            )
        )
        for negative_issue_type in negative_issue_types:
            entries.append(
                TrainingEntry[str](
                    data=log_message,
                    project_id=None,
                    issue_type=normalize_base_issue_type(negative_issue_type),
                    is_positive=False,
                    is_auto_analyzed=is_auto_analyzed,
                )
            )
    return entries


class DefectTypeModelTraining:
    app_config: ApplicationConfig
    search_cfg: SearchConfig
    db_access: DbAccess
    model_chooser: ModelChooser
    model_class: Type[DefectTypeModel]

    def __init__(
        self,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        model_chooser: ModelChooser,
        model_class: Optional[Type[DefectTypeModel]] = None,
        *,
        db_access: Optional[DbAccess] = None,
    ) -> None:
        """Create the training.

        :param app_config: Application configuration
        :param search_cfg: Search configuration
        :param model_chooser: Chooser of the baseline model: the custom model of the project, or the global one
        :param model_class: Class of the trained model, `CustomDefectTypeModel` by default
        :param db_access: Optional data access, the configured one is created by default
        """
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.db_access = db_access or create_db_access(app_config, search_cfg)
        self.model_chooser = model_chooser
        self.model_class = model_class if model_class else CustomDefectTypeModel

    async def _choose_baseline_model(self, project_id: int) -> Optional[DefectTypeModel]:
        """Choose the model the new one is compared with: the custom model of the project, or the global one.

        :param project_id: The project ID
        :return: The model, or None if the project has no custom model and the global model folder is not configured
        """
        model = await self.model_chooser.choose_model(project_id, ModelType.defect_type)
        if isinstance(model, DefectTypeModel):
            return model
        return None

    async def _query_data(self, projects: list[int]) -> list[TrainingEntry[str]]:
        data: list[TrainingEntry[str]] = []
        for project in projects:
            async for test_item in self.db_access.iter_items_with_issue_history(project, ITEM_FIELDS_TO_RETRIEVE):
                data.extend(build_entries_from_item(test_item))

        LOGGER.debug(f"Data gathered: {len(data)}")
        return data

    def _train_several_times(
        self,
        new_model: DefectTypeModel,
        label: str,
        data: list[TrainingEntry[str]],
        random_states: Optional[list[int]] = None,
        baseline_model: Optional[DefectTypeModel] = None,
    ) -> tuple[list[float], list[float], bool, float]:
        return train_several_times(new_model, label, data, random_states, baseline_model)

    @staticmethod
    def _is_new_model_better(
        baseline_model_results: list[float], new_model_results: list[float], label_info: dict[str, Any]
    ) -> bool:
        """Compare results of the new model part of a label with the baseline ones, and put the statistics into the
        train log of the label.

        :param baseline_model_results: F1 metric of the baseline model in each train run
        :param new_model_results: F1 metric of the new model in each train run
        :param label_info: Train log of the label
        :return: Whether the new model part is significantly better than the baseline one
        """
        LOGGER.debug(f"Baseline test results {baseline_model_results}")
        LOGGER.debug(f"New model test results {new_model_results}")
        _, p_value = stats.f_oneway(baseline_model_results, new_model_results)
        if p_value is None or math.isnan(p_value):
            p_value = np.float64(1.0)
        label_info["p_value"] = p_value
        baseline_mean_f1 = np.mean(baseline_model_results)
        mean_f1 = np.mean(new_model_results)
        label_info["baseline_mean_metric"] = baseline_mean_f1
        label_info["new_model_mean_metric"] = mean_f1
        LOGGER.info(
            f"Model training validation results: p-value={p_value:.3f}; mean F1 metric "
            f"baseline={baseline_mean_f1:.3f}; mean new model={mean_f1:.3f}."
        )
        return bool(p_value < MIN_P_VALUE and mean_f1 > baseline_mean_f1 and mean_f1 >= 0.4)

    def _train_label(
        self,
        new_model: DefectTypeModel,
        label: str,
        train_data: list[TrainingEntry[str]],
        baseline_model: Optional[DefectTypeModel],
        label_info: dict[str, Any],
    ) -> tuple[bool, float]:
        """Train the new model part of a label, keep it if it is better than the baseline one, or copy the baseline
        one otherwise.

        :param new_model: The new model
        :param label: The label to train
        :param train_data: Balanced train data, see `balance_data`
        :param baseline_model: The model the new one is compared with
        :param label_info: Train log of the label
        :return: Whether the new model part is kept, and the proportion of binary labels in the train data
        """
        time_training = monotonic()
        LOGGER.info(f"Label to train the model {label}")

        baseline_model_results, new_model_results, bad_data_proportion, proportion_binary_labels = (
            self._train_several_times(new_model, label, train_data, TRAIN_DATA_RANDOM_STATES, baseline_model)
        )
        use_custom_model = not bad_data_proportion and self._is_new_model_better(
            baseline_model_results, new_model_results, label_info
        )
        label_info["bad_data_proportion"] = int(bad_data_proportion)
        label_info["data_proportion"] = proportion_binary_labels

        if use_custom_model:
            LOGGER.debug(f"Custom model {label} should be saved")
            max_train_result_idx = int(np.argmax(new_model_results))
            best_random_state = TRAIN_DATA_RANDOM_STATES[max_train_result_idx]

            LOGGER.info(f"Perform final training with random state: {best_random_state}")
            self._train_several_times(new_model, label, train_data, [best_random_state], baseline_model)
            label_info["model_saved"] = 1
        else:
            label_info["model_saved"] = 0
            if baseline_model:
                copy_model_part_from_baseline(label, new_model, baseline_model)
        label_info["time_spent"] += monotonic() - time_training
        return use_custom_model, proportion_binary_labels

    def _create_model(
        self, project_id: int, model_folder: str, train_data: list[TrainingEntry[str]]
    ) -> DefectTypeModel:
        """Create the model to train.

        :param project_id: The project ID
        :param model_folder: Folder of the new model files
        :param train_data: Balanced train data, see ``balance_data``: subclasses can choose model parameters by it
        :return: The new model, with ``SearchConfig.DefectTypeModelNumEstimators`` trees
        """
        return self.model_class(
            storage.create(self.app_config, project_id, model_folder),
            n_estimators=self.search_cfg.DefectTypeModelNumEstimators,
        )

    async def train(self, project_info: TrainInfo) -> tuple[int, dict[str, dict[str, Any]]]:
        start_time = monotonic()
        model_name = f'{project_info.model_type.name}_model_{datetime.now().strftime("%Y-%m-%d")}'
        baseline_model = await self._choose_baseline_model(project_info.project)
        baseline_model_folder = get_model_folder_name(baseline_model)
        new_model_folder = f"{project_info.model_type.name}_model/{model_name}/"

        LOGGER.info(f'Train "{ModelType.defect_type.name}" model using class: {self.model_class.__name__}')

        train_log_info: DefaultDict[str, dict[str, Any]] = DefaultDict(
            lambda _, k: get_info_template(project_info, baseline_model_folder, model_name, k)
        )
        projects = [project_info.project]
        if project_info.additional_projects:
            projects.extend(project_info.additional_projects)
        data = remove_conflicting_entries(prefer_manual_labels(await self._query_data(projects)))
        label_counts = Counter(entry.issue_type for entry in data if entry.is_positive and entry.issue_type)
        for label, count in label_counts.items():
            train_log_info[label]["data_size"] = count
        train_log_info["all"]["data_size"] = len(data)
        train_data = balance_data(data)
        new_model = self._create_model(project_info.project, new_model_folder, train_data)

        LOGGER.debug(f"Loaded data for model training {project_info.model_type.name}")

        data_proportion_min = 1.0
        p_value_max = 0.0
        all_bad_data = 1
        custom_models = []
        f1_new_models = []
        f1_baseline_models = []

        unique_labels = {entry.issue_type for entry in data if entry.issue_type}
        for label in unique_labels:
            label_info = train_log_info[label]
            if label_counts.get(label, 0) < MIN_LABEL_POSITIVES:
                LOGGER.info(
                    f"Label {label} has {label_counts.get(label, 0)} positive entries, less than "
                    f"{MIN_LABEL_POSITIVES}: it is not trained"
                )
                label_info["bad_data_proportion"] = 1
                if baseline_model:
                    copy_model_part_from_baseline(label, new_model, baseline_model)
                continue
            use_custom_model, proportion_binary_labels = self._train_label(
                new_model, label, train_data, baseline_model, label_info
            )
            data_proportion_min = min(proportion_binary_labels, data_proportion_min)
            if not label_info["bad_data_proportion"]:
                all_bad_data = 0
                f1_baseline_models.append(label_info["baseline_mean_metric"])
                f1_new_models.append(label_info["new_model_mean_metric"])
            if use_custom_model:
                p_value_max = max(p_value_max, label_info["p_value"])
                custom_models.append(label)

        if baseline_model:
            # Without data a label keeps the baseline model part, otherwise the new model predicts nothing for it
            for label in get_model_labels(baseline_model) - unique_labels:
                copy_model_part_from_baseline(label, new_model, baseline_model)

        LOGGER.debug(f"Custom models were for labels: {custom_models}")
        if len(custom_models):
            LOGGER.debug("The custom model should be saved")
            train_log_info["all"]["model_saved"] = 1
            train_log_info["all"]["p_value"] = p_value_max
            await self.model_chooser.delete_old_model(project_info.model_type, project_info.project)
            await new_model.save_model()

        time_spent = monotonic() - start_time
        LOGGER.info("Finished for %d s", time_spent)
        train_log_info["all"]["time_spent"] = time_spent
        train_log_info["all"]["data_proportion"] = data_proportion_min
        train_log_info["all"]["baseline_mean_metric"] = np.mean(f1_baseline_models) if f1_baseline_models else 0.0
        train_log_info["all"]["new_model_mean_metric"] = np.mean(f1_new_models) if f1_new_models else 0.0
        train_log_info["all"]["bad_data_proportion"] = all_bad_data
        for label in train_log_info:
            train_log_info[label]["gather_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            train_log_info[label]["module_version"] = [self.app_config.appVersion]
        return len(data), train_log_info
