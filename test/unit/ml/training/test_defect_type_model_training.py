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

from typing import AsyncIterator, Optional
from unittest import mock

import pytest

from app.commons.model.ml import ModelType, TrainInfo
from app.commons.model.test_item_index import LogData, TestItemHistoryData, TestItemIndexData
from app.commons.model_chooser import ModelChooser
from app.ml.models import CustomDefectTypeModel, DefectTypeModel
from app.ml.models.defect_type_model import DEFAULT_MAX_FEATURES, DEFAULT_MIN_SAMPLES_LEAF
from app.ml.training import TRAIN_DATA_RANDOM_STATES
from app.ml.training.train_defect_type_model import MIN_LABEL_POSITIVES, DefectTypeModelTraining
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG

PROJECT_ID = 123
CUSTOM_MODEL_PATH = "defect_type_model/defect_type_model_2026-12-19/"
GLOBAL_MODEL_PATH = "res/model/defect_type_model_2026-12-18"


def _make_log_data(log_id: str, message: str) -> LogData:
    return LogData(
        log_id=log_id,
        log_order=0,
        log_time="2025-01-01 00:00:00",
        log_level=40000,
        cluster_id="",
        cluster_message="",
        cluster_with_numbers=False,
        original_message=message,
        message=message,
        message_for_clustering=message,
        message_lines=1,
        message_extended=message,
        message_without_params_extended=message,
        message_without_params_and_brackets=message,
        detected_message=message,
        detected_message_with_numbers=message,
        detected_message_extended=message,
        detected_message_without_params_extended=message,
        detected_message_without_params_and_brackets=message,
        stacktrace="",
        stacktrace_extended="",
        only_numbers="",
        potential_status_codes="",
        found_exceptions="",
        found_tests_and_methods="",
        urls="",
        message_params="",
        whole_message=message,
    )


TEST_ITEM = TestItemIndexData(
    test_item_id="1001",
    test_item_name="login test",
    test_case_hash=321,
    launch_id="10",
    launch_name="launch",
    issue_type="pb001",
    is_auto_analyzed=False,
    start_time="2025-01-01 00:00:00",
    logs=[_make_log_data("101", "authentication failed for account")],
    issue_history=[
        TestItemHistoryData(
            test_item_id="1001",
            is_auto_analyzed=True,
            issue_type="ab001",
            timestamp="2025-01-01 00:00:00",
            issue_comment="",
        ),
        TestItemHistoryData(
            test_item_id="1001",
            is_auto_analyzed=False,
            issue_type="pb001",
            timestamp="2025-01-02 00:00:00",
            issue_comment="user update",
        ),
    ],
)


def _make_item(item_id: int, history: list[str]) -> TestItemIndexData:
    """Make a Test Item with a unique log message and the given issue history, the last issue type is current."""
    return TEST_ITEM.model_copy(
        update={
            "test_item_id": str(item_id),
            "issue_type": history[-1],
            "logs": [_make_log_data(str(item_id), f"failure number {item_id} of the login test")],
            "issue_history": [
                TestItemHistoryData(
                    test_item_id=str(item_id),
                    is_auto_analyzed=i < len(history) - 1,
                    issue_type=issue_type,
                    timestamp=f"2025-01-0{i + 1} 00:00:00",
                )
                for i, issue_type in enumerate(history)
            ],
        }
    )


# Enough positive entries of "pb" and "ab" to train both labels, see MIN_LABEL_POSITIVES
PB_ITEMS = [_make_item(2000 + i, ["ab001", "pb001"]) for i in range(MIN_LABEL_POSITIVES + 5)]
AB_ITEMS = [_make_item(3000 + i, ["pb001", "ab001"]) for i in range(MIN_LABEL_POSITIVES + 5)]


async def _iter_items(*_args, **_kwargs) -> AsyncIterator[TestItemIndexData]:
    for item in PB_ITEMS + AB_ITEMS:
        yield item


def _make_baseline_with_label(label: str) -> tuple[DefectTypeModel, object, object]:
    baseline = DefectTypeModel(mock.Mock(path=""), path=GLOBAL_MODEL_PATH)
    classifier, vectorizer = object(), object()
    baseline.models[label] = classifier
    baseline.count_vectorizer_models[label] = vectorizer
    return baseline, classifier, vectorizer


def _make_model(model_class: type[DefectTypeModel], storage_path: str, path: Optional[str] = None) -> DefectTypeModel:
    return model_class(mock.Mock(path=storage_path), path=path)


@pytest.mark.parametrize(
    ("baseline_model", "expected_folder"),
    [
        (_make_model(CustomDefectTypeModel, CUSTOM_MODEL_PATH), "defect_type_model_2026-12-19"),
        # The storage of a global model holds its folder in the configuration, model chooser passes it to the model
        (_make_model(DefectTypeModel, "", GLOBAL_MODEL_PATH), "defect_type_model_2026-12-18"),
        (None, ""),
    ],
    ids=["custom", "global", "none"],
)
async def test_train_compares_with_model_of_model_chooser(
    baseline_model: Optional[DefectTypeModel], expected_folder: str
) -> None:
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = baseline_model
    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = _iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    with mock.patch.object(
        DefectTypeModelTraining, "_train_several_times", return_value=([], [], True, 0.0)
    ) as train_mock:
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    model_chooser.choose_model.assert_awaited_once_with(PROJECT_ID, ModelType.defect_type)
    # One training per label, labels come in the order of a set
    train_mock.assert_has_calls(
        [mock.call(mock.ANY, label, mock.ANY, TRAIN_DATA_RANDOM_STATES, baseline_model) for label in ("ab", "pb")],
        any_order=True,
    )
    assert train_mock.call_count == 2
    assert train_log_info["all"]["baseline_model"] == [expected_folder]


BETTER_RESULTS = ([0.5, 0.52, 0.48, 0.51, 0.49], [0.8, 0.82, 0.78, 0.9, 0.81], False, 0.5)
WORSE_RESULTS = ([0.6, 0.62, 0.58, 0.61, 0.59], [0.3, 0.32, 0.28, 0.31, 0.29], False, 0.4)


async def test_train_saves_model_with_better_labels_and_keeps_others() -> None:
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = None
    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = _iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    def train_several_times(_model, label, _data, _random_states, _baseline_model):
        return BETTER_RESULTS if label == "pb" else WORSE_RESULTS

    with (
        mock.patch.object(
            DefectTypeModelTraining, "_train_several_times", side_effect=train_several_times
        ) as train_mock,
        mock.patch.object(CustomDefectTypeModel, "save_model") as save_mock,
    ):
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    # The better label is trained once more with the random state of its best result
    train_mock.assert_any_call(mock.ANY, "pb", mock.ANY, [TRAIN_DATA_RANDOM_STATES[3]], None)
    assert train_mock.call_count == 3
    assert train_log_info["pb"]["model_saved"] == 1
    assert train_log_info["pb"]["new_model_mean_metric"] == pytest.approx(0.822)
    assert train_log_info["ab"]["model_saved"] == 0
    assert train_log_info["ab"]["p_value"] < 0.05
    assert train_log_info["all"]["model_saved"] == 1
    assert train_log_info["all"]["p_value"] == train_log_info["pb"]["p_value"]
    assert train_log_info["all"]["data_proportion"] == 0.4
    assert train_log_info["all"]["bad_data_proportion"] == 0
    # Means of all labels with enough data, whether their new model part is saved or not
    assert train_log_info["all"]["baseline_mean_metric"] == pytest.approx((0.5 + 0.6) / 2)
    assert train_log_info["all"]["new_model_mean_metric"] == pytest.approx((0.822 + 0.3) / 2)
    model_chooser.delete_old_model.assert_awaited_once_with(ModelType.defect_type, PROJECT_ID)
    save_mock.assert_awaited_once()


async def test_train_keeps_baseline_model_without_better_labels() -> None:
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = None
    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = _iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    with (
        mock.patch.object(DefectTypeModelTraining, "_train_several_times", return_value=WORSE_RESULTS) as train_mock,
        mock.patch.object(CustomDefectTypeModel, "save_model") as save_mock,
    ):
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    assert train_mock.call_count == 2
    assert train_log_info["all"]["model_saved"] == 0
    assert train_log_info["all"]["bad_data_proportion"] == 0
    assert train_log_info["all"]["baseline_mean_metric"] == pytest.approx(0.6)
    assert train_log_info["all"]["new_model_mean_metric"] == pytest.approx(0.3)
    model_chooser.delete_old_model.assert_not_called()
    save_mock.assert_not_called()


async def test_train_creates_model_from_balanced_data() -> None:
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = None
    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = _iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    with (
        mock.patch.object(DefectTypeModelTraining, "_train_several_times", return_value=WORSE_RESULTS) as train_mock,
        mock.patch.object(DefectTypeModelTraining, "_create_model", wraps=training._create_model) as create_mock,
    ):
        await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    create_mock.assert_called_once()
    project_id, model_folder, train_data = create_mock.call_args.args
    assert project_id == PROJECT_ID
    assert model_folder.startswith("defect_type_model/defect_type_model_")
    # Positive entries of both labels, their history negatives and positives of the other label copied as negatives
    assert {(entry.issue_type, entry.is_positive) for entry in train_data} == {
        ("pb", True),
        ("pb", False),
        ("ab", True),
        ("ab", False),
    }
    new_model = train_mock.call_args.args[0]
    assert isinstance(new_model, CustomDefectTypeModel)
    assert new_model.n_estimators == DEFAULT_SEARCH_CONFIG.DefectTypeModelNumEstimators
    assert new_model.min_samples_leaf == DEFAULT_MIN_SAMPLES_LEAF
    assert new_model.max_features == DEFAULT_MAX_FEATURES


async def test_train_skips_labels_with_few_positives() -> None:
    baseline, classifier, vectorizer = _make_baseline_with_label("si")
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = baseline
    few_items = [_make_item(4000 + i, ["si001"]) for i in range(MIN_LABEL_POSITIVES - 1)]

    async def iter_items(*_args, **_kwargs) -> AsyncIterator[TestItemIndexData]:
        for item in PB_ITEMS + few_items:
            yield item

    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    with mock.patch.object(DefectTypeModelTraining, "_train_several_times", return_value=WORSE_RESULTS) as train_mock:
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    # "ab" has only history negatives, "si" has too few positives: only "pb" is trained
    assert {call.args[1] for call in train_mock.call_args_list} == {"pb"}
    assert train_log_info["si"]["bad_data_proportion"] == 1
    assert train_log_info["si"]["data_size"] == MIN_LABEL_POSITIVES - 1
    assert train_log_info["ab"]["bad_data_proportion"] == 1
    new_model = train_mock.call_args.args[0]
    assert new_model.models["si"] is classifier
    assert new_model.count_vectorizer_models["si"] is vectorizer


async def test_train_copies_labels_missing_from_data() -> None:
    baseline, classifier, vectorizer = _make_baseline_with_label("si")
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = baseline
    db_access = mock.Mock()
    db_access.iter_items_with_issue_history = _iter_items
    training = DefectTypeModelTraining(APP_CONFIG, DEFAULT_SEARCH_CONFIG, model_chooser, db_access=db_access)

    def train_several_times(_model, label, _data, _random_states, _baseline_model):
        return BETTER_RESULTS if label == "pb" else WORSE_RESULTS

    with (
        mock.patch.object(
            DefectTypeModelTraining, "_train_several_times", side_effect=train_several_times
        ) as train_mock,
        mock.patch.object(CustomDefectTypeModel, "save_model") as save_mock,
    ):
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.defect_type, project=PROJECT_ID))

    save_mock.assert_awaited_once()
    assert "si" not in train_log_info.keys()
    new_model = train_mock.call_args.args[0]
    assert new_model.models["si"] is classifier
    assert new_model.count_vectorizer_models["si"] is vectorizer
