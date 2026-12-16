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

from typing import Any, Optional
from unittest import mock

import pytest

from app.commons.model.launch_objects import SearchConfig
from app.commons.model.ml import ModelType, TrainInfo
from app.commons.model_chooser import ModelChooser
from app.db.db_access import DbAccess
from app.ml.models import BoostingDecisionMaker, CustomBoostingDecisionMaker
from app.ml.training import TRAIN_DATA_RANDOM_STATES
from app.ml.training.train_analysis_model import (
    METRIC,
    AnalysisModelTraining,
    average_metric_results,
    get_data_feature_ids,
    train_several_times,
)
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG

PROJECT_ID = 123
CUSTOM_MODEL_PATH = "auto_analysis_model/auto_analysis_model_2026-12-01/"
GLOBAL_MODEL_PATH = "res/model/auto_analysis_model_2026-10-01"
CUSTOM_FEATURES = [0, 1, 2]
CUSTOM_MONOTONOUS_FEATURES = [1]
GLOBAL_FEATURES = [0, 1, 2, 3]
GLOBAL_MONOTONOUS_FEATURES = [2, 3]


def _custom_model() -> BoostingDecisionMaker:
    return CustomBoostingDecisionMaker(
        mock.Mock(path=CUSTOM_MODEL_PATH), features=CUSTOM_FEATURES, monotonous_features=CUSTOM_MONOTONOUS_FEATURES
    )


def _global_model() -> BoostingDecisionMaker:
    # The storage of a global model holds its folder in the configuration, model chooser passes it to the model
    return BoostingDecisionMaker(
        mock.Mock(path=""),
        features=GLOBAL_FEATURES,
        monotonous_features=GLOBAL_MONOTONOUS_FEATURES,
        path=GLOBAL_MODEL_PATH,
    )


def _make_model_chooser(
    custom_model: Optional[BoostingDecisionMaker], global_model: Optional[BoostingDecisionMaker]
) -> mock.AsyncMock:
    async def choose_model(_project_id: int, _model_type: ModelType, *, custom_model_prob: float = 1.0) -> Any:
        if custom_model is not None and custom_model_prob > 0:
            return custom_model
        return global_model

    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.side_effect = choose_model
    return model_chooser


BAD_DATA_RESULTS: tuple[dict[str, list[float]], dict[str, list[float]], bool, float] = ({}, {METRIC: []}, True, 0.0)


async def _train(
    model_chooser: mock.AsyncMock,
    search_cfg: SearchConfig = DEFAULT_SEARCH_CONFIG,
    train_results: tuple[dict[str, list[float]], dict[str, list[float]], bool, float] = BAD_DATA_RESULTS,
    featurize_mock: Optional[mock.AsyncMock] = None,
) -> tuple[mock.MagicMock, dict[str, Any]]:
    training = AnalysisModelTraining(
        APP_CONFIG, search_cfg, ModelType.auto_analysis, model_chooser, db_access=mock.Mock(spec=DbAccess)
    )
    featurize_mock = featurize_mock or mock.AsyncMock(return_value=([], []))
    with (
        mock.patch.object(AnalysisModelTraining, "_query_data", return_value=[]),
        mock.patch.object(AnalysisModelTraining, "_featurize_data", featurize_mock),
        mock.patch.object(AnalysisModelTraining, "_train_several_times", return_value=train_results) as train_mock,
        mock.patch.object(CustomBoostingDecisionMaker, "save_model"),
    ):
        _, train_log_info = await training.train(TrainInfo(model_type=ModelType.auto_analysis, project=PROJECT_ID))
    return train_mock, train_log_info


@pytest.mark.parametrize("has_custom_model", [True, False], ids=["custom", "global"])
async def test_train_compares_with_chosen_model_and_takes_global_features(has_custom_model: bool) -> None:
    custom_model = _custom_model() if has_custom_model else None
    global_model = _global_model()
    model_chooser = _make_model_chooser(custom_model, global_model)

    train_mock, train_log_info = await _train(model_chooser)

    assert model_chooser.choose_model.call_args_list == [
        mock.call(PROJECT_ID, ModelType.auto_analysis, custom_model_prob=1.0),
        mock.call(PROJECT_ID, ModelType.auto_analysis, custom_model_prob=0.0),
    ]
    baseline_model = custom_model or global_model
    # The features of the custom model are a subset of the global ones
    train_mock.assert_called_once_with(
        mock.ANY, [], [], baseline_model=baseline_model, data_feature_ids=GLOBAL_FEATURES
    )
    expected_folder = "auto_analysis_model_2026-12-01" if has_custom_model else "auto_analysis_model_2026-10-01"
    assert train_log_info[METRIC]["baseline_model"] == [expected_folder]
    new_model = train_mock.call_args.args[0]
    assert new_model.feature_ids == GLOBAL_FEATURES
    assert new_model.monotonous_features == set(GLOBAL_MONOTONOUS_FEATURES)


async def test_configured_features_override_global_ones() -> None:
    search_cfg = DEFAULT_SEARCH_CONFIG.model_copy(update={"AutoBoostModelFeatures": "4-6"})

    train_mock, _ = await _train(_make_model_chooser(None, _global_model()), search_cfg)

    new_model = train_mock.call_args.args[0]
    assert new_model.feature_ids == [4, 5, 6]
    assert new_model.monotonous_features == set(), "global monotonous features are not for configured features"


async def test_train_fails_without_global_model_and_configured_features() -> None:
    model_chooser = _make_model_chooser(None, None)
    with pytest.raises(ValueError, match="No feature config found"):
        await _train(model_chooser)


async def test_train_saves_better_model_trained_with_best_random_state() -> None:
    model_chooser = _make_model_chooser(None, _global_model())
    baseline_results = {METRIC: [0.5, 0.52, 0.48, 0.51, 0.49]}
    new_results = {METRIC: [0.8, 0.82, 0.78, 0.9, 0.81]}

    train_mock, train_log_info = await _train(model_chooser, train_results=(baseline_results, new_results, False, 0.5))

    assert train_mock.call_args_list[1] == mock.call(
        mock.ANY, [], [], [TRAIN_DATA_RANDOM_STATES[3]], mock.ANY, GLOBAL_FEATURES
    )
    assert train_mock.call_count == 2
    assert train_log_info[METRIC]["model_saved"] == 1
    assert train_log_info[METRIC]["new_model_mean_metric"] == pytest.approx(0.822)
    assert train_log_info[METRIC]["baseline_mean_metric"] == pytest.approx(0.5)
    assert train_log_info[METRIC]["data_proportion"] == 0.5
    model_chooser.delete_old_model.assert_awaited_once_with(ModelType.auto_analysis, PROJECT_ID)


async def test_train_does_not_save_worse_model() -> None:
    model_chooser = _make_model_chooser(None, _global_model())
    baseline_results = {METRIC: [0.6, 0.62, 0.58, 0.61, 0.59]}
    new_results = {METRIC: [0.3, 0.32, 0.28, 0.31, 0.29]}

    train_mock, train_log_info = await _train(model_chooser, train_results=(baseline_results, new_results, False, 0.5))

    train_mock.assert_called_once()
    assert train_log_info[METRIC]["model_saved"] == 0
    assert train_log_info[METRIC]["new_model_mean_metric"] == pytest.approx(0.3)
    model_chooser.delete_old_model.assert_not_called()


def test_average_metric_results_of_one_metric_are_its_results() -> None:
    assert average_metric_results({METRIC: [0.1, 0.2]}) == [0.1, 0.2]


def test_average_metric_results_are_means_of_metrics_per_train_run() -> None:
    results = average_metric_results({METRIC: [0.9, 0.4], "precision": [0.6, 0.6], "recall": [0.3, 0.8]})

    assert results == pytest.approx([0.6, 0.6])


@pytest.mark.parametrize(
    ("new_features", "baseline_features", "expected"),
    [
        ([0, 1, 2], [0, 1, 2], [0, 1, 2]),
        ([4, 1], [1, 3, 4, 2], [4, 1, 3, 2]),
        ([0, 1], None, [0, 1]),
    ],
    ids=["same", "baseline-extra", "no-baseline"],
)
def test_get_data_feature_ids(
    new_features: list[int], baseline_features: Optional[list[int]], expected: list[int]
) -> None:
    baseline_model = mock.Mock(feature_ids=baseline_features) if baseline_features is not None else None

    assert get_data_feature_ids(mock.Mock(feature_ids=new_features), baseline_model) == expected


async def test_train_gathers_features_of_both_models() -> None:
    search_cfg = DEFAULT_SEARCH_CONFIG.model_copy(update={"AutoBoostModelFeatures": "0-1,3"})
    custom_model = _custom_model()
    featurize_mock = mock.AsyncMock(return_value=([], []))

    train_mock, _ = await _train(
        _make_model_chooser(custom_model, _global_model()), search_cfg, featurize_mock=featurize_mock
    )

    new_model = train_mock.call_args.args[0]
    assert new_model.feature_ids == [0, 1, 3]
    # Feature 2 is gathered for the baseline model only
    featurize_mock.assert_awaited_once_with([], [0, 1, 3, 2], {}, {})
    assert train_mock.call_args.kwargs == {"baseline_model": custom_model, "data_feature_ids": [0, 1, 3, 2]}


def _make_validated_model(feature_ids: list[int]) -> mock.Mock:
    model = mock.Mock(feature_ids=feature_ids)
    model.validate_model.return_value = 0.5
    return model


@pytest.mark.parametrize(
    ("new_features", "baseline_features"),
    [([0, 2], [2, 5]), ([0, 2, 5], [0, 2, 5])],
    ids=["different", "same"],
)
def test_train_several_times_validates_models_with_their_own_features(
    new_features: list[int], baseline_features: list[int]
) -> None:
    data_feature_ids = [0, 2, 5]
    # Every column of a row holds the row number plus a column offset, so rows and columns are recognizable
    data = [[float(row), 100.0 + row, 200.0 + row] for row in range(40)]
    labels = [row % 2 for row in range(40)]
    new_model = _make_validated_model(new_features)
    baseline_model = _make_validated_model(baseline_features)

    train_several_times(new_model, data, labels, [TRAIN_DATA_RANDOM_STATES[0]], baseline_model, data_feature_ids)

    def columns(feature_ids: list[int]) -> list[int]:
        return [data_feature_ids.index(feature) for feature in feature_ids]

    new_model.train_model.assert_called_once()
    train_rows = new_model.train_model.call_args.args[0]
    assert len(train_rows) == 36
    assert all(row == [data[int(row[0])][column] for column in columns(new_features)] for row in train_rows)
    new_model.validate_model.assert_called_once()
    baseline_model.validate_model.assert_called_once()
    new_test_rows, new_test_labels = new_model.validate_model.call_args.args
    baseline_test_rows, baseline_test_labels = baseline_model.validate_model.call_args.args
    # Both models are validated on the same rows, each with the real values of its own features
    test_row_numbers = [int(row[0]) for row in new_test_rows]
    assert len(test_row_numbers) == 4
    assert new_test_rows == [[data[row][column] for column in columns(new_features)] for row in test_row_numbers]
    assert baseline_test_rows == [
        [data[row][column] for column in columns(baseline_features)] for row in test_row_numbers
    ]
    assert new_test_labels == baseline_test_labels == [labels[row] for row in test_row_numbers]
