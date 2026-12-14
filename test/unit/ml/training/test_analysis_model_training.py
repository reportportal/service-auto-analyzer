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
from app.ml.training.train_analysis_model import METRIC, AnalysisModelTraining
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


async def _train(
    model_chooser: mock.AsyncMock, search_cfg: SearchConfig = DEFAULT_SEARCH_CONFIG
) -> tuple[mock.MagicMock, dict[str, Any]]:
    training = AnalysisModelTraining(
        APP_CONFIG, search_cfg, ModelType.auto_analysis, model_chooser, db_access=mock.Mock(spec=DbAccess)
    )
    with (
        mock.patch.object(AnalysisModelTraining, "_query_data", return_value=[]),
        mock.patch.object(AnalysisModelTraining, "_featurize_data", return_value=([], [])),
        mock.patch.object(
            AnalysisModelTraining, "_train_several_times", return_value=({}, {METRIC: []}, True, 0.0)
        ) as train_mock,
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
    train_mock.assert_called_once_with(mock.ANY, [], [], baseline_model=baseline_model)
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
    with pytest.raises(ValueError, match="No feature config found"):
        await _train(_make_model_chooser(None, None))
