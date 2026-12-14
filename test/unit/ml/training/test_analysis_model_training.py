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

from typing import Optional
from unittest import mock

import pytest

from app.commons.model.ml import ModelType, TrainInfo
from app.commons.model_chooser import ModelChooser
from app.db.db_access import DbAccess
from app.ml.models import BoostingDecisionMaker, CustomBoostingDecisionMaker
from app.ml.training.train_analysis_model import METRIC, AnalysisModelTraining
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG

PROJECT_ID = 123
CUSTOM_MODEL_PATH = "auto_analysis_model/auto_analysis_model_2026-12-01/"
GLOBAL_MODEL_PATH = "res/model/auto_analysis_model_2026-10-01"


def _make_model(model_class: type[BoostingDecisionMaker], path: str) -> BoostingDecisionMaker:
    return model_class(mock.Mock(path=path))


@pytest.mark.parametrize(
    ("baseline_model", "expected_folder"),
    [
        (_make_model(CustomBoostingDecisionMaker, CUSTOM_MODEL_PATH), "auto_analysis_model_2026-12-01"),
        # The storage of a global model holds its folder in the configuration, not in the path
        (_make_model(BoostingDecisionMaker, ""), "auto_analysis_model_2026-10-01"),
        (None, ""),
    ],
    ids=["custom", "global", "none"],
)
async def test_train_compares_with_model_of_model_chooser(
    baseline_model: Optional[BoostingDecisionMaker], expected_folder: str
) -> None:
    model_chooser = mock.AsyncMock(spec=ModelChooser)
    model_chooser.choose_model.return_value = baseline_model
    search_cfg = DEFAULT_SEARCH_CONFIG.model_copy(
        update={"BoostModelFolder": GLOBAL_MODEL_PATH, "AutoBoostModelFeatures": "0-5"}
    )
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

    model_chooser.choose_model.assert_awaited_once_with(PROJECT_ID, ModelType.auto_analysis)
    train_mock.assert_called_once_with(mock.ANY, [], [], baseline_model=baseline_model)
    assert train_log_info[METRIC]["baseline_model"] == [expected_folder]
