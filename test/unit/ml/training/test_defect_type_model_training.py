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
from app.ml.training import TRAIN_DATA_RANDOM_STATES
from app.ml.training.train_defect_type_model import DefectTypeModelTraining
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG

PROJECT_ID = 123
CUSTOM_MODEL_PATH = "defect_type_model/defect_type_model_2026-12-01/"
GLOBAL_MODEL_PATH = "res/model/defect_type_model_2026-09-29"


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


async def _iter_items(*_args, **_kwargs) -> AsyncIterator[TestItemIndexData]:
    yield TEST_ITEM


def _make_model(model_class: type[DefectTypeModel], path: str) -> DefectTypeModel:
    return model_class(mock.Mock(path=path))


@pytest.mark.parametrize(
    ("baseline_model", "expected_folder"),
    [
        (_make_model(CustomDefectTypeModel, CUSTOM_MODEL_PATH), "defect_type_model_2026-12-01"),
        # The storage of a global model holds its folder in the configuration, not in the path
        (_make_model(DefectTypeModel, ""), "defect_type_model_2026-09-29"),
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
    search_cfg = DEFAULT_SEARCH_CONFIG.model_copy(update={"GlobalDefectTypeModelFolder": GLOBAL_MODEL_PATH})
    training = DefectTypeModelTraining(APP_CONFIG, search_cfg, model_chooser, db_access=db_access)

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
