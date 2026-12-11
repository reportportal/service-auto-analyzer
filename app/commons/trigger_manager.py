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

from typing import Any, Optional

from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.ml import ModelType
from app.commons.model_chooser import ModelChooser
from app.commons.retraining_triggering import RetrainingTriggering
from app.db.db_access import DbAccess
from app.ml.training.train_analysis_model import AnalysisModelTraining
from app.ml.training.train_defect_type_model import DefectTypeModelTraining
from app.storage import ObjectSaver

logger = logging.getLogger("analyzerApp.triggerManager")


TRIGGER_SETTINGS: dict[ModelType, tuple[str, int, int]] = {
    ModelType.defect_type: ("defect_type_trigger_info", 100, 100),
    ModelType.suggestion: ("suggestion_trigger_info", 100, 50),
    ModelType.auto_analysis: ("auto_analysis_trigger_info", 300, 100),
}
"""Name of the stored trigger information, start number and accumulated difference of each model type."""


class TriggerManager:
    """Triggers of model trainings, and the trainings themselves, which are created on the first use: they load the
    baseline models."""

    _object_saver: ObjectSaver
    _triggers: dict[ModelType, RetrainingTriggering]
    _trainings: dict[ModelType, Any]
    _model_chooser: ModelChooser
    _app_config: ApplicationConfig
    _search_cfg: SearchConfig
    _db_access: Optional[DbAccess]

    def __init__(
        self,
        model_chooser: ModelChooser,
        app_config: ApplicationConfig,
        search_cfg: SearchConfig,
        *,
        object_saver: Optional[ObjectSaver] = None,
        db_access: Optional[DbAccess] = None,
    ):
        self._object_saver = object_saver or ObjectSaver(app_config)
        self._model_chooser = model_chooser
        self._app_config = app_config
        self._search_cfg = search_cfg
        self._db_access = db_access
        self._triggers = {
            model_type: RetrainingTriggering(
                self._object_saver, name, start_number=start_number, accumulated_difference=accumulated_difference
            )
            for model_type, (name, start_number, accumulated_difference) in TRIGGER_SETTINGS.items()
        }
        self._trainings = {}

    def does_trigger_exist(self, model: ModelType) -> bool:
        return model in self._triggers

    async def _create_training(self, model: ModelType) -> Any:
        if model is ModelType.defect_type:
            return await DefectTypeModelTraining.create(
                self._app_config, self._search_cfg, self._model_chooser, db_access=self._db_access
            )
        return await AnalysisModelTraining.create(
            self._app_config, self._search_cfg, model, self._model_chooser, db_access=self._db_access
        )

    async def get_trigger_info(self, model: ModelType) -> tuple[RetrainingTriggering, Any]:
        """Get the trigger and the training of a model type, the training is created on the first call.

        :param model: The model type
        :return: The trigger and the training
        """
        training = self._trainings.get(model)
        if training is None:
            training = await self._create_training(model)
            self._trainings[model] = training
        return self._triggers[model], training

    async def delete_triggers(self, project_id: int) -> None:
        for trigger in self._triggers.values():
            await trigger.remove_triggering_info(project_id)
