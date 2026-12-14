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

import hashlib
import os
from typing import Any, Final, Optional

import numpy as np

from app import storage
from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.ml import ModelType
from app.ml.models import (
    MlModel,
    boosting_decision_maker,
    custom_boosting_decision_maker,
    custom_defect_type_model,
    defect_type_model,
)
from app.storage.object_saver import ObjectSaver

logger = logging.getLogger("analyzerApp.modelChooser")

DEFAULT_RANDOM_SEED = 1337
HASH_BYTE_ORDER: Final = "big"

CUSTOM_MODEL_MAPPING = {
    ModelType.defect_type: custom_defect_type_model.CustomDefectTypeModel,
    ModelType.suggestion: custom_boosting_decision_maker.CustomBoostingDecisionMaker,
    ModelType.auto_analysis: custom_boosting_decision_maker.CustomBoostingDecisionMaker,
}

GLOBAL_MODEL_MAPPING = {
    ModelType.defect_type: defect_type_model.DefectTypeModel,
    ModelType.suggestion: boosting_decision_maker.BoostingDecisionMaker,
    ModelType.auto_analysis: boosting_decision_maker.BoostingDecisionMaker,
}


class ModelChooser:
    app_config: ApplicationConfig
    object_saver: ObjectSaver
    search_cfg: SearchConfig
    _global_models: Optional[dict[ModelType, MlModel]]
    random_generator: np.random.Generator

    def __init__(
        self, app_config: ApplicationConfig, search_cfg: SearchConfig, *, object_saver: Optional[ObjectSaver] = None
    ):
        self.app_config = app_config
        self.search_cfg = search_cfg
        self.object_saver = object_saver or storage.create(self.app_config)
        # Loaded on the first use, constructors do not do I/O
        self._global_models = None

    async def _get_global_model(self, model_type: ModelType) -> MlModel:
        """Get the global model of the type, global models are loaded on the first call.

        :param model_type: The model type
        :return: The global model
        """
        global_models = self._global_models
        if global_models is None:
            global_models = await self.initialize_global_models()
            self._global_models = global_models
        return global_models[model_type]

    async def initialize_global_models(self) -> dict[ModelType, MlModel]:
        result = {}
        for model_type, folder in zip(
            [ModelType.defect_type, ModelType.suggestion, ModelType.auto_analysis],
            [
                self.search_cfg.GlobalDefectTypeModelFolder,
                self.search_cfg.SuggestBoostModelFolder,
                self.search_cfg.BoostModelFolder,
            ],
        ):
            if folder.strip():
                model = GLOBAL_MODEL_MAPPING[model_type](storage.create_filesystem(folder), path=folder)
                await model.load_model()
                result[model_type] = model
            else:
                result[model_type] = None
        return result

    async def choose_model(
        self,
        project_id: int,
        model_type: ModelType,
        *,
        custom_model_prob: float = 1.0,
        hash_source: Optional[Any] = None,
    ) -> MlModel:
        use_for_hash = str(hash_source if hash_source is not None else project_id).encode("utf-8")
        hash_code = hashlib.md5(use_for_hash, usedforsecurity=False).digest()
        # Values from 1 to 100: probability 0.0 chooses no project, 1.0 every project, 0.5 a half of them
        test_value = int.from_bytes(hash_code, HASH_BYTE_ORDER) % 100 + 1
        if test_value <= round(custom_model_prob * 100):
            folders = await self.object_saver.get_folder_objects(f"{model_type.name}_model/", project_id)
            if len(folders):
                try:
                    model = CUSTOM_MODEL_MAPPING[model_type](storage.create(self.app_config, project_id, folders[0]))
                    await model.load_model()
                    logger.debug(
                        f"Using custom model of type '{model_type.name}', for project '{project_id}', "
                        f"for hash source '{str(hash_source)}'."
                    )
                    return model
                except Exception as err:
                    logger.exception(f"Unable to load model of type: {model_type.name}", exc_info=err)
        logger.debug(
            f"Using global model of type '{model_type.name}', for project '{project_id}', "
            f"for hash source '{str(hash_source)}'."
        )
        return await self._get_global_model(model_type)

    async def delete_old_model(self, model_type: ModelType, project_id: str | int | None = None):
        all_folders = await self.object_saver.get_folder_objects(f"{model_type.name}_model/", project_id)
        deleted_models = 0
        for folder in all_folders:
            if os.path.basename(folder.strip("/").strip("\\")).startswith(model_type.name):
                deleted_models += int(await self.object_saver.remove_folder_objects(folder, project_id))
        return deleted_models

    async def delete_all_custom_models(self, project_id: str | int | None = None):
        for model in CUSTOM_MODEL_MAPPING.keys():
            await self.delete_old_model(model, project_id)

    async def get_model_info(self, model_type: ModelType, project_id: str | int | None = None):
        all_folders = await self.object_saver.get_folder_objects(f"{model_type.name}_model/", project_id)
        return all_folders[0] if len(all_folders) else ""
