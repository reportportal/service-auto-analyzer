#  Copyright 2025 EPAM Systems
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

import tempfile
from typing import Generator

import pytest
import pytest_asyncio

from app import storage
from app.commons.model.launch_objects import ApplicationConfig, SearchConfig
from app.commons.model.ml import ModelType
from app.commons.model_chooser import ModelChooser
from app.ml.models import (
    BoostingDecisionMaker,
    CustomBoostingDecisionMaker,
    CustomDefectTypeModel,
    DefectTypeModel,
    MlModel,
)
from app.storage import ObjectSaver
from app.utils import file_utils

# Test constants for deterministic project IDs
# Logic: if test_value > custom_model_prob -> use global model, else use custom model
# For 0.5 probability: hash % 100 >= 50 -> global model, hash % 100 < 50 -> custom model
PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH = 100000  # hash % 100 = 39, < 50 -> uses custom model
PROJECT_ID_CUSTOM_MODEL_GLOBAL_HASH = 100051  # hash % 100 = 55, >= 50 -> uses global model
HASH_SOURCE_CUSTOM = "test_hash_2"  # hash % 100 = 10, < 50 -> uses custom model
HASH_SOURCE_GLOBAL = "test_hash_1"  # hash % 100 = 90, >= 50 -> uses global model
# Hash sources on the boundaries of probabilities
HASH_SOURCE_0 = "boundary_22"  # hash % 100 = 0
HASH_SOURCE_28 = "boundary_3"  # hash % 100 = 28, 0.29 * 100 is 28.999999999999996 in floats
HASH_SOURCE_49 = "boundary_107"  # hash % 100 = 49
HASH_SOURCE_50 = "boundary_12"  # hash % 100 = 50
HASH_SOURCE_99 = "boundary_94"  # hash % 100 = 99
CUSTOM_DT_MODEL_TAGS = ["defect_type_model/model", "custom defect type model"]
GLOBAL_DT_MODEL_FOLDER = file_utils.strip_path(
    file_utils.read_json_file("res", "model_settings.json", to_json=True)["GLOBAL_DEFECT_TYPE_MODEL_FOLDER"]
)
GLOBAL_DT_MODEL_TAGS = [GLOBAL_DT_MODEL_FOLDER, "global defect type model"]
GLOBAL_AA_MODEL_TAGS = ["auto_analysis_model/model", "custom boosting model"]


def get_object_saver(app_config: ApplicationConfig, project_id: int, model_type: ModelType) -> ObjectSaver:
    """Create an ObjectSaver for the given project ID and model type."""
    return storage.create(app_config, project_id=project_id, path=f"{model_type.name}_model/model")


class TestModelChooserChooseModel:
    """Test cases for ModelChooser.choose_model method."""

    @pytest.fixture(scope="session")
    def temp_dir(self) -> Generator[str, None, None]:
        """Create a temporary directory for test files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield temp_dir

    @pytest.fixture(scope="session")
    def app_config(self, temp_dir: str) -> ApplicationConfig:
        """Create test ApplicationConfig with filesystem storage."""
        return ApplicationConfig(
            datastoreType="filesystem",
            filesystemDefaultPath=temp_dir,
            datastoreBucketPrefix="test-",
        )

    @pytest.fixture(scope="session")
    def search_config(self, temp_dir: str) -> SearchConfig:
        """Create test SearchConfig with empty global model folders."""
        model_settings = file_utils.read_json_file("res", "model_settings.json", to_json=True)
        return SearchConfig(
            BoostModelFolder=file_utils.strip_path(model_settings["BOOST_MODEL_FOLDER"]),
            SuggestBoostModelFolder=file_utils.strip_path(model_settings["SUGGEST_BOOST_MODEL_FOLDER"]),
            GlobalDefectTypeModelFolder=file_utils.strip_path(model_settings["GLOBAL_DEFECT_TYPE_MODEL_FOLDER"]),
        )

    @pytest.fixture(scope="session")
    def object_saver_dt_custom(self, app_config: ApplicationConfig) -> ObjectSaver:
        """Create a mock object_saver with a temporary directory."""
        saver = get_object_saver(app_config, PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type)
        return saver

    @pytest.fixture(scope="session")
    def object_saver_dt_global_hash(self, app_config: ApplicationConfig) -> ObjectSaver:
        """Create a mock object_saver with a temporary directory."""
        saver = get_object_saver(app_config, PROJECT_ID_CUSTOM_MODEL_GLOBAL_HASH, ModelType.defect_type)
        return saver

    @pytest.fixture(scope="session")
    def object_saver_aa_custom(self, app_config: ApplicationConfig) -> ObjectSaver:
        """Create a mock object_saver with a temporary directory."""
        saver = get_object_saver(app_config, PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.auto_analysis)
        return saver

    @pytest_asyncio.fixture(scope="session", loop_scope="session")
    async def custom_dt_model_test(self, object_saver_dt_custom: ObjectSaver) -> DefectTypeModel:
        """Create a mock custom DefectTypeModel."""
        model = CustomDefectTypeModel(object_saver_dt_custom)
        await model.save_model()
        return model

    @pytest_asyncio.fixture(scope="session", loop_scope="session")
    async def custom_dt_global_hash_model_test(self, object_saver_dt_global_hash: ObjectSaver) -> DefectTypeModel:
        """Create a mock custom DefectTypeModel."""
        model = CustomDefectTypeModel(object_saver_dt_global_hash)
        await model.save_model()
        return model

    @pytest_asyncio.fixture(scope="session", loop_scope="session")
    async def global_dt_model_test(self, search_config: SearchConfig) -> DefectTypeModel:
        """Load the global DefectTypeModel from the configured global model folder."""
        model = DefectTypeModel(storage.create_filesystem(search_config.GlobalDefectTypeModelFolder))
        await model.load_model()
        return model

    @pytest_asyncio.fixture(scope="session", loop_scope="session")
    async def custom_aa_model_test(self, object_saver_aa_custom: ObjectSaver) -> BoostingDecisionMaker:
        """Create a mock custom DefectTypeModel."""
        model = CustomBoostingDecisionMaker(object_saver_aa_custom)
        await model.save_model()
        return model

    @pytest.fixture(scope="session")
    def model_chooser(self, app_config: ApplicationConfig, search_config: SearchConfig) -> ModelChooser:
        """Create ModelChooser instance with mocked models."""
        chooser = ModelChooser(app_config, search_config)
        return chooser

    async def test_same_result_with_same_project_id_default_params(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel
    ) -> None:
        """Test 1.

        Method returns the same result (custom model) if hash_source and custom_model_prob are not set and project_id
        is the same.
        """
        # Call the method multiple times with the same project_id
        result1: MlModel = await model_chooser.choose_model(PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type)
        result2: MlModel = await model_chooser.choose_model(PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type)

        # Should return the same model instance
        assert result1.get_model_info() == CUSTOM_DT_MODEL_TAGS
        assert result1.get_model_info() == result2.get_model_info()

    async def test_same_result_with_different_project_id_prob_1_0(
        self, model_chooser: ModelChooser, custom_dt_model_test, custom_dt_global_hash_model_test
    ):
        """Test 2.

        Method returns the same result if hash_source is not set, custom_model_prob is 1.0, and project_id is
        different.
        """
        # Call with different project IDs but custom_model_prob=1.0 (always try custom)
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, custom_model_prob=1.0
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_GLOBAL_HASH, ModelType.defect_type, custom_model_prob=1.0
        )

        # Both results should be custom model, since its probability 1.0
        assert result1.get_model_info() == CUSTOM_DT_MODEL_TAGS
        assert result2.get_model_info() == CUSTOM_DT_MODEL_TAGS

    async def test_same_result_with_same_project_id_prob_0_5(
        self, model_chooser: ModelChooser, custom_aa_model_test: BoostingDecisionMaker
    ):
        """Test 3.

        Method returns the same result if hash_source is not set, custom_model_prob is 0.5, but project_id is the same.
        """
        # Call multiple times with the same project_id and custom_model_prob=0.5
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.auto_analysis, custom_model_prob=0.5
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.auto_analysis, custom_model_prob=0.5
        )

        # Should return the same model instance due to deterministic hash
        assert result1.get_model_info() == result2.get_model_info() == GLOBAL_AA_MODEL_TAGS

    async def test_different_results_with_different_project_id_prob_0_5(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel, global_dt_model_test: DefectTypeModel
    ):
        """Test 4.

        Method returns different results if hash_source is not set, custom_model_prob is 0.5 and project_id is
        different.
        """
        # Call with different project IDs that should produce different hash results
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, custom_model_prob=0.5
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_GLOBAL_HASH, ModelType.defect_type, custom_model_prob=0.5
        )

        # Should return different model types based on hash
        # PROJECT_ID_CUSTOM_MODEL (hash % 100 = 39 <= 50) should use custom model
        # PROJECT_ID_GLOBAL_MODEL (hash % 100 = 55 > 50) should use global model
        assert result1.get_model_info() == CUSTOM_DT_MODEL_TAGS
        assert result2.get_model_info() == GLOBAL_DT_MODEL_TAGS

    async def test_same_result_with_same_hash_source_default_params(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel
    ):
        """Test 5a: Method returns the same result when hash_source is the same and custom_model_prob is not set."""
        # Call multiple times with the same hash_source
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, hash_source=HASH_SOURCE_CUSTOM
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, hash_source=HASH_SOURCE_CUSTOM
        )

        # Should return the same model instance
        assert result1.get_model_info() == result2.get_model_info() == CUSTOM_DT_MODEL_TAGS

    async def test_same_result_with_different_hash_source_prob_1_0(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel
    ):
        """Test 5b: Method returns the same result when hash_source is different but custom_model_prob is 1.0."""
        # Call with different hash sources but custom_model_prob=1.0
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=1.0,
            hash_source=HASH_SOURCE_CUSTOM,
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=1.0,
            hash_source=HASH_SOURCE_GLOBAL,
        )

        # Both should try to use custom model since prob=1.0
        assert result1.get_model_info() == result2.get_model_info() == CUSTOM_DT_MODEL_TAGS

    async def test_same_result_with_same_hash_source_prob_0_5(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel
    ):
        """Test 5c: Method returns the same result when hash_source is the same and custom_model_prob is 0.5."""
        # Call multiple times with the same hash_source and custom_model_prob=0.5
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_CUSTOM,
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_CUSTOM,
        )

        # Should return the same model instance
        assert result1.get_model_info() == result2.get_model_info() == CUSTOM_DT_MODEL_TAGS

    async def test_different_results_with_different_hash_source_prob_0_5(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel, global_dt_model_test: DefectTypeModel
    ):
        """Test 5d: Method returns different results when hash_source is different and custom_model_prob is 0.5."""
        # Call with different hash sources that should produce different hash results
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_CUSTOM,
        )
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_GLOBAL,
        )

        # Should return different model types based on hash
        # HASH_SOURCE_CUSTOM (hash % 100 = 10 <= 50) should use custom model
        # HASH_SOURCE_GLOBAL (hash % 100 = 90 > 50) should use global model
        assert result1.get_model_info() == CUSTOM_DT_MODEL_TAGS
        assert result2.get_model_info() == GLOBAL_DT_MODEL_TAGS

    async def test_hash_source_overrides_project_id(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel, global_dt_model_test: DefectTypeModel
    ):
        """Test 6: Test when project_id and hash_source are set and hash_source overrides project_id."""
        # Use PROJECT_ID_CUSTOM_MODEL but with HASH_SOURCE_CUSTOM (would use custom)
        result1 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_CUSTOM,
        )

        # Use PROJECT_ID_CUSTOM_MODEL but with HASH_SOURCE_GLOBAL (would use global)
        result2 = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=0.5,
            hash_source=HASH_SOURCE_GLOBAL,
        )

        # hash_source should override project_id behavior
        assert result1.get_model_info() == CUSTOM_DT_MODEL_TAGS
        assert result2.get_model_info() == GLOBAL_DT_MODEL_TAGS

    async def test_deterministic_behavior(self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel):
        """Test that hash-based selection is deterministic and repeatable."""
        # Test with specific values to ensure deterministic behavior
        test_cases = [
            (PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, None, 0.5),
            (PROJECT_ID_CUSTOM_MODEL_GLOBAL_HASH, None, 0.5),
            (PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, HASH_SOURCE_CUSTOM, 0.5),
            (PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, HASH_SOURCE_GLOBAL, 0.5),
        ]

        for project_id, hash_source, prob in test_cases:
            # Call multiple times with the same parameters
            results: list[MlModel] = []
            for _ in range(5):
                result = await model_chooser.choose_model(
                    project_id, ModelType.defect_type, custom_model_prob=prob, hash_source=hash_source
                )
                results.append(result)

            # All results should be identical
            result = all(r.get_model_info() == results[0].get_model_info() for r in results)
            assert result, f"Non-deterministic behavior for project_id={project_id}, hash_source={hash_source}"

    @pytest.mark.parametrize(
        ("hash_source", "custom_model_prob", "expected_tags"),
        [
            pytest.param(HASH_SOURCE_0, 0.0, GLOBAL_DT_MODEL_TAGS, id="hash_0_prob_0"),
            pytest.param(HASH_SOURCE_0, 0.01, CUSTOM_DT_MODEL_TAGS, id="hash_0_prob_0.01"),
            pytest.param(HASH_SOURCE_28, 0.29, CUSTOM_DT_MODEL_TAGS, id="hash_28_prob_0.29"),
            pytest.param(HASH_SOURCE_49, 0.5, CUSTOM_DT_MODEL_TAGS, id="hash_49_prob_0.5"),
            pytest.param(HASH_SOURCE_50, 0.5, GLOBAL_DT_MODEL_TAGS, id="hash_50_prob_0.5"),
            pytest.param(HASH_SOURCE_99, 0.99, GLOBAL_DT_MODEL_TAGS, id="hash_99_prob_0.99"),
            pytest.param(HASH_SOURCE_99, 1.0, CUSTOM_DT_MODEL_TAGS, id="hash_99_prob_1"),
        ],
    )
    async def test_probability_boundaries(
        self,
        model_chooser: ModelChooser,
        custom_dt_model_test: DefectTypeModel,
        global_dt_model_test: DefectTypeModel,
        hash_source: str,
        custom_model_prob: float,
        expected_tags: list[str],
    ) -> None:
        """Probability P chooses the custom model for hash values below P * 100, so for exactly P of projects."""
        result = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH,
            ModelType.defect_type,
            custom_model_prob=custom_model_prob,
            hash_source=hash_source,
        )
        assert result.get_model_info() == expected_tags

    async def test_edge_cases(
        self, model_chooser: ModelChooser, custom_dt_model_test: DefectTypeModel, global_dt_model_test: DefectTypeModel
    ):
        """Test edge cases with different probability values."""
        # With probability 0.0, should always return global model
        result = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, custom_model_prob=0.0
        )
        assert result.get_model_info() == GLOBAL_DT_MODEL_TAGS

        # With probability 100.0, should try to use custom model if available
        result = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, custom_model_prob=100.0
        )
        assert result.get_model_info() == CUSTOM_DT_MODEL_TAGS

        # Use a project ID that has no custom model saved - should fall back to global
        project_id_no_custom = 999999999
        result = await model_chooser.choose_model(project_id_no_custom, ModelType.defect_type, custom_model_prob=1.0)
        assert result.get_model_info() == GLOBAL_DT_MODEL_TAGS

    async def test_models_know_their_folders(
        self, model_chooser: ModelChooser, search_config: SearchConfig, custom_dt_model_test: DefectTypeModel
    ) -> None:
        """Global models get the configured folder, their storages hold it in the configuration, not in the path."""
        global_model = await model_chooser.choose_model(
            PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type, custom_model_prob=0.0
        )
        assert global_model.get_model_info() == GLOBAL_DT_MODEL_TAGS
        assert global_model.path == search_config.GlobalDefectTypeModelFolder

        custom_model = await model_chooser.choose_model(PROJECT_ID_CUSTOM_MODEL_CUSTOM_HASH, ModelType.defect_type)
        assert custom_model.is_custom is True
        assert custom_model.path == custom_model.object_saver.path
