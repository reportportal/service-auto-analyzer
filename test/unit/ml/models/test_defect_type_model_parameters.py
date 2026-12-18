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

import random
from unittest import mock

import pytest

from app.ml.models import CustomDefectTypeModel, DefectTypeModel
from app.ml.models.defect_type_model import DEFAULT_MAX_FEATURES, DEFAULT_MIN_SAMPLES_LEAF, DEFAULT_N_ESTIMATORS

WORDS = [f"word{i:03d}" for i in range(60)]


def _make_train_data(n_samples: int) -> tuple[list[str], list[int]]:
    rnd = random.Random(1257)
    texts: list[str] = []
    labels: list[int] = []
    for i in range(n_samples):
        label = i % 2
        marker = "timeout connection refused" if label else "assertion element"
        texts.append(" ".join(rnd.sample(WORDS, 8)) + " " + marker)
        labels.append(label)
    return texts, labels


@pytest.mark.parametrize("model_class", [DefectTypeModel, CustomDefectTypeModel])
def test_train_model_uses_constructor_parameters(model_class: type[DefectTypeModel]) -> None:
    texts, labels = _make_train_data(200)
    model = model_class(mock.Mock(), n_estimators=7, min_samples_leaf=3, max_features=11)

    model.train_model("ab", texts, labels, random_state=1257)

    forest = model.models["ab"]
    assert (forest.n_estimators, forest.min_samples_leaf, forest.max_features) == (7, 3, 11)


@pytest.mark.parametrize("model_class", [DefectTypeModel, CustomDefectTypeModel])
def test_train_model_uses_default_parameters(model_class: type[DefectTypeModel]) -> None:
    texts, labels = _make_train_data(200)
    model = model_class(mock.Mock())

    model.train_model("ab", texts, labels, random_state=1257)

    forest = model.models["ab"]
    assert forest.n_estimators == DEFAULT_N_ESTIMATORS
    assert forest.min_samples_leaf == DEFAULT_MIN_SAMPLES_LEAF
    assert forest.max_features == DEFAULT_MAX_FEATURES
