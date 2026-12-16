#  Copyright 2026 EPAM Systems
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

"""Startup settings which choose the queues an instance consumes."""

import json
import warnings
from typing import Any
from unittest import mock

import pytest

from app import main
from app.commons.model.launch_objects import ApplicationConfig, DbType, SearchConfig
from app.coordinator.coordinator import DiscardingCoordinator, LaneCoordinator
from app.utils import file_utils

WORKER_VARIABLES = ["ANALYZER_WORKERS", "ANALYZER_TRAIN_WORKERS", "DISABLE_TRAIN"]


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in WORKER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "variables, workers, train_workers, disable_train",
    [
        ({}, 2, 1, False),
        ({"ANALYZER_WORKERS": "0"}, 0, 1, False),
        ({"ANALYZER_WORKERS": "-3"}, 0, 1, False),
        ({"ANALYZER_TRAIN_WORKERS": "0"}, 2, 0, False),
        ({"ANALYZER_TRAIN_WORKERS": "3"}, 2, 3, False),
        ({"DISABLE_TRAIN": "true"}, 2, 1, True),
        ({"DISABLE_TRAIN": "true", "ANALYZER_TRAIN_WORKERS": "0"}, 2, 0, True),
    ],
)
def test_worker_settings(
    environment: pytest.MonkeyPatch,
    variables: dict[str, str],
    workers: int,
    train_workers: int,
    disable_train: bool,
):
    for name, value in variables.items():
        environment.setenv(name, value)

    app_config = main.build_app_config()

    assert app_config.analyzerWorkers == workers
    assert app_config.analyzerTrainWorkers == train_workers
    assert app_config.disableTrain is disable_train


@pytest.mark.parametrize(
    "workers, train_workers, disable_train, expected",
    [
        (2, 1, False, [("all", LaneCoordinator), ("train", LaneCoordinator)]),
        (0, 1, False, [("train", LaneCoordinator)]),
        (2, 0, False, [("all", LaneCoordinator)]),
        (0, 0, False, []),
        # Training disabled: the queue is drained, whatever the number of train workers is
        (2, 1, True, [("all", LaneCoordinator), ("train", DiscardingCoordinator)]),
        (2, 0, True, [("all", LaneCoordinator), ("train", DiscardingCoordinator)]),
        (0, 0, True, [("train", DiscardingCoordinator)]),
    ],
)
def test_create_coordinators(workers: int, train_workers: int, disable_train: bool, expected: list[tuple[str, type]]):
    app_config = ApplicationConfig(
        analyzerWorkers=workers, analyzerTrainWorkers=train_workers, disableTrain=disable_train
    )

    coordinators = main.create_coordinators(app_config, SearchConfig())

    assert [(coordinator.name, type(coordinator)) for coordinator in coordinators] == expected


def test_main_exits_when_nothing_to_consume(environment: pytest.MonkeyPatch):
    environment.setenv("ANALYZER_WORKERS", "0")
    environment.setenv("ANALYZER_TRAIN_WORKERS", "0")

    with mock.patch.object(main, "run") as run, pytest.raises(SystemExit) as exit_info:
        main.main()

    assert exit_info.value.code == 1
    run.assert_not_called()


@pytest.mark.parametrize(
    "workers, disabled, description",
    [
        (0, False, "consumed by another instance"),
        (0, True, "messages are discarded, training is disabled"),
        (2, True, "messages are discarded, training is disabled"),
        (2, False, "2 worker processes"),
        (1, False, "1 worker process"),
    ],
)
def test_describe_queue(workers: int, disabled: bool, description: str):
    assert main.describe_queue(workers, disabled) == description


def test_build_app_config_reads_version(environment: pytest.MonkeyPatch):
    with open("VERSION") as file:
        version = file.read().strip()

    assert main.build_app_config().appVersion == version


def test_build_search_config_reads_model_settings():
    with open("res/model_settings.json") as file:
        model_settings = json.load(file)

    search_config = main.build_search_config()

    assert search_config.BoostModelFolder == file_utils.strip_path(model_settings["BOOST_MODEL_FOLDER"])
    assert search_config.SuggestBoostModelFolder == file_utils.strip_path(model_settings["SUGGEST_BOOST_MODEL_FOLDER"])
    assert search_config.GlobalDefectTypeModelFolder == file_utils.strip_path(
        model_settings["GLOBAL_DEFECT_TYPE_MODEL_FOLDER"]
    )


DATASTORE_VARIABLES = [
    "DATASTORE_TYPE",
    "ANALYZER_BINSTORE_TYPE",
    "ANALYZER_BINARYSTORE_TYPE",
    "DATASTORE_ENDPOINT",
    "MINIO_SHORT_HOST",
    "MINIO_USE_TLS",
    "DATASTORE_REGION",
    "ANALYZER_BINSTORE_MINIO_REGION",
    "ANALYZER_BINARYSTORE_MINIO_REGION",
    "DATASTORE_DEFAULTBUCKETNAME",
    "DATASTORE_BUCKETPREFIX",
    "ANALYZER_BINSTORE_BUCKETPREFIX",
    "ANALYZER_BINARYSTORE_BUCKETPREFIX",
    "DATASTORE_BUCKETPOSTFIX",
    "DATASTORE_ACCESSKEY",
    "MINIO_ACCESS_KEY",
    "DATASTORE_SECRETKEY",
    "MINIO_SECRET_KEY",
    "DATASTORE_AZURE_ACCOUNTNAME",
    "DATASTORE_AZURE_ACCOUNTKEY",
    "DATASTORE_AZURE_ENDPOINT",
    "DATASTORE_AZURE_CONTAINER",
    "DATASTORE_GCS_BUCKET",
    "DATASTORE_GCS_CREDENTIALSPATH",
    "DATASTORE_GCS_ENDPOINT",
    "DATASTORE_OPENDAL_OPTIONS",
    "DATASTORE_PATH",
    "FILESYSTEM_DEFAULT_PATH",
]


@pytest.fixture
def datastore_environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in DATASTORE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def datastore_settings(app_config: ApplicationConfig) -> dict[str, Any]:
    return {
        "type": app_config.datastoreType,
        "endpoint": app_config.datastoreEndpoint,
        "region": app_config.datastoreRegion,
        "prefix": app_config.datastoreBucketPrefix,
        "postfix": app_config.datastoreBucketPostfix,
        "access_key": app_config.datastoreAccessKey,
        "secret_key": app_config.datastoreSecretKey,
        "path": app_config.filesystemDefaultPath,
    }


def deprecation(old: str, new: str) -> str:
    return f"'{old}' configuration variable is deprecated, use '{new}' instead."


def test_datastore_defaults(datastore_environment: pytest.MonkeyPatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        app_config = main.build_app_config()

    assert datastore_settings(app_config) == {
        "type": "filesystem",
        "endpoint": None,
        "region": None,
        "prefix": "prj-",
        "postfix": "",
        "access_key": None,
        "secret_key": None,
        "path": "storage",
    }


def test_datastore_new_variables_win_over_deprecated(datastore_environment: pytest.MonkeyPatch):
    new_values = {
        "DATASTORE_TYPE": "s3",
        "DATASTORE_ENDPOINT": "https://s3.example.com",
        "DATASTORE_REGION": "eu-west-1",
        "DATASTORE_BUCKETPREFIX": "new-",
        "DATASTORE_ACCESSKEY": "new-access",
        "DATASTORE_SECRETKEY": "new-secret",
        "DATASTORE_PATH": "/data/new",
    }
    old_values = {
        "ANALYZER_BINSTORE_TYPE": "minio",
        "ANALYZER_BINARYSTORE_TYPE": "minio",
        "MINIO_SHORT_HOST": "minio:9000",
        "MINIO_USE_TLS": "true",
        "ANALYZER_BINSTORE_MINIO_REGION": "old-region-1",
        "ANALYZER_BINARYSTORE_MINIO_REGION": "old-region-2",
        "ANALYZER_BINSTORE_BUCKETPREFIX": "old-1-",
        "ANALYZER_BINARYSTORE_BUCKETPREFIX": "old-2-",
        "MINIO_ACCESS_KEY": "old-access",
        "MINIO_SECRET_KEY": "old-secret",
        "FILESYSTEM_DEFAULT_PATH": "/data/old",
    }
    for name, value in {**new_values, **old_values}.items():
        datastore_environment.setenv(name, value)

    with pytest.warns(DeprecationWarning) as record:
        app_config = main.build_app_config()

    assert datastore_settings(app_config) == {
        "type": "s3",
        "endpoint": "https://s3.example.com",
        "region": "eu-west-1",
        "prefix": "new-",
        "postfix": "",
        "access_key": "new-access",
        "secret_key": "new-secret",
        "path": "/data/new",
    }
    assert [str(warning.message) for warning in record] == [
        deprecation("ANALYZER_BINSTORE_TYPE", "DATASTORE_TYPE"),
        deprecation("ANALYZER_BINARYSTORE_TYPE", "DATASTORE_TYPE"),
        deprecation("MINIO_SHORT_HOST", "DATASTORE_ENDPOINT"),
        deprecation("MINIO_USE_TLS", "DATASTORE_ENDPOINT"),
        deprecation("ANALYZER_BINSTORE_MINIO_REGION", "DATASTORE_REGION"),
        deprecation("ANALYZER_BINARYSTORE_MINIO_REGION", "DATASTORE_REGION"),
        deprecation("ANALYZER_BINSTORE_BUCKETPREFIX", "DATASTORE_BUCKETPREFIX"),
        deprecation("ANALYZER_BINARYSTORE_BUCKETPREFIX", "DATASTORE_BUCKETPREFIX"),
        deprecation("FILESYSTEM_DEFAULT_PATH", "DATASTORE_PATH"),
        deprecation("MINIO_ACCESS_KEY", "DATASTORE_ACCESSKEY"),
        deprecation("MINIO_SECRET_KEY", "DATASTORE_SECRETKEY"),
    ]


@pytest.mark.parametrize(
    "variables, expected",
    [
        ({"ANALYZER_BINSTORE_TYPE": "minio"}, {"type": "s3"}),
        ({"ANALYZER_BINARYSTORE_TYPE": "minio"}, {"type": "s3"}),
        ({"ANALYZER_BINSTORE_TYPE": "minio", "ANALYZER_BINARYSTORE_TYPE": "s3"}, {"type": "s3"}),
        ({"MINIO_SHORT_HOST": "minio:9000"}, {"endpoint": "http://minio:9000"}),
        ({"MINIO_SHORT_HOST": "minio:9000", "MINIO_USE_TLS": "true"}, {"endpoint": "https://minio:9000"}),
        ({"MINIO_USE_TLS": "true"}, {}),
        ({"ANALYZER_BINARYSTORE_MINIO_REGION": "region-2"}, {"region": "region-2"}),
        (
            {"ANALYZER_BINSTORE_MINIO_REGION": "region-1", "ANALYZER_BINARYSTORE_MINIO_REGION": "region-2"},
            {"region": "region-1"},
        ),
        ({"ANALYZER_BINARYSTORE_BUCKETPREFIX": "old-2-"}, {"prefix": "old-2-"}),
        (
            {"ANALYZER_BINSTORE_BUCKETPREFIX": "old-1-", "ANALYZER_BINARYSTORE_BUCKETPREFIX": "old-2-"},
            {"prefix": "old-1-"},
        ),
        (
            {"MINIO_ACCESS_KEY": "access", "MINIO_SECRET_KEY": "secret"},
            {"access_key": "access", "secret_key": "secret"},
        ),
        ({"FILESYSTEM_DEFAULT_PATH": "/data/old"}, {"path": "/data/old"}),
    ],
)
def test_datastore_deprecated_variables_are_used(
    datastore_environment: pytest.MonkeyPatch, variables: dict[str, str], expected: dict[str, Any]
):
    for name, value in variables.items():
        datastore_environment.setenv(name, value)

    with pytest.warns(DeprecationWarning):
        app_config = main.build_app_config()

    settings = datastore_settings(app_config)
    assert {name: settings[name] for name in expected} == expected


@pytest.mark.parametrize(
    "variables, prefix, default_bucket",
    [
        ({}, "prj-", "rp-bucket"),
        ({"DATASTORE_DEFAULTBUCKETNAME": "bucket"}, "bucket", "bucket"),
        ({"DATASTORE_DEFAULTBUCKETNAME": "bucket", "DATASTORE_BUCKETPREFIX": "prj-"}, "bucket/prj-", "bucket"),
        ({"DATASTORE_BUCKETPREFIX": "custom-"}, "custom-", "rp-bucket"),
        ({"DATASTORE_BUCKETPREFIX": "my-bucket/reportportal/prj-"}, "my-bucket/reportportal/prj-", "my-bucket"),
        ({"DATASTORE_BUCKETPREFIX": "my-bucket\\prj-"}, "my-bucket\\prj-", "my-bucket"),
    ],
)
def test_datastore_default_bucket_name(
    datastore_environment: pytest.MonkeyPatch, variables: dict[str, str], prefix: str, default_bucket: str
):
    for name, value in variables.items():
        datastore_environment.setenv(name, value)

    app_config = main.build_app_config()

    assert app_config.datastoreBucketPrefix == prefix
    assert app_config.datastoreDefaultBucketName == default_bucket


def test_datastore_bucket_postfix(datastore_environment: pytest.MonkeyPatch):
    datastore_environment.setenv("DATASTORE_BUCKETPOSTFIX", "-data")

    assert main.build_app_config().datastoreBucketPostfix == "-data"


@pytest.mark.parametrize(
    "datastore_type, endpoint, region",
    [
        ("filesystem", None, None),
        ("s3", None, None),
        ("s3-compatible", "http://minio:9000", "us-east-1"),
        ("aws-s3", None, "us-east-1"),
        ("azure", None, None),
        ("gcs", None, None),
    ],
)
def test_datastore_type_defaults(
    datastore_environment: pytest.MonkeyPatch, datastore_type: str, endpoint: str | None, region: str | None
):
    datastore_environment.setenv("DATASTORE_TYPE", datastore_type)

    app_config = main.build_app_config()

    assert app_config.datastoreEndpoint == endpoint
    assert app_config.datastoreRegion == region


def test_minio_datastore_type_is_s3_with_minio_defaults(datastore_environment: pytest.MonkeyPatch):
    datastore_environment.setenv("DATASTORE_TYPE", "minio")

    with pytest.warns(DeprecationWarning, match="'minio' datastore type is deprecated, use 's3' instead."):
        app_config = main.build_app_config()

    settings = datastore_settings(app_config)
    assert {name: settings[name] for name in ("type", "endpoint", "access_key", "secret_key")} == {
        "type": "s3",
        "endpoint": "http://minio:9000",
        "access_key": "minio",
        "secret_key": "minio123",
    }


def test_minio_datastore_type_keeps_configured_settings(datastore_environment: pytest.MonkeyPatch):
    datastore_environment.setenv("DATASTORE_TYPE", "minio")
    datastore_environment.setenv("DATASTORE_ENDPOINT", "https://storage.example.com")
    datastore_environment.setenv("DATASTORE_ACCESSKEY", "access")
    datastore_environment.setenv("DATASTORE_SECRETKEY", "secret")

    with pytest.warns(DeprecationWarning):
        app_config = main.build_app_config()

    settings = datastore_settings(app_config)
    assert {name: settings[name] for name in ("type", "endpoint", "access_key", "secret_key")} == {
        "type": "s3",
        "endpoint": "https://storage.example.com",
        "access_key": "access",
        "secret_key": "secret",
    }


@pytest.mark.parametrize("datastore_type", ["s3-compatible", "aws-s3"])
def test_datastore_type_defaults_do_not_override_settings(
    datastore_environment: pytest.MonkeyPatch, datastore_type: str
):
    datastore_environment.setenv("DATASTORE_TYPE", datastore_type)
    datastore_environment.setenv("DATASTORE_ENDPOINT", "https://s3.example.com")
    datastore_environment.setenv("DATASTORE_REGION", "eu-west-1")

    app_config = main.build_app_config()

    assert app_config.datastoreEndpoint == "https://s3.example.com"
    assert app_config.datastoreRegion == "eu-west-1"


def test_datastore_azure_and_gcs_settings(datastore_environment: pytest.MonkeyPatch):
    variables = {
        "DATASTORE_AZURE_ACCOUNTNAME": "account",
        "DATASTORE_AZURE_ACCOUNTKEY": "key",
        "DATASTORE_AZURE_ENDPOINT": "https://account.blob.core.windows.net",
        "DATASTORE_AZURE_CONTAINER": "container",
        "DATASTORE_GCS_BUCKET": "gcs-bucket",
        "DATASTORE_GCS_CREDENTIALSPATH": "/etc/gcs/key.json",
        "DATASTORE_GCS_ENDPOINT": "https://storage.example.com",
    }
    for name, value in variables.items():
        datastore_environment.setenv(name, value)

    app_config = main.build_app_config()

    assert app_config.datastoreAzureAccountName == "account"
    assert app_config.datastoreAzureAccountKey == "key"
    assert app_config.datastoreAzureEndpoint == "https://account.blob.core.windows.net"
    assert app_config.datastoreAzureContainer == "container"
    assert app_config.datastoreGcsBucket == "gcs-bucket"
    assert app_config.datastoreGcsCredentialsPath == "/etc/gcs/key.json"
    assert app_config.datastoreGcsEndpoint == "https://storage.example.com"


def test_datastore_azure_container_and_gcs_bucket_default_to_default_bucket(
    datastore_environment: pytest.MonkeyPatch,
):
    datastore_environment.setenv("DATASTORE_DEFAULTBUCKETNAME", "bucket")

    app_config = main.build_app_config()

    assert app_config.datastoreAzureContainer == "bucket"
    assert app_config.datastoreGcsBucket == "bucket"


def test_datastore_opendal_options(datastore_environment: pytest.MonkeyPatch):
    datastore_environment.setenv("DATASTORE_OPENDAL_OPTIONS", '{"enable_virtual_host_style": true, "root": "/data"}')

    assert main.build_app_config().datastoreOpendalOptions == {"enable_virtual_host_style": "true", "root": "/data"}


def test_datastore_opendal_options_invalid(datastore_environment: pytest.MonkeyPatch):
    datastore_environment.setenv("DATASTORE_OPENDAL_OPTIONS", "not a json")

    with pytest.raises(ValueError):
        main.build_app_config()


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, {}),
        ("", {}),
        ("  ", {}),
        ("{}", {}),
        ('{"endpoint": "http://localhost:9000"}', {"endpoint": "http://localhost:9000"}),
        ('{"enable_virtual_host_style": true, "retries": 3}', {"enable_virtual_host_style": "true", "retries": "3"}),
    ],
)
def test_parse_string_map(value, expected):
    assert main.parse_string_map(value) == expected


@pytest.mark.parametrize("value", ["not a json", '["a", "b"]', '"string"', "{"])
def test_parse_string_map_invalid(value):
    with pytest.raises(ValueError):
        main.parse_string_map(value)


DB_VARIABLES = ["RP_DB_TYPE", "RP_DB_HOST", "RP_DB_PORT", "RP_DB_USER", "RP_DB_PASS", "RP_DB_NAME", "RP_DB_SCHEMA"]


@pytest.fixture
def db_environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in DB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_db_defaults(db_environment: pytest.MonkeyPatch):
    app_config = main.build_app_config()

    assert app_config.dbType is DbType.OPENSEARCH
    assert app_config.dbHost == "postgres"
    assert app_config.dbPort == 5432
    assert app_config.dbUser == "rpuser"
    assert app_config.dbPassword == ""
    assert app_config.dbName == "reportportal"
    assert app_config.dbSchema == "analyzer"


def test_db_variables(db_environment: pytest.MonkeyPatch):
    db_environment.setenv("RP_DB_TYPE", " PostgreSQL ")
    db_environment.setenv("RP_DB_HOST", "db.local")
    db_environment.setenv("RP_DB_PORT", "15432")
    db_environment.setenv("RP_DB_USER", "analyzer_user")
    db_environment.setenv("RP_DB_PASS", "secret")
    db_environment.setenv("RP_DB_NAME", "rp")
    db_environment.setenv("RP_DB_SCHEMA", "aa")

    app_config = main.build_app_config()

    assert app_config.dbType is DbType.POSTGRESQL
    assert app_config.dbHost == "db.local"
    assert app_config.dbPort == 15432
    assert app_config.dbUser == "analyzer_user"
    assert app_config.dbPassword == "secret"
    assert app_config.dbName == "rp"
    assert app_config.dbSchema == "aa"


@pytest.mark.parametrize("db_type, boost", [(None, 10.0), ("opensearch", 10.0), ("postgresql", 4.0)])
def test_manual_analysis_boost_default_depends_on_db_type(
    db_environment: pytest.MonkeyPatch, db_type: str | None, boost: float
):
    db_environment.delenv("ES_BOOST_MA", raising=False)
    if db_type:
        db_environment.setenv("RP_DB_TYPE", db_type)

    assert main.build_search_config().BoostMA == boost


def test_manual_analysis_boost_variable_wins_over_db_type_default(db_environment: pytest.MonkeyPatch):
    db_environment.setenv("RP_DB_TYPE", "postgresql")
    db_environment.setenv("ES_BOOST_MA", "7.5")

    assert main.build_search_config().BoostMA == 7.5


def test_db_type_unsupported(db_environment: pytest.MonkeyPatch):
    db_environment.setenv("RP_DB_TYPE", "mysql")

    with pytest.raises(ValueError, match="opensearch, postgresql"):
        main.build_app_config()
