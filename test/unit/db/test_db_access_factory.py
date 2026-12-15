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

from unittest import mock

import pytest

from app.commons.model.launch_objects import ApplicationConfig, DbType, SearchConfig
from app.db import db_access_factory, pg_client
from app.db.db_access_factory import create_db_access
from app.db.os_db_access import OsDbAccess
from app.db.pg_db_access import PgDbAccess


def test_create_opensearch_db_access():
    search_cfg = SearchConfig(BoostLaunch=3.0)

    db_access = create_db_access(
        ApplicationConfig(dbType=DbType.OPENSEARCH, esHost="http://localhost:9200"), search_cfg
    )

    assert isinstance(db_access, OsDbAccess)
    assert db_access.search_cfg is search_cfg


def test_create_postgresql_db_access_does_not_connect(monkeypatch: pytest.MonkeyPatch):
    get_engine = mock.Mock()
    monkeypatch.setattr(pg_client, "get_engine", get_engine)

    db_access = create_db_access(ApplicationConfig(dbType=DbType.POSTGRESQL, dbSchema="aa"))

    assert isinstance(db_access, PgDbAccess)
    assert db_access.text_search_config == '"aa".standard_english'
    get_engine.assert_not_called()


def test_create_unsupported_db_access(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(db_access_factory, "DB_ACCESS_FACTORIES", {DbType.OPENSEARCH: mock.Mock()})

    with pytest.raises(ValueError, match="possible types are: opensearch"):
        create_db_access(ApplicationConfig(dbType=DbType.POSTGRESQL))
