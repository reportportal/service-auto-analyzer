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

"""Creation of the data access of the configured database, see `ApplicationConfig.dbType`.

Implementations are imported only when they are created: the module is light, and the database client libraries of
the type which is not used are not loaded.
"""

from typing import Callable, Optional

from app.commons.model.launch_objects import ApplicationConfig, DbType, SearchConfig
from app.db.db_access import DbAccess


def create_os_db_access(app_config: ApplicationConfig, search_cfg: Optional[SearchConfig] = None) -> DbAccess:
    from app.db.os_db_access import OsDbAccess

    return OsDbAccess(app_config, search_cfg)


def create_pg_db_access(app_config: ApplicationConfig, search_cfg: Optional[SearchConfig] = None) -> DbAccess:
    from app.db.pg_db_access import PgDbAccess

    return PgDbAccess(app_config, search_cfg)


DB_ACCESS_FACTORIES: dict[DbType, Callable[[ApplicationConfig, Optional[SearchConfig]], DbAccess]] = {
    DbType.OPENSEARCH: create_os_db_access,
    DbType.POSTGRESQL: create_pg_db_access,
}


def create_db_access(app_config: ApplicationConfig, search_cfg: Optional[SearchConfig] = None) -> DbAccess:
    """Create the data access of the configured database.

    :param app_config: Application configuration
    :param search_cfg: Search configuration; defaults are used if not provided, which is enough for writes and deletes
                       only
    :return: The data access
    :raises ValueError: If the database type is not supported
    """
    factory = DB_ACCESS_FACTORIES.get(app_config.dbType)
    if factory is None:
        raise ValueError(
            f'Database "{app_config.dbType}" is not supported, possible types are: '
            + ", ".join(db_type.value for db_type in DB_ACCESS_FACTORIES)
        )
    return factory(app_config, search_cfg)
