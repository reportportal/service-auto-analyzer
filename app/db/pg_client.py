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

"""PostgreSQL connection of the analyzer: engine creation, health check and ownership of the analyzer schema.

The analyzer is responsible for its own schema, as it is for OpenSearch indices: the schema, its text search
configuration and tables are created on the first use if they do not exist.

The module must stay light, the coordinator process imports it for the health check: only SQLAlchemy is imported at the
module level.
"""

from threading import Lock
from typing import Optional

from sqlalchemy import URL, Connection, Engine, create_engine, text

from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig

LOGGER = logging.getLogger("analyzerApp.pgClient")

DRIVER_NAME = "postgresql+pg8000"
APPLICATION_NAME = "rp-analyzer"
HEALTH_CHECK_TIMEOUT = 10
POOL_SIZE = 2
POOL_MAX_OVERFLOW = 2
POOL_RECYCLE_SECONDS = 1800
SCHEMA_LOCK_ID = 0x5250_4141_5343_4D41
"""Advisory lock taken while the schema is created, so analyzer instances and workers do not race."""

_ENGINES: dict[tuple[str, int, str, str, str, str], Engine] = {}
_READY_SCHEMAS: set[tuple[str, int, str, str, str, str]] = set()
_LOCK = Lock()


def build_url(app_config: ApplicationConfig) -> URL:
    """Build the database URL, the password is kept out of the string representation.

    :param app_config: Application configuration
    :return: SQLAlchemy URL
    """
    return URL.create(
        DRIVER_NAME,
        username=app_config.dbUser or None,
        password=app_config.dbPassword or None,
        host=app_config.dbHost,
        port=app_config.dbPort,
        database=app_config.dbName,
    )


def create_pg_engine(
    app_config: ApplicationConfig, timeout: Optional[int] = None, pool_size: int = POOL_SIZE
) -> Engine:
    """Create a new engine for the analyzer schema.

    Tables are declared in `app.db.pg_schema.SCHEMA_PLACEHOLDER` schema, the engine maps it to the configured one.

    :param app_config: Application configuration
    :param timeout: Socket timeout in seconds for every operation, no timeout if not set
    :param pool_size: Number of connections kept in the pool
    :return: SQLAlchemy engine
    """
    # Imported here, so the mapping and its date utilities are not loaded until a database is created
    from app.db.pg_schema import SCHEMA_PLACEHOLDER

    connect_args: dict[str, object] = {"application_name": APPLICATION_NAME}
    if timeout is not None:
        connect_args["timeout"] = timeout
    return create_engine(
        build_url(app_config),
        pool_size=pool_size,
        max_overflow=POOL_MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_SECONDS,
        connect_args=connect_args,
        execution_options={"schema_translate_map": {SCHEMA_PLACEHOLDER: app_config.dbSchema}},
    )


def _get_engine_key(app_config: ApplicationConfig) -> tuple[str, int, str, str, str, str]:
    return (
        app_config.dbHost,
        app_config.dbPort,
        app_config.dbUser,
        app_config.dbPassword,
        app_config.dbName,
        app_config.dbSchema,
    )


def _quote(connection: Connection, identifier: str) -> str:
    return connection.dialect.identifier_preparer.quote_identifier(identifier)


def _exists(connection: Connection, query: str, schema: str, name: str) -> bool:
    return connection.execute(text(query), {"schema": schema, "name": name}).first() is not None


def _create_text_search_config(connection: Connection, schema: str) -> None:
    """Create the text search dictionary and configuration of the schema, if they do not exist.

    :param connection: Connection in the transaction which creates the schema
    :param schema: The schema name
    """
    # Imported here to keep the module light
    from app.db.pg_schema import TEXT_SEARCH_CONFIG, TEXT_SEARCH_DICTIONARY

    quoted_schema = _quote(connection, schema)
    dictionary = f"{quoted_schema}.{_quote(connection, TEXT_SEARCH_DICTIONARY)}"
    config = f"{quoted_schema}.{_quote(connection, TEXT_SEARCH_CONFIG)}"
    if not _exists(
        connection,
        "SELECT 1 FROM pg_catalog.pg_ts_dict d JOIN pg_catalog.pg_namespace n ON n.oid = d.dictnamespace "
        "WHERE n.nspname = :schema AND d.dictname = :name",
        schema,
        TEXT_SEARCH_DICTIONARY,
    ):
        connection.execute(
            text(f"CREATE TEXT SEARCH DICTIONARY {dictionary} (TEMPLATE = pg_catalog.simple, STOPWORDS = english)")
        )
    if not _exists(
        connection,
        "SELECT 1 FROM pg_catalog.pg_ts_config c JOIN pg_catalog.pg_namespace n ON n.oid = c.cfgnamespace "
        "WHERE n.nspname = :schema AND c.cfgname = :name",
        schema,
        TEXT_SEARCH_CONFIG,
    ):
        connection.execute(text(f"CREATE TEXT SEARCH CONFIGURATION {config} (COPY = pg_catalog.simple)"))
        connection.execute(
            text(f"ALTER TEXT SEARCH CONFIGURATION {config} ALTER MAPPING REPLACE pg_catalog.simple WITH {dictionary}")
        )


def create_schema(engine: Engine, schema: str) -> None:
    """Create the analyzer schema with its text search configuration and tables, if they do not exist.

    Everything is created in one transaction under an advisory lock, so concurrent workers do not race.

    :param engine: Engine of the analyzer schema
    :param schema: The schema name
    """
    # Imported here to keep the module light
    from app.db.pg_schema import Base

    with engine.begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": SCHEMA_LOCK_ID})
        quoted_schema = _quote(connection, schema)
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quoted_schema}"))
        # Composite GIN indices of the project ID and text search columns. The extension is installed in the default
        # schema: it is shared by the database, and dropping the analyzer schema must not drop indices of others.
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gin"))
        # The text search configuration of generated columns is resolved under the search path at the table creation
        connection.execute(text(f"SET LOCAL search_path TO {quoted_schema}, pg_catalog"))
        _create_text_search_config(connection, schema)
        Base.metadata.create_all(connection, checkfirst=True)
    LOGGER.info(f"PostgreSQL schema '{schema}' is ready")


def get_engine(app_config: ApplicationConfig) -> Engine:
    """Get the engine of the configured database, its schema is created on the first call.

    Engines are kept per process and per database, so all data access objects of a process share one pool.

    :param app_config: Application configuration
    :return: SQLAlchemy engine
    """
    key = _get_engine_key(app_config)
    with _LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            engine = create_pg_engine(app_config)
            _ENGINES[key] = engine
        if key not in _READY_SCHEMAS:
            create_schema(engine, app_config.dbSchema)
            _READY_SCHEMAS.add(key)
    return engine


def get_text_search_config(app_config: ApplicationConfig) -> str:
    """Get the schema qualified name of the text search configuration, to pass it as a `regconfig` value.

    :param app_config: Application configuration
    :return: The configuration name
    """
    # Imported here to keep the module light
    from app.db.pg_schema import TEXT_SEARCH_CONFIG

    schema = app_config.dbSchema.replace('"', '""')
    return f'"{schema}".{TEXT_SEARCH_CONFIG}'


class PgHealthChecker:
    """Checks that PostgreSQL accepts queries, with its own engine which gives up after `HEALTH_CHECK_TIMEOUT`."""

    _engine: Engine

    def __init__(self, app_config: ApplicationConfig, engine: Optional[Engine] = None) -> None:
        """Create the checker.

        :param app_config: Application configuration
        :param engine: Optional engine for tests, a new one with a timeout is created by default
        """
        self._engine = engine or create_pg_engine(app_config, timeout=HEALTH_CHECK_TIMEOUT, pool_size=1)

    def is_healthy(self) -> bool:
        """Run a trivial query.

        :return: True if the query succeeded
        """
        try:
            with self._engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.error(f"PostgreSQL is not healthy: {exc}")
            return False
