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

Engines use the asyncpg driver and are bound to the event loop they are used on, so they are kept per loop: a worker
process runs one loop for its whole life, tests run one loop per test.

The module must stay light, the coordinator process imports it for the health check: only SQLAlchemy is imported at the
module level.
"""

import asyncio
import weakref
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig

LOGGER = logging.getLogger("analyzerApp.pgClient")

DRIVER_NAME = "postgresql+asyncpg"
APPLICATION_NAME = "rp-analyzer"
# Settings of the analyzer's sessions: its statements are index lookups, JIT compilation only adds to their time
SERVER_SETTINGS: dict[str, str] = {"application_name": APPLICATION_NAME, "jit": "off"}
HEALTH_CHECK_TIMEOUT = 10
POOL_SIZE = 2
"""Connections kept per process: the database is shared with ReportPortal's service-api, the analyzer must not
take more connections than it needs."""
CLUSTER_CONNECTIONS = POOL_SIZE
"""Number of connections the cluster queries of a batch run on at once, no more than the pool keeps."""
PREPARED_STATEMENT_CACHE_SIZE = 10
"""Prepared statements kept per connection. The server keeps a plan for each of them: with the default of 100 a
server process grew to 170 MB of its own memory, with 10 it stays at 65 MB at the same speed."""
POOL_MAX_OVERFLOW = 2
POOL_RECYCLE_SECONDS = 1800
SCHEMA_LOCK_ID = 0x5250_4141_5343_4D41
"""Advisory lock taken while the schema is created, so analyzer instances and workers do not race."""

EngineKey = tuple[str, int, str, str, str, str]


@dataclass
class _LoopEngines:
    """Engines of one event loop, an engine can not be used on another loop."""

    engines: dict[EngineKey, AsyncEngine] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_LOOP_ENGINES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopEngines]" = weakref.WeakKeyDictionary()
# The schema is created in the database, once per process is enough whatever loop created it
_READY_SCHEMAS: set[EngineKey] = set()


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
) -> AsyncEngine:
    """Create a new engine for the analyzer schema.

    Tables are declared in `app.db.pg_schema.SCHEMA_PLACEHOLDER` schema, the engine maps it to the configured one.

    :param app_config: Application configuration
    :param timeout: Timeout in seconds of connecting and of every statement, no timeout if not set
    :param pool_size: Number of connections kept in the pool
    :return: SQLAlchemy engine
    """
    # Imported here, so the mapping and its date utilities are not loaded until a database is created
    from app.db.pg_schema import SCHEMA_PLACEHOLDER

    connect_args: dict[str, object] = {
        "server_settings": dict(SERVER_SETTINGS),
        "prepared_statement_cache_size": PREPARED_STATEMENT_CACHE_SIZE,
    }
    if timeout is not None:
        connect_args["timeout"] = timeout
        connect_args["command_timeout"] = timeout
    return create_async_engine(
        build_url(app_config),
        pool_size=pool_size,
        max_overflow=POOL_MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_SECONDS,
        connect_args=connect_args,
        execution_options={"schema_translate_map": {SCHEMA_PLACEHOLDER: app_config.dbSchema}},
    )


def _get_engine_key(app_config: ApplicationConfig) -> EngineKey:
    return (
        app_config.dbHost,
        app_config.dbPort,
        app_config.dbUser,
        app_config.dbPassword,
        app_config.dbName,
        app_config.dbSchema,
    )


def _quote(connection: AsyncConnection, identifier: str) -> str:
    return connection.dialect.identifier_preparer.quote_identifier(identifier)


async def _exists(connection: AsyncConnection, query: str, schema: str, name: str) -> bool:
    result = await connection.execute(text(query), {"schema": schema, "name": name})
    return result.first() is not None


async def _create_text_search_config(connection: AsyncConnection, schema: str) -> None:
    """Create the text search dictionary and configuration of the schema, if they do not exist.

    :param connection: Connection in the transaction which creates the schema
    :param schema: The schema name
    """
    # Imported here to keep the module light
    from app.db.pg_schema import TEXT_SEARCH_CONFIG, TEXT_SEARCH_DICTIONARY

    quoted_schema = _quote(connection, schema)
    dictionary = f"{quoted_schema}.{_quote(connection, TEXT_SEARCH_DICTIONARY)}"
    config = f"{quoted_schema}.{_quote(connection, TEXT_SEARCH_CONFIG)}"
    if not await _exists(
        connection,
        "SELECT 1 FROM pg_catalog.pg_ts_dict d JOIN pg_catalog.pg_namespace n ON n.oid = d.dictnamespace "
        "WHERE n.nspname = :schema AND d.dictname = :name",
        schema,
        TEXT_SEARCH_DICTIONARY,
    ):
        await connection.execute(
            text(f"CREATE TEXT SEARCH DICTIONARY {dictionary} (TEMPLATE = pg_catalog.simple, STOPWORDS = english)")
        )
    if not await _exists(
        connection,
        "SELECT 1 FROM pg_catalog.pg_ts_config c JOIN pg_catalog.pg_namespace n ON n.oid = c.cfgnamespace "
        "WHERE n.nspname = :schema AND c.cfgname = :name",
        schema,
        TEXT_SEARCH_CONFIG,
    ):
        await connection.execute(text(f"CREATE TEXT SEARCH CONFIGURATION {config} (COPY = pg_catalog.simple)"))
        await connection.execute(
            text(f"ALTER TEXT SEARCH CONFIGURATION {config} ALTER MAPPING REPLACE pg_catalog.simple WITH {dictionary}")
        )


async def create_schema(engine: AsyncEngine, schema: str) -> None:
    """Create the analyzer schema with its text search configuration and tables, if they do not exist.

    Everything is created in one transaction under an advisory lock, so concurrent workers do not race.

    :param engine: Engine of the analyzer schema
    :param schema: The schema name
    """
    # Imported here to keep the module light
    from app.db.pg_schema import Base

    async with engine.begin() as connection:
        await connection.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": SCHEMA_LOCK_ID})
        quoted_schema = _quote(connection, schema)
        await connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quoted_schema}"))
        # Composite GIN indices of the project ID and text search columns. The extension is installed in the default
        # schema: it is shared by the database, and dropping the analyzer schema must not drop indices of others.
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gin"))
        # The text search configuration of generated columns is resolved under the search path at the table creation
        await connection.execute(text(f"SET LOCAL search_path TO {quoted_schema}, pg_catalog"))
        await _create_text_search_config(connection, schema)
        await connection.run_sync(Base.metadata.create_all, checkfirst=True)
    LOGGER.info(f"PostgreSQL schema '{schema}' is ready")


def _loop_engines() -> _LoopEngines:
    loop = asyncio.get_running_loop()
    loop_engines = _LOOP_ENGINES.get(loop)
    if loop_engines is None:
        loop_engines = _LoopEngines()
        _LOOP_ENGINES[loop] = loop_engines
    return loop_engines


async def get_engine(app_config: ApplicationConfig) -> AsyncEngine:
    """Get the engine of the configured database on the running loop, its schema is created on the first call.

    Engines are kept per loop and per database, so all data access objects of a worker process share one pool.

    :param app_config: Application configuration
    :return: SQLAlchemy engine
    """
    key = _get_engine_key(app_config)
    loop_engines = _loop_engines()
    async with loop_engines.lock:
        engine = loop_engines.engines.get(key)
        if engine is None:
            engine = create_pg_engine(app_config)
            loop_engines.engines[key] = engine
        if key not in _READY_SCHEMAS:
            await create_schema(engine, app_config.dbSchema)
            _READY_SCHEMAS.add(key)
    return engine


async def dispose_engine(app_config: ApplicationConfig) -> None:
    """Close the connections of the engine of the configured database on the running loop, if there is one.

    :param app_config: Application configuration
    """
    loop_engines = _LOOP_ENGINES.get(asyncio.get_running_loop())
    if loop_engines is None:
        return
    async with loop_engines.lock:
        engine = loop_engines.engines.pop(_get_engine_key(app_config), None)
    if engine is not None:
        await engine.dispose()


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
    """Checks that PostgreSQL accepts queries, with its own engine which gives up after `HEALTH_CHECK_TIMEOUT`.

    The checker runs on the loop of the coordinator, its engine is bound to that loop.
    """

    _engine: AsyncEngine

    def __init__(self, app_config: ApplicationConfig, engine: Optional[AsyncEngine] = None) -> None:
        """Create the checker.

        :param app_config: Application configuration
        :param engine: Optional engine for tests, a new one with a timeout is created by default
        """
        self._engine = engine or create_pg_engine(app_config, timeout=HEALTH_CHECK_TIMEOUT, pool_size=1)

    async def is_healthy(self) -> bool:
        """Run a trivial query.

        :return: True if the query succeeded
        """
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.error(f"PostgreSQL is not healthy: {exc}")
            return False

    async def aclose(self) -> None:
        """Close the connections of the checker."""
        await self._engine.dispose()
