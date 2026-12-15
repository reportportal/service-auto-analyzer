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

import os
from typing import Any, Callable

from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig
from app.storage.filesystem_client import FilesystemSaver
from app.storage.opendal_client import DATASTORE_TYPES as OPENDAL_DATASTORE_TYPES
from app.storage.opendal_client import OpenDalClient
from app.storage.s3_client import S3Client
from app.storage.storage import Storage

logger = logging.getLogger("analyzerApp.objectSaver")


def create_filesystem_client(app_config: ApplicationConfig) -> Storage:
    return FilesystemSaver(app_config)


def create_s3_client(app_config: ApplicationConfig) -> Storage:
    return S3Client(app_config)


def create_opendal_client(app_config: ApplicationConfig) -> Storage:
    return OpenDalClient(app_config)


STORAGE_FACTORIES: dict[str, Callable[[ApplicationConfig], Storage]] = {
    "filesystem": create_filesystem_client,
    "s3": create_s3_client,
    **{datastore_type: create_opendal_client for datastore_type in OPENDAL_DATASTORE_TYPES},
}

_STORAGES: dict[str, Storage] = {}
"""Storages of the process by their configuration: object savers share the clients and their connections."""


def _get_storage_key(app_config: ApplicationConfig) -> str:
    fields = {name for name in type(app_config).model_fields if name.startswith(("datastore", "filesystem"))}
    return app_config.model_dump_json(include=fields)


def get_storage(app_config: ApplicationConfig) -> Storage:
    """Get the storage of the configuration, shared by the process.

    :param app_config: Application configuration
    :return: The storage
    :raises ValueError: if the datastore type is not supported
    """
    if app_config.datastoreType not in STORAGE_FACTORIES:
        raise ValueError(
            f'Storage "{app_config.datastoreType}" is not supported, possible types are: '
            + str(STORAGE_FACTORIES.keys())
        )
    key = _get_storage_key(app_config)
    storage = _STORAGES.get(key)
    if storage is None:
        storage = STORAGE_FACTORIES[app_config.datastoreType](app_config)
        _STORAGES[key] = storage
    return storage


async def close_storages() -> None:
    """Release the connections of all storages of the process, on the loop they were used on."""
    storages = list(_STORAGES.values())
    _STORAGES.clear()
    for storage in storages:
        try:
            await storage.aclose()
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Failed to close a storage", exc_info=exc)


class ObjectSaver:
    storage: Storage
    project_id: str | int | None = None
    path: str

    def __init__(
        self, app_config: ApplicationConfig, project_id: str | int | None = None, path: str | None = None
    ) -> None:
        self.project_id = project_id
        self.path = path or ""
        self.storage = get_storage(app_config)

    def get_project_id(self, project_id: str | int | None) -> str:
        if project_id is not None:
            return str(project_id)
        if self.project_id is not None:
            return str(self.project_id)
        return ""

    def get_object_name(self, object_names: str) -> str:
        return os.path.join(self.path, object_names)

    async def remove_project_objects(self, object_names: list[str], project_id: str | int | None = None) -> None:
        await self.storage.remove_project_objects(
            self.get_project_id(project_id), [self.get_object_name(n) for n in object_names]
        )

    async def put_project_object(
        self, data: Any, object_name: str, project_id: str | int | None = None, using_json: bool = False
    ) -> None:
        await self.storage.put_project_object(
            data, self.get_project_id(project_id), self.get_object_name(object_name), using_json=using_json
        )

    async def get_project_object(
        self, object_name: str, project_id: str | int | None = None, using_json: bool = False
    ) -> Any:
        return await self.storage.get_project_object(
            self.get_project_id(project_id), self.get_object_name(object_name), using_json=using_json
        )

    async def does_object_exists(self, object_name: str, project_id: str | int | None = None) -> bool:
        return await self.storage.does_object_exists(
            self.get_project_id(project_id), self.get_object_name(object_name)
        )

    async def get_folder_objects(self, folder: str, project_id: str | int | None = None) -> list[str]:
        return await self.storage.get_folder_objects(self.get_project_id(project_id), self.get_object_name(folder))

    async def remove_folder_objects(self, folder: str, project_id: str | int | None = None) -> bool:
        return await self.storage.remove_folder_objects(self.get_project_id(project_id), self.get_object_name(folder))
