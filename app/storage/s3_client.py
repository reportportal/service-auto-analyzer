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

"""Amazon S3 and S3 compatible storage, with the asynchronous aiobotocore client."""

import asyncio
from contextlib import AsyncExitStack
from typing import Any, AsyncIterator, Optional, TypedDict

from aiobotocore.session import get_session
from botocore.exceptions import BotoCoreError, ClientError

from app.commons import logging
from app.commons.model.launch_objects import ApplicationConfig
from app.storage.blob_storage import PATH_SEPARATOR, BlobStorage

LOGGER = logging.getLogger("analyzerApp.s3Client")


class _AwsOption(TypedDict, total=False):
    region_name: Optional[str]
    aws_access_key_id: Optional[str]
    aws_secret_access_key: Optional[str]
    endpoint_url: Optional[str]


class S3Client(BlobStorage):
    """Storage in S3 buckets, a bucket per project.

    The client opens its connections on the first request, on the running event loop, and is bound to that loop: a
    worker process runs one loop for its whole life.
    """

    region: str
    _options: _AwsOption
    _exit_stack: Optional[AsyncExitStack]
    _client: Any
    _client_loop: Optional[asyncio.AbstractEventLoop]

    def __init__(self, app_config: ApplicationConfig) -> None:
        super().__init__(app_config)
        self.region = app_config.datastoreRegion or "us-east-1"

        options: _AwsOption = {"region_name": self.region}
        # Only set credentials if explicitly provided, otherwise botocore will use:
        # - IAM roles on EC2 instances
        # - Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
        # - AWS credentials file (~/.aws/credentials)
        # - IAM roles for ECS tasks
        if app_config.datastoreAccessKey and app_config.datastoreSecretKey:
            options["aws_access_key_id"] = app_config.datastoreAccessKey
            options["aws_secret_access_key"] = app_config.datastoreSecretKey

        # An endpoint for S3 compatible services, such as MinIO, or for local testing
        if app_config.datastoreEndpoint:
            options["endpoint_url"] = app_config.datastoreEndpoint
        self._options = options
        self._exit_stack = None
        self._client = None
        self._client_loop = None
        LOGGER.debug(f"S3 client initialized with region {self.region}")

    async def _get_client(self) -> Any:
        """Get the client of the running loop, it is opened on the first call."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            # A client of another loop can not be used, nor closed, on this one
            exit_stack = AsyncExitStack()
            self._client = await exit_stack.enter_async_context(get_session().create_client("s3", **self._options))
            self._exit_stack = exit_stack
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        exit_stack = self._exit_stack
        if exit_stack is not None and self._client_loop is asyncio.get_running_loop():
            self._exit_stack = None
            self._client = None
            self._client_loop = None
            await exit_stack.aclose()

    async def _paginate_objects(self, bucket_name: str, prefix: str, recursive: bool = True) -> AsyncIterator[str]:
        """Paginate through S3 object keys with a given prefix.

        :param bucket_name: Name of the S3 bucket
        :param prefix: Prefix to filter objects
        :param recursive: If `False`, list only direct children of the prefix: keys of the objects which lie
            directly in the folder and prefixes of nested folders (with a trailing separator)
        :return: Async iterator of S3 object keys from the paginated results
        """
        client = await self._get_client()
        paginator = client.get_paginator("list_objects_v2")
        pagination_params = {"Bucket": bucket_name, "Prefix": prefix}
        if not recursive:
            pagination_params["Delimiter"] = PATH_SEPARATOR
        async for page in paginator.paginate(**pagination_params):
            for common_prefix in page.get("CommonPrefixes", []):
                yield common_prefix["Prefix"]
            for obj in page.get("Contents", []):
                yield obj["Key"]

    async def _bucket_exists(self, bucket_name: str) -> bool:
        client = await self._get_client()
        try:
            await client.head_bucket(Bucket=bucket_name)
        except ClientError:
            return False
        return True

    async def remove_project_objects(self, bucket: str, object_names: list[str]) -> None:
        bucket_name = self.get_bucket(bucket)
        if not await self._bucket_exists(bucket_name):
            return

        client = await self._get_client()
        for object_name in object_names:
            path = self.get_path(object_name, bucket_name, bucket)
            try:
                await client.delete_object(Bucket=bucket_name, Key=path)
            except ClientError as e:
                LOGGER.warning(f"Failed to delete object {path} from bucket {bucket_name}: {e}")

    async def _create_bucket(self, bucket_name: str) -> None:
        LOGGER.debug(f"Creating S3 bucket {bucket_name}")
        client = await self._get_client()
        try:
            bucket_config = {}
            if self.region != "us-east-1":
                # us-east-1 doesn't accept LocationConstraint
                bucket_config["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
            await client.create_bucket(Bucket=bucket_name, **bucket_config)
            LOGGER.debug(f"Created S3 bucket {bucket_name}")
        except ClientError as e:
            if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
                raise

    async def put_project_object(self, data: Any, bucket: str, object_name: str, using_json: bool = False) -> None:
        bucket_name = self.get_bucket(bucket)
        path = self.get_path(object_name, bucket_name, bucket)
        client = await self._get_client()

        # Create bucket if it doesn't exist
        if bucket_name:
            try:
                await client.head_bucket(Bucket=bucket_name)
            except ClientError as e:
                if e.response["Error"]["Code"] != "404":
                    raise e
                await self._create_bucket(bucket_name)

        data_to_save, content_type = self.serialize_data(data, using_json)
        response = await client.put_object(
            Bucket=bucket_name,
            Key=path,
            Body=data_to_save,
            ContentType=content_type,
        )
        etag = response.get("ETag", "")
        LOGGER.debug(f'Saved into bucket "{bucket_name}" with path "{path}", etag "{etag}": {data}')

    async def get_project_object(self, bucket: str, object_name: str, using_json: bool = False) -> object | None:
        bucket_name = self.get_bucket(bucket)
        path = self.get_path(object_name, bucket_name, bucket)
        client = await self._get_client()
        try:
            response = await client.get_object(Bucket=bucket_name, Key=path)
            async with response["Body"] as stream:
                data = await stream.read()
        except (BotoCoreError, ClientError) as exc:
            raise ValueError(f'Unable to get file in bucket "{bucket_name}" with path "{path}"', exc)
        return self.deserialize_data(data, using_json)

    async def does_object_exists(self, bucket: str, object_name: str) -> bool:
        bucket_name = self.get_bucket(bucket)
        path = self.get_path(object_name, bucket_name, bucket)

        if bucket_name and not await self._bucket_exists(bucket_name):
            return False

        client = await self._get_client()
        try:
            await client.head_object(Bucket=bucket_name, Key=path)
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise e
        return True

    async def get_folder_objects(self, bucket: str, folder: str) -> list[str]:
        bucket_name = self.get_bucket(bucket)
        path = self.get_path(folder, bucket_name, bucket)

        if bucket_name and not await self._bucket_exists(bucket_name):
            return []

        object_names = set()
        prefix = self.get_prefix(path)

        try:
            async for key in self._paginate_objects(bucket_name, prefix, recursive=False):
                object_names.add(self.extract_object_name(key, folder, path))
        except ClientError as e:
            LOGGER.warning(f"Failed to list objects in bucket {bucket_name} with prefix {prefix}: {e}")
            return []

        return sorted(object_names)

    async def remove_folder_objects(self, bucket: str, folder: str) -> bool:
        bucket_name = self.get_bucket(bucket)
        path = self.get_path(folder, bucket_name, bucket)

        if bucket_name and not await self._bucket_exists(bucket_name):
            return False

        result = False
        prefix = self.get_prefix(path)
        client = await self._get_client()

        try:
            async for key in self._paginate_objects(bucket_name, prefix):
                await client.delete_object(Bucket=bucket_name, Key=key)
                result = True
        except ClientError as e:
            LOGGER.warning(f"Failed to remove folder objects in bucket {bucket_name} with prefix {prefix}: {e}")
            return False

        return result
