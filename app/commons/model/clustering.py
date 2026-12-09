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

"""Clustering data model."""

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel

from app.commons.model.launch_objects import Launch
from app.commons.model.test_item_index import ClusterLogData, LogData, MergedLogData


@dataclass
class ClusterLog:
    """Log entry for clustering: a single log entry or a merged small log entry."""

    test_item_id: str
    message: str
    data: ClusterLogData
    log_ids: list[str]
    launch_id: Optional[str] = None
    merged: bool = False
    # Source of the cluster message, numbers are kept here and removed later according to `cleanNumbers`
    whole_message: str = ""

    @classmethod
    def create(
        cls,
        test_item_id: str,
        message: str,
        data: ClusterLogData,
        launch_id: Optional[str] = None,
        whole_message: Optional[str] = None,
    ) -> "ClusterLog":
        """Create a log entry for clustering from a single or a merged log entry.

        :param test_item_id: Identifier of the Test Item the log entry belongs to
        :param message: Message prepared for clustering
        :param data: Single (`LogData`) or merged (`MergedLogData`) log entry
        :param launch_id: Identifier of the Launch the log entry belongs to
        :param whole_message: Source of the cluster message, `data.whole_message` is used if not specified
        :return: Log entry for clustering
        """
        if whole_message is None:
            whole_message = data.whole_message or ""
        if isinstance(data, MergedLogData):
            return cls(
                test_item_id,
                message,
                data,
                list(data.log_ids),
                launch_id=launch_id,
                merged=True,
                whole_message=whole_message,
            )
        if isinstance(data, LogData):
            return cls(test_item_id, message, data, [data.log_id], launch_id=launch_id, whole_message=whole_message)
        raise ValueError(f"Unsupported log data type: {type(data).__name__}")


class LaunchInfoForClustering(BaseModel):
    launch: Launch
    project: int
    forUpdate: bool = False
    numberOfLogLines: int
    cleanNumbers: bool = False


class ClusterInfo(BaseModel):
    clusterId: int
    clusterMessage: str
    logIds: list[int]
    itemIds: list[int]


class ClusterResult(BaseModel):
    """Analysis result object"""

    project: int
    launchId: int
    clusters: list[ClusterInfo]
