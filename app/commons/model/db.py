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

from typing import Any, Generic, Optional

from pydantic import AliasChoices, BaseModel, Field, field_validator
from typing_extensions import Self, TypeVar

from app.commons.model.test_item_index import ClusterLogData, LogData

S = TypeVar("S")
T = TypeVar("T")
LogDataT = TypeVar("LogDataT", bound=ClusterLogData, default=LogData)


class InnerHit(BaseModel, Generic[S]):
    """Typed representation of an OpenSearch search hit without inner hits, e.g. a found nested log.

    The search engine score of a hit is not read: matches are scored by the analyzer, see `app.commons.log_match`.
    """

    source: S = Field(validation_alias=AliasChoices("source", "_source"))

    @classmethod
    def from_dict(cls, hit: dict[str, Any]) -> Self:
        """
        Build a typed hit object from OpenSearch raw hit using pydantic validation.

        :param hit: Raw hit dictionary returned by OpenSearch
        :return: Hit instance with mapped source
        """
        return cls.model_validate(hit)


class Hit(InnerHit[T], Generic[T, LogDataT]):
    """Typed representation of an OpenSearch search hit with found nested logs.

    The first type parameter is the type of the found document, the second one is the type of logs in its inner hits,
    `LogData` by default.
    """

    inner_hits: Optional[dict[str, list[InnerHit[LogDataT]]]] = Field(default=None)

    @field_validator("inner_hits", mode="before")
    @classmethod
    def _unwrap_inner_hits(cls, value: Any) -> Any:
        """Take hits of every named inner hits group out of the OpenSearch envelope `{"hits": {"hits": [...]}}`.

        :param value: Raw inner hits returned by OpenSearch, or inner hits names mapped to hit lists
        :return: Inner hits names mapped to hit lists
        """
        if not isinstance(value, dict):
            return value
        return {
            name: (group.get("hits") or {}).get("hits") or [] if isinstance(group, dict) else group
            for name, group in value.items()
        }
