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

from typing import Any

import pytest
from pydantic import ValidationError

from app.commons.model.db import Hit, InnerHit
from app.commons.model.test_item_index import LogData, MergedLogData, TestItemIndexData

ERROR_LEVEL = 40000
TEST_ITEM_SOURCE = {"test_item_id": "1", "launch_id": "2"}


def build_raw_hit(inner_hits: dict[str, Any]) -> dict[str, Any]:
    return {"_id": "1", "_score": 5.0, "_source": TEST_ITEM_SOURCE, "inner_hits": inner_hits}


def build_raw_inner_hits_group(*sources: dict[str, Any]) -> dict[str, Any]:
    """Build a named inner hits group as OpenSearch returns it."""
    return {
        "hits": {
            "total": {"value": len(sources), "relation": "eq"},
            "max_score": float(len(sources)),
            "hits": [
                {
                    "_id": "1",
                    "_nested": {"field": "logs", "offset": i},
                    "_score": float(len(sources) - i),
                    "_source": s,
                }
                for i, s in enumerate(sources)
            ],
        }
    }


def test_inner_hits_are_taken_out_of_opensearch_envelope():
    hit = Hit[TestItemIndexData].from_dict(
        build_raw_hit(
            {
                "log_0": build_raw_inner_hits_group(
                    {"log_id": "10", "log_level": ERROR_LEVEL}, {"log_id": "11", "log_level": ERROR_LEVEL}
                ),
                "log_1": build_raw_inner_hits_group(),
            }
        )
    )

    assert hit.inner_hits is not None
    assert list(hit.inner_hits.keys()) == ["log_0", "log_1"]
    assert [type(log_hit) for log_hit in hit.inner_hits["log_0"]] == [InnerHit[LogData], InnerHit[LogData]]
    assert [log_hit.source.log_id for log_hit in hit.inner_hits["log_0"]] == ["10", "11"]
    assert [log_hit.score for log_hit in hit.inner_hits["log_0"]] == [2.0, 1.0]
    assert hit.inner_hits["log_1"] == []


def test_hit_without_inner_hits_has_none():
    hit = Hit[TestItemIndexData].from_dict({"_id": "1", "_score": 5.0, "_source": TEST_ITEM_SOURCE})

    assert hit.inner_hits is None
    assert hit.score == 5.0
    assert hit.source.test_item_id == "1"


def test_merged_logs_are_read_with_merged_log_type():
    raw_hit = build_raw_hit(
        {"merged_small_logs": build_raw_inner_hits_group({"log_ids": ["10", "11"], "log_level": ERROR_LEVEL})}
    )

    hit = Hit[TestItemIndexData, MergedLogData].from_dict(raw_hit)

    assert hit.inner_hits is not None
    merged_log = hit.inner_hits["merged_small_logs"][0].source
    assert type(merged_log) is MergedLogData
    assert merged_log.log_ids == ["10", "11"]


def test_merged_logs_are_not_read_with_default_log_type():
    raw_hit = build_raw_hit(
        {"merged_small_logs": build_raw_inner_hits_group({"log_ids": ["10", "11"], "log_level": ERROR_LEVEL})}
    )

    with pytest.raises(ValidationError):
        Hit[TestItemIndexData].from_dict(raw_hit)


def test_logs_of_union_type_are_read_as_type_they_match():
    raw_hit = build_raw_hit(
        {
            "logs": build_raw_inner_hits_group({"log_id": "10", "log_level": ERROR_LEVEL}),
            "merged_small_logs": build_raw_inner_hits_group({"log_ids": ["11", "12"], "log_level": ERROR_LEVEL}),
        }
    )

    hit = Hit[TestItemIndexData, LogData | MergedLogData].from_dict(raw_hit)

    assert hit.inner_hits is not None
    assert type(hit.inner_hits["logs"][0].source) is LogData
    assert type(hit.inner_hits["merged_small_logs"][0].source) is MergedLogData


def test_dumped_hit_is_read_back():
    hit = Hit[TestItemIndexData].from_dict(
        build_raw_hit({"log_0": build_raw_inner_hits_group({"log_id": "10", "log_level": ERROR_LEVEL})})
    )

    assert Hit[TestItemIndexData].model_validate(hit.model_dump()) == hit
