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

from app.commons.model.launch_objects import AnalyzerConf, TestItemInfo
from app.db.db_access import DbAccess
from app.service.suggest_service import SuggestService
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG
from test.unit.service.test_similarity_filtering import REQUEST_MESSAGE, build_found_hit

CLUSTER_ID = 123456789
LAUNCH_ID = 10


def build_cluster_test_item_info() -> TestItemInfo:
    return TestItemInfo(testItemId=0, clusterId=CLUSTER_ID, launchId=LAUNCH_ID, project=1)


async def test_cluster_request_item_is_found_in_the_cluster():
    """The request Test Item of a cluster is any found one, its identity fields are cleared."""
    found_hit = build_found_hit(7, [REQUEST_MESSAGE], AnalyzerConf(), {})
    db_access = mock.Mock(spec=DbAccess)
    db_access.find_cluster_item.return_value = found_hit.source
    service = SuggestService(mock.Mock(), APP_CONFIG, DEFAULT_SEARCH_CONFIG, db_access=db_access)

    request_item, test_item_id_for_suggest = await service._prepare_request_data(build_cluster_test_item_info())

    db_access.find_cluster_item.assert_awaited_once_with(1, LAUNCH_ID, CLUSTER_ID)
    assert test_item_id_for_suggest == 7
    assert request_item is not None
    assert request_item.test_item_id == "0", "identity fields of the found Test Item should be cleared"
    assert request_item.logs == found_hit.source.logs


async def test_cluster_request_item_is_not_found():
    db_access = mock.Mock(spec=DbAccess)
    db_access.find_cluster_item.return_value = None
    service = SuggestService(mock.Mock(), APP_CONFIG, DEFAULT_SEARCH_CONFIG, db_access=db_access)

    request_item, test_item_id_for_suggest = await service._prepare_request_data(build_cluster_test_item_info())

    db_access.find_cluster_item.assert_awaited_once_with(1, LAUNCH_ID, CLUSTER_ID)
    assert request_item is None
    assert test_item_id_for_suggest == 0
