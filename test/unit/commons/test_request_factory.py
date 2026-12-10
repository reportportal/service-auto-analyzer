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

import pytest

from app.commons.model.launch_objects import AnalyzerConf, Launch, Log, TestItem
from app.commons.request_factory import prepare_log
from test import read_file


@pytest.mark.timeout(10)
def test_prepare_log_oversize_url_parameter():
    """A log with a 64 KiB + 1 URL parameter is prepared in linear time.

    Logs of boundary tests, which send oversize request parameters, took about a minute each to prepare because of
    quadratic regular expressions, so analysis and indexing workers hung on such launches.
    """
    message = read_file("test_res/test_logs/messages", "error_oversize_url_parameter.txt")
    log = Log(logId=9001, logLevel=40000, logTime=[2026, 12, 2, 21, 51, 20, 0], message=message)
    test_item = TestItem(
        testItemId=99999,
        testItemName="oversize value request boundary",
        uniqueId="auto:oversize",
        testCaseHash=999,
        isAutoAnalyzed=False,
        issueType="ti001",
        startTime=[2026, 12, 2, 21, 51, 20, 0],
        logs=[log],
    )
    launch = Launch(
        launchId=2000,
        project=20,
        launchName="boundary_launch",
        launchNumber=1,
        launchStartTime=[2026, 12, 2, 21, 27, 10, 0],
        analyzerConfig=AnalyzerConf(numberOfLogLines=-1),
        testItems=[test_item],
    )

    result = prepare_log(launch, test_item, log, "20")

    assert result["_id"] == 9001
    assert result["_source"]["potential_status_codes"] == "500"
    assert result["_source"]["found_exceptions"] == ""
    assert result["_source"]["found_exceptions_extended"] == ""
