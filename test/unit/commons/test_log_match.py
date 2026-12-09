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

from app.commons.log_match import MIN_SIMILARITY, item_match_score, log_match_score, log_similarity
from app.commons.model.launch_objects import Log
from app.commons.model.test_item_index import LogData, TestItemIndexData
from app.commons.request_factory import _prepare_log_data

POOL_FRAMES = [
    "com.zaxxer.hikari.pool.HikariPool.getConnection(HikariPool.java:181)",
    "com.acme.profile.db.ProfileRepository.findByAccount(ProfileRepository.java:88)",
    "com.acme.profile.service.ProfileService.load(ProfileService.java:142)",
    "com.acme.profile.tests.ProfileApiTest.profileIsReturned(ProfileApiTest.java:73)",
    "org.testng.internal.invokers.MethodInvocationHelper.invokeMethod(MethodInvocationHelper.java:139)",
    "org.testng.internal.invokers.TestInvoker.invokeMethod(TestInvoker.java:677)",
]
ORDER_FRAMES = [
    "com.acme.orders.domain.OrderStateMachine.transition(OrderStateMachine.java:112)",
    "com.acme.orders.domain.Order.cancel(Order.java:245)",
    "com.acme.orders.service.OrderService.cancel(OrderService.java:171)",
    "com.acme.orders.tests.OrderLifecycleTest.shippedOrderCanBeReturned(OrderLifecycleTest.java:133)",
    "org.testng.internal.invokers.MethodInvocationHelper.invokeMethod(MethodInvocationHelper.java:139)",
    "org.testng.internal.invokers.TestInvoker.invokeMethod(TestInvoker.java:677)",
]
POOL_EXCEPTION = "java.sql.SQLTransientConnectionException"
POOL_MESSAGE = "HikariPool-1 - Connection is not available, request timed out after 30000ms while loading user profile"
ORDER_EXCEPTION = "java.lang.IllegalStateException"
ORDER_MESSAGE = (
    "Order cannot transition from SHIPPED to CANCELLED: cancellation is allowed only for NEW and PAID orders"
)


def prepare_log(message: str) -> LogData:
    return _prepare_log_data(Log(logId=1, logLevel=40000, message=message), 0, -1)


def error_log(exception: str, message: str, frames: list[str]) -> LogData:
    return prepare_log(f"{exception}: {message}\n" + "\n".join(f"\tat {frame}" for frame in frames))


POOL_LOG = error_log(POOL_EXCEPTION, POOL_MESSAGE, POOL_FRAMES)


def test_equal_short_logs_score_less_than_long_similar_logs():
    short_score = log_match_score(prepare_log("ERROR!"), prepare_log("ERROR!"))
    reworded = error_log(POOL_EXCEPTION, POOL_MESSAGE.replace("loading", "fetching"), POOL_FRAMES)

    assert log_similarity(prepare_log("ERROR!"), prepare_log("ERROR!")) == 1.0
    assert short_score < log_match_score(POOL_LOG, reworded)
    assert short_score < log_match_score(POOL_LOG, POOL_LOG)


def test_rewording_costs_little():
    reworded = error_log(
        POOL_EXCEPTION,
        "HikariPool-1 - Could not get a connection within 30000ms, the user profile was not loaded",
        POOL_FRAMES,
    )
    unrelated = error_log(ORDER_EXCEPTION, ORDER_MESSAGE, ORDER_FRAMES)

    assert log_match_score(POOL_LOG, reworded) > 0.8 * log_match_score(POOL_LOG, POOL_LOG)
    assert log_match_score(POOL_LOG, reworded) > log_match_score(POOL_LOG, unrelated)


def test_same_error_with_other_trace_beats_other_error_with_same_trace():
    same_error = error_log(POOL_EXCEPTION, POOL_MESSAGE, ORDER_FRAMES)
    same_trace = error_log(ORDER_EXCEPTION, ORDER_MESSAGE, POOL_FRAMES)

    assert log_match_score(POOL_LOG, same_error) > log_match_score(POOL_LOG, same_trace)


def test_unrelated_logs_score_zero():
    unrelated = error_log(ORDER_EXCEPTION, ORDER_MESSAGE, ORDER_FRAMES)

    assert 0.0 < log_similarity(POOL_LOG, unrelated) < MIN_SIMILARITY, "unrelated logs share TestNG frames"
    assert log_match_score(POOL_LOG, unrelated) == 0.0
    assert log_match_score(POOL_LOG, unrelated) < log_match_score(prepare_log("ERROR!"), prepare_log("ERROR!"))


@pytest.mark.parametrize(
    "request_log, found_log",
    [
        (LogData(log_id="1", log_level=40000), LogData(log_id="2", log_level=40000)),
        (POOL_LOG, LogData(log_id="2", log_level=40000)),
    ],
)
def test_logs_with_nothing_in_common_score_zero(request_log: LogData, found_log: LogData):
    assert log_match_score(request_log, found_log) == 0.0


def test_score_is_symmetric():
    reworded = error_log(POOL_EXCEPTION, POOL_MESSAGE.replace("loading", "fetching"), ORDER_FRAMES)

    assert log_match_score(POOL_LOG, reworded) == pytest.approx(log_match_score(reworded, POOL_LOG))


def build_item(*logs: LogData) -> TestItemIndexData:
    return TestItemIndexData(test_item_id="1", launch_id="1", logs=list(logs))


ORDER_LOG = error_log(ORDER_EXCEPTION, ORDER_MESSAGE, ORDER_FRAMES)


@pytest.mark.parametrize(
    "request_logs, found_logs, expected_score",
    [
        pytest.param([POOL_LOG], [POOL_LOG], 89, id="one-pair-score-0.8913"),
        pytest.param([POOL_LOG, ORDER_LOG], [POOL_LOG, ORDER_LOG], 177, id="two-matching-pairs-of-four"),
        pytest.param([POOL_LOG], [ORDER_LOG], 0, id="unrelated-logs"),
        pytest.param([], [POOL_LOG], 0, id="request-without-logs"),
    ],
)
def test_item_match_score_sums_all_log_pairs(
    request_logs: list[LogData], found_logs: list[LogData], expected_score: int
):
    assert item_match_score(build_item(*request_logs), build_item(*found_logs)) == expected_score
