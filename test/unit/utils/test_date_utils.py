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

from datetime import datetime
from typing import Optional

import pytest

from app.utils.date_utils import format_datetime, is_date_only, parse_datetime


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2025-01-02 03:04:05", datetime(2025, 1, 2, 3, 4, 5)),
        ("2025-01-02", datetime(2025, 1, 2)),
        ("2025-01-02T03:04:05", datetime(2025, 1, 2, 3, 4, 5)),
        ("2025-01-02T03:04:05Z", datetime(2025, 1, 2, 3, 4, 5)),
        ("2025-01-02T05:04:05+02:00", datetime(2025, 1, 2, 3, 4, 5)),
        ("02.01.2025", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_datetime(value: Optional[str], expected: Optional[datetime]):
    assert parse_datetime(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [("2025-01-02", True), (" 2025-01-02 ", True), ("2025-01-02 00:00:00", False), ("2025-13-02", False)],
)
def test_is_date_only(value: str, expected: bool):
    assert is_date_only(value) is expected


def test_format_datetime():
    assert format_datetime(datetime(2025, 1, 2, 3, 4, 5, 999)) == "2025-01-02 03:04:05"
    assert format_datetime(None) is None
