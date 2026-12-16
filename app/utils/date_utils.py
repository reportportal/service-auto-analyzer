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

"""Parsing and formatting of the date and time strings of stored Test Items.

The module must stay light: it is imported by the coordinator process through the database clients.
"""

from datetime import datetime, timezone
from typing import Optional

DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DATE_FORMAT = "%Y-%m-%d"


def parse_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse a date and time string into a naive UTC datetime.

    ISO 8601 strings, with an optional time zone, and the 'yyyy-MM-dd HH:mm:ss' and 'yyyy-MM-dd' formats of the
    index are accepted.

    :param value: The string to parse
    :return: Naive UTC datetime, or None if the value is empty or has an unknown format
    """
    if not value:
        return None
    parsed: Optional[datetime]
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        parsed = None

    if parsed is None:
        for fmt in (DATETIME_FORMAT, DATE_FORMAT):
            try:
                parsed = datetime.strptime(value, fmt)
                break
            except ValueError:
                continue

    if parsed and parsed.tzinfo:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def is_date_only(value: str) -> bool:
    """Check whether a string holds a date without time, in the 'yyyy-MM-dd' format.

    :param value: The string to check
    :return: True if the string is a date only
    """
    try:
        datetime.strptime(value.strip(), DATE_FORMAT)
        return True
    except ValueError:
        return False


def format_datetime(value: Optional[datetime]) -> Optional[str]:
    """Format a datetime into the 'yyyy-MM-dd HH:mm:ss' format of the index.

    :param value: The datetime to format
    :return: Formatted string, or None if the value is None
    """
    if value is None:
        return None
    return value.strftime(DATETIME_FORMAT)
