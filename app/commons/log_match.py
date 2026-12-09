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

"""Scoring of how well a found log matches a request log, without a search engine score.

Plain text similarity does not tell the best match: two equal short messages like "ERROR!" are 100% similar, but they
mean nothing. The score multiplies the similarity of the logs by the evidence they share:

* The similarity is calculated per log part, with fixed weights, so stack frames, which outnumber the words of the
  error message, do not decide the match alone: exception names are compared as sets, the error message as an order
  free bag of words, so rewording costs little, and the stack trace as an ordered list of frames.
* The evidence is the number of distinct words both logs share, it is turned into a confidence with a pseudo-count:
  `shared / (shared + EVIDENCE_PSEUDO_COUNT)`, so a long matching log scores more than a short one.
* All words weigh the same: weighting rare words penalizes slightly reworded messages, since a new word is rare.
* A pair which is less similar than `MIN_SIMILARITY` scores zero: the logs of unrelated errors share framework stack
  frames and package names, which otherwise give a long unrelated pair more evidence than a short equal one.
"""

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Optional

from app.commons.model.test_item_index import LogData, TestItemIndexData

EXCEPTIONS_WEIGHT = 1.0
MESSAGE_WEIGHT = 2.0
STACKTRACE_WEIGHT = 1.0
EVIDENCE_PSEUDO_COUNT = 5.0
MIN_SIMILARITY = 0.2

WORD_PATTERN = re.compile(r"\w+")


def _words(text: Optional[str]) -> list[str]:
    return WORD_PATTERN.findall((text or "").lower())


def _frames(stacktrace: Optional[str]) -> list[str]:
    return [line.strip() for line in (stacktrace or "").splitlines() if line.strip()]


def _exceptions(found_exceptions: Optional[str]) -> set[str]:
    """Split the `found_exceptions` field back into the exception names, which preprocessing joined with spaces.

    The names are not split into words: fully qualified names of different exceptions share package names, like
    `java` and `lang`, which would make them look similar.

    :param found_exceptions: Exception names joined with spaces
    :return: Set of exception names
    """
    return set((found_exceptions or "").split())


def _jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    if not union:
        return 0.0
    return len(first & second) / len(union)


def _cosine(first: list[str], second: list[str]) -> float:
    first_counts, second_counts = Counter(first), Counter(second)
    dot_product = sum(count * second_counts[word] for word, count in first_counts.items())
    if not dot_product:
        return 0.0
    norms = math.sqrt(sum(count * count for count in first_counts.values())) * math.sqrt(
        sum(count * count for count in second_counts.values())
    )
    return dot_product / norms


def log_similarity(request_log: LogData, found_log: LogData) -> float:
    """Calculate the similarity of two logs as a weighted mean of the similarities of their parts.

    A part which is empty in both logs is not compared.

    :param request_log: Request log
    :param found_log: Found log
    :return: Similarity in the range [0.0, 1.0], 0.0 if the logs have nothing to compare
    """
    parts: list[tuple[float, float]] = []
    request_exceptions = _exceptions(request_log.found_exceptions)
    found_exceptions = _exceptions(found_log.found_exceptions)
    if request_exceptions or found_exceptions:
        parts.append((EXCEPTIONS_WEIGHT, _jaccard(request_exceptions, found_exceptions)))
    request_message, found_message = _words(request_log.detected_message), _words(found_log.detected_message)
    if request_message or found_message:
        parts.append((MESSAGE_WEIGHT, _cosine(request_message, found_message)))
    request_frames, found_frames = _frames(request_log.stacktrace), _frames(found_log.stacktrace)
    if request_frames or found_frames:
        stacktrace_similarity = 0.0
        if request_frames and found_frames:
            stacktrace_similarity = SequenceMatcher(None, request_frames, found_frames, autojunk=False).ratio()
        parts.append((STACKTRACE_WEIGHT, stacktrace_similarity))
    if not parts:
        return 0.0
    return sum(weight * similarity for weight, similarity in parts) / sum(weight for weight, _ in parts)


def log_match_score(request_log: LogData, found_log: LogData) -> float:
    """Score how well a found log matches a request log, the more similar and the longer the match, the higher.

    :param request_log: Request log
    :param found_log: Found log
    :return: Score in the range [0.0, 1.0), comparable between any pairs of logs
    """
    similarity = log_similarity(request_log, found_log)
    if similarity < MIN_SIMILARITY:
        return 0.0
    shared_words = len(set(_words(request_log.whole_message)) & set(_words(found_log.whole_message)))
    return math.sqrt(similarity) * shared_words / (shared_words + EVIDENCE_PSEUDO_COUNT)


def item_match_score(request_item: TestItemIndexData, found_item: TestItemIndexData) -> int:
    """Score how well a found Test Item matches a request one by the sum of `log_match_score` of all their log pairs.

    Every request log is paired with every found log, so the score grows with the number of matching logs.

    :param request_item: Request Test Item
    :param found_item: Found Test Item
    :return: The sum multiplied by 100 and rounded down
    """
    total = sum(
        log_match_score(request_log, found_log)
        for request_log in request_item.logs or []
        for found_log in found_item.logs or []
    )
    # Rounding first keeps a float error, e.g. 0.57 * 100 == 56.99999999999999, from losing one point
    return math.floor(round(total * 100, 6))
