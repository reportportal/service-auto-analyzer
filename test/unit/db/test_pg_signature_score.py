#  Copyright 2026 EPAM Systems
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Signature scores of PostgreSQL searches: text scores per content set and name scores per name are reused."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from app.db.pg_db_access import PgDbAccess, SearchState, SignatureMatch
from app.db.pg_query_builder import TermQuery
from app.db.query_builder import BOOST_SUPPORTING

TEST_CASE_BOOST = 8.0
NAME_QUERY = TermQuery.create(["login"], "1", {"login": 1}, 100)


def create_state(position: int, matched: dict[int, dict[int, float]], test_case_hash: int) -> SearchState:
    search: Any = SimpleNamespace(
        name_query=NAME_QUERY, min_clauses=1, request_item=SimpleNamespace(test_case_hash=test_case_hash)
    )
    return SearchState(position, search, matched)


def create_db_access() -> PgDbAccess:
    db_access = PgDbAccess.__new__(PgDbAccess)
    db_access.search_cfg = SimpleNamespace(BoostTestCaseHash=TEST_CASE_BOOST)  # type: ignore[assignment]
    return db_access


SIGNATURES = {
    1: SignatureMatch(1, (10, 11), 100, ("login",)),
    2: SignatureMatch(2, (10, 11), 200, ("logout",)),
    3: SignatureMatch(3, (10, 11), 300, ("login",)),
    4: SignatureMatch(4, (12,), 100, ("login",)),
}


@pytest.fixture
def states() -> list[SearchState]:
    return [
        create_state(0, {0: {10: 3.0, 12: 2.0}, 1: {11: 4.0}}, 100),
        create_state(1, {0: {12: 3.5}}, 300),
    ]


def test_signature_scores(states):
    create_db_access()._score_signatures(states, SIGNATURES)

    first, second = states
    assert [(s.signature_id, s.score) for s in first.signatures] == [
        (1, pytest.approx(7.0 + BOOST_SUPPORTING + TEST_CASE_BOOST)),
        (4, pytest.approx(2.0 + BOOST_SUPPORTING + TEST_CASE_BOOST)),
        (3, pytest.approx(7.0 + BOOST_SUPPORTING)),
        (2, pytest.approx(7.0)),
    ]
    assert [(s.signature_id, s.score) for s in second.signatures] == [(4, pytest.approx(3.5 + BOOST_SUPPORTING))]


def test_signature_scores_are_computed_once_per_content_set_and_name(states):
    with (
        mock.patch.object(PgDbAccess, "_score_contents", wraps=PgDbAccess._score_contents) as score_contents,
        mock.patch.object(PgDbAccess, "_score_name", wraps=PgDbAccess._score_name) as score_name,
    ):
        create_db_access()._score_signatures(states, SIGNATURES)

    # The first search: content sets (10, 11) and (12,), names "login" and "logout"; the second one: (12,) and "login"
    assert score_contents.call_count == 3
    assert score_name.call_count == 3
