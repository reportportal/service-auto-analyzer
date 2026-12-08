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

"""Test name score of PostgreSQL searches, as OpenSearch BM25 scores the test name clause."""

import pytest

from app.db.pg_db_access import PgDbAccess
from app.db.pg_query_builder import TermQuery
from app.db.query_builder import BOOST_SUPPORTING

QUERY = TermQuery.create(["login", "fails"], "1", {"login": 1, "fails": 50}, 100)


def test_name_of_the_average_length_with_all_terms_scores_the_clause_boost():
    assert PgDbAccess._score_name(QUERY, ("login", "fails"), 2.0) == pytest.approx(BOOST_SUPPORTING)


def test_shorter_name_scores_higher_with_the_same_terms():
    short = PgDbAccess._score_name(QUERY, ("login", "fails"), 4.0)
    long = PgDbAccess._score_name(QUERY, ("login", "fails", "on", "second", "attempt", "again"), 4.0)

    assert short > long


def test_rarer_term_weighs_more():
    assert PgDbAccess._score_name(QUERY, ("login", "page"), 2.0) > PgDbAccess._score_name(
        QUERY, ("fails", "page"), 2.0
    )


def test_name_without_enough_terms_scores_nothing():
    query = TermQuery.create(["login", "fails"], "2", {"login": 1, "fails": 50}, 100)

    assert PgDbAccess._score_name(query, ("login", "page"), 2.0) == 0.0
    assert PgDbAccess._score_name(None, ("login",), 2.0) == 0.0
