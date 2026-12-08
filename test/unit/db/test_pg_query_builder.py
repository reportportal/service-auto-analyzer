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

import itertools
import math
from datetime import datetime

import pytest
from sqlalchemy.dialects import postgresql

from app.commons.model.launch_objects import AnalyzerConf, Launch, SearchConfig, TestItemInfo
from app.db.pg_query_builder import (
    LexemeStat,
    TermBoost,
    TermQuery,
    TermStatSource,
    build_any_tsquery,
    build_empty_term_stats_delete,
    build_prefilter_tsquery,
    build_request_terms_query,
    build_term_stats_change,
    build_time_decay,
    calculate_min_should_match,
    get_bm25_term_weight,
    get_idf,
    parse_term_clauses,
    quote_lexeme,
    select_query_terms,
    translate_term_clauses,
)
from app.db.pg_schema import SignatureRow, TestItemRow, get_table
from app.db.query_builder import (
    add_constraints_for_launches_into_query,
    add_constraints_for_launches_into_query_suggest,
    append_aa_ma_boosts,
)

ITEM_TABLE = get_table(TestItemRow)
SIGNATURE_TABLE = get_table(SignatureRow)


def compile_sql(expression) -> str:
    return str(expression.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


@pytest.mark.parametrize(
    "spec, terms_number, expected",
    [
        ("80%", 10, 8),
        ("80%", 4, 3),
        ("80%", 1, 1),
        ("5<80%", 5, 5),
        ("5<80%", 3, 3),
        ("5<80%", 6, 4),
        ("5<80%", 10, 8),
        ("5<95%", 50, 47),
        ("1", 10, 1),
        ("3", 2, 3),
        ("-2", 10, 8),
        ("-25%", 10, 8),
        ("100%", 7, 7),
        ("2<-25% 9<-3", 2, 2),
        ("2<-25% 9<-3", 8, 6),
        ("2<-25% 9<-3", 12, 9),
        ("10%", 5, 1),
        ("80%", 0, 0),
    ],
)
def test_calculate_min_should_match(spec: str, terms_number: int, expected: int):
    assert calculate_min_should_match(spec, terms_number) == expected


def test_get_idf():
    assert get_idf(1, 100) == pytest.approx(math.log(101 / 2) + 1)
    assert get_idf(100, 100) == pytest.approx(1.0)
    assert get_idf(5, 0) == pytest.approx(1.0)


def test_get_bm25_term_weight_is_the_opensearch_term_score_without_the_boost():
    # OpenSearch explanation of a `term` query on `is_auto_analyzed`: idf 0.84722596 * tf 0.45454544 with these counts
    assert get_bm25_term_weight(217540, 507557) == pytest.approx(0.84722596 * 0.45454544)
    # A rare value weighs more than a common one
    assert get_bm25_term_weight(1, 100) > get_bm25_term_weight(90, 100)
    assert get_bm25_term_weight(0, 0) == pytest.approx(math.log(2) / 2.2)


def test_term_query_weighs_terms_by_rarity_only_with_the_total():
    doc_counts = {"rare": 1, "common": 50}

    assert TermQuery.create(["rare", "common"], "1", doc_counts, 100).weights == (
        pytest.approx(get_idf(1, 100)),
        pytest.approx(get_idf(50, 100)),
    )
    assert TermQuery.create(["rare", "common"], "1", doc_counts).weights == ()


def test_select_query_terms_ranks_by_tf_idf_then_earlier_terms():
    lexemes = [
        LexemeStat("timeout", 1, 4),
        LexemeStat("error", 3, 7),
        LexemeStat("connection", 1, 1),
        LexemeStat("refused", 2, 9),
        LexemeStat("unknown", 5, 2),
    ]
    doc_counts = {"timeout": 1, "error": 90, "connection": 1, "refused": 10}

    assert select_query_terms(lexemes, 3, doc_counts, 100) == ["refused", "connection", "timeout"]
    assert select_query_terms(lexemes, 10, doc_counts, 100) == ["refused", "connection", "timeout", "error"]
    assert select_query_terms(lexemes, 0, doc_counts, 100) == []


def test_select_query_terms_skips_terms_without_contents():
    lexemes = [LexemeStat("error", 3, 1), LexemeStat("refused", 1, 2)]

    assert select_query_terms(lexemes, 10, {"refused": 4, "error": 0}, 10) == ["refused"]
    assert select_query_terms(lexemes, 10, {}, 0) == []


@pytest.mark.parametrize(
    "lexeme, expected",
    [
        ("error", "'error'"),
        ("foo's", "'foo''s'"),
        ("c:\\temp", "'c:\\\\temp'"),
        ("a | b & !c", "'a | b & !c'"),
    ],
)
def test_quote_lexeme(lexeme: str, expected: str):
    assert quote_lexeme(lexeme) == expected


def test_build_any_tsquery():
    assert build_any_tsquery(["a", "b"]) == "'a' | 'b'"


def test_build_prefilter_tsquery_groups():
    lexemes = ["a", "b", "c", "d", "e", "f"]

    assert build_prefilter_tsquery(lexemes, 1) == "'a' | 'b' | 'c' | 'd' | 'e' | 'f'"
    assert build_prefilter_tsquery(lexemes, 4) == "('a' | 'b' | 'c') & ('d' | 'e' | 'f')"
    assert build_prefilter_tsquery(lexemes, 6) == "('a') & ('b') & ('c') & ('d') & ('e') & ('f')"
    assert build_prefilter_tsquery(lexemes, 5) == "('a' | 'b') & ('c' | 'd') & ('e' | 'f')"


def _prefilter_groups(lexemes: list[str], required: int) -> list[set[str]]:
    query = build_prefilter_tsquery(lexemes, required)
    return [{term.strip().strip("()").strip("'") for term in group.split("|")} for group in query.split("&")]


@pytest.mark.parametrize("terms_number", [1, 2, 3, 5, 7])
def test_prefilter_has_no_false_negatives(terms_number: int):
    lexemes = [f"t{i}" for i in range(terms_number)]
    for required in range(1, terms_number + 1):
        groups = _prefilter_groups(lexemes, required)
        for size in range(required, terms_number + 1):
            for subset in itertools.combinations(lexemes, size):
                # Every field with enough of the query terms passes the prefilter
                assert all(group & set(subset) for group in groups), (required, subset)


def test_term_query_can_match():
    assert TermQuery.create(["a", "b"], "80%").can_match
    assert not TermQuery.create([], "80%").can_match
    assert not TermQuery.create(["a", "b"], "3").can_match


def test_term_query_match_counts_terms_above_one_required():
    query = TermQuery.create(["a", "b", "c", "d", "e", "f"], "5<80%")

    sql = compile_sql(query.match(SIGNATURE_TABLE.c.test_item_name_tsv))

    assert query.required == 4
    assert "CAST('(''a'' | ''b'' | ''c'') & (''d'' | ''e'' | ''f'')' AS TSQUERY)" in sql
    assert ">= 4" in sql
    assert "ts_delete" in sql


def test_term_query_looks_up_the_rarest_terms_first():
    doc_counts = {"a": 50, "b": 1, "c": 40, "d": 2, "e": 30, "f": 3}
    query = TermQuery.create(["a", "b", "c", "d", "e", "f"], "5<80%", doc_counts)

    sql = compile_sql(query.match(SIGNATURE_TABLE.c.test_item_name_tsv))

    assert query.terms == ("a", "b", "c", "d", "e", "f")
    assert query.rarest_terms == ("b", "d", "f", "e", "c", "a")
    assert "CAST('(''b'' | ''d'' | ''f'') & (''e'' | ''c'' | ''a'')' AS TSQUERY)" in sql


def test_term_query_match_of_one_required_term_is_index_only():
    sql = compile_sql(TermQuery.create(["a", "b"], "1").match(SIGNATURE_TABLE.c.test_item_name_tsv))

    assert sql == "analyzer.signature.test_item_name_tsv @@ CAST('''a'' | ''b''' AS TSQUERY)"


def test_term_query_without_terms_does_not_match():
    sql = compile_sql(TermQuery.create([], "1").match(SIGNATURE_TABLE.c.test_item_name_tsv))

    assert sql == "false"


def test_build_request_terms_query():
    sql = compile_sql(build_request_terms_query(3, ["error here", "name"], ["log.message", "test_item.name"], "a.cfg"))

    assert (
        "unnest(CAST(ARRAY['error here', 'name'] AS TEXT[]), CAST(ARRAY['log.message', 'test_item.name'] AS TEXT[]))"
        in sql
    )
    assert "WITH ORDINALITY" in sql
    assert "unnest(to_tsvector(CAST('a.cfg' AS REGCONFIG)" in sql
    assert "LEFT OUTER JOIN analyzer.term_stat ON analyzer.term_stat.project_id = 3" in sql
    assert "analyzer.term_stat.term = ''" in sql
    assert "UNION ALL" in sql


def test_build_term_stats_change_counts_terms_and_contents():
    source = TermStatSource("test_item.test_item_name", "test_item_name_tsv")

    sql = compile_sql(build_term_stats_change(SIGNATURE_TABLE, "signature_id", 3, [7, 8], [source], -1))

    assert sql.startswith("INSERT INTO analyzer.term_stat (project_id, field, term, doc_count) SELECT 3")
    assert "count(*) * -1 AS doc_count" in sql
    assert "JOIN LATERAL unnest(tsvector_to_array(analyzer.signature.test_item_name_tsv))" in sql
    assert "length(analyzer.signature.test_item_name_tsv) > 0" in sql
    assert "analyzer.signature.signature_id = ANY (CAST(ARRAY[7, 8] AS BIGINT[]))" in sql
    assert sql.endswith(
        "ON CONFLICT (project_id, field, term) DO UPDATE SET doc_count = "
        "(analyzer.term_stat.doc_count + excluded.doc_count)"
    )


def test_build_empty_term_stats_delete():
    sql = compile_sql(build_empty_term_stats_delete(3))

    assert sql == (
        "DELETE FROM analyzer.term_stat WHERE analyzer.term_stat.project_id = 3 AND analyzer.term_stat.doc_count <= 0"
    )


def test_translate_analysis_constraints_launch_name_mode():
    launch = Launch(launchId=7, project=1, launchName="Smoke", analyzerConfig=AnalyzerConf(analyzerMode="LAUNCH_NAME"))
    query = add_constraints_for_launches_into_query({}, launch, 2.0)

    conditions, boosts = translate_term_clauses(query, ITEM_TABLE)

    assert [compile_sql(condition) for condition in conditions] == [
        "analyzer.test_item.launch_name = 'Smoke'",
        "analyzer.test_item.launch_id IS DISTINCT FROM '7'",
    ]
    assert boosts == []


def test_translate_analysis_constraints_current_and_the_same_name_mode():
    launch = Launch(
        launchId=7,
        project=1,
        launchName="Smoke",
        analyzerConfig=AnalyzerConf(analyzerMode="CURRENT_AND_THE_SAME_NAME"),
    )
    query = add_constraints_for_launches_into_query({}, launch, 2.0)

    conditions, boosts = translate_term_clauses(query, ITEM_TABLE)

    assert [compile_sql(condition) for condition in conditions] == ["analyzer.test_item.launch_name = 'Smoke'"]
    assert [compile_sql(boost) for boost in boosts] == [
        "CASE WHEN (analyzer.test_item.launch_id = '7') THEN 2.0 ELSE 0.0 END"
    ]


def test_translate_suggest_constraints_and_aa_boost():
    test_item_info = TestItemInfo(launchId=7, project=1, launchName="Smoke")
    query = add_constraints_for_launches_into_query_suggest({}, test_item_info, 2.0)
    append_aa_ma_boosts(query, SearchConfig(BoostAA=0.0, BoostMA=5.0))

    conditions, boosts = translate_term_clauses(query, ITEM_TABLE)

    assert conditions == []
    assert [compile_sql(boost) for boost in boosts] == [
        "CASE WHEN (analyzer.test_item.launch_name = 'Smoke') THEN 2.0 ELSE 0.0 END",
        "CASE WHEN (analyzer.test_item.launch_id = '7') THEN 0.5 ELSE 0.0 END",
        "CASE WHEN (analyzer.test_item.is_auto_analyzed = false) THEN 5.0 ELSE 0.0 END",
    ]


def test_translate_rejects_other_clauses():
    with pytest.raises(ValueError, match="Unsupported clause"):
        translate_term_clauses({"query": {"bool": {"must": [{"match": {"launch_name": "x"}}]}}}, ITEM_TABLE)


def test_parse_suggest_constraints_and_aa_boost():
    test_item_info = TestItemInfo(launchId=7, project=1, launchName="Smoke")
    query = add_constraints_for_launches_into_query_suggest({}, test_item_info, 2.0)
    append_aa_ma_boosts(query, SearchConfig(BoostAA=0.0, BoostMA=5.0))

    constraints = parse_term_clauses(query, ITEM_TABLE)

    assert constraints.conditions == ()
    assert constraints.boosts == (
        TermBoost("launch_name", "Smoke", 2.0),
        TermBoost("launch_id", "7", 0.5),
        TermBoost("is_auto_analyzed", False, 5.0),
    )


def test_time_decay_without_origin_is_one():
    assert compile_sql(build_time_decay(ITEM_TABLE.c.start_time, None, 0.95, 0.6)) == "1.0"


def test_time_decay_expression():
    sql = compile_sql(build_time_decay(ITEM_TABLE.c.start_time, datetime(2025, 1, 15), 0.95, 0.6))

    assert sql.startswith("greatest(coalesce(power(0.95, ")
    assert "'2025-01-15 00:00:00'" in sql
    assert sql.endswith(", 1.0), 0.6)")
