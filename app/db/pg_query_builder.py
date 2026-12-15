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

"""PostgreSQL full-text query building, the counterpart of `app.db.query_builder`.

OpenSearch `more_like_this` clauses are replaced with `TermQuery`: the request text is split into lexemes with the text
search configuration of the analyzer schema, lexemes which no stored content of the project has are dropped, as
`more_like_this` drops terms without document frequency, and at most `max_query_terms` ones with the highest TF-IDF
are kept, as `more_like_this` keeps them. Document frequencies are the numbers of distinct contents with the term, see
`app.db.pg_schema.TermStatRow`. A stored field matches if it has at least the number of the query terms
`minimum_should_match` requires, and scores its share of the query terms multiplied by the clause boost. The share
replaces the BM25 score of OpenSearch: found Test Items are scored by the analyzer itself, the database score only
orders and cuts candidates.

Launch, analyzer mode and auto-analysis boosts and restrictions are built by the functions of `app.db.query_builder`
on an empty OpenSearch query and translated with `parse_term_clauses`, so both databases follow the same rules.
"""

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy import (
    BigInteger,
    ColumnElement,
    CompoundSelect,
    Delete,
    Float,
    Integer,
    Select,
    Table,
    Text,
    and_,
    any_,
    case,
    cast,
    column,
    delete,
    func,
    literal,
    select,
    true,
    union_all,
)
from sqlalchemy.dialects.postgresql import ARRAY, REGCONFIG, SMALLINT, TSQUERY, Insert, insert
from typing_extensions import Unpack

from app.db.pg_schema import MAX_TSV_TEXT_LENGTH, TOTAL_TERM, TermStatRow, get_table

AnySelect = Select[Unpack[tuple[Any, ...]]]
"""A query of any columns."""

SECONDS_IN_DAY = 86400.0
DECAY_SCALE_DAYS = 7.0
DECAY_OFFSET_DAYS = 1.0
MAX_DECAY_DAYS = 36500.0
"""Distance from the origin in days, which Test Items are not expected to be beyond."""

_CONDITION_PATTERN = re.compile(r"^(\d+)<(.+)$")


@dataclass(frozen=True)
class LexemeStat:
    """A lexeme of a request text with its statistics in the text."""

    lexeme: str
    frequency: int
    first_position: int


def _calculate_simple_min_should_match(spec: str, terms_number: int) -> int:
    spec = spec.strip()
    if spec.endswith("%"):
        percent = float(spec[:-1])
        count = math.floor(terms_number * abs(percent) / 100)
        return terms_number - count if percent < 0 else count
    value = int(spec)
    return terms_number + value if value < 0 else value


def calculate_min_should_match(spec: str, terms_number: int) -> int:
    """Calculate the number of query terms a field must have, by OpenSearch `minimum_should_match` syntax.

    Integers, percentages, negative ones and conditional specifications like "5<80%" are supported: if the number of
    terms is not greater than the condition integer, all terms are required. Percentages are rounded down. A query of
    optional terms only requires at least one of them.

    :param spec: Minimum should match specification
    :param terms_number: Number of query terms
    :return: Number of required terms, can be greater than the number of terms, then nothing matches
    """
    if terms_number <= 0:
        return 0
    conditions = spec.split()
    required: Optional[int] = None
    if all(_CONDITION_PATTERN.match(condition) for condition in conditions):
        required = terms_number
        for condition in conditions:
            matched = _CONDITION_PATTERN.match(condition)
            if matched and terms_number > int(matched.group(1)):
                required = _calculate_simple_min_should_match(matched.group(2), terms_number)
    else:
        required = _calculate_simple_min_should_match(spec, terms_number)
    return max(1, required)


def get_idf(doc_count: int, total: int) -> float:
    """Get the inverse document frequency of a term, as Lucene `ClassicSimilarity`, which `more_like_this` uses.

    :param doc_count: Number of documents with the term
    :param total: Number of documents with the field
    :return: The inverse document frequency
    """
    return math.log((max(total, doc_count) + 1) / (doc_count + 1)) + 1.0


BM25_K1 = 1.2
"""Term frequency saturation of BM25, as OpenSearch uses it: test names are scored with it."""

BM25_B = 0.75
"""Length normalization of BM25, as OpenSearch uses it: longer test names weigh less."""


def select_query_terms(
    lexemes: Sequence[LexemeStat], max_query_terms: int, doc_counts: Mapping[str, int], total: int
) -> list[str]:
    """Select query terms of a request text as `more_like_this` does: the ones stored contents have, with the highest
    TF-IDF, earlier ones first on ties.

    :param lexemes: Lexemes of the request text
    :param max_query_terms: Maximum number of terms to select
    :param doc_counts: Lexemes mapped to the numbers of stored contents with them, others are left out
    :param total: Number of stored contents with the field
    :return: Selected lexemes
    """
    known = [stat for stat in lexemes if doc_counts.get(stat.lexeme, 0) > 0]
    ordered = sorted(
        known,
        key=lambda stat: (
            -stat.frequency * get_idf(doc_counts[stat.lexeme], total),
            stat.first_position,
            stat.lexeme,
        ),
    )
    return [stat.lexeme for stat in ordered[: max(max_query_terms, 0)]]


def quote_lexeme(lexeme: str) -> str:
    """Quote a lexeme for `tsquery` text input, so it is taken as is.

    :param lexeme: The lexeme
    :return: Quoted lexeme
    """
    escaped = lexeme.replace("\\", "\\\\").replace("'", "''")
    return f"'{escaped}'"


def build_any_tsquery(lexemes: Sequence[str]) -> str:
    """Build `tsquery` text which matches any of the lexemes.

    :param lexemes: Lexemes, not empty
    :return: Query text
    """
    return " | ".join(quote_lexeme(lexeme) for lexeme in lexemes)


def build_prefilter_tsquery(lexemes: Sequence[str], required: int) -> str:
    """Build `tsquery` text which every field with at least `required` of the lexemes matches.

    A field with `required` of `n` lexemes misses at most `n - required` of them, so it has at least one lexeme of
    every group of `n - required + 1` lexemes. The query requires one lexeme of each of the disjoint groups, which lets
    the GIN index skip most fields without missing any matching one.

    :param lexemes: Lexemes, not empty
    :param required: Number of required lexemes, from 1 to the number of lexemes
    :return: Query text
    """
    group_size = len(lexemes) - required + 1
    groups_number = max(len(lexemes) // group_size, 1)
    groups = [lexemes[i * group_size : (i + 1) * group_size] for i in range(groups_number)]
    if len(groups) == 1:
        return build_any_tsquery(groups[0])
    return " & ".join(f"({build_any_tsquery(group)})" for group in groups)


def _text_array(values: Sequence[str]) -> ColumnElement[Any]:
    return cast(literal(list(values), ARRAY(Text)), ARRAY(Text))


def matched_terms_count(tsv: ColumnElement[Any], terms: Sequence[str]) -> ColumnElement[int]:
    """Build an expression of the number of the terms a `tsvector` has.

    :param tsv: The `tsvector` column
    :param terms: Distinct terms
    :return: SQL expression
    """
    return func.length(tsv) - func.length(func.ts_delete(tsv, _text_array(terms)))


@dataclass(frozen=True)
class TermQuery:
    """Replacement of an OpenSearch `more_like_this` clause: query terms and the number of required ones."""

    terms: tuple[str, ...]
    required: int
    rarest_terms: tuple[str, ...] = ()
    """The terms from the rarest, the index lookup starts with the rarest ones."""
    weights: tuple[float, ...] = ()
    """Inverse document frequencies of the terms, in the order of the terms; empty if the terms are not weighed."""

    @classmethod
    def create(
        cls,
        terms: Sequence[str],
        min_should_match: str,
        doc_counts: Optional[Mapping[str, int]] = None,
        total: Optional[int] = None,
    ) -> "TermQuery":
        """Create a query by its terms and OpenSearch `minimum_should_match` specification.

        :param terms: Distinct query terms
        :param min_should_match: Minimum should match specification
        :param doc_counts: Terms mapped to the numbers of stored contents with them, to look up the rarest terms first
        :param total: Number of stored contents with the field, to weigh the terms by their rarity
        :return: The query
        """
        counts = doc_counts or {}
        rarest = sorted(terms, key=lambda term: counts.get(term, 0))
        weights = tuple(get_idf(counts.get(term, 0), total) for term in terms) if total else ()
        return cls(tuple(terms), calculate_min_should_match(min_should_match, len(terms)), tuple(rarest), weights)

    @property
    def can_match(self) -> bool:
        """Whether any field can match: there are terms and the required number is reachable."""
        return 0 < self.required <= len(self.terms)

    def match(self, tsv: ColumnElement[Any]) -> ColumnElement[bool]:
        """Build a condition of a field which matches the query.

        :param tsv: The `tsvector` column of the field
        :return: SQL condition
        """
        if not self.can_match:
            return literal(False)
        prefilter = cast(literal(build_prefilter_tsquery(self.rarest_terms or self.terms, self.required)), TSQUERY)
        condition = tsv.bool_op("@@")(prefilter)
        if self.required <= 1:
            return condition
        return and_(condition, matched_terms_count(tsv, self.terms) >= self.required)

    def share(self, tsv: ColumnElement[Any]) -> ColumnElement[float]:
        """Build an expression of the share of the query terms a field has, from 0.0 to 1.0.

        :param tsv: The `tsvector` column of the field
        :return: SQL expression
        """
        if not self.terms:
            return literal(0.0)
        return cast(matched_terms_count(tsv, self.terms), Float) / float(len(self.terms))

    def score(self, tsv: ColumnElement[Any], boost: float) -> ColumnElement[float]:
        """Build an expression of the score of a field: its share of the query terms if it matches, otherwise zero.

        :param tsv: The `tsvector` column of the field
        :param boost: Boost of the clause
        :return: SQL expression
        """
        if not self.can_match:
            return literal(0.0)
        return case((self.match(tsv), self.share(tsv) * boost), else_=0.0)


TERM_STAT_TABLE = get_table(TermStatRow)


def build_request_terms_query(
    project_id: int, texts: Sequence[str], fields: Sequence[str], text_search_config: str
) -> CompoundSelect[Unpack[tuple[Any, ...]]]:
    """Build a query of lexemes of request texts with their statistics, and of the numbers of contents with the fields.

    Lexemes have their frequency and the first position in the text, and the number of stored contents with them in
    the field of the text, if any content has them. Rows of the text position 0 have the numbers of stored contents
    with a non-empty field, their lexeme is `TOTAL_TERM`.

    :param project_id: The project identifier
    :param texts: Request texts
    :param fields: Term statistics fields of the texts, one per text
    :param text_search_config: Schema qualified text search configuration name
    :return: Query of rows (text position from 1, field, lexeme, frequency, first position, number of contents)
    """
    texts_table = (
        func.unnest(_text_array(texts), _text_array(fields))
        .table_valued(column("txt", Text), column("field", Text), with_ordinality="ord")
        .render_derived()
    )
    tsv = func.to_tsvector(
        cast(literal(text_search_config), REGCONFIG), func.left(texts_table.c.txt, MAX_TSV_TEXT_LENGTH)
    )
    lexemes_table = (
        func.unnest(tsv)
        .table_valued(column("lexeme", Text), column("positions", ARRAY(SMALLINT)), column("weights", ARRAY(Text)))
        .render_derived()
        .lateral()
    )
    lexemes = select(
        cast(texts_table.c.ord, BigInteger).label("ord"),
        texts_table.c.field,
        lexemes_table.c.lexeme,
        func.cardinality(lexemes_table.c.positions).label("frequency"),
        cast(lexemes_table.c.positions[1], Integer).label("first_position"),
        TERM_STAT_TABLE.c.doc_count,
    ).select_from(
        texts_table.join(lexemes_table, true()).outerjoin(
            TERM_STAT_TABLE,
            and_(
                TERM_STAT_TABLE.c.project_id == project_id,
                TERM_STAT_TABLE.c.field == texts_table.c.field,
                TERM_STAT_TABLE.c.term == lexemes_table.c.lexeme,
                TERM_STAT_TABLE.c.doc_count > 0,
            ),
        )
    )
    totals = select(
        cast(literal(0), BigInteger),
        TERM_STAT_TABLE.c.field,
        TERM_STAT_TABLE.c.term,
        cast(literal(0), Integer),
        cast(literal(0), Integer),
        TERM_STAT_TABLE.c.doc_count,
    ).where(
        TERM_STAT_TABLE.c.project_id == project_id,
        TERM_STAT_TABLE.c.field == any_(_text_array(sorted(set(fields)))),
        TERM_STAT_TABLE.c.term == TOTAL_TERM,
        TERM_STAT_TABLE.c.doc_count > 0,
    )
    return union_all(lexemes, totals)


@dataclass(frozen=True)
class TermStatSource:
    """A text search column of a table to count terms of, as a term statistics field."""

    stat_field: str
    tsv_column_name: str
    condition: Optional[ColumnElement[bool]] = None


def build_term_stats_change(
    table: Table,
    id_column_name: str,
    project_id: int,
    ids: Sequence[int],
    sources: Sequence[TermStatSource],
    sign: int,
) -> Insert:
    """Build a statement which adds terms of the rows to term statistics, or subtracts them with a negative sign.

    :param table: Table of the rows
    :param id_column_name: Identifier column of the rows
    :param project_id: The project identifier
    :param ids: Identifiers of the rows
    :param sources: Text search columns to count terms of
    :param sign: 1 to add terms, -1 to subtract them
    :return: The statement
    """
    id_condition = table.c[id_column_name] == any_(cast(literal(list(ids), ARRAY(BigInteger)), ARRAY(BigInteger)))
    parts = []
    for source in sources:
        tsv = table.c[source.tsv_column_name]
        conditions = [table.c.project_id == project_id, id_condition]
        if source.condition is not None:
            conditions.append(source.condition)
        lexemes = (
            func.unnest(func.tsvector_to_array(tsv)).table_valued(column("term", Text)).render_derived().lateral()
        )
        parts.append(
            select(literal(source.stat_field, Text).label("field"), lexemes.c.term)
            .select_from(table.join(lexemes, true()))
            .where(*conditions)
        )
        parts.append(
            select(literal(source.stat_field, Text).label("field"), literal(TOTAL_TERM, Text).label("term")).where(
                *conditions, func.length(tsv) > 0
            )
        )
    terms = union_all(*parts).subquery("terms")
    counts = select(
        literal(project_id, BigInteger), terms.c.field, terms.c.term, (func.count() * sign).label("doc_count")
    ).group_by(terms.c.field, terms.c.term)
    statement = insert(TERM_STAT_TABLE).from_select(["project_id", "field", "term", "doc_count"], counts)
    return statement.on_conflict_do_update(
        index_elements=[TERM_STAT_TABLE.c.project_id, TERM_STAT_TABLE.c.field, TERM_STAT_TABLE.c.term],
        set_={"doc_count": TERM_STAT_TABLE.c.doc_count + statement.excluded.doc_count},
    )


def build_empty_term_stats_delete(project_id: int) -> Delete:
    """Build a statement which deletes term statistics of terms no content has anymore.

    :param project_id: The project identifier
    :return: The statement
    """
    return delete(TERM_STAT_TABLE).where(TERM_STAT_TABLE.c.project_id == project_id, TERM_STAT_TABLE.c.doc_count <= 0)


def _term_value(table: Table, field: str, value: Any) -> Any:
    column_type = table.c[field].type
    if isinstance(value, bool) or column_type.python_type is bool:
        return bool(value)
    if column_type.python_type is int:
        return int(value)
    return str(value)


def _get_term(clause: dict[str, Any]) -> Optional[tuple[str, Any, float]]:
    term = clause.get("term")
    if not isinstance(term, dict) or len(term) != 1:
        return None
    field, spec = next(iter(term.items()))
    if isinstance(spec, dict):
        return field, spec.get("value"), float(spec.get("boost", 1.0))
    return field, spec, 1.0


@dataclass(frozen=True)
class TermBoost:
    """Boost of rows with the value of a field, a `should` clause of an OpenSearch query."""

    field: str
    value: Any
    boost: float


@dataclass(frozen=True)
class TermConstraints:
    """`term` clauses of the top level `bool` of an OpenSearch query: SQL conditions and boosts."""

    conditions: tuple[ColumnElement[bool], ...]
    boosts: tuple[TermBoost, ...]

    def boost_expressions(self, table: Table) -> list[ColumnElement[float]]:
        """Build SQL expressions of the boosts.

        :param table: The table of the fields
        :return: Boost expressions
        """
        return [case((table.c[boost.field] == boost.value, boost.boost), else_=0.0) for boost in self.boosts]


def parse_term_clauses(query: dict[str, Any], table: Table) -> TermConstraints:
    """Parse `term` clauses of the top level `bool` of an OpenSearch query into SQL conditions and boosts.

    `must` and `filter` clauses become equality conditions, `must_not` ones become inequality conditions which keep
    rows without a value, as OpenSearch keeps documents without the field, and `should` ones become boosts.

    :param query: OpenSearch query built by `app.db.query_builder` functions on an empty query
    :param table: The table of the fields
    :return: Conditions and boosts
    :raises ValueError: If the query has clauses other than `term` ones
    """
    bool_query = query.get("query", {}).get("bool", {})
    conditions: list[ColumnElement[bool]] = []
    boosts: list[TermBoost] = []
    for occur, clauses in bool_query.items():
        for clause in clauses:
            term = _get_term(clause)
            if term is None:
                raise ValueError(f"Unsupported clause: {clause}")
            field, value, boost = term
            value = _term_value(table, field, value)
            column_value = table.c[field]
            if occur in {"must", "filter"}:
                conditions.append(column_value == value)
            elif occur == "must_not":
                conditions.append(column_value.is_distinct_from(value))
            elif occur == "should":
                boosts.append(TermBoost(field, value, boost))
            else:
                raise ValueError(f"Unsupported occurrence: {occur}")
    return TermConstraints(tuple(conditions), tuple(boosts))


def translate_term_clauses(
    query: dict[str, Any], table: Table
) -> tuple[list[ColumnElement[bool]], list[ColumnElement[float]]]:
    """Translate `term` clauses of the top level `bool` of an OpenSearch query into SQL conditions and boosts.

    :param query: OpenSearch query built by `app.db.query_builder` functions on an empty query
    :param table: The table of the fields
    :return: Conditions and boost expressions, see `parse_term_clauses`
    :raises ValueError: If the query has clauses other than `term` ones
    """
    constraints = parse_term_clauses(query, table)
    return list(constraints.conditions), constraints.boost_expressions(table)


def build_time_decay(
    time_column: ColumnElement[Any],
    origin: Optional[datetime | ColumnElement[Any]],
    decay: float,
    min_multiplier: float,
) -> ColumnElement[float]:
    """Build a score multiplier which decreases with the distance of the time from the origin.

    The same function as `app.db.query_builder.add_start_time_decay`: exponential decay by `decay` per 7 days after
    the first day, not lower than `min_multiplier`; rows without time are not decayed.

    :param time_column: The time column
    :param origin: The origin time or a column of it, no decay if not set
    :param decay: Decay rate per 7 days
    :param min_multiplier: The lowest multiplier
    :return: SQL expression
    """
    if origin is None:
        return literal(1.0)
    origin_value = literal(origin) if isinstance(origin, datetime) else origin
    distance_days = func.abs(cast(func.extract("epoch", time_column - origin_value), Float)) / SECONDS_IN_DAY
    exponent = func.greatest(distance_days - DECAY_OFFSET_DAYS, 0.0) / DECAY_SCALE_DAYS
    multiplier = func.coalesce(func.power(literal(float(decay)), exponent), 1.0)
    return func.greatest(multiplier, float(min_multiplier))


def get_time_decay_bounds(decay: float, min_multiplier: float) -> tuple[float, Optional[float]]:
    """Get distances from the origin which bound the decreasing part of `build_time_decay`.

    The multiplier is the same up to the first distance, decreases between the distances, and is the lowest one from
    the second distance on, so Test Items closer than the first distance or farther than the second one have the same
    multiplier.

    :param decay: Decay rate per 7 days
    :param min_multiplier: The lowest multiplier
    :return: Distances in days: where the multiplier starts to decrease, and where it reaches the lowest one, None if
             it does not within `MAX_DECAY_DAYS`
    """
    if not 0.0 < decay < 1.0 or min_multiplier >= 1.0:
        # No decreasing part: OpenSearch accepts decay rates between 0 and 1 only
        return 0.0, 0.0
    if min_multiplier <= 0.0:
        return DECAY_OFFSET_DAYS, None
    lowest_days = DECAY_OFFSET_DAYS + DECAY_SCALE_DAYS * math.log(min_multiplier) / math.log(decay)
    return DECAY_OFFSET_DAYS, lowest_days if lowest_days <= MAX_DECAY_DAYS else None


def is_not_blank(text_column: ColumnElement[Any]) -> ColumnElement[bool]:
    """Build a condition of a text column which has non-whitespace characters.

    :param text_column: The text column
    :return: SQL condition
    """
    return func.coalesce(func.btrim(text_column), "") != ""


def same_status_codes(codes_column: ColumnElement[Any], status_codes: str) -> ColumnElement[bool]:
    """Build a condition of the exact status code sequence, see `app.db.query_builder.build_status_codes_exact_query`.

    :param codes_column: The status codes column
    :param status_codes: Status codes, whitespace separated; empty codes match columns without codes
    :return: SQL condition
    """
    return func.coalesce(func.btrim(codes_column), "") == status_codes.strip()


def contains_status_codes(
    codes_tsv: ColumnElement[Any], status_codes: str, text_search_config: str
) -> ColumnElement[bool]:
    """Build a condition of the status code sequence found inside a longer one, in order.

    :param codes_tsv: The `tsvector` column of status codes
    :param status_codes: Status codes, whitespace separated, not empty
    :param text_search_config: Schema qualified text search configuration name
    :return: SQL condition
    """
    phrase = func.phraseto_tsquery(cast(literal(text_search_config), REGCONFIG), status_codes.strip())
    return codes_tsv.bool_op("@@")(phrase)
