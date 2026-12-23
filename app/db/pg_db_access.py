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

"""PostgreSQL implementation of the data access interface, see `app.db.pg_schema` for the tables.

Searches follow the OpenSearch queries of `app.db.query_builder`: the same request logs and fields are searched, with
the same filters, boosts and time decay. `more_like_this` clauses are replaced with full-text term queries, see
`app.db.pg_query_builder`, so candidates and their order are close to, but not exactly the same as OpenSearch ones.

A search of Test Items similar to a request one reads few rows, however many Test Items match it:

1. distinct log contents which match each request log are found with the text search indices and scored;
2. signatures with the matched contents are scored: all Test Items of a signature have the same text score;
3. the best Test Items of the best signatures are read from the signature indices. Test Items of a signature differ
   by launch and auto-analysis boosts and by time decay only, so the Test Items closest in time of every boost class
   are the best ones of the signature. Signatures are read from the best one, until no remaining signature can beat
   the Test Items found.

The result is the same as of scoring every matching Test Item.
"""

import asyncio
import hashlib
import json
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from time import monotonic
from typing import Any, AsyncGenerator, AsyncIterator, Iterable, Iterator, Optional, Sequence, TypeVar

from sqlalchemy import (
    CTE,
    BigInteger,
    Boolean,
    ColumnElement,
    CompoundSelect,
    Float,
    Integer,
    Result,
    Subquery,
    Table,
    Text,
    and_,
    any_,
    bindparam,
    case,
    cast,
    column,
    delete,
    exists,
    func,
    insert,
    literal,
    literal_column,
    not_,
    null,
    or_,
    select,
    text,
    true,
    type_coerce,
    union,
    union_all,
    update,
    values,
)
from sqlalchemy.dialects.postgresql import ARRAY, TIMESTAMP, TSQUERY, aggregate_order_by, array
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from typing_extensions import Unpack

from app.commons import logging
from app.commons.model.clustering import ClusterLog, LaunchInfoForClustering
from app.commons.model.db import Hit
from app.commons.model.launch_objects import (
    ApplicationConfig,
    BulkResponse,
    Launch,
    SearchConfig,
    SearchLogs,
    TestItemInfo,
)
from app.commons.model.ml import ModelType
from app.commons.model.test_item_index import (
    LogClusterData,
    LogData,
    MergedLogData,
    MergedLogsClusterData,
    TestItemHistoryData,
    TestItemIndexData,
)
from app.db import pg_client
from app.db.db_access import ClusterHit, DbAccess
from app.db.pg_query_builder import (
    BM25_B,
    BM25_K1,
    AnySelect,
    LexemeStat,
    TermBoost,
    TermConstraints,
    TermQuery,
    TermStatSource,
    build_empty_term_stats_delete,
    build_prefilter_tsquery,
    build_request_terms_query,
    build_term_stats_change,
    build_time_decay,
    calculate_min_should_match,
    contains_status_codes,
    get_time_decay_bounds,
    is_not_blank,
    parse_term_clauses,
    same_status_codes,
    select_query_terms,
)
from app.db.pg_schema import (
    CONTENT_FIELDS,
    INCOMPLETE_ITEM_CONDITION,
    LOG_SEARCH_FIELDS,
    MERGED_LOG_CONTENT_FIELDS,
    STATUS_CODES_FIELD,
    TEST_ITEM_NAME_STAT_FIELD,
    Base,
    ContentKind,
    IssueHistoryRow,
    LogContentRow,
    LogRow,
    MergedLogRow,
    RpDateTime,
    SignatureRow,
    TermStatRow,
    TestItemRow,
    get_stored_columns,
    get_table,
    get_term_stat_field,
    get_tsv_column_name,
)
from app.db.query_builder import (
    ANALYSIS_QUERY_SIZE,
    BOOST_ERROR_IDENTITY,
    BOOST_MESSAGE,
    BOOST_SUPPORTING,
    CLUSTER_INNER_HITS_SIZE,
    CLUSTER_LOG_FIELDS,
    CLUSTER_MIN_TIME_DECAY_MULTIPLIER,
    CLUSTER_QUERY_SIZE,
    CONTAINED_SEQUENCE_BOOST_FACTOR,
    DEFAULT_ITEM_QUERY_SIZE,
    DEFAULT_MIN_TIME_DECAY_MULTIPLIER,
    ERROR_HASH_SOURCE_FIELDS,
    INNER_HITS_SIZE,
    INNER_HITS_SOURCE,
    LOGS_PATH,
    MERGED_LOGS_PATH,
    TEST_ITEM_SOURCE_FIELDS,
    ErrorHashQueryBuilder,
    ItemQueryBuilder,
    add_constraints_for_launches_into_query,
    add_constraints_for_launches_into_query_suggest,
    add_training_launch_boosts,
    append_aa_ma_boosts,
    get_log_inner_hits_name,
    get_min_should_match,
)
from app.utils import text_processing
from app.utils.date_utils import is_date_only, parse_datetime

LOGGER = logging.getLogger("analyzerApp.pgDbAccess")

MAX_STATEMENT_PARAMETERS = 30_000
"""Maximum number of bound parameters in one statement, asyncpg allows 32767."""

MAX_ARRAY_LENGTH = 10_000
"""Maximum number of values in one array parameter."""

FIRST_SIGNATURE_BATCH_SIZE = 16
"""Number of the best signatures which Test Items are read of first, the next batches are larger."""

SIGNATURE_BATCH_SIZE = 64
"""Maximum number of signatures of a search which Test Items are read of at once."""

MAX_UNION_PARTS = 200
"""Maximum number of request logs searched with one statement."""

SIGNATURE_LOOKUP_CHUNK_SIZE = 500
"""Number of matched contents looked up in the signature index at once. A GIN lookup of an array overlap gets
superlinearly slower with the array length: 600 contents take ~2 ms, 6,000 ~170 ms, but 12 lookups of 500 ~25 ms."""

FETCHED_ITEM = "item"
FETCHED_CONTENT = "content"
"""Kinds of rows of the query of Test Items."""

JSON_DATE_TIME_FORMAT = "YYYY-MM-DD HH24:MI:SS"

MATCHED_CONTENT = "content"
MATCHED_SIGNATURE = "signature"
LATEST_START = "latest_start"
"""Kinds of rows of the query of matches."""

ITEM_REQUIRED_FIELDS = frozenset({"test_item_id", "launch_id"})
LOG_REQUIRED_FIELDS = frozenset({"log_id", "log_level"})
LOG_KEY_COLUMNS = frozenset({"project_id", "test_item_id", "position", "content_id"})
LOG_ROW_FIELDS = tuple(column for column in get_stored_columns(LogRow) if column not in LOG_KEY_COLUMNS)
"""Log fields stored in log rows, the searched ones are stored in log contents."""
LOG_FIELDS = LOG_ROW_FIELDS + LOG_SEARCH_FIELDS
MERGED_LOG_ROW_FIELDS = tuple(column for column in get_stored_columns(MergedLogRow) if column not in LOG_KEY_COLUMNS)
MERGED_LOG_FIELDS = MERGED_LOG_ROW_FIELDS + MERGED_LOG_CONTENT_FIELDS
ITEM_FIELDS = tuple(
    column for column in get_stored_columns(TestItemRow) if column not in {"project_id", "signature_id"}
)

BOOST_FIELDS = frozenset({"launch_name", "launch_id", "is_auto_analyzed"})
"""Test Item fields which launch and auto-analysis rules boost by."""

T = TypeVar("T")

CLUSTER_HIT_ITEM_FIELDS = frozenset({"test_item_id", "launch_id", "launch_name"})
"""Test Item fields of clustering hits, the `_source` of `build_cluster_similar_items_query`."""

ITEM_TABLE = get_table(TestItemRow)
LOG_TABLE = get_table(LogRow)
MERGED_LOG_TABLE = get_table(MergedLogRow)
HISTORY_TABLE = get_table(IssueHistoryRow)
CONTENT_TABLE = get_table(LogContentRow)
SIGNATURE_TABLE = get_table(SignatureRow)
TERM_STAT_TABLE = get_table(TermStatRow)

CONTENT_TERM_STAT_SOURCES = tuple(
    TermStatSource(get_term_stat_field(kind, name), get_tsv_column_name(name), CONTENT_TABLE.c.kind == int(kind))
    for kind, names in CONTENT_FIELDS.items()
    for name in names
    if name != STATUS_CODES_FIELD
)
SIGNATURE_TERM_STAT_SOURCES = (TermStatSource(TEST_ITEM_NAME_STAT_FIELD, get_tsv_column_name("test_item_name")),)


def _chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    size = max(size, 1)
    for offset in range(0, len(items), size):
        yield items[offset : offset + size]


def _text_array(items: Sequence[str]) -> ColumnElement[Any]:
    return cast(literal(list(items), ARRAY(Text)), ARRAY(Text))


def _id_array(items: Sequence[int]) -> ColumnElement[Any]:
    return cast(literal(list(items), ARRAY(BigInteger)), ARRAY(BigInteger))


def _rows(result: Result[Unpack[tuple[Any, ...]]]) -> Iterator[tuple[Any, ...]]:
    """Iterate over rows of a result as plain tuples, which unpack into untyped values.

    :param result: The result
    :return: Iterator of rows
    """
    for row in result:
        yield tuple(row)


def _any_of(table_column: ColumnElement[Any], items: Sequence[str]) -> ColumnElement[bool]:
    return table_column == any_(_text_array(items))


def _any_id_of(table_column: ColumnElement[Any], items: Sequence[int]) -> ColumnElement[bool]:
    return table_column == any_(_id_array(items))


def _int_set(result: Result[Unpack[tuple[Any, ...]]]) -> set[int]:
    """Get values of the first column of a result as integers.

    :param result: The result
    :return: Distinct values
    """
    return {int(row[0]) for row in _rows(result)}


def _digest(values: Sequence[Any]) -> str:
    return hashlib.blake2b(json.dumps(list(values), ensure_ascii=False).encode("utf-8"), digest_size=16).hexdigest()


@dataclass(frozen=True)
class ContentData:
    """Searched fields of a log or of merged small logs."""

    kind: ContentKind
    values: dict[str, Optional[str]]

    @classmethod
    def of_log(cls, log: LogData) -> "ContentData":
        """Get the content of a log.

        :param log: The log
        :return: The content
        """
        return cls(ContentKind.LOG, {name: getattr(log, name) for name in LOG_SEARCH_FIELDS})

    @classmethod
    def of_merged_log(cls, merged_log: MergedLogData) -> "ContentData":
        """Get the content of merged small logs.

        :param merged_log: Merged small logs
        :return: The content
        """
        return cls(ContentKind.MERGED_LOG, {name: getattr(merged_log, name) for name in MERGED_LOG_CONTENT_FIELDS})

    @property
    def content_hash(self) -> str:
        """Hash of the content, which identifies it in a project."""
        return _digest([int(self.kind), *(self.values.get(name) for name in CONTENT_FIELDS[self.kind])])


@dataclass(frozen=True)
class SignatureData:
    """Everything that a Test Item matches searches by: its log contents, test name and test case hash."""

    content_ids: tuple[int, ...]
    test_item_name: Optional[str]
    test_case_hash: Optional[int]

    @classmethod
    def create(
        cls, content_ids: Iterable[int], test_item_name: Optional[str], test_case_hash: Optional[int]
    ) -> "SignatureData":
        """Create a signature of distinct contents.

        :param content_ids: Contents of the logs
        :param test_item_name: The test name
        :param test_case_hash: The test case hash
        :return: The signature
        """
        return cls(tuple(sorted(set(content_ids))), test_item_name, test_case_hash)

    @property
    def signature_hash(self) -> str:
        """Hash of the signature, which identifies it in a project."""
        return _digest(["signature", list(self.content_ids), self.test_item_name, self.test_case_hash])


@dataclass
class Garbage:
    """Signatures and contents which removed rows referred to, they are deleted if nothing refers to them anymore."""

    signature_ids: set[int] = field(default_factory=set)
    content_ids: set[int] = field(default_factory=set)

    def __bool__(self) -> bool:
        return bool(self.signature_ids or self.content_ids)


@dataclass(frozen=True)
class FieldSelection:
    """Fields of Test Items to read, the counterpart of OpenSearch `_source` filtering."""

    item_fields: frozenset[str]
    log_fields: frozenset[str]
    merged_logs: bool = False
    issue_history: bool = False

    @classmethod
    def parse(cls, fields: Iterable[str]) -> "FieldSelection":
        """Parse fields in OpenSearch `_source` notation, e.g. "launch_id", "logs", "logs.message".

        Required fields of the models are always read.

        :param fields: Field names
        :return: The selection
        """
        item_fields: set[str] = set(ITEM_REQUIRED_FIELDS)
        log_fields: set[str] = set()
        merged_logs = False
        issue_history = False
        for name in fields:
            path, _, sub_field = name.partition(".")
            if path == LOGS_PATH:
                log_fields.update([sub_field] if sub_field else LOG_FIELDS)
            elif path == MERGED_LOGS_PATH:
                merged_logs = True
            elif path == "issue_history":
                issue_history = True
            elif path in ITEM_FIELDS:
                item_fields.add(path)
        log_fields = {name for name in log_fields if name in LOG_FIELDS}
        if log_fields:
            log_fields.update(LOG_REQUIRED_FIELDS)
        return cls(frozenset(item_fields), frozenset(log_fields), merged_logs, issue_history)

    @classmethod
    def all(cls) -> "FieldSelection":
        """Select all stored fields.

        :return: The selection
        """
        return cls(frozenset(ITEM_FIELDS), frozenset(LOG_FIELDS), True, True)

    def union(self, other: "FieldSelection") -> "FieldSelection":
        """Select fields of both selections.

        :param other: Another selection
        :return: The joined selection
        """
        return FieldSelection(
            self.item_fields | other.item_fields,
            self.log_fields | other.log_fields,
            self.merged_logs or other.merged_logs,
            self.issue_history or other.issue_history,
        )


ALL_FIELDS = FieldSelection.all()
ITEM_SEARCH_FIELDS = FieldSelection.parse(TEST_ITEM_SOURCE_FIELDS)
INNER_HIT_FIELDS = FieldSelection.parse(INNER_HITS_SOURCE)
ITEM_SEARCH_LOAD_FIELDS = ITEM_SEARCH_FIELDS.union(INNER_HIT_FIELDS)


@dataclass
class StoredItem:
    """Rows of a stored Test Item, log rows have their content fields and the content ID."""

    fields: dict[str, Any]
    logs: list[dict[str, Any]] = field(default_factory=list)
    merged_logs: list[dict[str, Any]] = field(default_factory=list)
    issue_history: list[dict[str, Any]] = field(default_factory=list)

    def get_log(self, position: int) -> Optional[dict[str, Any]]:
        """Get a log by its position in the Test Item.

        :param position: Position of the log
        :return: Log row, or None if the log was not read
        """
        for log in self.logs:
            if log["position"] == position:
                return log
        return None

    def to_model(self, selection: FieldSelection) -> TestItemIndexData:
        """Build the Test Item model with the selected fields.

        :param selection: Fields to put into the model
        :return: The model
        """
        data: dict[str, Any] = {name: value for name, value in self.fields.items() if name in selection.item_fields}
        if selection.log_fields and self.logs:
            data["logs"] = [_pick(log, selection.log_fields) for log in self.logs]
        if selection.merged_logs and self.merged_logs:
            data["merged_small_logs"] = [_pick(log, MERGED_LOG_FIELDS) for log in self.merged_logs]
        if selection.issue_history and self.issue_history:
            data["issue_history"] = self.issue_history
        return TestItemIndexData.model_validate(data)


def _json_value(table_column: ColumnElement[Any]) -> ColumnElement[Any]:
    if isinstance(table_column.type, RpDateTime):
        # The format the column reads, see `RpDateTime`
        return func.to_char(type_coerce(table_column, TIMESTAMP), JSON_DATE_TIME_FORMAT)
    return table_column


def _json_object(columns: Sequence[ColumnElement[Any]]) -> ColumnElement[Any]:
    """Build a JSON object of columns, keyed by column names.

    :param columns: Table columns
    :return: SQL expression
    """
    parts: list[ColumnElement[Any]] = []
    for table_column in columns:
        parts.extend((literal_column(f"'{table_column.key}'"), _json_value(table_column)))
    return func.json_build_object(*parts)


def _log_order(content_scores: dict[int, float], log: dict[str, Any]) -> tuple[float, int]:
    """Get the order of a found log: the best score first, then the earliest position.

    :param content_scores: Matched contents with their scores
    :param log: Log row
    :return: Sort key
    """
    return -content_scores[log["content_id"]], int(log["position"])


def _pick(row: dict[str, Any], names: Iterable[str]) -> dict[str, Any]:
    return {name: row[name] for name in names if name in row and row[name] is not None}


def _read_stored_items(rows: Iterable[tuple[Any, ...]]) -> list[StoredItem]:
    """Build stored Test Items of the rows of a fetch query: Test Items and the contents their logs refer to.

    :param rows: Rows (kind, JSON payload) of the fetch query
    :return: Stored Test Items, their logs have the fields of their contents
    """
    contents: dict[int, dict[str, Any]] = {}
    items: list[StoredItem] = []
    for kind, payload in rows:
        data = json.loads(payload) if isinstance(payload, str) else payload
        if kind == FETCHED_CONTENT:
            contents[int(data.pop("content_id"))] = data
        else:
            items.append(
                StoredItem(
                    data["fields"],
                    data.get("logs") or [],
                    data.get("merged_logs") or [],
                    data.get("issue_history") or [],
                )
            )
    for item in items:
        for log in [*item.logs, *item.merged_logs]:
            log.update(contents.get(log["content_id"], {}))
    return items


@dataclass(frozen=True)
class TermRequest:
    """Request text to build a term query of, for the given term statistics field."""

    text: str
    stat_field: str
    max_query_terms: int
    min_should_match: str


@dataclass(frozen=True)
class LogClause:
    """Query of one request log: the counterpart of the `nested` clause of `ItemQueryBuilder`."""

    log_index: int
    message: TermQuery
    found_exceptions: Optional[TermQuery]
    status_codes: str


@dataclass(frozen=True)
class ItemSearch:
    """Search of Test Items similar to the request one by all its logs, the counterpart of `ItemQueryBuilder.build`."""

    project_id: int
    request_item: TestItemIndexData
    message_field: str
    clauses: tuple[LogClause, ...]
    min_clauses: int
    name_query: Optional[TermQuery]
    filter_status_codes: bool
    filter_no_defect: bool
    exclude_issue_type: str
    constraints: TermConstraints
    size: int
    origin: Optional[datetime]


@dataclass(frozen=True)
class ItemSearchOptions:
    """Options of an item search, the arguments of `ItemQueryBuilder.build` with launch constraints."""

    builder: ItemQueryBuilder
    number_of_log_lines: int
    min_should_match: str
    min_logs_to_match: str
    filter_no_defect: bool
    constraints: dict[str, Any]
    size: int = DEFAULT_ITEM_QUERY_SIZE
    exclude_issue_type: str = ""


@dataclass(frozen=True)
class ScoredSignature:
    """A signature which matches a search, with the score of its Test Items without launch boosts and time decay."""

    signature_id: int
    score: float


@dataclass(frozen=True)
class SignatureMatch:
    """A signature with a content which matches a request log."""

    signature_id: int
    content_ids: tuple[int, ...]
    test_case_hash: Optional[int]
    name_lexemes: tuple[str, ...]


@dataclass
class SignatureScoreCache:
    """Scores which signatures share within one scoring: a content set and a test name are scored once per search."""

    average_name_length: float
    """Average number of lexemes of the names of the scored signatures."""
    text_scores: dict[tuple[int, tuple[int, ...]], Optional[float]] = field(default_factory=dict)
    """Search positions and content sets mapped to their text scores."""
    name_scores: dict[tuple[int, tuple[str, ...]], float] = field(default_factory=dict)
    """Search positions and test name lexemes mapped to their name scores."""


@dataclass(frozen=True)
class FoundItem:
    """A found Test Item with its final score."""

    test_item_id: str
    score: float
    start_time: Optional[datetime]

    @property
    def order(self) -> tuple[float, bool, datetime, str]:
        """Order of the item: the score, then the start time, the latest first, then the identifier, descending."""
        return self.score, self.start_time is not None, self.start_time or datetime.min, self.test_item_id


def _first_signature_batch_size() -> int:
    return min(FIRST_SIGNATURE_BATCH_SIZE, SIGNATURE_BATCH_SIZE)


@dataclass
class SearchState:
    """A search in progress among the searches run together."""

    position: int
    search: ItemSearch
    matched: dict[int, dict[int, float]] = field(default_factory=dict)
    """Request log indices mapped to matched contents with their scores."""
    signatures: list[ScoredSignature] = field(default_factory=list)
    """Signatures which match the search, the best first."""
    found: dict[str, FoundItem] = field(default_factory=dict)
    offset: int = 0
    """Number of signatures which Test Items are read."""
    batch_size: int = field(default_factory=_first_signature_batch_size)

    def get_threshold(self, size: int) -> Optional[float]:
        """Get the score a Test Item must have to be among the best ones found.

        :param size: Number of the best Test Items
        :return: The score of the last one of the best Test Items, or None if fewer Test Items are found
        """
        if len(self.found) < size:
            return None
        return sorted((item.score for item in self.found.values()), reverse=True)[size - 1]


@dataclass(frozen=True)
class ItemClass:
    """Test Items of a signature which are boosted the same way: by the auto-analysis flag and the launch name."""

    auto_analyzed: Optional[bool]
    """The auto-analysis flag, None for any."""
    launch_name: Optional[str]
    """The launch name, None for any."""
    max_boost: float
    """The boost of Test Items of the class, launch ID boosts aside."""


@dataclass(frozen=True)
class SignatureRead:
    """A signature of a search to read Test Items of."""

    state: SearchState
    signature: ScoredSignature
    read_classes: tuple[bool, ...]
    """Whether to read each boost class, the ones which can not have better Test Items than found are not read."""


def _index_searches_by_content(states: Sequence[SearchState]) -> dict[int, list[SearchState]]:
    """Index searches by their matched contents.

    :param states: Searches with matched contents
    :return: Content IDs mapped to the searches which match them, every search once
    """
    searches_by_content: dict[int, list[SearchState]] = {}
    for state in states:
        for contents in state.matched.values():
            for content_id in contents:
                users = searches_by_content.setdefault(content_id, [])
                if not users or users[-1] is not state:
                    users.append(state)
    return searches_by_content


def _build_inner_hits(state: SearchState, item: StoredItem) -> dict[str, list[dict[str, Any]]]:
    """Build inner hits of a found Test Item: its best logs per request log.

    :param state: The search with matched contents
    :param item: The found Test Item
    :return: Inner hits, named `log_{i}`
    """
    inner_hits: dict[str, list[dict[str, Any]]] = {}
    for clause in state.search.clauses:
        contents = state.matched.get(clause.log_index)
        if not contents:
            continue
        logs = sorted(
            (log for log in item.logs if log["content_id"] in contents),
            key=partial(_log_order, contents),
        )
        if logs:
            inner_hits[get_log_inner_hits_name(clause.log_index)] = [
                {"source": _pick(log, INNER_HIT_FIELDS.log_fields)} for log in logs[:INNER_HITS_SIZE]
            ]
    return inner_hits


@dataclass(frozen=True)
class TermQueryTemplate:
    """A `TermQuery` whose terms are statement parameters, so one statement serves all queries of its shape."""

    name: str
    counted: bool
    """Whether more than one term is required, so the matched terms are counted."""

    def _count(self, tsv: ColumnElement[Any]) -> ColumnElement[int]:
        terms = cast(bindparam(f"{self.name}_terms", type_=ARRAY(Text)), ARRAY(Text))
        return func.length(tsv) - func.length(func.ts_delete(tsv, terms))

    def match(self, tsv: ColumnElement[Any]) -> ColumnElement[bool]:
        condition = tsv.bool_op("@@")(cast(bindparam(f"{self.name}_prefilter", type_=Text), TSQUERY))
        if not self.counted:
            return condition
        return and_(condition, self._count(tsv) >= bindparam(f"{self.name}_required", type_=Integer))

    def share(self, tsv: ColumnElement[Any]) -> ColumnElement[float]:
        return cast(self._count(tsv), Float) / bindparam(f"{self.name}_size", type_=Float)

    def values(self, query: TermQuery) -> dict[str, Any]:
        result: dict[str, Any] = {
            f"{self.name}_terms": list(query.terms),
            f"{self.name}_prefilter": build_prefilter_tsquery(query.rarest_terms or query.terms, query.required),
            f"{self.name}_size": float(len(query.terms)),
        }
        if self.counted:
            result[f"{self.name}_required"] = query.required
        return result


ClusterQuery = tuple[AnySelect, dict[str, Any]]
"""The statement of a cluster query and its parameter values."""

ITEM_HIT = Hit[TestItemIndexData]
"""The hit model of a found Test Item: parametrizing the generic model per hit took a tenth of the search time."""


class PgDbAccess(DbAccess):
    """Data access over PostgreSQL tables of the analyzer schema."""

    _cluster_templates: dict[tuple[Any, ...], AnySelect] = {}
    """Cluster statements by their shape, shared by all instances: the schema is mapped at execution."""

    app_config: ApplicationConfig
    search_cfg: SearchConfig
    text_search_config: str
    launch_boost: float
    analysis_query_builder: ItemQueryBuilder
    suggest_query_builder: ItemQueryBuilder
    error_hash_query_builder: ErrorHashQueryBuilder
    _engine: Optional[AsyncEngine]

    def __init__(
        self,
        app_config: ApplicationConfig,
        search_cfg: Optional[SearchConfig] = None,
        *,
        engine: Optional[AsyncEngine] = None,
    ) -> None:
        """Initialize the data access.

        :param app_config: Application configuration
        :param search_cfg: Search configuration; defaults are used if not provided, which is enough for writes and
                           deletes only
        :param engine: Optional engine with the schema created, the caller disposes it; the shared engine of the
                       loop is used by default
        """
        self.app_config = app_config
        self.search_cfg = search_cfg or SearchConfig()
        self.text_search_config = pg_client.get_text_search_config(app_config)
        self.launch_boost = abs(self.search_cfg.BoostLaunch)
        self.analysis_query_builder = ItemQueryBuilder(self.search_cfg, filter_by_status_codes=True)
        self.suggest_query_builder = ItemQueryBuilder(self.search_cfg)
        self.error_hash_query_builder = ErrorHashQueryBuilder(self.search_cfg)
        self._engine = engine

    async def _get_engine(self) -> AsyncEngine:
        """Get the engine, the shared one is created with the schema on the first use."""
        if self._engine is not None:
            return self._engine
        return await pg_client.get_engine(self.app_config)

    @asynccontextmanager
    async def _connect(self, autocommit: bool = False) -> AsyncIterator[AsyncConnection]:
        """Open a connection without a transaction of its own, for reads.

        :param autocommit: Run every statement on its own, without BEGIN and ROLLBACK round trips around them; a
                           statement reads one snapshot either way, as in a READ COMMITTED transaction
        """
        engine = await self._get_engine()
        if autocommit:
            engine = engine.execution_options(isolation_level="AUTOCOMMIT")
        async with engine.connect() as connection:
            yield connection

    @asynccontextmanager
    async def _begin(self) -> AsyncIterator[AsyncConnection]:
        """Open a connection in a transaction, which is committed when the block exits without an error."""
        engine = await self._get_engine()
        async with engine.begin() as connection:
            yield connection

    async def aclose(self) -> None:
        if self._engine is None:
            await pg_client.dispose_engine(self.app_config)

    # Row conversion

    @staticmethod
    def _item_row(project_id: int, item: TestItemIndexData, signature_id: int) -> dict[str, Any]:
        row = {name: getattr(item, name) for name in ITEM_FIELDS}
        row.update(project_id=project_id, signature_id=signature_id)
        return row

    @staticmethod
    def _log_rows(project_id: int, item: TestItemIndexData, content_ids: Sequence[int]) -> list[dict[str, Any]]:
        rows = []
        for position, log in enumerate(item.logs or []):
            row = {name: getattr(log, name) for name in LOG_ROW_FIELDS}
            row.update(
                project_id=project_id,
                test_item_id=item.test_item_id,
                position=position,
                content_id=content_ids[position],
            )
            rows.append(row)
        return rows

    @staticmethod
    def _merged_log_rows(
        project_id: int,
        test_item_id: str,
        merged_logs: Optional[Sequence[MergedLogData]],
        content_ids: dict[str, int],
    ) -> list[dict[str, Any]]:
        rows = []
        for position, merged_log in enumerate(merged_logs or []):
            row = {name: getattr(merged_log, name) for name in MERGED_LOG_ROW_FIELDS}
            row.update(
                project_id=project_id,
                test_item_id=test_item_id,
                position=position,
                content_id=content_ids[ContentData.of_merged_log(merged_log).content_hash],
            )
            rows.append(row)
        return rows

    @staticmethod
    def _history_row(project_id: int, test_item_id: str, position: int, entry: TestItemHistoryData) -> dict[str, Any]:
        return {
            "project_id": project_id,
            "test_item_id": test_item_id,
            "position": position,
            "is_auto_analyzed": entry.is_auto_analyzed,
            "issue_type": entry.issue_type,
            "timestamp": entry.timestamp,
            "issue_comment": entry.issue_comment,
        }

    @staticmethod
    async def _insert_rows(connection: AsyncConnection, row_type: type[Base], rows: list[dict[str, Any]]) -> None:
        """Insert rows with one statement run for every row in a single protocol batch.

        :param connection: Connection in a transaction
        :param row_type: The mapped class of the table
        :param rows: Rows with all stored columns
        """
        if not rows:
            return
        # One cached statement run per row in one protocol batch. A multi-row statement is compiled anew on every
        # call, and the server keeps a plan of several megabytes for each of its shapes
        await connection.execute(insert(get_table(row_type)), rows)

    # Contents, signatures and term statistics

    @staticmethod
    async def _change_term_stats(
        connection: AsyncConnection,
        table: Table,
        id_column_name: str,
        project_id: int,
        ids: Sequence[int],
        sources: Sequence[TermStatSource],
        sign: int,
    ) -> None:
        """Add terms of new rows to term statistics, or subtract terms of rows to delete.

        :param connection: Connection in a transaction
        :param table: Table of the rows
        :param id_column_name: Identifier column of the rows
        :param project_id: The project identifier
        :param ids: Identifiers of the rows
        :param sources: Text search columns to count terms of
        :param sign: 1 to add terms, -1 to subtract them
        """
        if not ids:
            return
        for chunk in _chunks(sorted(ids), MAX_ARRAY_LENGTH):
            await connection.execute(build_term_stats_change(table, id_column_name, project_id, chunk, sources, sign))
        if sign < 0:
            await connection.execute(build_empty_term_stats_delete(project_id))

    async def _store_rows_by_hash(
        self,
        connection: AsyncConnection,
        table: Table,
        hash_column_name: str,
        id_column_name: str,
        project_id: int,
        rows: dict[str, dict[str, Any]],
        sources: Sequence[TermStatSource],
    ) -> dict[str, int]:
        """Insert rows which the project does not have yet, rows are identified by their hashes.

        :param connection: Connection in a transaction
        :param table: The table
        :param hash_column_name: Hash column of the table
        :param id_column_name: Identifier column of the table, generated
        :param project_id: The project identifier
        :param rows: Hashes mapped to rows with all stored columns but the identifier
        :param sources: Text search columns of the rows to count terms of
        :return: Hashes mapped to identifiers of the rows
        """
        hash_column = table.c[hash_column_name]
        id_column = table.c[id_column_name]
        ids: dict[str, int] = {}

        async def find(hashes: Sequence[str]) -> None:
            for chunk in _chunks(hashes, MAX_ARRAY_LENGTH):
                query = select(hash_column, id_column).where(
                    table.c.project_id == project_id, _any_of(hash_column, chunk)
                )
                ids.update((str(row_hash), int(row_id)) for row_hash, row_id in _rows(await connection.execute(query)))

        await find(sorted(rows))
        missing = [row_hash for row_hash in sorted(rows) if row_hash not in ids]
        if not missing:
            return ids
        new_ids: list[int] = []
        rows_per_statement = max(MAX_STATEMENT_PARAMETERS // len(rows[missing[0]]), 1)
        for chunk in _chunks(missing, rows_per_statement):
            statement = (
                pg_insert(table)
                .values([rows[row_hash] for row_hash in chunk])
                .on_conflict_do_nothing(index_elements=[table.c.project_id, hash_column])
                .returning(hash_column, id_column)
            )
            for row_hash, row_id in _rows(await connection.execute(statement)):
                ids[str(row_hash)] = int(row_id)
                new_ids.append(int(row_id))
        # Rows another transaction inserted meanwhile
        await find([row_hash for row_hash in missing if row_hash not in ids])
        await self._change_term_stats(connection, table, id_column_name, project_id, new_ids, sources, 1)
        return ids

    async def _store_contents(
        self, connection: AsyncConnection, project_id: int, contents: Iterable[ContentData]
    ) -> dict[str, int]:
        """Store contents the project does not have yet.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param contents: Contents
        :return: Content hashes mapped to content identifiers
        """
        rows: dict[str, dict[str, Any]] = {}
        for content in contents:
            content_hash = content.content_hash
            if content_hash not in rows:
                rows[content_hash] = {
                    "project_id": project_id,
                    "kind": int(content.kind),
                    "content_hash": content_hash,
                    **{name: content.values.get(name) for name in LOG_SEARCH_FIELDS},
                }
        if not rows:
            return {}
        return await self._store_rows_by_hash(
            connection, CONTENT_TABLE, "content_hash", "content_id", project_id, rows, CONTENT_TERM_STAT_SOURCES
        )

    async def _store_signatures(
        self, connection: AsyncConnection, project_id: int, signatures: Iterable[SignatureData]
    ) -> dict[str, int]:
        """Store signatures the project does not have yet.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param signatures: Signatures
        :return: Signature hashes mapped to signature identifiers
        """
        rows: dict[str, dict[str, Any]] = {}
        for signature in signatures:
            signature_hash = signature.signature_hash
            if signature_hash not in rows:
                rows[signature_hash] = {
                    "project_id": project_id,
                    "signature_hash": signature_hash,
                    "content_ids": list(signature.content_ids),
                    "test_item_name": signature.test_item_name,
                    "test_case_hash": signature.test_case_hash,
                }
        if not rows:
            return {}
        return await self._store_rows_by_hash(
            connection,
            SIGNATURE_TABLE,
            "signature_hash",
            "signature_id",
            project_id,
            rows,
            SIGNATURE_TERM_STAT_SOURCES,
        )

    @staticmethod
    async def _find_garbage(
        connection: AsyncConnection, project_id: int, item_condition: ColumnElement[bool]
    ) -> Garbage:
        """Find signatures and contents of Test Items to delete or to replace.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param item_condition: Condition on the Test Item table
        :return: Signatures and contents of the Test Items
        """
        item_ids = select(ITEM_TABLE.c.test_item_id).where(ITEM_TABLE.c.project_id == project_id, item_condition)
        garbage = Garbage()
        signature_query = (
            select(ITEM_TABLE.c.signature_id).distinct().where(ITEM_TABLE.c.project_id == project_id, item_condition)
        )
        garbage.signature_ids.update(_int_set(await connection.execute(signature_query)))
        for table in (LOG_TABLE, MERGED_LOG_TABLE):
            content_query = (
                select(table.c.content_id)
                .distinct()
                .where(table.c.project_id == project_id, table.c.test_item_id.in_(item_ids))
            )
            garbage.content_ids.update(_int_set(await connection.execute(content_query)))
        return garbage

    async def _collect_garbage(self, connection: AsyncConnection, project_id: int, garbage: Garbage) -> None:
        """Delete signatures and contents which nothing refers to anymore, with their terms in term statistics.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param garbage: Signatures and contents removed rows referred to
        """
        for chunk in _chunks(sorted(garbage.signature_ids), MAX_ARRAY_LENGTH):
            used = exists().where(
                ITEM_TABLE.c.project_id == SIGNATURE_TABLE.c.project_id,
                ITEM_TABLE.c.signature_id == SIGNATURE_TABLE.c.signature_id,
            )
            unused_query = select(SIGNATURE_TABLE.c.signature_id).where(
                SIGNATURE_TABLE.c.project_id == project_id,
                _any_id_of(SIGNATURE_TABLE.c.signature_id, chunk),
                not_(used),
            )
            unused = sorted(_int_set(await connection.execute(unused_query)))
            if unused:
                await self._change_term_stats(
                    connection, SIGNATURE_TABLE, "signature_id", project_id, unused, SIGNATURE_TERM_STAT_SOURCES, -1
                )
                await connection.execute(
                    delete(SIGNATURE_TABLE).where(
                        SIGNATURE_TABLE.c.project_id == project_id, _any_id_of(SIGNATURE_TABLE.c.signature_id, unused)
                    )
                )
        for chunk in _chunks(sorted(garbage.content_ids), MAX_ARRAY_LENGTH):
            references = [
                exists().where(
                    table.c.project_id == CONTENT_TABLE.c.project_id, table.c.content_id == CONTENT_TABLE.c.content_id
                )
                for table in (LOG_TABLE, MERGED_LOG_TABLE)
            ]
            references.append(
                exists().where(
                    SIGNATURE_TABLE.c.project_id == CONTENT_TABLE.c.project_id,
                    SIGNATURE_TABLE.c.content_ids.contains(array([CONTENT_TABLE.c.content_id])),
                )
            )
            unused_query = select(CONTENT_TABLE.c.content_id).where(
                CONTENT_TABLE.c.project_id == project_id,
                _any_id_of(CONTENT_TABLE.c.content_id, chunk),
                *[not_(reference) for reference in references],
            )
            unused = sorted(_int_set(await connection.execute(unused_query)))
            if unused:
                await self._change_term_stats(
                    connection, CONTENT_TABLE, "content_id", project_id, unused, CONTENT_TERM_STAT_SOURCES, -1
                )
                await connection.execute(
                    delete(CONTENT_TABLE).where(
                        CONTENT_TABLE.c.project_id == project_id, _any_id_of(CONTENT_TABLE.c.content_id, unused)
                    )
                )

    async def _refresh_signatures(
        self, connection: AsyncConnection, project_id: int, test_item_ids: Sequence[str]
    ) -> None:
        """Update signatures of Test Items which logs were removed.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param test_item_ids: Test Items, logs of which were removed; ones without logs are already deleted
        """
        query = (
            select(
                ITEM_TABLE.c.test_item_id,
                ITEM_TABLE.c.test_item_name,
                ITEM_TABLE.c.test_case_hash,
                func.array_agg(LOG_TABLE.c.content_id),
            )
            .select_from(
                ITEM_TABLE.join(
                    LOG_TABLE,
                    and_(
                        LOG_TABLE.c.project_id == ITEM_TABLE.c.project_id,
                        LOG_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
                    ),
                )
            )
            .where(ITEM_TABLE.c.project_id == project_id, _any_of(ITEM_TABLE.c.test_item_id, test_item_ids))
            .group_by(ITEM_TABLE.c.test_item_id, ITEM_TABLE.c.test_item_name, ITEM_TABLE.c.test_case_hash)
        )
        signatures: dict[str, SignatureData] = {
            str(test_item_id): SignatureData.create(content_ids, name, test_case_hash)
            for test_item_id, name, test_case_hash, content_ids in _rows(await connection.execute(query))
        }
        if not signatures:
            return
        signature_ids = await self._store_signatures(connection, project_id, signatures.values())
        rows = [
            (test_item_id, signature_ids[signature.signature_hash]) for test_item_id, signature in signatures.items()
        ]
        for chunk in _chunks(rows, MAX_STATEMENT_PARAMETERS // 2):
            changes = values(column("test_item_id", Text), column("signature_id", BigInteger), name="u").data(
                list(chunk)
            )
            await connection.execute(
                update(ITEM_TABLE)
                .where(ITEM_TABLE.c.project_id == project_id, ITEM_TABLE.c.test_item_id == changes.c.test_item_id)
                .values(signature_id=changes.c.signature_id)
            )

    # Reads of stored Test Items

    @staticmethod
    def _build_fetch_query(
        project_id: int, test_item_ids: Sequence[str], selection: FieldSelection
    ) -> CompoundSelect[Unpack[tuple[Any, ...]]]:
        """Build a query of Test Items with their nested objects as JSON, and of the contents of their logs.

        Contents are read once for all logs which refer to them.

        :param project_id: The project identifier
        :param test_item_ids: Test Item identifiers
        :param selection: Fields to read
        :return: Query of rows (kind, JSON object): `FETCHED_ITEM` rows have Test Item fields with "logs",
                 "merged_logs" and "issue_history" lists, `FETCHED_CONTENT` ones have content fields with "content_id"
        """
        item_condition = and_(ITEM_TABLE.c.project_id == project_id, _any_of(ITEM_TABLE.c.test_item_id, test_item_ids))
        item_fields = [ITEM_TABLE.c[name] for name in ITEM_FIELDS if name in selection.item_fields]
        nested: list[tuple[str, ColumnElement[Any]]] = [("fields", _json_object(item_fields))]
        content_fields: list[str] = []
        content_ids = []

        def nested_list(table: Table, columns: Sequence[ColumnElement[Any]]) -> ColumnElement[Any]:
            return (
                select(func.json_agg(aggregate_order_by(_json_object(columns), table.c.position)))
                .where(
                    table.c.project_id == ITEM_TABLE.c.project_id, table.c.test_item_id == ITEM_TABLE.c.test_item_id
                )
                .scalar_subquery()
            )

        if selection.log_fields:
            log_columns = [LOG_TABLE.c[name] for name in LOG_ROW_FIELDS if name in selection.log_fields]
            nested.append(
                ("logs", nested_list(LOG_TABLE, [LOG_TABLE.c.position, LOG_TABLE.c.content_id, *log_columns]))
            )
            content_fields.extend(name for name in LOG_SEARCH_FIELDS if name in selection.log_fields)
            content_ids.append(LOG_TABLE)
        if selection.merged_logs:
            merged_columns = [MERGED_LOG_TABLE.c[name] for name in MERGED_LOG_ROW_FIELDS]
            nested.append(
                (
                    "merged_logs",
                    nested_list(
                        MERGED_LOG_TABLE, [MERGED_LOG_TABLE.c.position, MERGED_LOG_TABLE.c.content_id, *merged_columns]
                    ),
                )
            )
            content_fields.extend(name for name in MERGED_LOG_CONTENT_FIELDS if name not in content_fields)
            content_ids.append(MERGED_LOG_TABLE)
        if selection.issue_history:
            history_columns = [
                HISTORY_TABLE.c.is_auto_analyzed,
                HISTORY_TABLE.c.issue_type,
                HISTORY_TABLE.c.timestamp,
                HISTORY_TABLE.c.issue_comment,
            ]
            nested.append(("issue_history", nested_list(HISTORY_TABLE, history_columns)))
        items = select(
            literal_column(f"'{FETCHED_ITEM}'").label("kind"),
            func.json_build_object(*[part for key, value in nested for part in (literal_column(f"'{key}'"), value)]),
        ).where(item_condition)
        parts: list[AnySelect] = [items]
        if content_fields:
            referred = union_all(
                *[
                    select(table.c.content_id).where(
                        table.c.project_id == project_id, _any_of(table.c.test_item_id, test_item_ids)
                    )
                    for table in content_ids
                ]
            )
            parts.append(
                select(
                    literal_column(f"'{FETCHED_CONTENT}'"),
                    _json_object([CONTENT_TABLE.c.content_id, *[CONTENT_TABLE.c[name] for name in content_fields]]),
                ).where(CONTENT_TABLE.c.project_id == project_id, CONTENT_TABLE.c.content_id.in_(referred))
            )
        return union_all(*parts)

    async def _fetch_items(
        self, connection: AsyncConnection, project_id: int, test_item_ids: Sequence[str], selection: FieldSelection
    ) -> dict[str, StoredItem]:
        """Read Test Items with their nested objects, one query per `esChunkNumber` Test Items.

        :param connection: Connection
        :param project_id: The project identifier
        :param test_item_ids: Test Item identifiers
        :param selection: Fields to read
        :return: Test Item identifiers mapped to stored Test Items, missing ones are left out
        """
        stored: dict[str, StoredItem] = {}
        for chunk in _chunks(test_item_ids, self.app_config.esChunkNumber):
            result = await connection.execute(self._build_fetch_query(project_id, chunk, selection))
            for item in _read_stored_items(_rows(result)):
                stored[item.fields["test_item_id"]] = item
        return stored

    async def _iter_items(
        self, project_id: int, condition: ColumnElement[bool], selection: FieldSelection
    ) -> AsyncGenerator[TestItemIndexData, None]:
        """Iterate over all Test Items of the project which meet the condition, page by page.

        Every page is read with its own connection, so no connection is held while the caller processes Test Items.

        :param project_id: The project identifier
        :param condition: Condition on the Test Item table
        :param selection: Fields to read
        :return: Async iterator of Test Items in the order of their identifiers
        """
        last_id: Optional[str] = None
        while True:
            conditions = [ITEM_TABLE.c.project_id == project_id, condition]
            if last_id is not None:
                conditions.append(ITEM_TABLE.c.test_item_id > last_id)
            query = (
                select(ITEM_TABLE.c.test_item_id)
                .where(*conditions)
                .order_by(ITEM_TABLE.c.test_item_id)
                .limit(self.app_config.esChunkNumber)
            )
            async with self._connect() as connection:
                test_item_ids: list[str] = list((await connection.execute(query)).scalars())
                if not test_item_ids:
                    return
                stored = await self._fetch_items(connection, project_id, test_item_ids, selection)
            for test_item_id in test_item_ids:
                if test_item_id in stored:
                    yield stored[test_item_id].to_model(selection)
            last_id = test_item_ids[-1]

    # Writes

    async def _index_chunk(
        self, connection: AsyncConnection, project_id: int, chunk: Sequence[TestItemIndexData]
    ) -> None:
        """Replace Test Items with the given ones.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param chunk: Test Items with unique identifiers
        """
        test_item_ids = [item.test_item_id for item in chunk]
        item_condition = _any_of(ITEM_TABLE.c.test_item_id, test_item_ids)
        # New Test Items have nothing to replace: one probe instead of three garbage queries and a delete
        probe = select(ITEM_TABLE.c.test_item_id).where(ITEM_TABLE.c.project_id == project_id, item_condition)
        is_new = (await connection.execute(probe.limit(1))).first() is None
        garbage = Garbage() if is_new else await self._find_garbage(connection, project_id, item_condition)
        log_contents = [[ContentData.of_log(log) for log in item.logs or []] for item in chunk]
        merged_contents = [
            ContentData.of_merged_log(merged) for item in chunk for merged in item.merged_small_logs or []
        ]
        content_ids = await self._store_contents(
            connection, project_id, [content for contents in log_contents for content in contents] + merged_contents
        )
        item_content_ids = [[content_ids[content.content_hash] for content in contents] for contents in log_contents]
        signatures = [
            SignatureData.create(ids, item.test_item_name, item.test_case_hash)
            for item, ids in zip(chunk, item_content_ids)
        ]
        signature_ids = await self._store_signatures(connection, project_id, signatures)
        if not is_new:
            await connection.execute(delete(ITEM_TABLE).where(ITEM_TABLE.c.project_id == project_id, item_condition))
        await self._insert_rows(
            connection,
            TestItemRow,
            [
                self._item_row(project_id, item, signature_ids[signature.signature_hash])
                for item, signature in zip(chunk, signatures)
            ],
        )
        await self._insert_rows(
            connection,
            LogRow,
            [row for item, ids in zip(chunk, item_content_ids) for row in self._log_rows(project_id, item, ids)],
        )
        await self._insert_rows(
            connection,
            MergedLogRow,
            [
                row
                for item in chunk
                for row in self._merged_log_rows(project_id, item.test_item_id, item.merged_small_logs, content_ids)
            ],
        )
        await self._insert_rows(
            connection,
            IssueHistoryRow,
            [
                self._history_row(project_id, item.test_item_id, position, entry)
                for item in chunk
                for position, entry in enumerate(item.issue_history or [])
            ],
        )
        if garbage:
            await self._collect_garbage(connection, project_id, garbage)

    async def index_test_items(self, project_id: str | int, test_items: list[TestItemIndexData]) -> BulkResponse:
        if not test_items:
            return BulkResponse(took=0, errors=False)
        project = int(project_id)
        # The last Test Item with the same ID wins, as in the OpenSearch bulk index
        unique_items = list({item.test_item_id: item for item in test_items}.values())
        succeeded = 0
        failed_ids: list[str] = []
        t_start = monotonic()
        for chunk in _chunks(unique_items, self.app_config.esChunkNumber):
            try:
                async with self._begin() as connection:
                    await self._index_chunk(connection, project, chunk)
                succeeded += len(chunk)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception(f"Failed to index {len(chunk)} test items of project {project}", exc_info=exc)
                failed_ids.extend(item.test_item_id for item in chunk)
        LOGGER.debug(f"Indexed {succeeded} test items in {round(monotonic() - t_start, 2)} sec")
        return BulkResponse(took=succeeded, errors=bool(failed_ids), failed_ids=failed_ids)

    @staticmethod
    async def _get_existing_ids(
        connection: AsyncConnection, project_id: int, test_item_ids: Sequence[str]
    ) -> set[str]:
        query = select(ITEM_TABLE.c.test_item_id).where(
            ITEM_TABLE.c.project_id == project_id, _any_of(ITEM_TABLE.c.test_item_id, list(test_item_ids))
        )
        return set((await connection.execute(query)).scalars())

    async def update_issue_history(self, project_id: str | int, updates: list[TestItemHistoryData]) -> BulkResponse:
        if not updates:
            return BulkResponse(took=0, errors=False)
        project = int(project_id)
        succeeded = 0
        failed_ids: list[str] = []
        for chunk in _chunks(updates, self.app_config.esChunkNumber):
            test_item_ids = list(dict.fromkeys(entry.test_item_id for entry in chunk))
            try:
                async with self._begin() as connection:
                    positions_query = (
                        select(ITEM_TABLE.c.test_item_id, func.coalesce(func.max(HISTORY_TABLE.c.position), -1))
                        .select_from(
                            ITEM_TABLE.outerjoin(
                                HISTORY_TABLE,
                                and_(
                                    HISTORY_TABLE.c.project_id == ITEM_TABLE.c.project_id,
                                    HISTORY_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
                                ),
                            )
                        )
                        .where(ITEM_TABLE.c.project_id == project, _any_of(ITEM_TABLE.c.test_item_id, test_item_ids))
                        .group_by(ITEM_TABLE.c.test_item_id)
                    )
                    last_positions: dict[str, int] = {
                        str(test_item_id): int(position)
                        for test_item_id, position in _rows(await connection.execute(positions_query))
                    }
                    history_rows: list[dict[str, Any]] = []
                    current: dict[str, TestItemHistoryData] = {}
                    chunk_failed: list[str] = []
                    for entry in chunk:
                        if entry.test_item_id not in last_positions:
                            chunk_failed.append(entry.test_item_id)
                            continue
                        last_positions[entry.test_item_id] += 1
                        position = last_positions[entry.test_item_id]
                        history_rows.append(self._history_row(project, entry.test_item_id, position, entry))
                        current[entry.test_item_id] = entry
                    await self._update_current_issue_types(connection, project, current)
                    await self._insert_rows(connection, IssueHistoryRow, history_rows)
                succeeded += len(history_rows)
                failed_ids.extend(chunk_failed)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception(f"Failed to update issue history of project {project}", exc_info=exc)
                failed_ids.extend(entry.test_item_id for entry in chunk)
        if failed_ids:
            LOGGER.error(f"{len(failed_ids)} of {len(updates)} issue history updates failed: {failed_ids}")
        return BulkResponse(took=succeeded, errors=bool(failed_ids), failed_ids=failed_ids)

    @staticmethod
    async def _update_current_issue_types(
        connection: AsyncConnection, project_id: int, current: dict[str, TestItemHistoryData]
    ) -> None:
        if not current:
            return
        rows_per_statement = MAX_STATEMENT_PARAMETERS // 3
        entries = list(current.items())
        for chunk in _chunks(entries, rows_per_statement):
            updates = values(
                column("test_item_id", Text), column("issue_type", Text), column("is_auto_analyzed", Boolean), name="u"
            ).data([(test_item_id, entry.issue_type, entry.is_auto_analyzed) for test_item_id, entry in chunk])
            await connection.execute(
                update(ITEM_TABLE)
                .where(ITEM_TABLE.c.project_id == project_id, ITEM_TABLE.c.test_item_id == updates.c.test_item_id)
                .values(issue_type=updates.c.issue_type, is_auto_analyzed=updates.c.is_auto_analyzed)
            )

    async def _replace_merged_logs(
        self, connection: AsyncConnection, project_id: int, updates: dict[str, MergedLogsClusterData]
    ) -> None:
        """Replace merged small logs of Test Items.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param updates: Identifiers of existing Test Items mapped to their new merged small logs
        """
        test_item_ids = sorted(updates)
        old_contents = (
            select(MERGED_LOG_TABLE.c.content_id)
            .distinct()
            .where(
                MERGED_LOG_TABLE.c.project_id == project_id, _any_of(MERGED_LOG_TABLE.c.test_item_id, test_item_ids)
            )
        )
        garbage = Garbage(content_ids=_int_set(await connection.execute(old_contents)))
        content_ids = await self._store_contents(
            connection,
            project_id,
            [ContentData.of_merged_log(merged) for update in updates.values() for merged in update.merged_small_logs],
        )
        await connection.execute(
            delete(MERGED_LOG_TABLE).where(
                MERGED_LOG_TABLE.c.project_id == project_id, _any_of(MERGED_LOG_TABLE.c.test_item_id, test_item_ids)
            )
        )
        await self._insert_rows(
            connection,
            MergedLogRow,
            [
                row
                for test_item_id, update in updates.items()
                for row in self._merged_log_rows(project_id, test_item_id, update.merged_small_logs, content_ids)
            ],
        )
        if garbage:
            await self._collect_garbage(connection, project_id, garbage)

    async def update_cluster_info(
        self,
        project_id: str | int,
        updates: list[LogClusterData],
        merged_updates: Optional[list[MergedLogsClusterData]] = None,
        refresh: bool = False,
        chunk_size: Optional[int] = None,
    ) -> BulkResponse:
        # Changes are visible to searches right after the transaction commit, so `refresh` is not needed
        if not updates and not merged_updates:
            return BulkResponse(took=0, errors=False)
        project = int(project_id)
        batch_size = chunk_size or self.app_config.esChunkNumber
        succeeded = 0
        failed_ids: list[str] = []
        for chunk in _chunks(updates, batch_size):
            try:
                async with self._begin() as connection:
                    existing = await self._get_existing_ids(
                        connection, project, list(dict.fromkeys(update.test_item_id for update in chunk))
                    )
                    rows = [
                        (
                            update.test_item_id,
                            update.log_id,
                            update.cluster_id,
                            update.cluster_message,
                            update.cluster_with_numbers,
                        )
                        for update in chunk
                        if update.test_item_id in existing
                    ]
                    await self._update_log_clusters(connection, project, rows)
                succeeded += len(rows)
                failed_ids.extend(update.test_item_id for update in chunk if update.test_item_id not in existing)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception(f"Failed to update cluster info of project {project}", exc_info=exc)
                failed_ids.extend(update.test_item_id for update in chunk)
        for merged_chunk in _chunks(merged_updates or [], batch_size):
            try:
                async with self._begin() as connection:
                    latest = {update.test_item_id: update for update in merged_chunk}
                    existing = await self._get_existing_ids(connection, project, list(latest))
                    await self._replace_merged_logs(
                        connection,
                        project,
                        {test_item_id: update for test_item_id, update in latest.items() if test_item_id in existing},
                    )
                succeeded += sum(1 for update in merged_chunk if update.test_item_id in existing)
                failed_ids.extend(
                    update.test_item_id for update in merged_chunk if update.test_item_id not in existing
                )
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception(f"Failed to update merged logs of project {project}", exc_info=exc)
                failed_ids.extend(update.test_item_id for update in merged_chunk)
        if failed_ids:
            LOGGER.error(f"{len(failed_ids)} cluster info updates failed: {failed_ids}")
        return BulkResponse(took=succeeded, errors=bool(failed_ids), failed_ids=failed_ids)

    @staticmethod
    async def _update_log_clusters(
        connection: AsyncConnection, project_id: int, rows: list[tuple[str, str, str, str, bool]]
    ) -> None:
        rows_per_statement = MAX_STATEMENT_PARAMETERS // 5
        for chunk in _chunks(rows, rows_per_statement):
            updates = values(
                column("test_item_id", Text),
                column("log_id", Text),
                column("cluster_id", Text),
                column("cluster_message", Text),
                column("cluster_with_numbers", Boolean),
                name="u",
            ).data(list(chunk))
            await connection.execute(
                update(LOG_TABLE)
                .where(
                    LOG_TABLE.c.project_id == project_id,
                    LOG_TABLE.c.test_item_id == updates.c.test_item_id,
                    LOG_TABLE.c.log_id == updates.c.log_id,
                )
                .values(
                    cluster_id=updates.c.cluster_id,
                    cluster_message=updates.c.cluster_message,
                    cluster_with_numbers=updates.c.cluster_with_numbers,
                )
            )

    # Deletes

    async def delete_index(self, project_id: str | int) -> bool:
        project = int(project_id)
        LOGGER.info(f"Deleting all test items of project {project}")
        try:
            async with self._begin() as connection:
                result = await connection.execute(delete(ITEM_TABLE).where(ITEM_TABLE.c.project_id == project))
                for table in (SIGNATURE_TABLE, CONTENT_TABLE, TERM_STAT_TABLE):
                    await connection.execute(delete(table).where(table.c.project_id == project))
            # As an OpenSearch index which does not exist, a project without data is not deleted
            return result.rowcount > 0
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.exception(f"Failed to delete test items of project {project}", exc_info=exc)
            return False

    async def _clean_up_items(
        self,
        connection: AsyncConnection,
        project_id: int,
        test_item_ids: Sequence[str],
        removed_log_ids: Sequence[str],
        garbage: Garbage,
    ) -> None:
        """Delete Test Items left without logs, remove merged entries of removed logs, update counts and signatures.

        :param connection: Connection in a transaction
        :param project_id: The project identifier
        :param test_item_ids: Test Items, logs of which were removed
        :param removed_log_ids: Identifiers of removed logs
        :param garbage: Contents of removed logs, signatures and contents which were removed are added to it
        """
        item_condition = _any_of(ITEM_TABLE.c.test_item_id, test_item_ids)
        signatures_query = (
            select(ITEM_TABLE.c.signature_id).distinct().where(ITEM_TABLE.c.project_id == project_id, item_condition)
        )
        garbage.signature_ids.update(_int_set(await connection.execute(signatures_query)))
        # Merged entries are deleted before Test Items: deleting a Test Item cascades to its merged entries, and
        # their contents would not be collected then
        merged_item_logs = exists().where(
            LOG_TABLE.c.project_id == MERGED_LOG_TABLE.c.project_id,
            LOG_TABLE.c.test_item_id == MERGED_LOG_TABLE.c.test_item_id,
        )
        merged_result = await connection.execute(
            delete(MERGED_LOG_TABLE)
            .where(
                MERGED_LOG_TABLE.c.project_id == project_id,
                _any_of(MERGED_LOG_TABLE.c.test_item_id, test_item_ids),
                or_(MERGED_LOG_TABLE.c.log_ids.overlap(_text_array(removed_log_ids)), not_(merged_item_logs)),
            )
            .returning(MERGED_LOG_TABLE.c.content_id)
        )
        garbage.content_ids.update(_int_set(merged_result))
        item_logs = exists().where(
            LOG_TABLE.c.project_id == ITEM_TABLE.c.project_id, LOG_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id
        )
        await connection.execute(
            delete(ITEM_TABLE).where(ITEM_TABLE.c.project_id == project_id, item_condition, not_(item_logs))
        )
        log_count = (
            select(func.count())
            .where(
                LOG_TABLE.c.project_id == ITEM_TABLE.c.project_id,
                LOG_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
            )
            .scalar_subquery()
        )
        await connection.execute(
            update(ITEM_TABLE).where(ITEM_TABLE.c.project_id == project_id, item_condition).values(log_count=log_count)
        )
        await self._refresh_signatures(connection, project_id, test_item_ids)
        await self._collect_garbage(connection, project_id, garbage)

    async def delete_logs_by_ids(self, project_id: str | int, log_ids: list[str]) -> int:
        if not log_ids:
            return 0
        project = int(project_id)
        LOGGER.info(f"Deleting {len(log_ids)} logs of project {project}")
        t_start = monotonic()
        unique_log_ids = list(dict.fromkeys(str(log_id) for log_id in log_ids))
        changed = 0
        for chunk in _chunks(unique_log_ids, self.app_config.esChunkNumber):
            try:
                async with self._begin() as connection:
                    result = await connection.execute(
                        delete(LOG_TABLE)
                        .where(LOG_TABLE.c.project_id == project, _any_of(LOG_TABLE.c.log_id, chunk))
                        .returning(LOG_TABLE.c.test_item_id, LOG_TABLE.c.content_id)
                    )
                    removed = [(str(test_item_id), int(content_id)) for test_item_id, content_id in _rows(result)]
                    test_item_ids = sorted({test_item_id for test_item_id, _ in removed})
                    if test_item_ids:
                        garbage = Garbage(content_ids={content_id for _, content_id in removed})
                        await self._clean_up_items(connection, project, test_item_ids, chunk, garbage)
                changed += len(test_item_ids)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception(f"Failed to delete logs of project {project}", exc_info=exc)
        LOGGER.info(f"Deleted logs from {changed} test items in {round(monotonic() - t_start, 2)} sec")
        return changed

    async def _delete_items_by(self, project_id: int, condition: ColumnElement[bool]) -> int:
        try:
            async with self._begin() as connection:
                garbage = await self._find_garbage(connection, project_id, condition)
                result = await connection.execute(
                    delete(ITEM_TABLE).where(ITEM_TABLE.c.project_id == project_id, condition)
                )
                if garbage:
                    await self._collect_garbage(connection, project_id, garbage)
            return result.rowcount
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.exception(f"Failed to delete test items of project {project_id}", exc_info=exc)
            return 0

    async def delete_test_items(self, project_id: str | int, test_item_ids: list[str]) -> int:
        if not test_item_ids:
            return 0
        project = int(project_id)
        ids = [str(test_item_id) for test_item_id in test_item_ids]
        deleted = 0
        for chunk in _chunks(ids, self.app_config.esChunkNumber):
            deleted += await self._delete_items_by(project, _any_of(ITEM_TABLE.c.test_item_id, chunk))
        LOGGER.info(f"Deleted {deleted} test items of project {project}")
        return deleted

    async def delete_by_launch_ids(self, project_id: str | int, launch_ids: list[str]) -> int:
        if not launch_ids:
            return 0
        project = int(project_id)
        ids = [str(launch_id) for launch_id in launch_ids]
        deleted = 0
        for chunk in _chunks(ids, self.app_config.esChunkNumber):
            deleted += await self._delete_items_by(project, _any_of(ITEM_TABLE.c.launch_id, chunk))
        LOGGER.info(f"Deleted {deleted} test items of {len(launch_ids)} launches of project {project}")
        return deleted

    @staticmethod
    def _parse_interval(start_date: str, end_date: str) -> Optional[tuple[datetime, datetime]]:
        start = parse_datetime(start_date)
        end = parse_datetime(end_date)
        if start is None or end is None:
            LOGGER.error(f"Unable to parse the interval from '{start_date}' to '{end_date}'")
            return None
        return start, end

    async def delete_by_launch_start_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        interval = self._parse_interval(start_date, end_date)
        if interval is None:
            return 0
        start, end = interval
        launch_start_time = ITEM_TABLE.c.launch_start_time
        # OpenSearch rounds a date without time up to the end of the day for the end of a range
        if is_date_only(end_date):
            end_condition = launch_start_time < end + timedelta(days=1)
        else:
            end_condition = launch_start_time <= end
        return await self._delete_items_by(int(project_id), and_(launch_start_time >= start, end_condition))

    async def delete_by_log_time_range(self, project_id: str | int, start_date: str, end_date: str) -> int:
        interval = self._parse_interval(start_date, end_date)
        if interval is None:
            return 0
        start, end = interval
        project = int(project_id)
        try:
            async with self._begin() as connection:
                result = await connection.execute(
                    delete(LOG_TABLE)
                    .where(LOG_TABLE.c.project_id == project, LOG_TABLE.c.log_time.between(start, end))
                    .returning(LOG_TABLE.c.test_item_id, LOG_TABLE.c.log_id, LOG_TABLE.c.content_id)
                )
                removed: list[tuple[str, str, int]] = [
                    (str(test_item_id), str(log_id), int(content_id))
                    for test_item_id, log_id, content_id in _rows(result)
                ]
                if removed:
                    await self._clean_up_items(
                        connection,
                        project,
                        sorted({test_item_id for test_item_id, _, _ in removed}),
                        sorted({log_id for _, log_id, _ in removed}),
                        Garbage(content_ids={content_id for _, _, content_id in removed}),
                    )
            return len(removed)
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.exception(f"Failed to delete logs by log time of project {project}", exc_info=exc)
            return 0

    # Term queries

    async def _build_term_queries(
        self, connection: AsyncConnection, project_id: int, requests: Sequence[TermRequest]
    ) -> list[TermQuery]:
        """Build term queries of the terms stored contents of the project have, as `more_like_this` does.

        Request texts are split into lexemes with the text search configuration of the schema, and their statistics
        are read, with one query.

        :param connection: Connection
        :param project_id: The project identifier
        :param requests: Request texts with their fields
        :return: Queries, in the order of requests
        """
        lexemes: list[list[LexemeStat]] = [[] for _ in requests]
        doc_counts: list[dict[str, int]] = [{} for _ in requests]
        totals: dict[str, int] = {}
        if any(request.text.strip() for request in requests):
            query = build_request_terms_query(
                project_id,
                [request.text for request in requests],
                [request.stat_field for request in requests],
                self.text_search_config,
            )
            for ordinal, stat_field, lexeme, frequency, first_position, doc_count in _rows(
                await connection.execute(query)
            ):
                if int(ordinal) == 0:
                    totals[str(stat_field)] = int(doc_count)
                    continue
                position = int(ordinal) - 1
                lexemes[position].append(LexemeStat(str(lexeme), int(frequency or 0), int(first_position or 0)))
                if doc_count:
                    doc_counts[position][str(lexeme)] = int(doc_count)
        queries = []
        for request, text_lexemes, text_doc_counts in zip(requests, lexemes, doc_counts):
            text_lexemes.sort(key=lambda stat: stat.first_position)
            total = totals.get(request.stat_field, 0)
            terms = select_query_terms(text_lexemes, request.max_query_terms, text_doc_counts, total)
            queries.append(TermQuery.create(terms, request.min_should_match, text_doc_counts, total))
        return queries

    # Similar Test Item searches

    async def _prepare_item_searches(
        self,
        connection: AsyncConnection,
        project_id: int,
        requests: Sequence[tuple[TestItemIndexData, ItemSearchOptions]],
    ) -> list[Optional[ItemSearch]]:
        """Prepare searches of Test Items similar to request ones, the term queries of all of them are built at once.

        :param connection: Connection
        :param project_id: The project identifier
        :param requests: Request Test Items with search options
        :return: Searches in the order of requests, None for request Test Items without logs to search by
        """
        term_requests, selections = self._collect_term_requests(requests)
        term_queries = iter(await self._build_term_queries(connection, project_id, term_requests))
        searches: list[Optional[ItemSearch]] = []
        for (request_item, options), selection in zip(requests, selections):
            if selection is None:
                searches.append(None)
                continue
            message_field, logs = selection
            searches.append(
                self._build_item_search(project_id, request_item, options, message_field, logs, term_queries)
            )
        return searches

    def _collect_term_requests(
        self, requests: Sequence[tuple[TestItemIndexData, ItemSearchOptions]]
    ) -> tuple[list[TermRequest], list[Optional[tuple[str, list[tuple[int, Any]]]]]]:
        """Choose logs to search by of request Test Items, and collect texts to build term queries of.

        Every chosen log gives a message and a found exceptions request, then every request Test Item with chosen logs
        gives a test name request; `_build_item_search` takes term queries in the same order.

        :param requests: Request Test Items with search options
        :return: Term requests, and the message field with chosen logs (index, log) of each request Test Item, None
                 for request Test Items without logs to search by
        """
        term_requests: list[TermRequest] = []
        selections: list[Optional[tuple[str, list[tuple[int, Any]]]]] = []
        exceptions_stat_field = get_term_stat_field(ContentKind.LOG, "found_exceptions")
        for request_item, options in requests:
            message_field = options.builder.choose_message_field(options.number_of_log_lines)
            logs = options.builder.select_logs(request_item, message_field)
            if not logs:
                selections.append(None)
                continue
            max_query_terms = options.builder.get_terms_per_log(len(logs))
            selections.append((message_field, logs))
            message_stat_field = get_term_stat_field(ContentKind.LOG, message_field)
            for _, log in logs:
                term_requests.append(
                    TermRequest(
                        (getattr(log, message_field, None) or "").strip(),
                        message_stat_field,
                        max_query_terms,
                        "5<" + options.min_should_match,
                    )
                )
                term_requests.append(
                    TermRequest((log.found_exceptions or "").strip(), exceptions_stat_field, max_query_terms, "1")
                )
            term_requests.append(
                TermRequest(
                    (request_item.test_item_name or "").strip(),
                    TEST_ITEM_NAME_STAT_FIELD,
                    self.search_cfg.MaxQueryTerms,
                    "1",
                )
            )
        return term_requests, selections

    @staticmethod
    def _build_item_search(
        project_id: int,
        request_item: TestItemIndexData,
        options: ItemSearchOptions,
        message_field: str,
        logs: list[tuple[int, Any]],
        term_queries: Iterator[TermQuery],
    ) -> ItemSearch:
        """Build a search of Test Items similar to a request one, see `_collect_term_requests`.

        :param project_id: The project identifier
        :param request_item: Request Test Item
        :param options: Search options
        :param message_field: Message field to search by
        :param logs: Chosen logs of the request Test Item with their indices
        :param term_queries: Term queries in the order of term requests, the ones of the search are taken
        :return: The search
        """
        clauses = []
        for log_index, log in logs:
            message_query = next(term_queries)
            exceptions_query = next(term_queries)
            clauses.append(
                LogClause(
                    log_index,
                    message_query,
                    exceptions_query if (log.found_exceptions or "").strip() else None,
                    (log.potential_status_codes or "").strip(),
                )
            )
        name_query = next(term_queries)
        return ItemSearch(
            project_id=project_id,
            request_item=request_item,
            message_field=message_field,
            clauses=tuple(clauses),
            min_clauses=calculate_min_should_match(options.min_logs_to_match, len(clauses)),
            name_query=name_query if (request_item.test_item_name or "").strip() else None,
            filter_status_codes=options.builder.filter_by_status_codes,
            filter_no_defect=options.filter_no_defect,
            exclude_issue_type=options.exclude_issue_type,
            constraints=parse_term_clauses(options.constraints, ITEM_TABLE),
            size=options.size,
            origin=parse_datetime(request_item.start_time),
        )

    def _build_clause_queries(self, states: Sequence[SearchState]) -> list[AnySelect]:
        """Build queries of log contents matching request logs, as `ItemQueryBuilder._build_log_clause` builds clauses.

        :param states: Searches
        :return: Queries of rows (search position, request log index, content ID, score), one per request log
        """
        parts = []
        for state in states:
            search = state.search
            message_tsv = CONTENT_TABLE.c[get_tsv_column_name(search.message_field)]
            for clause in search.clauses:
                if not clause.message.can_match:
                    continue
                score: ColumnElement[float] = clause.message.share(message_tsv) * BOOST_MESSAGE
                if clause.found_exceptions is not None:
                    score = score + clause.found_exceptions.score(
                        CONTENT_TABLE.c.found_exceptions_tsv, BOOST_ERROR_IDENTITY
                    )
                if clause.status_codes:
                    score = (
                        score
                        + case(
                            (
                                same_status_codes(CONTENT_TABLE.c.potential_status_codes, clause.status_codes),
                                BOOST_ERROR_IDENTITY,
                            ),
                            else_=0.0,
                        )
                        + case(
                            (
                                contains_status_codes(
                                    CONTENT_TABLE.c.potential_status_codes_tsv,
                                    clause.status_codes,
                                    self.text_search_config,
                                ),
                                BOOST_ERROR_IDENTITY * CONTAINED_SEQUENCE_BOOST_FACTOR,
                            ),
                            else_=0.0,
                        )
                    )
                conditions = [
                    CONTENT_TABLE.c.project_id == search.project_id,
                    CONTENT_TABLE.c.kind == int(ContentKind.LOG),
                    clause.message.match(message_tsv),
                ]
                if search.filter_status_codes:
                    # Logs with different status codes are different failures, however similar their texts are
                    conditions.append(same_status_codes(CONTENT_TABLE.c.potential_status_codes, clause.status_codes))
                parts.append(
                    select(
                        cast(literal(state.position), Integer).label("position"),
                        cast(literal(clause.log_index), Integer).label("clause"),
                        CONTENT_TABLE.c.content_id,
                        cast(score, Float).label("score"),
                    ).where(*conditions)
                )
        return parts

    async def _find_matches(
        self, connection: AsyncConnection, project_id: int, states: Sequence[SearchState]
    ) -> tuple[dict[int, SignatureMatch], Optional[datetime]]:
        """Find log contents which match request logs and signatures with them, of all searches at once.

        One query per `MAX_UNION_PARTS` request logs reads the matched contents, the signatures with them and the
        latest start time of the project's Test Items. Signatures are looked up by chunks of
        `SIGNATURE_LOOKUP_CHUNK_SIZE` matched contents, a signature with contents of several chunks is read once per
        chunk.

        :param connection: Connection
        :param project_id: The project identifier
        :param states: Searches, matched contents are put into them
        :return: Signatures with any matched content, the latest start time of Test Items, if there are ones
        """
        by_position = {state.position: state for state in states}
        signatures: dict[int, SignatureMatch] = {}
        latest_start: Optional[datetime] = None
        for index, chunk in enumerate(_chunks(self._build_clause_queries(states), MAX_UNION_PARTS)):
            matched = union_all(*chunk).cte("matched")
            distinct_ids = select(matched.c.content_id).distinct().subquery("distinct_ids")
            numbered_ids = select(
                distinct_ids.c.content_id,
                (
                    (func.row_number().over(order_by=distinct_ids.c.content_id) - 1) // SIGNATURE_LOOKUP_CHUNK_SIZE
                ).label("chunk"),
            ).subquery("numbered_ids")
            id_chunks = (
                select(func.array_agg(numbered_ids.c.content_id).label("content_ids"))
                .group_by(numbered_ids.c.chunk)
                .subquery("id_chunks")
            )
            parts: list[AnySelect] = [
                select(
                    literal(MATCHED_CONTENT, Text).label("kind"),
                    matched.c.position,
                    matched.c.clause,
                    matched.c.content_id,
                    matched.c.score,
                    cast(null(), BigInteger).label("signature_id"),
                    cast(null(), ARRAY(BigInteger)).label("content_ids"),
                    cast(null(), BigInteger).label("test_case_hash"),
                    cast(null(), ARRAY(Text)).label("name_lexemes"),
                    cast(null(), TIMESTAMP).label("latest_start"),
                ),
                select(
                    literal(MATCHED_SIGNATURE, Text),
                    cast(null(), Integer),
                    cast(null(), Integer),
                    cast(null(), BigInteger),
                    cast(null(), Float),
                    SIGNATURE_TABLE.c.signature_id,
                    SIGNATURE_TABLE.c.content_ids,
                    SIGNATURE_TABLE.c.test_case_hash,
                    func.tsvector_to_array(SIGNATURE_TABLE.c.test_item_name_tsv),
                    cast(null(), TIMESTAMP),
                )
                .select_from(id_chunks)
                .join(
                    SIGNATURE_TABLE,
                    and_(
                        SIGNATURE_TABLE.c.project_id == project_id,
                        SIGNATURE_TABLE.c.content_ids.overlap(id_chunks.c.content_ids),
                    ),
                ),
            ]
            if index == 0 and any(state.search.origin is not None for state in states):
                parts.append(
                    select(
                        literal(LATEST_START, Text),
                        cast(null(), Integer),
                        cast(null(), Integer),
                        cast(null(), BigInteger),
                        cast(null(), Float),
                        cast(null(), BigInteger),
                        cast(null(), ARRAY(BigInteger)),
                        cast(null(), BigInteger),
                        cast(null(), ARRAY(Text)),
                        func.max(type_coerce(ITEM_TABLE.c.start_time, TIMESTAMP)),
                    ).where(ITEM_TABLE.c.project_id == project_id)
                )
            for row in _rows(await connection.execute(union_all(*parts))):
                kind = row[0]
                if kind == MATCHED_CONTENT:
                    _, position, clause_index, content_id, content_score = row[:5]
                    matched_contents = by_position[int(position)].matched
                    matched_contents.setdefault(int(clause_index), {})[int(content_id)] = float(content_score)
                elif kind == MATCHED_SIGNATURE:
                    signature_id, content_ids, test_case_hash, name_lexemes = row[5:9]
                    signatures[int(signature_id)] = SignatureMatch(
                        int(signature_id), tuple(content_ids), test_case_hash, tuple(name_lexemes or ())
                    )
                else:
                    latest_start = row[9]
        return signatures, latest_start

    @staticmethod
    def _score_name(name_query: Optional[TermQuery], name_lexemes: Sequence[str], average_length: float) -> float:
        """Score a test name as OpenSearch BM25 does: its rarer matched terms weigh more, a longer name weighs less.

        The score is normalized by the score of a name of the average length with all query terms, so a name of the
        average length with all of them scores `BOOST_SUPPORTING`, the boost of the OpenSearch clause.

        :param name_query: Query of the request test name
        :param name_lexemes: Lexemes of the stored test name
        :param average_length: Average number of lexemes of the names of the candidates
        :return: The score
        """
        if name_query is None or not name_query.can_match:
            return 0.0
        lexemes = set(name_lexemes)
        matched = [position for position, term in enumerate(name_query.terms) if term in lexemes]
        if len(matched) < name_query.required:
            return 0.0
        weights = name_query.weights or (1.0,) * len(name_query.terms)
        relative_length = len(lexemes) / average_length if average_length > 0 else 1.0
        length_norm = (BM25_K1 + 1) / (1 + BM25_K1 * (1 - BM25_B + BM25_B * relative_length))
        return sum(weights[position] for position in matched) * length_norm / sum(weights) * BOOST_SUPPORTING

    def _score_signature(
        self, state: SearchState, signature: SignatureMatch, cache: SignatureScoreCache
    ) -> Optional[float]:
        """Score a signature for a search: the text score of its contents, the test name and case hash scores.

        :param state: The search with matched contents
        :param signature: The signature to score
        :param cache: Scores computed for other signatures of the same scoring, new scores are put into it
        :return: The score, or None if the signature's contents match fewer request logs than the search requires
        """
        text_key = (state.position, signature.content_ids)
        if text_key not in cache.text_scores:
            cache.text_scores[text_key] = self._score_contents(state, signature.content_ids)
        text_score = cache.text_scores[text_key]
        if text_score is None:
            return None
        name_key = (state.position, signature.name_lexemes)
        name_score = cache.name_scores.get(name_key)
        if name_score is None:
            name_score = self._score_name(state.search.name_query, signature.name_lexemes, cache.average_name_length)
            cache.name_scores[name_key] = name_score
        score = text_score + name_score
        test_case_hash = state.search.request_item.test_case_hash
        if test_case_hash and signature.test_case_hash == test_case_hash:
            score += abs(self.search_cfg.BoostTestCaseHash)
        return score

    def _score_signatures(self, states: Sequence[SearchState], signatures: dict[int, SignatureMatch]) -> None:
        """Score signatures with matched contents: the best content per request log, the test name and case hash.

        Many signatures share a content set or a test name, so the text score is computed once per search and content
        set, and the name score once per search and name.

        :param states: Searches with matched contents, signatures which match enough request logs are put into them
        :param signatures: Signatures with any matched content
        """
        searches_by_content = _index_searches_by_content(states)
        named = [len(set(signature.name_lexemes)) for signature in signatures.values() if signature.name_lexemes]
        cache = SignatureScoreCache(sum(named) / len(named) if named else 0.0)
        scored: dict[int, dict[int, ScoredSignature]] = {state.position: {} for state in states}
        searches_by_contents: dict[tuple[int, ...], list[SearchState]] = {}
        for signature in signatures.values():
            content_ids = signature.content_ids
            signature_searches = searches_by_contents.get(content_ids)
            if signature_searches is None:
                signature_searches = list(
                    {
                        id(state): state
                        for content_id in content_ids
                        for state in searches_by_content.get(content_id, ())
                    }.values()
                )
                searches_by_contents[content_ids] = signature_searches
            for state in signature_searches:
                score = self._score_signature(state, signature, cache)
                if score is not None:
                    scored[state.position][signature.signature_id] = ScoredSignature(signature.signature_id, score)
        for state in states:
            state.signatures = sorted(scored[state.position].values(), key=lambda item: -item.score)

    @staticmethod
    def _score_contents(state: SearchState, content_ids: Sequence[int]) -> Optional[float]:
        """Score a content set for a search: the sum of the best content score per request log.

        :param state: The search with matched contents
        :param content_ids: The content set of a signature
        :return: The score, or None if the content set matches fewer request logs than the search requires
        """
        text_score = 0.0
        matched_clauses = 0
        for clause_contents in state.matched.values():
            best = max(
                (clause_contents[content] for content in content_ids if content in clause_contents),
                default=None,
            )
            if best is not None:
                text_score += best
                matched_clauses += 1
        if matched_clauses < state.search.min_clauses:
            return None
        return text_score

    @staticmethod
    def _item_filters(search: ItemSearch) -> list[ColumnElement[bool]]:
        """Build Test Item conditions of a search, the counterpart of the top level `bool` query filters.

        The request Test Item is excluded by the query of signatures.

        :param search: The search
        :return: Conditions
        """
        issue_type = ITEM_TABLE.c.issue_type
        conditions: list[ColumnElement[bool]] = [issue_type.is_not(None), not_(issue_type.ilike("ti%"))]
        if search.filter_no_defect:
            conditions.append(not_(issue_type.ilike("nd%")))
        if search.exclude_issue_type:
            conditions.append(issue_type.is_distinct_from(search.exclude_issue_type))
        conditions.extend(search.constraints.conditions)
        return conditions

    @staticmethod
    def _signature_item_columns() -> list[ColumnElement[Any]]:
        return [
            ITEM_TABLE.c.test_item_id,
            ITEM_TABLE.c.launch_name,
            ITEM_TABLE.c.launch_id,
            ITEM_TABLE.c.is_auto_analyzed,
            # Read as is, the time decay is calculated of it
            type_coerce(ITEM_TABLE.c.start_time, TIMESTAMP).label("start_time"),
        ]

    @staticmethod
    def _build_signatures_cte(rows: Sequence[SignatureRead], name: str, classes_number: int = 0) -> CTE:
        """Build rows of signatures to read Test Items of, with their searches.

        :param rows: Signatures of searches to read Test Items of
        :param name: Name of the CTE
        :param classes_number: Number of boost classes, every row tells which of them to read
        :return: CTE of rows (search position, request Test Item ID, origin, signature ID, signature score, whether to
                 read every boost class)
        """
        positions: list[int] = []
        request_ids: list[str] = []
        origins: list[Optional[datetime]] = []
        signature_ids: list[int] = []
        scores: list[float] = []
        for row in rows:
            positions.append(row.state.position)
            request_ids.append(str(row.state.search.request_item.test_item_id))
            origins.append(row.state.search.origin)
            signature_ids.append(row.signature.signature_id)
            scores.append(row.signature.score)
        arrays: list[ColumnElement[Any]] = [
            cast(literal(positions, ARRAY(Integer)), ARRAY(Integer)),
            _text_array(request_ids),
            cast(literal(origins, ARRAY(TIMESTAMP)), ARRAY(TIMESTAMP)),
            _id_array(signature_ids),
            cast(literal(scores, ARRAY(Float)), ARRAY(Float)),
        ]
        columns: list[ColumnElement[Any]] = [
            column("position", Integer),
            column("request_item_id", Text),
            column("origin", TIMESTAMP),
            column("signature_id", BigInteger),
            column("signature_score", Float),
        ]
        for index in range(classes_number):
            flags = [row.read_classes[index] for row in rows]
            arrays.append(cast(literal(flags, ARRAY(Boolean)), ARRAY(Boolean)))
            columns.append(column(f"read_class_{index}", Boolean))
        table = func.unnest(*arrays).table_valued(*columns).render_derived()
        return select(*table.c).cte(name)

    def _select_best_items(self, search: ItemSearch, candidates: Subquery) -> AnySelect:
        """Select the best Test Items of candidates of every search: the signature score with boosts, decayed by time.

        :param search: One of the searches, they have the same boosts and size
        :param candidates: Candidate Test Items with their search positions, origins and signature scores
        :return: Query of rows (search position, Test Item ID, score, start time)
        """
        score: ColumnElement[float] = candidates.c.signature_score
        for boost in search.constraints.boosts:
            if boost.boost:
                score = score + case((candidates.c[boost.field] == boost.value, boost.boost), else_=0.0)
        if search.origin is not None:
            score = score * build_time_decay(
                candidates.c.start_time,
                candidates.c.origin,
                self.search_cfg.TimeWeightDecay,
                DEFAULT_MIN_TIME_DECAY_MULTIPLIER,
            )
        labeled = score.label("score")
        rank = (
            func.row_number()
            .over(
                partition_by=candidates.c.position,
                order_by=(score.desc(), candidates.c.start_time.desc().nulls_last(), candidates.c.test_item_id.desc()),
            )
            .label("rank")
        )
        ranked = select(
            candidates.c.position, candidates.c.test_item_id, labeled, candidates.c.start_time, rank
        ).subquery("ranked")
        return select(ranked.c.position, ranked.c.test_item_id, ranked.c.score, ranked.c.start_time).where(
            ranked.c.rank <= search.size
        )

    def _get_later_sides(self, origin: ColumnElement[Any]) -> list[tuple[ColumnElement[bool], tuple[Any, ...]]]:
        """Split Test Items started after the request time into ranges, which are read in the order of found ones.

        Found Test Items with the same score are ordered by the start time, the latest first. Closer Test Items are
        better, but time decay has the same multiplier up to its offset and beyond its lowest multiplier, where the
        latest Test Items are the best; Test Items with the same start time are ordered by the identifier.

        :param origin: The request start time
        :return: Conditions of the ranges with the order to read Test Items of each of them in
        """
        start_time = ITEM_TABLE.c.start_time
        test_item_id = ITEM_TABLE.c.test_item_id
        latest_first = (start_time.desc(), test_item_id.desc())
        closest_first = (start_time.asc(), test_item_id.desc())
        decay_start, decay_end = get_time_decay_bounds(
            self.search_cfg.TimeWeightDecay, DEFAULT_MIN_TIME_DECAY_MULTIPLIER
        )
        sides: list[tuple[ColumnElement[bool], tuple[Any, ...]]] = []
        after: ColumnElement[bool] = start_time > origin
        if decay_start > 0:
            decay_start_time = origin + timedelta(days=decay_start)
            sides.append((and_(after, start_time <= decay_start_time), latest_first))
            after = start_time > decay_start_time
        if decay_end is None:
            sides.append((after, closest_first))
            return sides
        if decay_end > decay_start:
            decay_end_time = origin + timedelta(days=decay_end)
            sides.append((and_(after, start_time < decay_end_time), closest_first))
            after = start_time >= decay_end_time
        sides.append((after, latest_first))
        return sides

    def _build_signature_items_query(
        self, search: ItemSearch, rows: Sequence[SignatureRead], classes: Sequence[ItemClass], later_items: bool
    ) -> AnySelect:
        """Build a query of the best Test Items of signatures, of the closest in time ones of every boost class.

        Test Items of a signature in the same boost class differ by time decay only, so the `size` ones closest in time
        to the request are the best ones of the class; time decay is the same on both sides of the request time. Test
        Items started after the request are read by ranges, see `_get_later_sides`. Test Items without the start time
        or the auto-analysis flag are all read.

        :param search: One of the searches, they have the same filters, boosts, size and whether they have an origin
        :param rows: Signatures of searches to read Test Items of
        :param classes: Boost classes
        :param later_items: Whether the project has Test Items which started after the request ones
        :return: Query of rows (search position, Test Item ID, score, start time)
        """
        signature_rows = self._build_signatures_cte(rows, "signatures", len(classes))
        start_time = ITEM_TABLE.c.start_time
        test_item_id = ITEM_TABLE.c.test_item_id
        sides: list[tuple[ColumnElement[bool], tuple[Any, ...]]]
        if search.origin is None:
            sides = [(start_time.is_not(None), (start_time.desc(), test_item_id.desc()))]
        else:
            sides = [(start_time <= signature_rows.c.origin, (start_time.desc(), test_item_id.desc()))]
            if later_items:
                sides.extend(self._get_later_sides(signature_rows.c.origin))
        common = [
            ITEM_TABLE.c.project_id == search.project_id,
            ITEM_TABLE.c.signature_id == signature_rows.c.signature_id,
            ITEM_TABLE.c.test_item_id != signature_rows.c.request_item_id,
            *self._item_filters(search),
        ]
        groups: list[tuple[list[ColumnElement[bool]], tuple[Any, ...], Optional[int]]] = [
            ([INCOMPLETE_ITEM_CONDITION], (), None)
        ]
        for index, item_class in enumerate(classes):
            class_conditions: list[ColumnElement[bool]] = [signature_rows.c[f"read_class_{index}"]]
            if item_class.auto_analyzed is not None:
                class_conditions.append(ITEM_TABLE.c.is_auto_analyzed == literal(item_class.auto_analyzed, Boolean))
            if item_class.launch_name is not None:
                class_conditions.append(ITEM_TABLE.c.launch_name == item_class.launch_name)
            for side, order in sides:
                groups.append(([*class_conditions, side], order, search.size))
        parts = []
        for conditions, order, limit in groups:
            items_query = select(*self._signature_item_columns()).where(*common, *conditions).order_by(*order)
            if limit is not None:
                items_query = items_query.limit(limit)
            items = items_query.lateral()
            parts.append(
                select(
                    signature_rows.c.position,
                    signature_rows.c.origin,
                    signature_rows.c.signature_score,
                    *items.c,
                ).select_from(signature_rows.join(items, true()))
            )
        return self._select_best_items(search, union(*parts).subquery("candidates"))

    def _build_launch_items_query(
        self, search: ItemSearch, rows: Sequence[SignatureRead], launch_ids: Sequence[str]
    ) -> AnySelect:
        """Build a query of the best Test Items of boosted launches with the signatures.

        :param search: One of the searches, they have the same filters, boosts, size and whether they have an origin
        :param rows: Signatures of searches
        :param launch_ids: Boosted launches
        :return: Query of rows (search position, Test Item ID, score, start time)
        """
        signature_rows = self._build_signatures_cte(rows, "launch_signatures")
        candidates = (
            select(
                signature_rows.c.position,
                signature_rows.c.origin,
                signature_rows.c.signature_score,
                *self._signature_item_columns(),
            )
            .select_from(
                ITEM_TABLE.join(
                    signature_rows,
                    and_(
                        ITEM_TABLE.c.project_id == search.project_id,
                        ITEM_TABLE.c.signature_id == signature_rows.c.signature_id,
                    ),
                )
            )
            .where(
                _any_of(ITEM_TABLE.c.launch_id, launch_ids),
                ITEM_TABLE.c.test_item_id != signature_rows.c.request_item_id,
                *self._item_filters(search),
            )
            .subquery("candidates")
        )
        return self._select_best_items(search, candidates)

    @staticmethod
    async def _add_found_items(
        connection: AsyncConnection, query: CompoundSelect[Unpack[tuple[Any, ...]]], states: dict[int, SearchState]
    ) -> None:
        for position, test_item_id, score, start_time in _rows(await connection.execute(query)):
            states[int(position)].found[str(test_item_id)] = FoundItem(str(test_item_id), float(score), start_time)

    @staticmethod
    def _get_item_classes(boosts: Sequence[TermBoost]) -> list[ItemClass]:
        """Get boost classes of Test Items: by the auto-analysis flag and by each boosted launch name.

        Test Items of a class with any launch name are boosted by the auto-analysis flag only there, the ones of the
        boosted launch name are read by the class of the launch name.

        :param boosts: Launch name and auto-analysis boosts
        :return: Classes
        """

        def boost_of(field_name: str, value: Any) -> float:
            return sum(boost.boost for boost in boosts if boost.field == field_name and boost.value == value)

        auto_analysis_values: list[Optional[bool]] = [None]
        if any(boost.field == "is_auto_analyzed" for boost in boosts):
            auto_analysis_values = [True, False]
        launch_names = sorted({str(boost.value) for boost in boosts if boost.field == "launch_name"})
        classes = []
        for auto_analyzed in auto_analysis_values:
            auto_analysis_boost = boost_of("is_auto_analyzed", auto_analyzed) if auto_analyzed is not None else 0.0
            classes.append(ItemClass(auto_analyzed, None, auto_analysis_boost))
            for launch_name in launch_names:
                classes.append(
                    ItemClass(auto_analyzed, launch_name, auto_analysis_boost + boost_of("launch_name", launch_name))
                )
        return classes

    @staticmethod
    def _next_signature_reads(
        state: SearchState, size: int, classes: Sequence[ItemClass], max_boost: float, max_decay: float
    ) -> list[SignatureRead]:
        """Take the next batch of signatures of a search to read Test Items of, with the boost classes to read.

        :param state: The search with scored signatures, its offset is moved past the taken signatures, or to the end
                      if no remaining signature can have a Test Item better than the found ones
        :param size: Number of the best Test Items to find
        :param classes: Boost classes of Test Items
        :param max_boost: The greatest boost of the classes
        :param max_decay: The greatest time decay multiplier
        :return: Signatures to read Test Items of
        """
        rows = []
        threshold = state.get_threshold(size)
        batch = state.signatures[state.offset : state.offset + state.batch_size]
        for signature in batch:
            if threshold is not None and (signature.score + max_boost) * max_decay < threshold:
                # Signatures are ordered by score, the remaining ones are not better
                state.offset = len(state.signatures)
                break
            read_classes = tuple(
                threshold is None or (signature.score + item_class.max_boost) * max_decay >= threshold
                for item_class in classes
            )
            rows.append(SignatureRead(state, signature, read_classes))
            state.offset += 1
        state.batch_size = min(state.batch_size * 4, SIGNATURE_BATCH_SIZE)
        return rows

    async def _find_best_items(
        self, connection: AsyncConnection, states: Sequence[SearchState], latest_start: Optional[datetime]
    ) -> None:
        """Find the best Test Items of the signatures, the same ones as of scoring every Test Item of them.

        Test Items of boosted launches are read all, with the first Test Items of signatures, the others by signatures,
        from the best one. Boost classes of a signature which can not have a Test Item better than the found ones are
        not read, signatures are read until no remaining one can. Test Items of all searches are read together.

        :param connection: Connection
        :param states: Searches with the same options and scored signatures, found Test Items are put into them
        :param latest_start: The latest start time of Test Items of the project
        :raises ValueError: If the searches boost fields other than launch and auto-analysis ones
        """
        search = states[0].search
        boosts = [boost for boost in search.constraints.boosts if boost.boost]
        unsupported = {boost.field for boost in boosts} - BOOST_FIELDS
        if unsupported:
            raise ValueError(f"Unsupported boost fields: {sorted(unsupported)}")
        launch_ids = sorted({str(boost.value) for boost in boosts if boost.field == "launch_id"})
        # Test Items of boosted launches are all read, the boost can not lift Test Items which are not read
        classes = self._get_item_classes([boost for boost in boosts if boost.field != "launch_id"])
        max_boost = max(item_class.max_boost for item_class in classes)
        max_decay = max(1.0, DEFAULT_MIN_TIME_DECAY_MULTIPLIER)
        origins = [state.search.origin for state in states if state.search.origin is not None]
        later_items = latest_start is not None and bool(origins) and latest_start > min(origins)
        with_signatures = [state for state in states if state.signatures]
        by_position = {state.position: state for state in with_signatures}
        launch_query: Optional[AnySelect] = None
        if launch_ids:
            launch_rows = [
                SignatureRead(state, signature, ()) for state in with_signatures for signature in state.signatures
            ]
            launch_query = self._build_launch_items_query(search, launch_rows, launch_ids)
        pending = list(with_signatures)
        while pending:
            rows = []
            for state in pending:
                rows.extend(self._next_signature_reads(state, search.size, classes, max_boost, max_decay))
            queries = []
            if launch_query is not None:
                # Read with the first signatures
                queries.append(launch_query)
                launch_query = None
            if rows:
                queries.append(self._build_signature_items_query(search, rows, classes, later_items))
            if queries:
                await self._add_found_items(connection, union_all(*queries), by_position)
            pending = [state for state in pending if state.offset < len(state.signatures)]

    async def _build_item_hits(
        self, connection: AsyncConnection, project_id: int, states: Sequence[SearchState]
    ) -> dict[int, list[Hit[TestItemIndexData]]]:
        """Read found Test Items of all searches and build hits with the best logs per request log in inner hits.

        :param connection: Connection
        :param project_id: The project identifier
        :param states: Searches with found Test Items
        :return: Search positions mapped to their hits, best first; inner hits are named `log_{i}`
        """
        best: dict[int, list[FoundItem]] = {
            state.position: sorted(state.found.values(), key=lambda item: item.order, reverse=True)[
                : state.search.size
            ]
            for state in states
        }
        test_item_ids = sorted({item.test_item_id for items in best.values() for item in items})
        stored = await self._fetch_items(connection, project_id, test_item_ids, ITEM_SEARCH_LOAD_FIELDS)
        results: dict[int, list[Hit[TestItemIndexData]]] = {}
        for state in states:
            hits = []
            for found_item in best[state.position]:
                item = stored.get(found_item.test_item_id)
                if item is None:
                    continue
                hits.append(
                    ITEM_HIT.model_validate(
                        {"source": item.to_model(ITEM_SEARCH_FIELDS), "inner_hits": _build_inner_hits(state, item)}
                    )
                )
            results[state.position] = hits
        return results

    async def _run_item_searches(
        self, connection: AsyncConnection, project_id: int, searches: Sequence[tuple[int, ItemSearch]]
    ) -> dict[int, list[Hit[TestItemIndexData]]]:
        """Run searches with the same options together, see the module docstring.

        :param connection: Connection
        :param project_id: The project identifier
        :param searches: Searches with their positions
        :return: Search positions mapped to found Test Items, best first
        """
        states = []
        for position, search in searches:
            matchable = sum(1 for clause in search.clauses if clause.message.can_match)
            if matchable and search.min_clauses <= matchable:
                states.append(SearchState(position, search))
        results: dict[int, list[Hit[TestItemIndexData]]] = {position: [] for position, _ in searches}
        if not states:
            return results
        signatures, latest_start = await self._find_matches(connection, project_id, states)
        states = [state for state in states if state.matched and len(state.matched) >= state.search.min_clauses]
        if not states:
            return results
        self._score_signatures(states, signatures)
        states = [state for state in states if state.signatures]
        if not states:
            return results
        # Searches with and without the request time read Test Items by different sides of the time
        for has_origin in (True, False):
            group = [state for state in states if (state.search.origin is not None) is has_origin]
            if group:
                await self._find_best_items(connection, group, latest_start)
        results.update(await self._build_item_hits(connection, project_id, states))
        return results

    async def _search_items(
        self, project_id: int, requests: Sequence[tuple[TestItemIndexData, ItemSearchOptions]]
    ) -> list[Optional[list[Hit[TestItemIndexData]]]]:
        """Search for Test Items similar to each request one, requests with the same options are searched together.

        :param project_id: The project identifier
        :param requests: Request Test Items with search options
        :return: Found Test Items in the order of requests, None for request Test Items without logs to search by
        """
        if not requests:
            return []
        async with self._connect(autocommit=True) as connection:
            searches = await self._prepare_item_searches(connection, project_id, requests)
            groups: dict[int, list[tuple[int, ItemSearch]]] = {}
            for position, ((_, options), search) in enumerate(zip(requests, searches)):
                if search is not None:
                    groups.setdefault(id(options), []).append((position, search))
            found: dict[int, list[Hit[TestItemIndexData]]] = {}
            for group in groups.values():
                found.update(await self._run_item_searches(connection, project_id, group))
        return [found[position] if search is not None else None for position, search in enumerate(searches)]

    def _build_constraints(self, query: dict[str, Any]) -> dict[str, Any]:
        """Add auto-analysis boosts to launch constraints.

        :param query: OpenSearch query with launch constraints
        :return: Search constraints
        """
        append_aa_ma_boosts(query, self.search_cfg)
        return query

    async def search_for_similar_logs(
        self, search_req: SearchLogs, log_messages: list[str]
    ) -> list[Hit[TestItemIndexData]]:
        # The OpenSearch query requires an error log of the found Test Item only: its "more like this" clauses are
        # optional, as the nested `bool` has a filter, they only score logs, and the scroll does not keep the score.
        # Found Test Items are filtered by similarity in `SearchService`.
        if not log_messages:
            return []
        project = int(search_req.projectId)
        error_logs = exists().where(
            LOG_TABLE.c.project_id == ITEM_TABLE.c.project_id,
            LOG_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
            LOG_TABLE.c.log_level >= search_req.analyzerConfig.minimumLogLevel,
        )
        condition = and_(
            ITEM_TABLE.c.issue_type.ilike("ti%"),
            _any_of(ITEM_TABLE.c.launch_id, [str(launch_id) for launch_id in search_req.filteredLaunchIds]),
            ITEM_TABLE.c.test_item_id != str(search_req.itemId),
            error_logs,
        )
        return [Hit[TestItemIndexData](source=item) async for item in self._iter_items(project, condition, ALL_FIELDS)]

    def _suggest_options(self, test_item_info: TestItemInfo) -> ItemSearchOptions:
        constraints = add_constraints_for_launches_into_query_suggest({}, test_item_info, self.launch_boost)
        return ItemSearchOptions(
            builder=self.suggest_query_builder,
            number_of_log_lines=test_item_info.analyzerConfig.numberOfLogLines,
            min_should_match=get_min_should_match(test_item_info.analyzerConfig, self.search_cfg.MinShouldMatch),
            min_logs_to_match="1",
            filter_no_defect=False,
            constraints=self._build_constraints(constraints),
        )

    async def find_similar_items_for_suggest(
        self, test_item_info: TestItemInfo, request_item: TestItemIndexData
    ) -> list[Hit[TestItemIndexData]]:
        results = await self._search_items(
            int(test_item_info.project), [(request_item, self._suggest_options(test_item_info))]
        )
        return results[0] or []

    async def find_cluster_item(
        self, project_id: str | int, launch_id: str | int, cluster_id: str | int
    ) -> Optional[TestItemIndexData]:
        project = int(project_id)
        cluster_logs = exists().where(
            LOG_TABLE.c.project_id == ITEM_TABLE.c.project_id,
            LOG_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
            LOG_TABLE.c.cluster_id == str(cluster_id),
        )
        query = (
            select(ITEM_TABLE.c.test_item_id)
            .where(
                ITEM_TABLE.c.project_id == project,
                ITEM_TABLE.c.launch_id == str(launch_id),
                ITEM_TABLE.c.issue_type.is_not(None),
                cluster_logs,
            )
            .limit(1)
        )
        selection = FieldSelection.parse(TEST_ITEM_SOURCE_FIELDS + [LOGS_PATH])
        async with self._connect() as connection:
            test_item_id = (await connection.execute(query)).scalar()
            if test_item_id is None:
                return None
            stored = await self._fetch_items(connection, project, [test_item_id], selection)
        item = stored.get(test_item_id)
        return item.to_model(selection) if item else None

    async def iter_items_by_issue_types(
        self, project_id: str | int, issue_types: Iterable[str]
    ) -> AsyncIterator[TestItemIndexData]:
        conditions = [ITEM_TABLE.c.issue_type.ilike(f"{issue_type}%") for issue_type in issue_types]
        if not conditions:
            return
        selection = FieldSelection.parse(["launch_id", "test_item_id", LOGS_PATH, "issue_type"])
        async with aclosing(self._iter_items(int(project_id), or_(*conditions), selection)) as items:
            async for item in items:
                yield item

    async def iter_items_with_issue_history(
        self, project_id: str | int, fields: Sequence[str]
    ) -> AsyncIterator[TestItemIndexData]:
        history = exists().where(
            HISTORY_TABLE.c.project_id == ITEM_TABLE.c.project_id,
            HISTORY_TABLE.c.test_item_id == ITEM_TABLE.c.test_item_id,
        )
        async with aclosing(self._iter_items(int(project_id), history, FieldSelection.parse(fields))) as items:
            async for item in items:
                yield item

    # Clustering

    def _build_cluster_query(
        self,
        launch_info: LaunchInfoForClustering,
        log: ClusterLog,
        message_query: TermQuery,
        exceptions_query: Optional[TermQuery],
    ) -> Optional[ClusterQuery]:
        """Build a query of Test Items with logs which can join the cluster of the log, the counterpart of
        `build_cluster_similar_items_query`.

        :param launch_info: Clustering request
        :param log: Log of the launch, the first one in its cluster
        :param message_query: Query of the message
        :param exceptions_query: Query of the found exceptions, if the log has them
        :return: Statement and its parameter values of the query of rows (Test Item ID, launch ID, launch name, found
                 log fields), best first, or None if nothing can be found
        """
        if not message_query.can_match or (exceptions_query is not None and not exceptions_query.can_match):
            return None
        status_codes = (log.data.potential_status_codes or "").strip()
        launch = launch_info.launch
        values: dict[str, Any] = {
            "project": int(launch_info.project),
            "min_level": launch.analyzerConfig.minimumLogLevel,
            "with_numbers": not launch_info.cleanNumbers,
            "item_id": str(log.test_item_id),
            "launch_name": launch.launchName,
            "launch_id": str(launch.launchId),
            "now": datetime.now(),
        }
        # The statement of a shape is built once, its values are parameters: building it per log took a third of
        # the search time
        shape = (
            log.merged,
            message_query.required > 1,
            None if exceptions_query is None else exceptions_query.required > 1,
            bool(status_codes),
            launch_info.forUpdate,
            self.search_cfg.TimeWeightDecay,
        )
        template = self._cluster_templates.get(shape)
        if template is None:
            template = self._cluster_statement(
                log.merged,
                TermQueryTemplate("message", shape[1]),
                None if exceptions_query is None else TermQueryTemplate("exceptions", bool(shape[2])),
                bindparam("status_codes", type_=Text) if status_codes else None,
                launch_info.forUpdate,
                project=bindparam("project", type_=BigInteger),
                min_level=bindparam("min_level", type_=Integer),
                with_numbers=bindparam("with_numbers", type_=Boolean),
                item_id=bindparam("item_id", type_=Text),
                launch_name=bindparam("launch_name", type_=Text),
                launch_id=bindparam("launch_id", type_=Text),
                now=bindparam("now", type_=TIMESTAMP),
            )
            self._cluster_templates[shape] = template
        values.update(TermQueryTemplate("message", shape[1]).values(message_query))
        if exceptions_query is not None:
            values.update(TermQueryTemplate("exceptions", bool(shape[2])).values(exceptions_query))
        if status_codes:
            values["status_codes"] = status_codes
        return template, values

    def _cluster_statement(
        self,
        merged: bool,
        message_query: Any,
        exceptions_query: Any,
        status_codes: Any,
        for_update: bool,
        project: Any,
        min_level: Any,
        with_numbers: Any,
        item_id: Any,
        launch_name: Any,
        launch_id: Any,
        now: Any,
    ) -> AnySelect:
        """Build the cluster query of a log, values are either literals or parameters of a reused statement."""
        table = MERGED_LOG_TABLE if merged else LOG_TABLE
        kind = ContentKind.MERGED_LOG if merged else ContentKind.LOG
        content_score: ColumnElement[float] = message_query.share(CONTENT_TABLE.c.whole_message_tsv)
        content_conditions = [
            CONTENT_TABLE.c.project_id == project,
            CONTENT_TABLE.c.kind == int(kind),
            message_query.match(CONTENT_TABLE.c.whole_message_tsv),
        ]
        if exceptions_query is not None:
            content_conditions.append(exceptions_query.match(CONTENT_TABLE.c.found_exceptions_tsv))
            content_score = content_score + exceptions_query.share(CONTENT_TABLE.c.found_exceptions_tsv)
        if status_codes is not None:
            # Clustering requires the same codes in the same order
            content_conditions.append(
                func.coalesce(func.btrim(CONTENT_TABLE.c.potential_status_codes), "") == status_codes
            )
        contents = (
            select(CONTENT_TABLE.c.content_id, content_score.label("content_score"))
            .where(*content_conditions)
            .cte("contents")
        )
        log_score = contents.c.content_score
        hits = (
            select(
                table.c.test_item_id,
                table.c.position,
                log_score.label("log_score"),
                func.row_number()
                .over(partition_by=table.c.test_item_id, order_by=(log_score.desc(), table.c.position))
                .label("rn"),
            )
            .select_from(table.join(contents, table.c.content_id == contents.c.content_id))
            .where(
                table.c.project_id == project,
                table.c.log_level >= min_level,
                table.c.cluster_with_numbers == with_numbers,
                is_not_blank(table.c.cluster_message),
            )
        )
        log_hits = hits.cte("log_hits")

        item_conditions: list[ColumnElement[bool]] = [
            ITEM_TABLE.c.issue_type.is_not(None),
            ITEM_TABLE.c.test_item_id != item_id,
        ]
        score: ColumnElement[float] = log_hits.c.log_score + case(
            (ITEM_TABLE.c.launch_name == launch_name, 1.0), else_=0.0
        )
        if for_update:
            score = score + case((ITEM_TABLE.c.launch_id == launch_id, 1.0), else_=0.0)
        else:
            item_conditions.append(ITEM_TABLE.c.launch_id.is_distinct_from(launch_id))
        score = score * build_time_decay(
            ITEM_TABLE.c.start_time,
            now,
            self.search_cfg.TimeWeightDecay,
            CLUSTER_MIN_TIME_DECAY_MULTIPLIER,
        )
        order = (score.desc(), ITEM_TABLE.c.start_time.desc().nulls_last(), ITEM_TABLE.c.test_item_id.desc())
        top_items = (
            select(
                ITEM_TABLE.c.test_item_id,
                ITEM_TABLE.c.launch_id,
                ITEM_TABLE.c.launch_name,
                func.row_number().over(order_by=order).label("item_rank"),
            )
            .select_from(
                log_hits.join(
                    ITEM_TABLE,
                    and_(ITEM_TABLE.c.project_id == project, ITEM_TABLE.c.test_item_id == log_hits.c.test_item_id),
                )
            )
            .where(log_hits.c.rn == 1, *item_conditions)
            .order_by(*order)
            .limit(CLUSTER_QUERY_SIZE)
            .cte("top_items")
        )
        id_column = table.c.log_ids if merged else table.c.log_id
        log_columns = [
            CONTENT_TABLE.c[name] if name in MERGED_LOG_CONTENT_FIELDS else table.c[name]
            for name in CLUSTER_LOG_FIELDS
        ]
        return (
            select(top_items.c.test_item_id, top_items.c.launch_id, top_items.c.launch_name, id_column, *log_columns)
            .select_from(
                top_items.join(
                    log_hits,
                    and_(
                        log_hits.c.test_item_id == top_items.c.test_item_id, log_hits.c.rn <= CLUSTER_INNER_HITS_SIZE
                    ),
                )
                .join(
                    table,
                    and_(
                        table.c.project_id == project,
                        table.c.test_item_id == log_hits.c.test_item_id,
                        table.c.position == log_hits.c.position,
                    ),
                )
                .join(
                    CONTENT_TABLE,
                    and_(
                        CONTENT_TABLE.c.project_id == project,
                        CONTENT_TABLE.c.content_id == table.c.content_id,
                    ),
                )
            )
            .order_by(top_items.c.item_rank, log_hits.c.rn)
        )

    async def _run_cluster_query(
        self, connection: AsyncConnection, query: Optional[ClusterQuery], merged: bool
    ) -> list[ClusterHit]:
        if query is None:
            return []
        path = MERGED_LOGS_PATH if merged else LOGS_PATH
        found: dict[str, dict[str, Any]] = {}
        for row in (await connection.execute(*query)).mappings():
            hit = found.setdefault(
                row["test_item_id"],
                {
                    "source": {
                        "test_item_id": row["test_item_id"],
                        "launch_id": row["launch_id"],
                        "launch_name": row["launch_name"],
                    },
                    "inner_hits": {path: []},
                },
            )
            log_source = {name: value for name, value in row.items() if name not in CLUSTER_HIT_ITEM_FIELDS}
            hit["inner_hits"][path].append(
                {"source": {name: value for name, value in log_source.items() if value is not None}}
            )
        return [ClusterHit.model_validate(hit) for hit in found.values()]

    async def _run_cluster_query_batch(
        self,
        indices: Sequence[int],
        own: Optional[AsyncConnection],
        queries: Sequence[Optional[ClusterQuery]],
        merged: Sequence[bool],
        results: list[list[ClusterHit]],
    ) -> None:
        """Run a share of the cluster queries of a batch on one connection.

        :param indices: Indices of the queries to run
        :param own: The connection of the batch, or None to open a new connection planned with the query values
        :param queries: Queries of the logs of the batch
        :param merged: Whether each log is a merged one
        :param results: Hits of each query, filled in at the indices
        """
        if own is not None:
            for index in indices:
                results[index] = await self._run_cluster_query(own, queries[index], merged[index])
            return
        async with self._connect() as other:
            await other.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
            for index in indices:
                results[index] = await self._run_cluster_query(other, queries[index], merged[index])

    async def _run_cluster_queries(
        self, connection: AsyncConnection, queries: Sequence[Optional[ClusterQuery]], merged: Sequence[bool]
    ) -> list[list[ClusterHit]]:
        """Run the cluster queries of a batch on several connections at once, the counterpart of `msearch`.

        :param connection: The connection of the batch, runs a share of the queries
        :param queries: Queries of the logs
        :param merged: Whether each log is a merged one
        :return: Hits of each query, in the order of the queries
        """
        results: list[list[ClusterHit]] = [[] for _ in queries]
        pending = [index for index, query in enumerate(queries) if query is not None]
        workers = min(pg_client.CLUSTER_CONNECTIONS, len(pending))

        shares = [pending[worker::workers] for worker in range(workers)]
        # A task group cancels the other shares if one fails, so none of them outlives the connection of the batch
        async with asyncio.TaskGroup() as group:
            for worker, share in enumerate(shares):
                group.create_task(
                    self._run_cluster_query_batch(share, connection if worker == 0 else None, queries, merged, results)
                )
        return results

    async def find_cluster_candidates(
        self, launch_info: LaunchInfoForClustering, requests: Sequence[tuple[ClusterLog, float]]
    ) -> AsyncIterator[list[ClusterHit]]:
        project = int(launch_info.project)
        for batch in _chunks(requests, self.search_cfg.AnalysisQueryBatchSize):
            async with self._connect() as connection:
                # Cluster queries of all logs share a few statement texts, so prepared statements switch to generic
                # plans, which can't see the terms: they start from the index of a common exception, e.g. 5,000
                # contents instead of 600 by the message, and are 5–10 times slower. Planning takes ~0.5 ms.
                await connection.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
                term_requests = []
                for log, min_similarity in batch:
                    kind = ContentKind.MERGED_LOG if log.merged else ContentKind.LOG
                    min_should_match = "5<" + text_processing.prepare_es_min_should_match(min_similarity)
                    term_requests.append(
                        TermRequest(
                            log.message,
                            get_term_stat_field(kind, "whole_message"),
                            self.search_cfg.MaxQueryTerms,
                            min_should_match,
                        )
                    )
                    term_requests.append(
                        TermRequest(
                            (log.data.found_exceptions or "").strip(),
                            get_term_stat_field(kind, "found_exceptions"),
                            self.search_cfg.MaxQueryTerms,
                            "1",
                        )
                    )
                term_queries = await self._build_term_queries(connection, project, term_requests)
                queries = []
                for position, (log, _) in enumerate(batch):
                    message_query = term_queries[position * 2]
                    exceptions_query = (
                        term_queries[position * 2 + 1] if (log.data.found_exceptions or "").strip() else None
                    )
                    queries.append(self._build_cluster_query(launch_info, log, message_query, exceptions_query))
                results = await self._run_cluster_queries(connection, queries, [log.merged for log, _ in batch])
            for result in results:
                yield result

    # Analysis

    async def find_items_by_error_hash(
        self,
        launch: Launch,
        request_items: Sequence[TestItemIndexData],
        *,
        size: int,
        same_test_case: bool,
        batch_size: int,
    ) -> list[list[Hit[TestItemIndexData]]]:
        # Every request Test Item is looked up with its own query, `batch_size` is the batch of the OpenSearch search
        project = int(launch.project)
        constraints = add_constraints_for_launches_into_query({}, launch, self.launch_boost)
        launch_conditions = parse_term_clauses(constraints, ITEM_TABLE).conditions
        selection = FieldSelection.parse(ERROR_HASH_SOURCE_FIELDS)
        results: list[list[Hit[TestItemIndexData]]] = []
        cache: dict[tuple[str, Optional[int]], list[Hit[TestItemIndexData]]] = {}
        async with self._connect() as connection:
            for request_item in request_items:
                if not request_item.error_hash or (same_test_case and not request_item.test_case_hash):
                    results.append([])
                    continue
                key = (request_item.error_hash, request_item.test_case_hash if same_test_case else None)
                if key not in cache:
                    conditions = [
                        ITEM_TABLE.c.project_id == project,
                        ITEM_TABLE.c.error_hash == request_item.error_hash,
                        or_(ITEM_TABLE.c.issue_type.is_(None), not_(ITEM_TABLE.c.issue_type.ilike("ti%"))),
                        *launch_conditions,
                    ]
                    if same_test_case:
                        conditions.append(ITEM_TABLE.c.test_case_hash == request_item.test_case_hash)
                    query = (
                        select(ITEM_TABLE.c.test_item_id)
                        .where(*conditions)
                        .order_by(
                            ITEM_TABLE.c.start_time.desc().nulls_last(),
                            ITEM_TABLE.c.test_item_id.collate("C").desc(),
                        )
                        .limit(size)
                    )
                    test_item_ids: list[str] = list((await connection.execute(query)).scalars())
                    stored = await self._fetch_items(connection, project, test_item_ids, selection)
                    cache[key] = [
                        Hit[TestItemIndexData](source=stored[test_item_id].to_model(selection))
                        for test_item_id in test_item_ids
                        if test_item_id in stored
                    ]
                results.append(cache[key])
        return results

    def _analysis_options(self, launch: Launch) -> ItemSearchOptions:
        analyzer_config = launch.analyzerConfig
        constraints = add_constraints_for_launches_into_query({}, launch, self.launch_boost)
        return ItemSearchOptions(
            builder=self.analysis_query_builder,
            number_of_log_lines=analyzer_config.numberOfLogLines,
            min_should_match=get_min_should_match(analyzer_config, self.search_cfg.MinShouldMatch),
            min_logs_to_match="100%" if analyzer_config.allMessagesShouldMatch else "1",
            filter_no_defect=False,
            constraints=self._build_constraints(constraints),
            size=ANALYSIS_QUERY_SIZE,
        )

    async def iter_analysis_candidates(
        self, launch: Launch, request_items: Sequence[TestItemIndexData], batch_size: int
    ) -> AsyncIterator[tuple[int, list[Hit[TestItemIndexData]]]]:
        options = self._analysis_options(launch)
        project = int(launch.project)
        for offset in range(0, len(request_items), max(batch_size, 1)):
            batch = request_items[offset : offset + max(batch_size, 1)]
            results = await self._search_items(project, [(request_item, options) for request_item in batch])
            for position, hits in enumerate(results):
                if hits is not None:
                    yield offset + position, hits

    def get_searched_log_indices(self, launch: Launch, request_item: TestItemIndexData) -> list[int]:
        return self.analysis_query_builder.select_log_indices(request_item, launch.analyzerConfig.numberOfLogLines)

    # Training

    def _get_training_query_builder(self, model_type: ModelType) -> ItemQueryBuilder:
        if model_type is ModelType.suggestion:
            return self.suggest_query_builder
        if model_type is ModelType.auto_analysis:
            return self.analysis_query_builder
        raise ValueError(f"Incorrect model type {model_type}")

    async def find_similar_items_for_training(
        self, project_id: str | int, model_type: ModelType, requests: Sequence[tuple[TestItemIndexData, str]]
    ) -> list[list[Hit[TestItemIndexData]]]:
        project = int(project_id)
        builder = self._get_training_query_builder(model_type)
        # Requests with the same options are searched together, and options differ by the launch boosts and the
        # excluded issue type only
        options_by_key: dict[tuple[str, str, str], ItemSearchOptions] = {}
        search_requests = []
        for request_item, exclude_issue_type in requests:
            key = (request_item.launch_name or "", request_item.launch_id, exclude_issue_type)
            options = options_by_key.get(key)
            if options is None:
                constraints: dict[str, Any] = {}
                add_training_launch_boosts(constraints, model_type, request_item, self.launch_boost)
                options = ItemSearchOptions(
                    builder=builder,
                    number_of_log_lines=-1,
                    min_should_match=self.search_cfg.MinShouldMatch,
                    min_logs_to_match="1",
                    filter_no_defect=model_type is ModelType.auto_analysis,
                    constraints=self._build_constraints(constraints),
                    exclude_issue_type=exclude_issue_type,
                )
                options_by_key[key] = options
            search_requests.append((request_item, options))
        results: list[list[Hit[TestItemIndexData]]] = []
        for batch in _chunks(search_requests, self.search_cfg.AnalysisQueryBatchSize):
            results.extend(hits or [] for hits in await self._search_items(project, batch))
        return results
