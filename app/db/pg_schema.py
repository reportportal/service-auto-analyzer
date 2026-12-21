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

"""PostgreSQL mapping of the Test Item index, the counterpart of `res/test_item_index_mappings.json`.

A Test Item is one row of `test_item`, its nested objects are rows of the child tables `log`, `merged_log` and
`issue_history`, which are deleted together with the Test Item. All projects share the tables, every row has the
project ID as the first part of its key.

Failures repeat: the same tests fail with the same logs launch after launch, so the fields which are searched as full
text, analyzed fields of the OpenSearch mapping, are stored once per distinct content in `log_content`, which logs and
merged logs refer to. Only these fields have a generated `tsvector` column with a GIN index; the fields which the
mapping does not index (`"index": false`) are stored in log rows only.

Test Items with the same log contents, test name and test case hash have the same `signature`: searches score a
signature once, as all its Test Items match a request the same way, and take only the best Test Items of the best
signatures. `term_stat` keeps the number of distinct contents with each term per field, the document frequency of
OpenSearch: searches skip terms nothing has, as `more_like_this` does, and look up candidates by the rarest terms.

Tables are declared in the `SCHEMA_PLACEHOLDER` schema, which the engine maps to the configured schema with
`schema_translate_map`, see `app.db.pg_client`. Text search columns are computed with the `TEXT_SEARCH_CONFIG`
configuration of that schema, which mirrors `standard_english_analyzer` of `res/index_settings.json`: words are
lowercased and English stopwords are removed, words are not stemmed.
"""

from datetime import datetime
from enum import IntEnum
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Computed,
    Dialect,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    TypeDecorator,
    UniqueConstraint,
    or_,
)
from sqlalchemy.dialects.postgresql import ARRAY, TIMESTAMP, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.utils.date_utils import format_datetime, parse_datetime

SCHEMA_PLACEHOLDER = "analyzer"
"""Schema name the tables are declared in, the engine maps it to the configured schema."""

TEXT_SEARCH_CONFIG = "standard_english"
"""Text search configuration, created in the schema of the tables."""

TEXT_SEARCH_DICTIONARY = "english_stopwords"
"""Text search dictionary of `TEXT_SEARCH_CONFIG`: lowercases words and removes English stopwords."""

MAX_TSV_TEXT_LENGTH = 100_000
"""Number of first characters of a field put into its `tsvector`, a `tsvector` can not be larger than 1 MB."""

TSV_SUFFIX = "_tsv"

LOG_SEARCH_FIELDS = (
    "message",
    "message_extended",
    "detected_message_extended",
    "detected_message_without_params_extended",
    "potential_status_codes",
    "found_exceptions",
    "whole_message",
)
"""Log fields searched as full text, stored in `log_content`, each has a `<field>_tsv` column."""

MERGED_LOG_SEARCH_FIELDS = ("found_exceptions", "whole_message")
"""Merged small log entry fields searched as full text."""

MERGED_LOG_CONTENT_FIELDS = ("potential_status_codes", "found_exceptions", "whole_message")
"""Merged small log entry fields searched, stored in `log_content`: status codes are matched by the code sequence."""

TEST_ITEM_SEARCH_FIELDS = ("test_item_name",)
"""Test Item fields searched as full text, stored in `signature`, each has a `<field>_tsv` column."""

STATUS_CODES_FIELD = "potential_status_codes"
"""Field of status codes, matched by the code sequence, not by terms, so it has no term statistics."""


class ContentKind(IntEnum):
    """Kind of a searched content: of a log, or of merged small logs, as OpenSearch indexes them as separate fields."""

    LOG = 0
    MERGED_LOG = 1


CONTENT_FIELDS: dict[ContentKind, tuple[str, ...]] = {
    ContentKind.LOG: LOG_SEARCH_FIELDS,
    ContentKind.MERGED_LOG: MERGED_LOG_CONTENT_FIELDS,
}
"""Searched fields of each content kind."""

CONTENT_FIELD_PREFIXES: dict[ContentKind, str] = {ContentKind.LOG: "log", ContentKind.MERGED_LOG: "merged_log"}


def get_term_stat_field(kind: ContentKind, field: str) -> str:
    """Get the name of a content field in term statistics, e.g. "log.message".

    :param kind: The content kind
    :param field: The field name
    :return: The field name of term statistics
    """
    return f"{CONTENT_FIELD_PREFIXES[kind]}.{field}"


TEST_ITEM_NAME_STAT_FIELD = "test_item.test_item_name"
"""Field name of Test Item names in term statistics."""

TOTAL_TERM = ""
"""Term of the row which counts the contents with a non-empty field, no lexeme is empty."""


def get_tsv_column_name(field: str) -> str:
    """Get the name of the `tsvector` column of a field searched as full text.

    :param field: The field name
    :return: The column name
    """
    return f"{field}{TSV_SUFFIX}"


def _gin_index(name: str, *columns: str) -> Index:
    """Declare a GIN index without the pending list (`fastupdate = off`).

    With the pending list, new entries are kept unsorted until a vacuum merges them, and every search scans all of
    them: with Test Items indexed all the time, searches would depend on when the last vacuum ran. Without it, every
    insert updates the index, which makes indexing a few percent slower.

    :param name: Index name
    :param columns: Indexed columns
    :return: The index
    """
    return Index(name, *columns, postgresql_using="gin", postgresql_with={"fastupdate": "off"})


def _tsv_column(field: str) -> Mapped[Any]:
    # The configuration is resolved when the table is created, under the search path of its schema, and is stored as
    # an OID, so queries do not depend on the search path
    return mapped_column(
        TSVECTOR,
        Computed(
            f"to_tsvector('{TEXT_SEARCH_CONFIG}'::regconfig, left(coalesce({field}, ''), {MAX_TSV_TEXT_LENGTH}))",
            persisted=True,
        ),
    )


class RpDateTime(TypeDecorator[str]):
    """Timestamp column which reads and writes date and time strings in the 'yyyy-MM-dd HH:mm:ss' format.

    Strings of the 'yyyy-MM-dd' format and ISO 8601 strings are accepted too, values with a time zone are stored in
    UTC. Strings of an unknown format are stored as NULL, as OpenSearch can not range them.
    """

    impl = TIMESTAMP
    cache_ok = True

    def process_bind_param(self, value: Optional[Any], dialect: Dialect) -> Optional[datetime]:
        if value is None or isinstance(value, datetime):
            return value
        return parse_datetime(str(value))

    def process_result_value(self, value: Optional[Any], dialect: Dialect) -> Optional[str]:
        if isinstance(value, datetime):
            return format_datetime(value)
        return value


class Base(DeclarativeBase):
    """Base class of the Test Item index tables."""

    metadata = MetaData(schema=SCHEMA_PLACEHOLDER)


class SignatureRow(Base):
    """Signature of Test Items which match every search the same way: their log contents, test name and case hash."""

    __tablename__ = "signature"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    signature_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    signature_hash: Mapped[str] = mapped_column(Text, nullable=False)
    # Distinct contents of the logs, merged logs are searched by clustering only
    content_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), nullable=False)
    test_item_name: Mapped[Optional[str]] = mapped_column(Text)
    test_case_hash: Mapped[Optional[int]] = mapped_column(BigInteger)
    test_item_name_tsv: Mapped[Any] = _tsv_column("test_item_name")

    __table_args__ = (
        UniqueConstraint("project_id", "signature_hash", name="signature_hash_key"),
        _gin_index("signature_content_ids_idx", "project_id", "content_ids"),
    )


class TestItemRow(Base):
    """A Test Item, `TestItemIndexData` without nested objects."""

    __tablename__ = "test_item"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    test_item_id: Mapped[str] = mapped_column(Text, primary_key=True)
    signature_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    test_item_name: Mapped[Optional[str]] = mapped_column(Text)
    test_case_hash: Mapped[Optional[int]] = mapped_column(BigInteger)
    launch_id: Mapped[str] = mapped_column(Text, nullable=False)
    launch_name: Mapped[Optional[str]] = mapped_column(Text)
    launch_number: Mapped[Optional[str]] = mapped_column(Text)
    launch_start_time: Mapped[Optional[str]] = mapped_column(RpDateTime)
    is_auto_analyzed: Mapped[Optional[bool]] = mapped_column(Boolean)
    issue_type: Mapped[Optional[str]] = mapped_column(Text)
    start_time: Mapped[Optional[str]] = mapped_column(RpDateTime)
    log_count: Mapped[Optional[int]] = mapped_column(Integer)
    error_hash: Mapped[Optional[str]] = mapped_column(Text)

    __table_args__ = (
        Index("test_item_launch_id_idx", "project_id", "launch_id"),
        Index("test_item_launch_name_idx", "project_id", "launch_name"),
        Index("test_item_launch_start_time_idx", "project_id", "launch_start_time"),
        Index("test_item_start_time_idx", "project_id", "start_time"),
        Index("test_item_issue_type_idx", "project_id", "issue_type"),
        Index("test_item_error_hash_idx", "project_id", "error_hash"),
        Index("test_item_test_case_hash_idx", "project_id", "test_case_hash"),
    )


SIGNATURE_PROBE_COLUMNS = ("test_item_id", "issue_type", "launch_id", "launch_name", "is_auto_analyzed", "start_time")
"""Test Item columns which searches read for the Test Items of a signature, covered by the signature indices."""

# The latest Test Items of a signature by the auto-analysis flag and by the launch name, read from the indices only
Index(
    "test_item_signature_idx",
    TestItemRow.project_id,
    TestItemRow.signature_id,
    TestItemRow.is_auto_analyzed,
    TestItemRow.start_time.desc(),
    TestItemRow.test_item_id.desc(),
    postgresql_include=["issue_type", "launch_id", "launch_name"],
)
# Test Items without the start time or the auto-analysis flag, the signature indices do not order them
INCOMPLETE_ITEM_CONDITION = or_(TestItemRow.start_time.is_(None), TestItemRow.is_auto_analyzed.is_(None))
Index(
    "test_item_signature_incomplete_idx",
    TestItemRow.project_id,
    TestItemRow.signature_id,
    postgresql_where=INCOMPLETE_ITEM_CONDITION,
)
Index(
    "test_item_signature_launch_name_idx",
    TestItemRow.project_id,
    TestItemRow.signature_id,
    TestItemRow.launch_name,
    TestItemRow.is_auto_analyzed,
    TestItemRow.start_time.desc(),
    TestItemRow.test_item_id.desc(),
    postgresql_include=["issue_type", "launch_id"],
)


class LogContentRow(Base):
    """A distinct content of searched fields of logs or merged small logs."""

    __tablename__ = "log_content"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    content_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    message: Mapped[Optional[str]] = mapped_column(Text)
    message_extended: Mapped[Optional[str]] = mapped_column(Text)
    detected_message_extended: Mapped[Optional[str]] = mapped_column(Text)
    detected_message_without_params_extended: Mapped[Optional[str]] = mapped_column(Text)
    potential_status_codes: Mapped[Optional[str]] = mapped_column(Text)
    found_exceptions: Mapped[Optional[str]] = mapped_column(Text)
    whole_message: Mapped[Optional[str]] = mapped_column(Text)

    message_tsv: Mapped[Any] = _tsv_column("message")
    message_extended_tsv: Mapped[Any] = _tsv_column("message_extended")
    detected_message_extended_tsv: Mapped[Any] = _tsv_column("detected_message_extended")
    detected_message_without_params_extended_tsv: Mapped[Any] = _tsv_column("detected_message_without_params_extended")
    potential_status_codes_tsv: Mapped[Any] = _tsv_column("potential_status_codes")
    found_exceptions_tsv: Mapped[Any] = _tsv_column("found_exceptions")
    whole_message_tsv: Mapped[Any] = _tsv_column("whole_message")

    __table_args__ = (
        UniqueConstraint("project_id", "content_hash", name="log_content_hash_key"),
        *(
            _gin_index(f"log_content_{field}_tsv_idx", "project_id", "kind", get_tsv_column_name(field))
            for field in LOG_SEARCH_FIELDS
        ),
    )


class TermStatRow(Base):
    """Number of distinct contents of a project with a term in a field, `TOTAL_TERM` counts contents with the field."""

    __tablename__ = "term_stat"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    field: Mapped[str] = mapped_column(Text, primary_key=True)
    term: Mapped[str] = mapped_column(Text, primary_key=True)
    doc_count: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (Index("term_stat_empty_idx", "project_id", postgresql_where="doc_count <= 0"),)


def _test_item_foreign_key() -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        ["project_id", "test_item_id"],
        [f"{SCHEMA_PLACEHOLDER}.test_item.project_id", f"{SCHEMA_PLACEHOLDER}.test_item.test_item_id"],
        ondelete="CASCADE",
    )


class LogRow(Base):
    """A log entry of a Test Item, `LogData`."""

    __tablename__ = "log"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    test_item_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    log_id: Mapped[str] = mapped_column(Text, nullable=False)
    content_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    log_order: Mapped[Optional[int]] = mapped_column(Integer)
    log_time: Mapped[Optional[str]] = mapped_column(RpDateTime)
    log_level: Mapped[int] = mapped_column(Integer, nullable=False)
    cluster_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cluster_message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cluster_with_numbers: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    original_message: Mapped[Optional[str]] = mapped_column(Text)
    message_without_params_extended: Mapped[Optional[str]] = mapped_column(Text)
    message_without_params_and_brackets: Mapped[Optional[str]] = mapped_column(Text)
    detected_message: Mapped[Optional[str]] = mapped_column(Text)
    detected_message_with_numbers: Mapped[Optional[str]] = mapped_column(Text)
    detected_message_without_params_and_brackets: Mapped[Optional[str]] = mapped_column(Text)
    stacktrace: Mapped[Optional[str]] = mapped_column(Text)
    stacktrace_extended: Mapped[Optional[str]] = mapped_column(Text)
    only_numbers: Mapped[Optional[str]] = mapped_column(Text)
    found_tests_and_methods: Mapped[Optional[str]] = mapped_column(Text)
    urls: Mapped[Optional[str]] = mapped_column(Text)
    message_params: Mapped[Optional[str]] = mapped_column(Text)

    __table_args__ = (
        _test_item_foreign_key(),
        Index("log_log_id_idx", "project_id", "log_id"),
        Index("log_cluster_id_idx", "project_id", "cluster_id"),
        Index("log_log_time_idx", "project_id", "log_time"),
        Index("log_content_id_idx", "project_id", "content_id"),
    )


class MergedLogRow(Base):
    """Small log entries of one log level of a Test Item merged into one entry, `MergedLogData`."""

    __tablename__ = "merged_log"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    test_item_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    log_ids: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    content_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    log_level: Mapped[int] = mapped_column(Integer, nullable=False)
    cluster_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cluster_message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cluster_with_numbers: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        _test_item_foreign_key(),
        _gin_index("merged_log_log_ids_idx", "log_ids"),
        Index("merged_log_content_id_idx", "project_id", "content_id"),
    )


class IssueHistoryRow(Base):
    """An issue type assignment of a Test Item, `TestItemHistoryData`."""

    __tablename__ = "issue_history"

    project_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    test_item_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    is_auto_analyzed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    issue_type: Mapped[str] = mapped_column(Text, nullable=False)
    # Not ranged by any query, kept as it was sent
    timestamp: Mapped[str] = mapped_column(Text, nullable=False)
    issue_comment: Mapped[str] = mapped_column(Text, nullable=False, default="")

    __table_args__ = (_test_item_foreign_key(),)


def get_stored_columns(row_type: type[Base]) -> list[str]:
    """Get names of the columns of a table which are written, generated columns are left out.

    :param row_type: The mapped class of the table
    :return: Column names in the order of the table
    """
    return [column.name for column in row_type.__table__.columns if column.computed is None]


def get_table(row_type: type[Base]) -> Table:
    """Get the table of a mapped class.

    :param row_type: The mapped class
    :return: The table
    """
    table = row_type.__table__
    if not isinstance(table, Table):
        raise TypeError(f"{row_type.__name__} is not mapped to a table")
    return table
