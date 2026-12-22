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
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.commons.model.test_item_index import LogData, MergedLogData, TestItemIndexData
from app.db.pg_schema import (
    CONTENT_FIELDS,
    LOG_SEARCH_FIELDS,
    MERGED_LOG_CONTENT_FIELDS,
    MERGED_LOG_SEARCH_FIELDS,
    TEST_ITEM_SEARCH_FIELDS,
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
from app.utils import file_utils

DIALECT = postgresql.dialect()
# Analyzed in the OpenSearch mapping, but only checked for a value with a wildcard, not searched as full text
NOT_SEARCHED_ANALYZED_FIELDS = {"cluster_message"}


def _read_mapping() -> dict[str, Any]:
    return file_utils.read_json_file("res", "test_item_index_mappings.json", to_json=True)["properties"]


def _searched_fields(properties: dict[str, Any]) -> set[str]:
    return {
        name
        for name, spec in properties.items()
        if spec.get("type") == "text" and spec.get("index", True) and name not in NOT_SEARCHED_ANALYZED_FIELDS
    }


@pytest.mark.parametrize(
    "properties_path, search_fields",
    [
        ((), TEST_ITEM_SEARCH_FIELDS),
        (("logs",), LOG_SEARCH_FIELDS),
        (("merged_small_logs",), MERGED_LOG_SEARCH_FIELDS),
    ],
)
def test_search_fields_follow_opensearch_mapping(properties_path: tuple[str, ...], search_fields: tuple[str, ...]):
    properties = _read_mapping()
    for path in properties_path:
        properties = properties[path]["properties"]

    assert set(search_fields) == _searched_fields(properties)


@pytest.mark.parametrize(
    "row_types, model, nested",
    [
        ((TestItemRow,), TestItemIndexData, {"logs", "merged_small_logs", "issue_history"}),
        ((LogRow, LogContentRow), LogData, set()),
        ((MergedLogRow, LogContentRow), MergedLogData, set()),
    ],
)
def test_every_stored_model_field_has_a_column(row_types: tuple[type[Base], ...], model: type, nested: set[str]):
    stored_fields = {name for name, info in model.model_fields.items() if not info.exclude} - nested
    columns = {name for row_type in row_types for name in get_stored_columns(row_type)}

    assert stored_fields - columns == set()


@pytest.mark.parametrize(
    "row_type, search_fields",
    [
        (TestItemRow, ()),
        (LogRow, ()),
        (MergedLogRow, ()),
        (IssueHistoryRow, ()),
        (TermStatRow, ()),
        (LogContentRow, LOG_SEARCH_FIELDS),
        (SignatureRow, TEST_ITEM_SEARCH_FIELDS),
    ],
)
def test_only_search_fields_have_text_search_columns(row_type: type[Base], search_fields: tuple[str, ...]):
    table = get_table(row_type)
    tsv_columns = {column.name for column in table.columns if column.computed is not None}

    assert tsv_columns == {get_tsv_column_name(name) for name in search_fields}


@pytest.mark.parametrize("name", LOG_SEARCH_FIELDS)
def test_log_content_search_fields_have_project_gin_indices(name: str):
    assert any(
        index.dialect_options["postgresql"]["using"] == "gin"
        and [column.name for column in index.columns] == ["project_id", "kind", get_tsv_column_name(name)]
        for index in get_table(LogContentRow).indexes
    )


def test_gin_indices_have_no_pending_list():
    gin_indices = [
        index
        for table in Base.metadata.sorted_tables
        for index in table.indexes
        if index.dialect_options["postgresql"]["using"] == "gin"
    ]

    assert len(gin_indices) == len(LOG_SEARCH_FIELDS) + 2
    for index in gin_indices:
        assert "WITH (fastupdate = off)" in str(CreateIndex(index).compile(dialect=DIALECT))


def test_log_content_has_fields_of_every_kind():
    assert set(CONTENT_FIELDS[ContentKind.LOG]) == set(LOG_SEARCH_FIELDS)
    assert set(CONTENT_FIELDS[ContentKind.MERGED_LOG]) == set(MERGED_LOG_CONTENT_FIELDS)
    assert set(MERGED_LOG_SEARCH_FIELDS) < set(MERGED_LOG_CONTENT_FIELDS) < set(get_stored_columns(LogContentRow))


@pytest.mark.parametrize(
    "kind, name, expected",
    [
        (ContentKind.LOG, "message", "log.message"),
        (ContentKind.MERGED_LOG, "whole_message", "merged_log.whole_message"),
    ],
)
def test_get_term_stat_field(kind: ContentKind, name: str, expected: str):
    assert get_term_stat_field(kind, name) == expected


def test_ddl_compiles():
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=DIALECT))
        assert f"CREATE TABLE analyzer.{table.name}" in ddl
        for index in table.indexes:
            assert "CREATE INDEX" in str(CreateIndex(index).compile(dialect=DIALECT))


def test_log_table_ddl():
    ddl = str(CreateTable(get_table(LogRow)).compile(dialect=DIALECT))

    assert "content_id BIGINT NOT NULL" in ddl
    assert "PRIMARY KEY (project_id, test_item_id, position)" in ddl
    assert (
        "FOREIGN KEY(project_id, test_item_id) REFERENCES analyzer.test_item (project_id, test_item_id) "
        "ON DELETE CASCADE"
    ) in ddl


def test_log_content_table_ddl():
    ddl = str(CreateTable(get_table(LogContentRow)).compile(dialect=DIALECT))

    assert (
        "message_extended_tsv TSVECTOR GENERATED ALWAYS AS "
        "(to_tsvector('standard_english'::regconfig, left(coalesce(message_extended, ''), 100000))) STORED"
    ) in ddl
    assert "content_id BIGINT GENERATED BY DEFAULT AS IDENTITY" in ddl
    assert "UNIQUE (project_id, content_hash)" in ddl


def test_signature_indices_cover_searched_test_item_columns():
    indices = {str(CreateIndex(index).compile(dialect=DIALECT)) for index in get_table(TestItemRow).indexes}

    assert (
        "CREATE INDEX test_item_signature_idx ON analyzer.test_item (project_id, signature_id, is_auto_analyzed, "
        "start_time DESC, test_item_id DESC) INCLUDE (issue_type, launch_id, launch_name)"
    ) in indices
    assert (
        "CREATE INDEX test_item_signature_launch_name_idx ON analyzer.test_item (project_id, signature_id, "
        "launch_name, is_auto_analyzed, start_time DESC, test_item_id DESC) INCLUDE (issue_type, launch_id)"
    ) in indices


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2025-01-02 03:04:05", datetime(2025, 1, 2, 3, 4, 5)),
        ("2025-01-02", datetime(2025, 1, 2)),
        ("2025-01-02T03:04:05Z", datetime(2025, 1, 2, 3, 4, 5)),
        ("unknown", None),
        (None, None),
    ],
)
def test_rp_datetime_bind(value: Any, expected: Any):
    assert RpDateTime().process_bind_param(value, DIALECT) == expected


def test_rp_datetime_result():
    assert RpDateTime().process_result_value(datetime(2025, 1, 2, 3, 4, 5), DIALECT) == "2025-01-02 03:04:05"
    assert RpDateTime().process_result_value(None, DIALECT) is None
