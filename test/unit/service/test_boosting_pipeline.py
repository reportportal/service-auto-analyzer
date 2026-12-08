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

"""Boosting handler searches the next batch of request Test Items while the current one is processed."""

import asyncio
from contextlib import aclosing
from typing import AsyncIterator, Sequence
from unittest import mock

from app.commons.model.db import Hit
from app.commons.model.launch_objects import Launch
from app.commons.model.test_item_index import TestItemIndexData
from app.db.db_access import DbAccess
from app.service.analysis.boosting_handler import BoostingHandler
from test import APP_CONFIG, DEFAULT_SEARCH_CONFIG

LAUNCH = Launch(launchId=1, project=1)


def build_items(count: int) -> list[TestItemIndexData]:
    return [TestItemIndexData(test_item_id=str(i), launch_id="1") for i in range(1, count + 1)]


def build_handler(db_access: mock.Mock) -> BoostingHandler:
    return BoostingHandler(mock.Mock(), APP_CONFIG, DEFAULT_SEARCH_CONFIG, db_access, mock.Mock())


def item_ids(batch: Sequence[tuple[TestItemIndexData, list[Hit[TestItemIndexData]]]]) -> list[str]:
    return [request_item.test_item_id for request_item, _ in batch]


async def test_next_batch_is_searched_while_the_current_one_is_processed():
    events: list[str] = []

    async def search(
        _launch: Launch, batch: Sequence[TestItemIndexData], _batch_size: int
    ) -> AsyncIterator[tuple[int, list[Hit[TestItemIndexData]]]]:
        events.append(f"search {[item.test_item_id for item in batch]}")
        hit = Hit[TestItemIndexData](
            source=TestItemIndexData(test_item_id=f"found{batch[0].test_item_id}", launch_id="1")
        )
        yield 0, [hit]

    db_access = mock.Mock(spec=DbAccess)
    db_access.iter_analysis_candidates.side_effect = search
    batches = []

    async with aclosing(build_handler(db_access)._search_batches(LAUNCH, build_items(5), 2)) as found:
        async for batch, search_time in found:
            events.append(f"processing {item_ids(batch)}")
            # Processing lets the event loop run, as processing in a thread does
            await asyncio.sleep(0)
            events.append(f"processed {item_ids(batch)}")
            batches.append(batch)
            assert search_time >= 0.0

    # The current batch and the one ahead are searched at once, a batch is searched while the previous one is processed
    assert events == [
        "search ['1', '2']",
        "search ['3', '4']",
        "processing ['1', '2']",
        "processed ['1', '2']",
        "processing ['3', '4']",
        "search ['5']",
        "processed ['3', '4']",
        "processing ['5']",
        "processed ['5']",
    ]
    # Every request Test Item is in its batch, the ones without found Test Items with an empty list
    assert [
        [(item.test_item_id, [hit.source.test_item_id for hit in hits]) for item, hits in batch] for batch in batches
    ] == [
        [("1", ["found1"]), ("2", [])],
        [("3", ["found3"]), ("4", [])],
        [("5", ["found5"])],
    ]
    assert db_access.iter_analysis_candidates.call_count == 3


async def test_search_ahead_is_cancelled_when_the_caller_stops():
    started = asyncio.Event()
    cancelled: list[list[str]] = []

    async def search(
        _launch: Launch, batch: Sequence[TestItemIndexData], _batch_size: int
    ) -> AsyncIterator[tuple[int, list[Hit[TestItemIndexData]]]]:
        if batch[0].test_item_id == "1":
            yield 0, []
            return
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append([item.test_item_id for item in batch])
            raise
        yield 0, []

    db_access = mock.Mock(spec=DbAccess)
    db_access.iter_analysis_candidates.side_effect = search

    async with aclosing(build_handler(db_access)._search_batches(LAUNCH, build_items(4), 2)) as found:
        async for batch, _ in found:
            assert item_ids(batch) == ["1", "2"]
            await started.wait()
            break

    assert cancelled == [["3", "4"]]
