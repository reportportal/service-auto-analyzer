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

"""Task processing in a worker: each task runs in its own context on the worker's loop."""

import asyncio
import contextvars
from typing import Any

from app.commons import logging
from app.commons.model.processing import ProcessingItem, Reply
from app.commons.processing import Worker


def item(number: int, correlation_id: str) -> ProcessingItem:
    return ProcessingItem(
        priority=0,
        number=number,
        routing_key="noop_echo",
        reply_to=None,
        log_correlation_id=correlation_id,
        msg_correlation_id="msg",
        item=b'"A"',
    )


class CorrelationIdProcessor:
    """Replies with the correlation ID the task sees."""

    async def process(self, routing_key: str, body: Any) -> list[Reply]:
        return [Reply(logging.get_correlation_id())]


def test_every_task_sees_its_own_correlation_id():
    processor = CorrelationIdProcessor()
    with asyncio.Runner() as runner:
        results = [
            runner.run(Worker.process(item(number, f"id-{number}"), processor), context=contextvars.copy_context())
            for number in (1, 2)
        ]

    assert [[reply.payload for reply in result.result or []] for result in results] == [["id-1"], ["id-2"]]
    assert all(result.success for result in results)
