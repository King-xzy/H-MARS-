"""A2A message thread management."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field

from hmars.a2a.message import AgentMessage
from hmars.utils.time_utils import utc_now_str


class MessageThread(BaseModel):
    """Message thread around one topic or plan."""

    thread_id: str
    topic: str
    plan_id: str | None = None
    messages: list[AgentMessage] = Field(default_factory=list)
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MessageThreadManager:
    """Manage local A2A message threads."""

    def __init__(self):
        """Create a thread manager."""

        self._threads: dict[str, MessageThread] = {}

    def create_thread(self, topic: str, plan_id: str | None = None, metadata: dict[str, Any] | None = None) -> MessageThread:
        """Create a new thread."""

        now = utc_now_str()
        thread = MessageThread(
            thread_id=str(uuid.uuid4()),
            topic=topic,
            plan_id=plan_id,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._threads[thread.thread_id] = thread
        return thread

    def add_message(self, thread_id: str, message: AgentMessage) -> None:
        """Add a message to a thread."""

        thread = self._threads[thread_id]
        thread.messages.append(message)
        thread.updated_at = utc_now_str()

    def get_thread(self, thread_id: str) -> MessageThread | None:
        """Return a thread by id."""

        return self._threads.get(thread_id)

    def summarize_thread(self, thread_id: str) -> dict:
        """Summarize a thread."""

        thread = self._threads[thread_id]
        positions = [message.payload.position for message in thread.messages]
        return {
            "thread_id": thread.thread_id,
            "topic": thread.topic,
            "plan_id": thread.plan_id,
            "message_count": len(thread.messages),
            "agents": sorted({message.from_agent for message in thread.messages}),
            "support_count": positions.count("support"),
            "oppose_count": positions.count("oppose"),
            "suggest_count": positions.count("suggest"),
            "decision_count": positions.count("decide"),
            "evidence_count": sum(len(message.evidence) for message in thread.messages),
            "last_updated": thread.updated_at,
        }
