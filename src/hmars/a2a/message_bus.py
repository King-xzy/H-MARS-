"""In-memory local A2A message bus."""

from __future__ import annotations

from collections import Counter

from hmars.a2a.message import AgentMessage
from hmars.a2a.protocol import A2AProtocol
from hmars.a2a.schemas import A2AValidationResult
from hmars.core.enums import MessageType


class A2AMessageBus:
    """Local in-memory bus for validated A2A messages."""

    def __init__(self, protocol: A2AProtocol | None = None):
        """Create a message bus."""

        self.protocol = protocol or A2AProtocol()
        self._messages: list[AgentMessage] = []

    def publish(self, message: AgentMessage) -> A2AValidationResult:
        """Validate and store a message when valid."""

        validation = self.protocol.validate_message(message)
        if validation.valid:
            self._messages.append(message)
        return validation

    def get_messages(self) -> list[AgentMessage]:
        """Return all messages."""

        return list(self._messages)

    def get_thread_messages(self, thread_id: str) -> list[AgentMessage]:
        """Return messages in one thread."""

        return [message for message in self._messages if message.thread_id == thread_id]

    def get_messages_for_agent(self, agent_name: str) -> list[AgentMessage]:
        """Return messages sent to or from an agent."""

        return [message for message in self._messages if agent_name in {message.from_agent, message.to_agent}]

    def get_messages_by_type(self, message_type: MessageType) -> list[AgentMessage]:
        """Return messages by type."""

        return [message for message in self._messages if message.message_type == message_type]

    def clear(self) -> None:
        """Clear all stored messages."""

        self._messages.clear()

    def summarize(self) -> dict:
        """Summarize message counts, positions, and participating agents."""

        agents = sorted({agent for message in self._messages for agent in (message.from_agent, message.to_agent)})
        thread_ids = {message.thread_id for message in self._messages if message.thread_id}
        return {
            "message_count": len(self._messages),
            "thread_count": len(thread_ids),
            "agent_count": len(agents),
            "message_type_counts": dict(Counter(message.message_type.value for message in self._messages)),
            "position_counts": dict(Counter(message.payload.position or "none" for message in self._messages)),
            "agents": agents,
        }
