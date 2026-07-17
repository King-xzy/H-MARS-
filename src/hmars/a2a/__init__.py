"""Local A2A protocol primitives for H-MARS."""

from hmars.a2a.evidence import (
    evidence_from_game_summary,
    evidence_from_metrics,
    evidence_from_schedule_plan,
    evidence_from_tool_log,
    evidence_from_tool_output,
)
from hmars.a2a.message import AgentMessage, create_message
from hmars.a2a.message_bus import A2AMessageBus
from hmars.a2a.message_thread import MessageThread, MessageThreadManager
from hmars.a2a.opinion import A2AAgentOpinion, opinion_from_message
from hmars.a2a.opinion_builder import OpinionBuilder
from hmars.a2a.protocol import A2AProtocol
from hmars.a2a.schemas import (
    A2AMessagePayload,
    A2AValidationResult,
    AgentCapability,
    AgentCard,
    EvidenceReference,
)
from hmars.a2a.serialization import save_a2a_messages, save_a2a_opinions

__all__ = [
    "A2AAgentOpinion",
    "A2AMessageBus",
    "A2AMessagePayload",
    "A2AProtocol",
    "A2AValidationResult",
    "AgentCapability",
    "AgentCard",
    "AgentMessage",
    "EvidenceReference",
    "MessageThread",
    "MessageThreadManager",
    "OpinionBuilder",
    "create_message",
    "evidence_from_game_summary",
    "evidence_from_metrics",
    "evidence_from_schedule_plan",
    "evidence_from_tool_log",
    "evidence_from_tool_output",
    "opinion_from_message",
    "save_a2a_messages",
    "save_a2a_opinions",
]
