"""Tests for BaseAgent helpers."""

from hmars.a2a import A2AMessageBus, A2AAgentOpinion
from hmars.agents.base_agent import BaseAgent
from hmars.core.enums import AgentRole
from hmars.llm import AgentLLMService


class TestAgent(BaseAgent):
    """Concrete test agent."""

    def __init__(self):
        super().__init__("TestAgent", AgentRole.REPORT, AgentLLMService(), A2AMessageBus())

    def build_opinion(self, state):
        return A2AAgentOpinion(
            opinion_id="op-test",
            agent_name="TestAgent",
            role=AgentRole.REPORT,
            position="report",
            objective="test",
            reason="test reason",
        )


def test_base_agent_llm_and_publish_opinion() -> None:
    """BaseAgent should call LLM service and publish A2A messages."""

    agent = TestAgent()
    response = agent.call_llm("report", {"best_plan": "p", "game_summary": "g", "rule_summary": "r", "a2a_summary": "a"})
    opinion = agent.build_opinion({})
    message = agent.publish_opinion(opinion)

    assert response.success is True
    assert message.message_id
    assert agent.message_bus.get_messages()
