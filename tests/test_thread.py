"""
Tests for the Thread class.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from openai.types.responses import ResponseInputParam

from fast_agents import Agent, LlmContext, Thread, Tool, ToolResponse
from pydantic import BaseModel
from tests.conftest import MockResponse, MockResponseOutputItem


class TestThread:
    """Test cases for the Thread class."""

    @pytest.fixture
    def thread_with_agent(self, sample_agent):
        """Create a thread with a sample agent."""
        return Thread(
            agent=sample_agent,
            input=[],
            max_turns=5,
        )

    @pytest.mark.asyncio
    async def test_thread_initialization(self, sample_agent):
        """Test thread initialization with proper parameters."""
        class Context(BaseModel):
            user_id: str

        thread = Thread(
            agent=sample_agent,
            input=[],
            max_turns=10,
            context=Context(user_id="test_user")
        )
        
        assert thread.agent == sample_agent
        assert thread.input == []
        assert thread.max_turns == 10
        assert thread.agent.model == "gpt-4"
        assert thread.context.user_id == "test_user"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 1000])
async def test_context_is_applied_once_per_request_without_mutating_history(sample_agent, limit):
    class Screen(LlmContext):
        async def get_content(self):
            return "current screen"

    message = {"role": "user", "content": "hello", "id": "local"}
    thread = Thread(agent=sample_agent, input=[message], llm_contexts=[Screen()], max_input_tokens=limit)

    for _ in range(3):
        system, user = await thread.get_run_input()
        assert system["role"] == "system" and "current screen" in system["content"]
        assert user == {"role": "user", "content": "hello"}
        assert thread.input == [{"role": "user", "content": "hello", "id": "local"}]

@pytest.mark.asyncio
async def test_simple_thread_creation():
    """Test simple thread creation without complex setup."""
    from fast_agents import Agent, Thread
    
    agent = Agent(name="simple", instructions="Simple test agent", model="gpt-4")
    thread = Thread(agent=agent, input=[], max_turns=1)
    
    assert thread.agent.name == "simple"
    assert thread.max_turns == 1
    assert thread.input == []
