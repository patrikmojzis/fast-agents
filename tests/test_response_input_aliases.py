"""Offline regressions for replaying Responses SDK objects as API input."""

import json

import httpx
import pytest
from openai import AsyncOpenAI
from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel, Field

from fast_agents import Agent, Thread, Tool, ToolResponse
from fast_agents.helpers.function_helper import response_to_dict
from fast_agents.helpers.input_filters import to_api_item


def function_call(**extra):
    return ResponseFunctionToolCall.model_validate({
        "type": "function_call", "id": "fc_example", "call_id": "call_example",
        "name": "echo", "arguments": '{"text":"async_ is literal content"}',
        **extra,
    })


@pytest.mark.parametrize("value", [True, False])
def test_sdk_function_call_uses_wire_alias(value):
    call = function_call(**{"async": value})
    result = to_api_item([call])[0]
    assert result["async"] is value
    assert "async_" not in result
    assert result["call_id"] == "call_example"
    assert result["arguments"] == call.arguments
    assert not {"id", "status", "parsed_arguments"} & result.keys()
    assert call.id == "fc_example"  # Do not mutate the SDK object.


def test_omitted_optional_sdk_fields_are_not_invented():
    result = to_api_item([function_call()])[0]
    assert set(result) == {"type", "name", "call_id", "arguments"}


def test_nested_aliases_and_explicit_false_null_survive():
    class Child(BaseModel):
        async_: bool = Field(alias="async")
        optional: str | None = None

    class Parent(BaseModel):
        content: list[Child]

    item = Parent(content=[Child(**{"async": False, "optional": None})])
    assert response_to_dict(item) == {"content": [{"async": False, "optional": None}]}


def test_dictionary_and_argument_content_are_not_renamed():
    item = {"type": "function_call_output", "call_id": "call_example",
            "output": '{"async_":"literal user data"}'}
    assert response_to_dict(item) is item
    assert response_to_dict(item)["output"] == '{"async_":"literal user data"}'


@pytest.mark.asyncio
async def test_real_sdk_second_turn_request_has_valid_function_call_alias():
    """Real Thread + SDK encoding and decoding; HTTP never leaves MockTransport."""
    requests = []

    async def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            output = [{"type": "function_call", "id": "fc_example",
                       "call_id": "call_example", "name": "echo",
                       "arguments": '{"text":"async_ is literal content"}',
                       "async": False, "status": "completed"}]
        else:
            call = next(item for item in body["input"] if item.get("type") == "function_call")
            assert "async_" not in call
            assert call["async"] is False
            assert call["arguments"] == '{"text":"async_ is literal content"}'
            tool_output = next(item for item in body["input"] if item.get("type") == "function_call_output")
            assert tool_output["call_id"] == call["call_id"]
            assert "async_ is literal content" in tool_output["output"]
            output = [{"type": "message", "id": "msg_example", "role": "assistant",
                       "status": "completed", "content": [
                           {"type": "output_text", "text": "done", "annotations": []}]}]
        return httpx.Response(200, json={
            "id": "resp_example", "object": "response", "created_at": 1,
            "model": "gpt-4.1", "status": "completed", "output": output,
            "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        })

    class EchoSchema(BaseModel):
        text: str

    class Echo(Tool):
        name = "echo"
        description = "Echo synthetic test text."
        schema = EchoSchema

        async def handle(self, text: str) -> ToolResponse:
            return ToolResponse(output=text)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        async with AsyncOpenAI(api_key="test-not-a-secret", http_client=http, max_retries=0) as client:
            thread = Thread(agent=Agent(name="test", model="gpt-4.1", tools=[Echo()]),
                            input=[{"role": "user", "content": "Echo the synthetic text."}],
                            max_turns=2, openai_store_responses=False)
            thread.client = client
            result = await thread.run_to_completion()
    assert result.content[0].text == "done"
    assert len(requests) == 2
