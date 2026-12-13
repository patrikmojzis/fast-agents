# Fast Agents

A clean, standalone AI framework package for building AI agents with OpenAI's API.

**Author:** Patrik Mojzis  
**Website:** https://fast-agents.patrikmojzis.com  
**Repository:** https://github.com/patrikmojzis/fast-agents

## Features

- Simple and elegant agent framework
- Tool-based extensibility
- Built-in validation and transformation
- Async/await support
- Type-safe with Pydantic models

## Installation

### Local Development Installation

```bash
pip install -e .
```

### From PyPI (when published)

```bash
pip install fast-agents
```

## Quick Start

```python
from fast_agents import Agent, Tool, ToolResponse
from pydantic import BaseModel

class GreetingArgs(BaseModel):
    pass

# Create a custom tool
class MyTool(Tool):
    name = "my_tool"
    description = "A sample tool"
    schema = GreetingArgs
    
    async def handle(self, **kwargs) -> ToolResponse:
        return ToolResponse(output="Hello from my tool!")

# Create an agent
agent = Agent(
    name="my_agent",
    instructions="You are a helpful assistant.",
    tools=[MyTool()]
)

# Use the agent in your application
```

## WebRTC input transcription

Version 0.2 uses `gpt-live-transcribe` by default, with no language restriction.
This changes the previous Whisper default and can affect transcription costs.
Set `transcription_enabled=False` to skip input transcripts.

```python
from fast_agents.openai.realtime.realtime_agent import RealtimeAgent
from fast_agents.openai.realtime.web_rtc_session import WebRTCSession

session = WebRTCSession(
    RealtimeAgent(model="gpt-realtime-2.1"),
    transcription={"model": "gpt-live-transcribe", "languages": ["en", "fr"]},
)
```

Both `get_ephemeral_key()` and `create_sdp_call()` use the supplied
`audio.input.transcription` settings. Pass the full object for your model.
Create a separate session for each caller to keep vocabulary hints private.

## Dependencies

- `pydantic>=2.0.0` - Data validation and settings management
- `openai>=1.0.0` - OpenAI API client
- `tiktoken>=0.4.0` - Token counting for OpenAI models

## License

MIT License
