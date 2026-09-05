from __future__ import annotations

from typing import Literal

from fast_agents.tool import Tool
from pydantic import BaseModel, Field, ConfigDict


class RealtimeAgent(BaseModel):
    name: str = Field("agent")
    instructions: str = Field("You are a helpful assistant.")
    model: str = Field("gpt-realtime", description="Default model to use.")
    tools: list[Tool | dict] = Field([], description="List of tools available. A list of Tool objects.")
    voice: Literal["alloy", "bash", "ballad", "cedar", "coral", "echo", "marin", "sage", "shimmer", "verse"] = Field("alloy", description="Voice of the agent")
    speed: float = Field(1, ge=0.25, le=1.5)
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh"] | None = Field(
        None, description="Reasoning effort for reasoning-capable Realtime models."
    )

    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )