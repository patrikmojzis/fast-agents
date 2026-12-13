from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import httpx
from fast_agents.exceptions import RealtimeSessionException
from fast_agents.helpers.function_helper import merge_dicts
from fast_agents.tool import Tool

if TYPE_CHECKING:
    from fast_agents.openai.realtime.realtime_agent import RealtimeAgent


class WebRTCSession:
    def __init__(
            self,
            agent: "RealtimeAgent",
            *,
            transcription_enabled: bool = True,
            transcription: dict[str, Any] | None = None,
    ):
        """Pass the complete OpenAI input transcription settings for this session."""
        self.agent = agent
        self.transcription_enabled = transcription_enabled
        self.transcription = deepcopy(transcription) if transcription is not None else {
            "model": "gpt-live-transcribe"
        }

    def build_session_config(self, overrides: dict | None = None) -> dict:
        config: dict[str, Any] = {
            "type": "realtime",
            "model": self.agent.model,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "turn_detection": {
                        "type": "semantic_vad",
                        "eagerness": "low"
                    },
                    "noise_reduction": {"type": "near_field"}
                }
            }
        }

        if self.agent.reasoning_effort is not None:
            config["reasoning"] = {"effort": self.agent.reasoning_effort}

        if self.agent.instructions:
            config["instructions"] = self.agent.instructions

        tools = [
            tool.tool_definition if isinstance(tool, Tool) else tool
            for tool in self.agent.tools
        ]
        if tools:
            config["tools"] = tools

        voice = getattr(self.agent, "voice", None)
        if voice:
            config.setdefault("audio", {}).setdefault("output", {})["voice"] = voice

        speed = getattr(self.agent, "speed", None)
        if speed:
            config.setdefault("audio", {}).setdefault("output", {})["speed"] = speed

        if overrides:
            config = merge_dicts(config, overrides)

        # A transcription override replaces all model-specific settings, including language hints.
        if self.transcription_enabled:
            config["audio"]["input"].setdefault("transcription", deepcopy(self.transcription))

        return config

    async def get_ephemeral_key(
            self,
            *,
            expires_after_seconds: int | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "session": self.build_session_config(),
        }

        if expires_after_seconds is not None:
            payload["expires_after"] = {
                "anchor": "created_at",
                "seconds": expires_after_seconds,
            }

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"https://api.openai.com/v1/realtime/client_secrets",
                    headers={
                        "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RealtimeSessionException(
                "Failed to create client secret.",
                status_code=exc.response.status_code,
                response_text=exc.response.text,
            ) from exc
        except httpx.RequestError as exc:
            raise RealtimeSessionException("Failed to reach OpenAI API.") from exc
        try:
            return response.json()
        except ValueError as exc:
            raise RealtimeSessionException("Invalid JSON in client secret response.") from exc

    async def create_sdp_call(
            self,
            sdp_offer: str,
    ) -> str:
        session = self.build_session_config()
        if not sdp_offer:
            raise RealtimeSessionException("SDP offer is required.")

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"https://api.openai.com/v1/realtime/calls",
                    headers={
                        "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
                    },
                    files={
                        "sdp": (None, sdp_offer, "application/sdp"),
                        "session": (None, json.dumps(session)),
                    }
                )
                response.raise_for_status()
                return response.text
        except httpx.HTTPStatusError as exc:
            raise RealtimeSessionException(
                "Failed to create realtime call.",
                status_code=exc.response.status_code,
                response_text=exc.response.text,
            ) from exc
        except httpx.RequestError as exc:
            raise RealtimeSessionException("Failed to reach OpenAI API.") from exc
