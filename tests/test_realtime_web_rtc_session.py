import os
import json

import httpx
import pytest
from fast_agents.exceptions import RealtimeSessionException
from fast_agents.openai.realtime.realtime_agent import RealtimeAgent
from fast_agents.openai.realtime.web_rtc_session import WebRTCSession
from fast_agents.tool import Tool
from pydantic import BaseModel

TEST_SDP_PAYLOAD = "v=0\r\no=- 6856871550623457498 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE 0 1\r\na=extmap-allow-mixed\r\na=msid-semantic: WMS 35a2f8dd-7601-41a4-87ef-badcadbe7df7\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111 63 9 0 8 13 110 126\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\na=ice-ufrag:N/HD\r\na=ice-pwd:SQv5tDtEUO3NyhNCf4uk/Irt\r\na=ice-options:trickle\r\na=fingerprint:sha-256 E6:78:D5:07:9B:2E:10:11:0C:D6:66:79:44:4D:B0:02:6E:51:23:3A:6E:4D:C0:B7:9A:E3:61:61:F8:DC:AC:BC\r\na=setup:actpass\r\na=mid:0\r\na=extmap:1 urn:ietf:params:rtp-hdrext:ssrc-audio-level\r\na=extmap:2 http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time\r\na=extmap:3 http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01\r\na=extmap:4 urn:ietf:params:rtp-hdrext:sdes:mid\r\na=sendrecv\r\na=msid:35a2f8dd-7601-41a4-87ef-badcadbe7df7 fc144ffa-43fd-4417-aac8-665e687b7910\r\na=rtcp-mux\r\na=rtcp-rsize\r\na=rtpmap:111 opus/48000/2\r\na=rtcp-fb:111 transport-cc\r\na=fmtp:111 minptime=10;useinbandfec=1\r\na=rtpmap:63 red/48000/2\r\na=fmtp:63 111/111\r\na=rtpmap:9 G722/8000\r\na=rtpmap:0 PCMU/8000\r\na=rtpmap:8 PCMA/8000\r\na=rtpmap:13 CN/8000\r\na=rtpmap:110 telephone-event/48000\r\na=rtpmap:126 telephone-event/8000\r\na=ssrc:2338356826 cname:Jm3oMqcDqHZCNl25\r\na=ssrc:2338356826 msid:35a2f8dd-7601-41a4-87ef-badcadbe7df7 fc144ffa-43fd-4417-aac8-665e687b7910\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\nc=IN IP4 0.0.0.0\r\na=ice-ufrag:N/HD\r\na=ice-pwd:SQv5tDtEUO3NyhNCf4uk/Irt\r\na=ice-options:trickle\r\na=fingerprint:sha-256 E6:78:D5:07:9B:2E:10:11:0C:D6:66:79:44:4D:B0:02:6E:51:23:3A:6E:4D:C0:B7:9A:E3:61:61:F8:DC:AC:BC\r\na=setup:actpass\r\na=mid:1\r\na=sctp-port:5000\r\na=max-message-size:262144\r\n"

class EchoSchema(BaseModel):
    message: str


class EchoTool(Tool):
    name = "echo"
    description = "Echo a message"
    schema = EchoSchema

    async def handle(self, **kwargs):
        return kwargs


@pytest.mark.asyncio
async def test_get_ephemeral_key_builds_session_config_and_calls_endpoint():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == httpx.URL(
            "https://api.openai.com/v1/realtime/client_secrets"
        )
        payload = json.loads(request.read())
        session = payload["session"]
        assert session["type"] == "realtime"
        assert session["model"] == "gpt-realtime"
        assert session["instructions"] == "Say hi"
        assert session["audio"]["output"]["voice"] == "marin"
        assert session["tools"][0]["name"] == "echo"
        return httpx.Response(200, json={"value": "ek_test", "expires_at": 123})

    transport = httpx.MockTransport(handler)
    agent = RealtimeAgent(
        instructions="Say hi",
        model="gpt-realtime",
        tools=[EchoTool()],
        voice="marin",
    )
    session = WebRTCSession(agent, api_key="sk-test", http_transport=transport)

    data = await session.get_ephemeral_key()
    assert data["value"] == "ek_test"


@pytest.mark.asyncio
async def test_get_ephemeral_key_raises_on_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    transport = httpx.MockTransport(handler)
    agent = RealtimeAgent(
        instructions="Say hi",
        model="gpt-realtime",
        tools=[],
        voice="marin",
    )
    session = WebRTCSession(agent, api_key="sk-test", http_transport=transport)

    with pytest.raises(RealtimeSessionException):
        await session.get_ephemeral_key()


@pytest.mark.asyncio
async def test_create_sdp_call_returns_sdp_and_call_id():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == httpx.URL("https://api.openai.com/v1/realtime/calls")
        body = request.read()
        assert b"v=0" in body
        assert b"gpt-realtime" in body
        assert b"application/sdp" in body
        return httpx.Response(
            201,
            text="sdp-answer",
            headers={"Location": "https://api.openai.com/v1/realtime/calls/call_123"},
        )

    transport = httpx.MockTransport(handler)
    agent = RealtimeAgent(
        instructions="Say hi",
        model="gpt-realtime",
        tools=[],
        voice="marin",
    )
    session = WebRTCSession(agent, api_key="sk-test", http_transport=transport)

    result = await session.create_sdp_call("v=0")
    assert result["sdp"] == "sdp-answer"
    assert result["call_id"] == "call_123"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_create_sdp_call():
    api_key = os.getenv("OPENAI_API_KEY")
    sdp_payload = os.getenv("TEST_SDP_PAYLOAD", TEST_SDP_PAYLOAD)
    if not api_key or not sdp_payload:
        pytest.skip("Set OPENAI_API_KEY and TEST_SDP_PAYLOAD to run live test.")

    agent = RealtimeAgent(
        instructions="Say hi",
        model="gpt-realtime",
        tools=[],
        voice="marin",
    )
    session = WebRTCSession(agent, api_key=api_key)

    result = await session.create_sdp_call(sdp_payload)
    assert isinstance(result.get("sdp"), str)
    assert result["sdp"]
