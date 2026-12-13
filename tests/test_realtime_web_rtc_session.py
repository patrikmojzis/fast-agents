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


@pytest.fixture
def mock_http(monkeypatch):
    client_class = httpx.AsyncClient

    def install(handler):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(
            httpx, "AsyncClient",
            lambda: client_class(transport=httpx.MockTransport(handler)),
        )

    return install


@pytest.mark.asyncio
@pytest.mark.parametrize("model,effort", [
    ("gpt-realtime", None),
    ("gpt-realtime-2.1", "low"),
    ("gpt-realtime-2.1", "high"),
])
async def test_get_ephemeral_key_builds_session_config_and_calls_endpoint(mock_http, model, effort):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == httpx.URL("https://api.openai.com/v1/realtime/client_secrets")
        payload = json.loads(request.read())
        session = payload["session"]
        assert session["type"] == "realtime"
        assert session["model"] == model
        assert session["instructions"] == "Say hi"
        assert session["audio"]["output"]["voice"] == "marin"
        assert session["tools"][0]["name"] == "echo"
        if effort is None:
            assert "reasoning" not in session
        else:
            assert session["reasoning"] == {"effort": effort}
        return httpx.Response(200, json={"value": "ek_test", "expires_at": 123})

    mock_http(handler)
    agent = RealtimeAgent(
        instructions="Say hi",
        model=model,
        reasoning_effort=effort,
        tools=[EchoTool()],
        voice="marin",
    )

    data = await WebRTCSession(agent).get_ephemeral_key()
    assert data["value"] == "ek_test"


@pytest.mark.asyncio
async def test_get_ephemeral_key_raises_on_http_error(mock_http):
    mock_http(lambda request: httpx.Response(401, json={"error": "unauthorized"}))

    with pytest.raises(RealtimeSessionException):
        await WebRTCSession(RealtimeAgent()).get_ephemeral_key()


def test_transcription_is_language_neutral_by_default_and_can_be_disabled():
    agent = RealtimeAgent()
    default = WebRTCSession(agent).build_session_config()
    assert default["audio"]["input"]["transcription"] == {"model": "gpt-live-transcribe"}
    disabled = WebRTCSession(agent, transcription_enabled=False).build_session_config()
    assert "transcription" not in disabled["audio"]["input"]


def test_transcription_settings_are_isolated_and_replaced_as_a_unit():
    settings = {"model": "gpt-live-transcribe", "languages": ["fr"], "keywords": ["Paris"]}
    session = WebRTCSession(RealtimeAgent(), transcription=settings)
    settings["languages"].append("en")
    session.build_session_config()["audio"]["input"]["transcription"]["keywords"].clear()
    override = {"model": "another-model", "language": "de"}
    config = session.build_session_config({"audio": {"input": {"transcription": override}}})
    assert config["audio"]["input"]["transcription"] == override
    assert session.build_session_config()["audio"]["input"]["transcription"] == {
        "model": "gpt-live-transcribe", "languages": ["fr"], "keywords": ["Paris"],
    }


@pytest.mark.asyncio
async def test_custom_transcription_reaches_both_webrtc_endpoints(mock_http):
    settings = {"model": "gpt-live-transcribe", "languages": ["en", "es"]}

    def handler(request):
        if request.url.path == "/v1/realtime/client_secrets":
            session = json.loads(request.read())["session"]
            assert session["audio"]["input"]["transcription"] == settings
            return httpx.Response(200, json={"value": "ek_test"})
        assert request.url.path == "/v1/realtime/calls"
        assert json.dumps(settings).encode() in request.read()
        return httpx.Response(201, text="sdp-answer")

    mock_http(handler)
    session = WebRTCSession(RealtimeAgent(), transcription=settings)
    assert (await session.get_ephemeral_key())["value"] == "ek_test"
    assert await session.create_sdp_call("v=0") == "sdp-answer"


@pytest.mark.asyncio
async def test_create_sdp_call_returns_sdp(mock_http):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == httpx.URL("https://api.openai.com/v1/realtime/calls")
        body = request.read()
        assert b"v=0" in body
        assert b"gpt-realtime-2.1" in body
        assert b'"reasoning": {"effort": "low"}' in body
        assert b"application/sdp" in body
        return httpx.Response(201, text="sdp-answer")

    mock_http(handler)
    agent = RealtimeAgent(model="gpt-realtime-2.1", reasoning_effort="low")

    assert await WebRTCSession(agent).create_sdp_call("v=0") == "sdp-answer"


def test_session_overrides_preserve_other_audio_settings_and_agent_defaults():
    session = WebRTCSession(RealtimeAgent(
        model="gpt-realtime-2.1", reasoning_effort="low", voice="marin", speed=1.15,
    ))
    defaults = session.build_session_config()
    config = session.build_session_config({
        "reasoning": {"effort": "medium"},
        "audio": {"output": {"speed": 1.3}},
    })

    assert config["reasoning"] == {"effort": "medium"}
    assert config["audio"]["output"] == {"voice": "marin", "speed": 1.3}
    assert config["audio"]["input"] == defaults["audio"]["input"]
    assert session.build_session_config() == defaults


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_create_sdp_call():
    sdp_payload = os.getenv("TEST_SDP_PAYLOAD", TEST_SDP_PAYLOAD)
    if not os.getenv("OPENAI_API_KEY") or not sdp_payload:
        pytest.skip("Set OPENAI_API_KEY and TEST_SDP_PAYLOAD to run live test.")

    agent = RealtimeAgent(
        instructions="Say hi",
        model="gpt-realtime-2.1",
        reasoning_effort="low",
        voice="marin",
    )
    result = await WebRTCSession(agent).create_sdp_call(sdp_payload)
    assert isinstance(result, str)
    assert result
