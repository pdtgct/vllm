# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pybase64 as base64
import pytest
import websockets

from tests.utils import ROCM_EXTRA_ARGS, RemoteOpenAIServer
from vllm.assets.audio import AudioAsset
from vllm.entrypoints.serve.exception_handling.utils import sanitize_message
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.interfaces import (
    SupportsPersistentState,
    SupportsRealtime,
)
from vllm.model_executor.models.voxtral_realtime import VoxtralRealtimeGeneration
from vllm.multimodal.media.audio import load_audio
from vllm.outputs import CompletionOutput, RequestError, RequestOutput
from vllm.sampling_params import SamplingParams

MISTRAL_FORMAT_ARGS = [
    "--tokenizer_mode",
    "mistral",
    "--config_format",
    "mistral",
    "--load_format",
    "mistral",
] + ROCM_EXTRA_ARGS

MODEL_NAME = "mistralai/Voxtral-Mini-4B-Realtime-2602"


class _RealtimeModel(SupportsRealtime):
    """An ordinary realtime model that keeps the `SupportsRealtime` defaults."""


class _NoFeedbackRealtimeModel(SupportsRealtime):
    """A realtime model whose outputs do not feed its next input."""

    realtime_max_tokens = 4
    realtime_feeds_output_tokens = False


class _InputDrivenRealtimeModel(SupportsPersistentState, SupportsRealtime):
    """An input-driven realtime model that leaves output feedback on."""

    persistent_state_stream_mode = "input_driven"
    persistent_state_max_row_output_tokens = 3


class _InputDrivenNoFeedbackRealtimeModel(_InputDrivenRealtimeModel):
    """An input-driven realtime model that turns output feedback off."""

    realtime_feeds_output_tokens = False


class _RealtimeModelWithoutFeedAttribute:
    """A realtime model class that does not subclass `SupportsRealtime` and so
    has no `realtime_feeds_output_tokens`."""

    supports_realtime = True
    realtime_max_tokens = 1


def test_realtime_generation_preserves_watermarking(monkeypatch):
    transcription_outputs = []

    class EngineClient:
        def generate(self, **kwargs):
            async def outputs():
                output = SimpleNamespace(
                    outputs=[],
                    prompt_token_ids=[],
                    is_watermarked=kwargs["sampling_params"].watermarking,
                )
                transcription_outputs.append(output)
                yield output

            return outputs()

    async def streaming_input():
        chunk: np.ndarray
        for chunk in ():
            yield chunk

    async def send(_event):
        return None

    connection = object.__new__(RealtimeConnection)
    connection.connection_id = "test"
    connection.serving = SimpleNamespace(
        model_cls=_RealtimeModel,
        engine_client=EngineClient(),
    )
    connection.audio_queue = asyncio.Queue()
    connection._is_connected = True
    monkeypatch.setattr(connection, "send", send)

    asyncio.run(connection._run_generation(streaming_input(), asyncio.Queue()))

    assert len(transcription_outputs) == 1
    assert transcription_outputs[0].is_watermarked is None


class _RecordingWebSocket:
    """A client socket that keeps each event the server sends."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send_text(self, data: str) -> None:
        self.events.append(json.loads(data))


@dataclass
class _Session:
    sampling_params: SamplingParams
    fed_token_ids: list[list[int]]
    events: list[dict]


def _output(
    token_ids: list[int], *, text: str = "a", finished: bool = False
) -> RequestOutput:
    return RequestOutput(
        request_id="rt",
        prompt=None,
        prompt_token_ids=[0],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
            )
        ],
        finished=finished,
    )


def _run_session(
    model_cls: type,
    outputs_to_return: list[list[int] | RequestOutput],
    failure: Exception | None = None,
) -> _Session:
    """Run one realtime generation whose engine returns one output per entry of
    `outputs_to_return`, given as the output or its token ids, and then raises
    `failure`, if set.

    The serving object holds only `model_cls` and the engine client, so a
    route that read a `ModelConfig` would end the session with an error.
    """
    generate_kwargs: list[dict] = []

    class EngineClient:
        def generate(self, **kwargs):
            generate_kwargs.append(kwargs)

            async def outputs():
                for entry in outputs_to_return:
                    yield entry if isinstance(entry, RequestOutput) else _output(entry)
                if failure is not None:
                    raise failure

            return outputs()

    async def streaming_input():
        chunk: np.ndarray
        for chunk in ():
            yield chunk

    websocket = _RecordingWebSocket()
    connection = RealtimeConnection(
        websocket,
        SimpleNamespace(model_cls=model_cls, engine_client=EngineClient()),
    )
    connection._is_connected = True
    input_stream: asyncio.Queue[list[int]] = asyncio.Queue()

    asyncio.run(connection._run_generation(streaming_input(), input_stream))

    fed = [input_stream.get_nowait() for _ in range(input_stream.qsize())]
    return _Session(generate_kwargs[0]["sampling_params"], fed, websocket.events)


# @spec PSTATE-DECL-032
def test_supports_realtime_feeds_output_tokens_by_default():
    assert SupportsRealtime.realtime_feeds_output_tokens is True


# @spec PSTATE-DECL-032
def test_realtime_route_feeds_no_token_ids_when_the_model_turns_feedback_off():
    """The route reads `realtime_feeds_output_tokens` through `model_cls` and,
    when it is false, puts no token ids on `input_stream`."""
    session = _run_session(_NoFeedbackRealtimeModel, [[5, 6], [7]])

    assert session.fed_token_ids == []
    assert session.events[-1]["type"] == "transcription.done"


# @spec PSTATE-DECL-032 PSTATE-DECL-013
def test_realtime_route_feeds_each_output_token_ids_by_default():
    session = _run_session(_RealtimeModel, [[5, 6], [7]])

    assert session.fed_token_ids == [[5, 6], [7]]


# @spec PSTATE-DECL-032
@pytest.mark.parametrize("model_cls", [_RealtimeModel, _NoFeedbackRealtimeModel])
def test_realtime_route_passes_realtime_max_tokens_as_max_tokens(model_cls):
    """Guard: passes on the base because the route already passes
    `realtime_max_tokens` as `max_tokens`; turning feedback off must keep it."""
    session = _run_session(model_cls, [[5]])

    assert session.sampling_params.max_tokens == model_cls.realtime_max_tokens


# @spec PSTATE-DECL-033
def test_realtime_route_serves_an_input_driven_model_that_leaves_feedback_on():
    """The route refuses no session for the attribute's value; it follows the
    attribute, whatever stream mode the model declares.

    Guard: passes on the base because the base route feeds output token ids
    back for every model and reads no stream mode."""
    session = _run_session(_InputDrivenRealtimeModel, [[5]])

    assert session.fed_token_ids == [[5]]
    assert session.events[-1]["type"] == "transcription.done"


# @spec PSTATE-ACC-014 PSTATE-DECL-013
def test_voxtral_realtime_keeps_feeding_token_ids_with_one_token_turns():
    """Voxtral's realtime model keeps the default: the route feeds each
    output's token ids back and requests one token per turn."""
    assert VoxtralRealtimeGeneration.realtime_feeds_output_tokens is True

    session = _run_session(VoxtralRealtimeGeneration, [[5], [7]])

    assert session.sampling_params.max_tokens == 1
    assert session.fed_token_ids == [[5], [7]]


# @spec PSTATE-DECL-032
def test_realtime_route_feeds_token_ids_for_a_model_class_without_the_attribute():
    """The route reads `realtime_feeds_output_tokens` with a true default, so a
    model class without the attribute keeps the feed."""
    session = _run_session(_RealtimeModelWithoutFeedAttribute, [[5], [7]])

    assert session.fed_token_ids == [[5], [7]]
    assert session.events[-1]["type"] == "transcription.done"


def _deltas(session: _Session) -> list[str]:
    return [
        event["delta"]
        for event in session.events
        if event["type"] == "transcription.delta"
    ]


# @spec PSTATE-DECL-035 PSTATE-DECL-013
@pytest.mark.parametrize(
    "model_cls", [_RealtimeModel, _InputDrivenNoFeedbackRealtimeModel]
)
def test_realtime_route_sends_no_delta_for_an_unfinished_output_without_tokens(
    model_cls,
):
    """For every realtime model, an output with no token ids that does not
    finish the request, such as an input-driven row's empty completion report,
    sends no `transcription.delta`; outputs with token ids still do."""
    session = _run_session(model_cls, [[5], _output([], text=""), [7]])

    assert _deltas(session) == ["a", "a"]
    assert session.events[-1]["type"] == "transcription.done"


# @spec PSTATE-DECL-035
def test_realtime_route_sends_the_delta_of_a_finishing_output_without_tokens():
    """An output that finishes the request sends its delta even with no token
    ids, as without the rule.

    Guard: passes on the base, which sends a delta for every output."""
    session = _run_session(
        _InputDrivenNoFeedbackRealtimeModel,
        [[5], _output([], text="", finished=True)],
    )

    assert _deltas(session) == ["a", ""]
    assert session.events[-1]["type"] == "transcription.done"


# @spec PSTATE-DECL-036
@pytest.mark.parametrize(
    "failure",
    [
        RequestError(
            code="model_failure",
            message="model could not advance the request's state",
        ).to_exception(),
        RequestError(
            code="row_bound_exceeded", message="row output bound exceeded"
        ).to_exception(),
        VLLMValidationError(
            "temperature is not supported for this model", parameter="temperature"
        ),
    ],
    ids=["model_failure", "row_bound_exceeded", "refused_input"],
)
def test_realtime_route_ends_a_failed_input_driven_stream_with_one_error(failure):
    """When `generate` raises for an input-driven stream, the route sends one
    `error` event with code `processing_error` and the exception's sanitized
    text, after the deltas already sent, and no `transcription.done`.

    Guard: passes on the base, whose generation task reports any exception
    this way."""
    session = _run_session(_InputDrivenNoFeedbackRealtimeModel, [[5]], failure)

    assert [event["type"] for event in session.events] == [
        "transcription.delta",
        "error",
    ]
    assert session.events[-1]["code"] == "processing_error"
    assert session.events[-1]["error"] == sanitize_message(str(failure))


def _get_websocket_url(server: RemoteOpenAIServer) -> str:
    """Convert HTTP URL to WebSocket URL for realtime endpoint."""
    http_url = server.url_root
    ws_url = http_url.replace("http://", "ws://")
    return f"{ws_url}/v1/realtime"


async def receive_event(ws, timeout: float = 60.0) -> dict:
    """Receive and parse JSON event from WebSocket."""
    message = await asyncio.wait_for(ws.recv(), timeout=timeout)
    return json.loads(message)


async def send_event(ws, event: dict) -> None:
    """Send JSON event to WebSocket."""
    await ws.send(json.dumps(event))


@pytest.fixture
def mary_had_lamb_audio_chunks() -> list[str]:
    """Audio split into ~1 second chunks for streaming."""
    path = AudioAsset("mary_had_lamb").get_local_path()
    audio, _ = load_audio(str(path), sr=16000, mono=True)

    # Split into ~0.1 second chunks (1600 samples at 16kHz)
    chunk_size = 1600
    chunks = []
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i : i + chunk_size]
        chunk_int16 = (chunk * 32767).astype(np.int16)
        chunk_bytes = chunk_int16.tobytes()
        chunks.append(base64.b64encode(chunk_bytes).decode("utf-8"))

    return chunks


# @spec PSTATE-ACC-014 PSTATE-DECL-013
@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_multi_chunk_streaming(model_name, mary_had_lamb_audio_chunks):
    """Test streaming multiple audio chunks before committing."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            # Receive session.created
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            # Wait for the server to acknowledge the session update.
            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # (ROCm) Warm-up: send a non-final commit (required to start
            # transcription) with a small audio chunk to trigger aiter
            # compilation on first use.
            await send_event(ws, {"type": "input_audio_buffer.commit"})
            await send_event(
                ws,
                {
                    "type": "input_audio_buffer.append",
                    "audio": mary_had_lamb_audio_chunks[0],
                },
            )
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # (ROCm) Drain all warm-up responses with generous timeout for
            # JIT compilation
            warmup_done = False
            while not warmup_done:
                event = await receive_event(ws, timeout=600.0)
                if event["type"] in ("transcription.done", "error"):
                    warmup_done = True

            # Now send the real test audio
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            # Send multiple audio chunks
            for chunk in mary_had_lamb_audio_chunks:
                await send_event(
                    ws, {"type": "input_audio_buffer.append", "audio": chunk}
                )

            # Send commit to end
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # Collect transcription deltas
            full_text = ""
            done_received = False

            while not done_received:
                event = await receive_event(ws, timeout=60.0)

                if event["type"] == "transcription.delta":
                    full_text += event["delta"]
                elif event["type"] == "transcription.done":
                    done_received = True
                    assert "text" in event
                elif event["type"] == "error":
                    pytest.fail(f"Received error: {event}")

            # Verify transcription contains expected content
            assert event["type"] == "transcription.done"
            assert event["text"] == full_text
            assert full_text == (
                " First words I spoke in the original phonograph."
                " A little piece of practical poetry. Mary had a little lamb,"
                " it sleeps with quite a flow, and everywhere that Mary went,"
                " the lamb was sure to go."
            ) or full_text == (
                " First words I spoke in the original phonograph."
                " A little piece of practical poetry. Mary had a little lamb,"
                " it squeaked with quite a flow, and everywhere that Mary went,"
                " the lamb was sure to go."
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_empty_commit_does_not_crash_engine(
    model_name, mary_had_lamb_audio_chunks
):
    """Test that committing without audio does not crash the engine.

    Regression test for https://github.com/vllm-project/vllm/issues/34532.
    An empty commit (no prior input_audio_buffer.append) used to trigger
    `AssertionError: For realtime you must provide a multimodal_embedding
    at every step` which killed the entire engine process, disconnecting
    every connected client.
    """
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)

        # --- First connection: empty commit (no audio appended) ----------
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # Start generation without sending any audio
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            # Immediately signal end-of-audio
            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            # We should get *some* response (error or empty transcription),
            # but the engine must NOT crash.
            # (ROCm) Use generous timeout for first request (aiter JIT compilation)
            event = await receive_event(ws, timeout=360.0)
            assert event["type"] in (
                "error",
                "transcription.done",
                "transcription.delta",
            )

        # --- Second connection: normal transcription ---------------------
        # Verifies the engine is still alive after the empty commit above.
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            await send_event(ws, {"type": "session.update", "model": model_name})

            try:
                while True:
                    event = await receive_event(ws, timeout=5.0)
                    if event["type"] == "session.updated":
                        break
            except TimeoutError:
                warnings.warn(
                    f"session.updated not received within {5.0}s after "
                    "session.update. The server may not implement this event.",
                    stacklevel=2,
                )

            # Start transcription
            await send_event(ws, {"type": "input_audio_buffer.commit"})

            for chunk in mary_had_lamb_audio_chunks:
                await send_event(
                    ws, {"type": "input_audio_buffer.append", "audio": chunk}
                )

            await send_event(ws, {"type": "input_audio_buffer.commit", "final": True})

            done_received = False
            while not done_received:
                event = await receive_event(ws, timeout=60.0)
                if event["type"] == "transcription.done":
                    done_received = True
                elif event["type"] == "error":
                    pytest.fail(f"Engine error after empty commit: {event}")
            assert done_received


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_session_update_invalid_model_returns_error(model_name):
    """Test that session.update with an invalid model returns an error."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            # Send session.update with a model that doesn't exist
            await send_event(
                ws,
                {"type": "session.update", "model": "nonexistent-model"},
            )

            event = await receive_event(ws, timeout=10.0)
            assert event["type"] == "error"
            assert "nonexistent-model" in event["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_commit_without_session_update_returns_error(model_name):
    """Test that committing before validating the model returns an error
    and does not fall through to processing."""
    server_args = ["--enforce-eager", "--max-model-len", "2048"]

    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        ws_url = _get_websocket_url(remote_server)
        async with websockets.connect(ws_url) as ws:
            event = await receive_event(ws, timeout=30.0)
            assert event["type"] == "session.created"

            # Send commit without sending session.update first
            await send_event(
                ws,
                {"type": "input_audio_buffer.commit", "final": True},
            )

            event = await receive_event(ws, timeout=10.0)
            assert event["type"] == "error"
            assert "model_not_validated" in event.get("code", "")
