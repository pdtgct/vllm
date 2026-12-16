# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The transcription and translation routes of an input-driven model, which
send a whole file as one stream of its audio chunks.

Most tests run the routes over a stand-in for `AsyncLLM.generate`; those about
usage, credits and the release of a stream run them over a real `AsyncLLM` with a
mocked engine core. Both routes share this code, so most tests use one of them.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import weakref
from collections.abc import AsyncGenerator, Callable
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from anyio import CancelScope
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.entrypoints.unit_tests.speech_to_text.transcription.test_transcription_inter_chunk_spacing import (  # noqa: E501
    _request_output,
    _sse_delta_contents,
    _StubTranscriptionModel,
)
from tests.v1.engine.test_persistent_state_engine import (
    INPUT_DRIVEN,
    _aborted,
    _emit,
    _let_ready_tasks_run,
    _sent,
    _state_llm,
    _stream_id,
    _until,
)
from vllm.config.speech_to_text import SpeechToTextConfig, SpeechToTextParams
from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, OpenAIBaseModel
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.entrypoints.speech_to_text.transcription.api_router import (
    router as transcription_router,
)
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
    TranscriptionResponseDiarized,
)
from vllm.entrypoints.speech_to_text.transcription.serving import (
    OpenAIServingTranscription,
)
from vllm.entrypoints.speech_to_text.translation.api_router import (
    router as translation_router,
)
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest
from vllm.entrypoints.speech_to_text.translation.serving import (
    OpenAIServingTranslation,
)
from vllm.exceptions import (
    GenerationError,
    RetryableRequestError,
    VLLMValidationError,
)
from vllm.inputs import TokensInput, tokens_input
from vllm.lora.request import LoRARequest
from vllm.model_executor.models.interfaces import (
    DiarizedTranscriptionSegment,
    StreamingDiarizedTranscriptParser,
    StreamingTranscriptionPostProcessor,
)
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import StreamAdmissionError

_BASE_SERVING = "vllm.entrypoints.speech_to_text.base.serving"
_ROUTES: dict[type[SpeechToTextBaseServing], tuple[type[OpenAIBaseModel], str]] = {
    OpenAIServingTranscription: (TranscriptionRequest, "create_transcription"),
    OpenAIServingTranslation: (TranslationRequest, "create_translation"),
}
_SERVING_CLASSES = pytest.mark.parametrize(
    "serving_cls", [OpenAIServingTranscription, OpenAIServingTranslation]
)


class _StubInputDrivenModel(_StubTranscriptionModel):
    """`_StubTranscriptionModel` with every response format;
    `post_process_output` brackets the text it receives."""

    supports_segment_timestamp = True
    supports_diarized_transcription = True

    @classmethod
    def post_process_output(cls, text: str, model_config) -> str:
        return f"[{text}]"

    @classmethod
    def parse_diarized_transcript(
        cls, text: str, model_config
    ) -> list[DiarizedTranscriptionSegment]:
        return [
            DiarizedTranscriptionSegment(start=0.0, end=1.0, speaker="A", text=text)
        ]

    @classmethod
    def get_streaming_diarized_parser_cls(
        cls,
    ) -> type[StreamingDiarizedTranscriptParser]:
        return StreamingDiarizedTranscriptParser

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        return language or "auto"

    @classmethod
    def validate_transcript_mode(cls, transcript_mode, model_config) -> str | None:
        return transcript_mode

    @classmethod
    def get_num_audio_tokens(cls, duration_s, stt_config, model_config) -> int | None:
        return None

    @classmethod
    def get_generation_prompt(cls, stt_params) -> dict:
        return {"prompt_token_ids": [1]}


class _IncrementalDiarizedParser:
    """Returns a segment for each output, so that `diarized_json` sends an
    event as each output arrives."""

    def __init__(self, model_cls, model_config) -> None:
        pass

    def process_delta(self, text_delta: str, finished: bool):
        if not finished:
            yield DiarizedTranscriptionSegment(
                start=0.0, end=1.0, speaker="A", text=text_delta
            )


def _parse_diarized_incrementally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_diarized_parser_cls",
        classmethod(lambda cls: _IncrementalDiarizedParser),
    )


def _refuse_logprobs(sampling_params: SamplingParams) -> None:
    if sampling_params.logprobs is not None:
        raise VLLMValidationError(
            "logprobs is not supported for this model", parameter="logprobs"
        )


class _InputDrivenEngine:
    """Stands in for `AsyncLLM.generate` of an input-driven model.

    A stream gets, per input and in order, a completion report (`"stop"`,
    request not finished) and, once its generator ends, a terminal output
    without text; a plain request gets one finished output. Like `AsyncLLM`,
    it refuses `logprobs` for the model.

    Args:
        texts: The text of each input's report, or of each plain request.
        terminal_reason: The finish reason of the stream's terminal output.
        terminal_text: The text of the stream's terminal output.
        refusal: Raised before the stream reads its first input, as an
            admission refusal is.
        admission_gate: Awaited before the refusal and before the stream reads
            its first input, as an admission that core has not answered yet
            is; `admitting` is set while the stream waits on it.
        failure: Raised after `num_reports` reports, by default all, as
            `AsyncLLM.generate` raises the exception of a failed row or a
            refused input.
        report_gate: Awaited before the report that follows `num_reports`, as
            an output that core has not sent yet is.
        unread_texts: The texts of the reports of a stream that ends before it
            reads its first input.
        teardown_gate: Awaited when the stream is cancelled or closed, before
            it ends, as an abort that takes time is; `tearing_down` is set
            while the stream waits on it.
        teardown_failure: Raised, after the teardown gate, in place of the
            cancellation or close that ends the stream.

    """

    def __init__(
        self,
        texts: list[str],
        terminal_reason: str = "stop",
        *,
        terminal_text: str = "",
        refusal: Exception | None = None,
        admission_gate: asyncio.Event | None = None,
        failure: Exception | None = None,
        report_gate: asyncio.Event | None = None,
        num_reports: int | None = None,
        unread_texts: list[str] | None = None,
        teardown_gate: asyncio.Event | None = None,
        teardown_failure: Exception | None = None,
    ) -> None:
        self.texts = texts
        self.terminal_reason = terminal_reason
        self.terminal_text = terminal_text
        self.refusal = refusal
        self.admission_gate = admission_gate
        self.failure = failure
        self.report_gate = report_gate
        self.num_reports = len(texts) if num_reports is None else num_reports
        self.unread_texts = unread_texts
        self.teardown_gate = teardown_gate
        self.teardown_failure = teardown_failure
        self.tearing_down = asyncio.Event()
        self.admitting = asyncio.Event()
        self.calls: list[tuple[object, SamplingParams, dict]] = []
        self.inputs: list[StreamingInput] = []
        self.ended = False
        self.cancelled = False
        self.closed = False
        self._num_plain = 0

    def generate(
        self, prompt, sampling_params: SamplingParams, request_id: str, **kwargs
    ) -> AsyncGenerator[RequestOutput, None]:
        self.calls.append((prompt, sampling_params, kwargs))
        if isinstance(prompt, AsyncGenerator):
            return self._stream(prompt, sampling_params)
        self._num_plain += 1
        return self._plain(self._num_plain - 1, sampling_params)

    async def _stream(
        self, inputs: AsyncGenerator[StreamingInput, None], params: SamplingParams
    ) -> AsyncGenerator[RequestOutput, None]:
        _refuse_logprobs(params)
        try:
            if self.admission_gate is not None:
                self.admitting.set()
                await self.admission_gate.wait()
            if self.refusal is not None:
                raise self.refusal
            if self.unread_texts is not None:
                for text in self.unread_texts:
                    yield _request_output(text, finished=False)
                return
            async for item in inputs:
                self.inputs.append(item)
                if len(self.inputs) == self.num_reports + 1:
                    if self.failure is not None:
                        raise self.failure
                    if self.report_gate is not None:
                        await self.report_gate.wait()
                yield _request_output(self.texts[len(self.inputs) - 1], finished=False)
            self.ended = True
            if self.failure is not None:
                raise self.failure
            yield _request_output(self.terminal_text, self.terminal_reason)
        except (asyncio.CancelledError, GeneratorExit) as e:
            self.cancelled = isinstance(e, asyncio.CancelledError)
            if self.teardown_gate is not None:
                self.tearing_down.set()
                await self.teardown_gate.wait()
            if self.teardown_failure is not None:
                raise self.teardown_failure from e
            raise
        finally:
            self.closed = True

    async def _plain(
        self, index: int, params: SamplingParams
    ) -> AsyncGenerator[RequestOutput, None]:
        _refuse_logprobs(params)
        yield _request_output(self.texts[index] if index < len(self.texts) else "")


def _input_driven_serving(
    engine: _InputDrivenEngine | AsyncLLM,
    model_cls: type[_StubTranscriptionModel] = _StubInputDrivenModel,
    stream_mode: str = "input_driven",
    serving_cls: type[SpeechToTextBaseServing] = OpenAIServingTranscription,
) -> SpeechToTextBaseServing:
    engine_client = MagicMock()
    engine_client.model_config = MagicMock()
    engine_client.model_config.get_diff_sampling_param.return_value = {
        "max_tokens": 256,
        "temperature": 0.0,
    }
    engine_client.model_config.max_model_len = 8192
    engine_client.model_config.is_encoder_decoder = False
    engine_client.model_config.has_persistent_state = True
    engine_client.model_config.persistent_state_stream_mode = stream_mode
    engine_client.model_config.persistent_state_max_row_output_tokens = 3
    engine_client.errored = False
    engine_client.generate = engine.generate
    engine_client.abort = AsyncMock()
    engine_client.renderer.render_cmpl_async = AsyncMock(
        side_effect=lambda prompts: [
            tokens_input(prompt["prompt_token_ids"]) for prompt in prompts
        ]
    )

    models = MagicMock(spec=OpenAIServingModels)
    models.lora_requests = {}
    models.is_base_model.return_value = True

    with (
        patch(
            "vllm.model_executor.model_loader.get_model_cls",
            return_value=model_cls,
        ),
        patch(f"{_BASE_SERVING}.get_tokenizer", return_value=MagicMock()),
    ):
        return serving_cls(engine_client, models, request_logger=None)


def _preprocess_into_chunks(
    serving: SpeechToTextBaseServing, monkeypatch: pytest.MonkeyPatch, num: int = 2
) -> list[TokensInput]:
    """Make `serving` preprocess any file into `num` chunk prompts."""
    chunk_prompts = [tokens_input([11 + i]) for i in range(num)]
    offsets = [5.0 * i for i in range(num)]
    monkeypatch.setattr(
        serving,
        "_preprocess_speech_to_text",
        AsyncMock(return_value=(chunk_prompts, 5.0 * num, offsets)),
    )
    return chunk_prompts


async def _create(
    serving: SpeechToTextBaseServing, *, language: str | None = "en", **fields
):
    """Send a request with `fields` to the route that `serving` serves."""
    request_cls, method = _ROUTES[type(serving)]
    request = request_cls.model_construct(
        file=MagicMock(), model="stub-model", language=language, **fields
    )
    return await getattr(serving, method)(b"\x00\x00", request, raw_request=None)


async def _sse_body(response) -> str:
    assert not isinstance(response, ErrorResponse)
    return "".join([line async for line in response])


def _sse_events(sse_body: str) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in sse_body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _sse_finish_reasons(sse_body: str) -> list[str | None]:
    """Return `choices[0].finish_reason` of each streamed chunk with a choice."""
    return [
        event["choices"][0].get("finish_reason")
        for event in _sse_events(sse_body)
        if event.get("choices")
    ]


@pytest.mark.parametrize("response_format", ["text", "json", "diarized_json"])
@pytest.mark.asyncio
async def test_file_post_processes_the_unseparated_text_once(
    response_format, monkeypatch
):
    """Without `stream`, the outputs' texts join with no separator, and the
    joined text is post-processed, or parsed raw for `diarized_json`, once."""
    serving = _input_driven_serving(_InputDrivenEngine(["hello", " world"]))
    _preprocess_into_chunks(serving, monkeypatch)

    response = await _create(serving, stream=False, response_format=response_format)

    if response_format == "diarized_json":
        assert isinstance(response, TranscriptionResponseDiarized)
        assert [segment.text for segment in response.segments] == ["hello world"]
    else:
        assert response.text == "[hello world]"


@pytest.mark.asyncio
async def test_stream_passes_every_output_to_one_post_processor(monkeypatch):
    """With `stream`, one post-processor sees each output's text in order.
    Completion reports show `"stop"` but do not finish the request, so only the
    finishing output is `finished` and sends a `finish_reason`, its own, and a
    report without text sends no chunk."""
    deltas_per_processor: list[list[tuple[str, bool]]] = []

    class RecordingPostProcessor(StreamingTranscriptionPostProcessor):
        def __init__(self) -> None:
            self.deltas: list[tuple[str, bool]] = []
            deltas_per_processor.append(self.deltas)

        def process_delta(self, text_delta: str, finished: bool) -> str:
            self.deltas.append((text_delta, finished))
            return text_delta

    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_post_processor_cls",
        classmethod(lambda cls: RecordingPostProcessor),
    )
    engine = _InputDrivenEngine(["hello", "", " world"], terminal_reason="abort")
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch, 3)

    sse = await _sse_body(await _create(serving, stream=True, response_format="json"))

    assert deltas_per_processor == [
        [("hello", False), ("", False), (" world", False), ("", True)]
    ]
    assert _sse_delta_contents(sse) == ["hello", " world", ""]
    assert _sse_finish_reasons(sse) == [None, None, "abort"]


@pytest.mark.asyncio
async def test_diarized_stream_parses_the_raw_text_once(monkeypatch):
    """With `stream`, `diarized_json` feeds each output's raw text to one
    streaming parser and finishes it once, after the finishing output."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    sse = await _sse_body(
        await _create(serving, stream=True, response_format="diarized_json")
    )

    segment_texts = [
        event["text"]
        for event in _sse_events(sse)
        if event.get("type") == "transcript.text.segment"
    ]
    assert segment_texts == ["hello world"]


# --- Through the API server: an input-driven file stream that ends in error ---

_HTTP_ROUTES: dict[type[SpeechToTextBaseServing], tuple[str, str]] = {
    OpenAIServingTranscription: (
        "/v1/audio/transcriptions",
        "openai_serving_transcription",
    ),
    OpenAIServingTranslation: ("/v1/audio/translations", "openai_serving_translation"),
}

# How the file's stream ends: the `_InputDrivenEngine` arguments that end it,
# the HTTP status of that end, the `param` of the error and the texts of the
# chunks a streaming response sends before the error.
_STREAM_ERRORS: dict[str, tuple[dict, int, str | None, list[str]]] = {
    "model_failure": (
        {"failure": GenerationError("model failure")},
        500,
        None,
        ["hello", " world"],
    ),
    "error_finish_reason": (
        {"terminal_reason": "error", "terminal_text": "tail"},
        500,
        None,
        ["hello", " world"],
    ),
    "max_model_len": (
        {"terminal_reason": "length"},
        422,
        None,
        ["hello", " world"],
    ),
    "refused_input": (
        {"failure": VLLMValidationError("not supported", parameter="temperature")},
        400,
        "temperature",
        ["hello", " world"],
    ),
    "retryable": (
        {"failure": RetryableRequestError("cache miss")},
        503,
        None,
        ["hello", " world"],
    ),
    "first_output_failure": (
        {"failure": GenerationError("model failure"), "num_reports": 0},
        500,
        None,
        [],
    ),
}


def _app(serving: SpeechToTextBaseServing) -> FastAPI:
    """An app with the API server's exception handlers and the file routes,
    of which `serving` serves one."""
    _, state_name = _HTTP_ROUTES[type(serving)]
    app = FastAPI()
    app.state.args = SimpleNamespace(log_error_stack=False)
    setattr(app.state, state_name, serving)
    init_exception_handler(app)
    app.include_router(transcription_router)
    app.include_router(translation_router)
    return app


def _form(serving: SpeechToTextBaseServing, **fields: str) -> dict:
    """The arguments of a client's `post` of a file, with form `fields`, to
    the route that `serving` serves."""
    path, _ = _HTTP_ROUTES[type(serving)]
    return dict(
        url=path,
        files={"file": ("audio.wav", b"\x00\x00", "audio/wav")},
        data={"model": "stub-model", "language": "en", **fields},
    )


def _post(serving: SpeechToTextBaseServing, **fields: str) -> httpx.Response:
    with TestClient(_app(serving)) as client:
        return client.post(**_form(serving, **fields))


@_SERVING_CLASSES
@pytest.mark.parametrize("case", list(_STREAM_ERRORS))
def test_file_error_answers_with_its_status_and_no_transcript(
    serving_cls, case, monkeypatch
):
    """Without `stream`, an exception that ends the file's stream, or an
    `"error"` or `"length"` finish, answers before any header with the exception's HTTP
    status and `param`, and with no transcript."""
    engine_kwargs, status, param, _ = _STREAM_ERRORS[case]
    engine = _InputDrivenEngine(["hello", " world"], **engine_kwargs)
    serving = _input_driven_serving(engine, serving_cls=serving_cls)
    _preprocess_into_chunks(serving, monkeypatch)

    response = _post(serving, stream="false", response_format="json")

    assert response.status_code == status
    body = response.json()
    assert "text" not in body
    assert body["error"]["code"] == status
    assert body["error"]["param"] == param


def test_file_past_max_model_len_names_the_limit(monkeypatch):
    """`max_completion_tokens` does not limit a stream, so even a request that
    sets it did not ask for a truncated transcript."""
    engine = _InputDrivenEngine(["hello", " world"], terminal_reason="length")
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    response = _post(serving, max_completion_tokens="1")

    assert response.status_code == 422
    message = response.json()["error"]["message"]
    assert "max_model_len (8192)" in message
    assert "shorter audio" in message


@pytest.mark.parametrize("response_format", ["json", "diarized_json"])
@pytest.mark.parametrize("case", list(_STREAM_ERRORS))
def test_stream_error_sends_one_error_frame_then_done(
    case, response_format, monkeypatch
):
    """With `stream`, the response has started when the stream ends in error,
    so the route sends, after the chunks or segments already sent, one error
    frame with the exception's code and `param`, then `[DONE]`, and neither a
    chunk with a `finish_reason` nor a `transcript.text.done` event."""
    _parse_diarized_incrementally(monkeypatch)
    engine_kwargs, code, param, sent_texts = _STREAM_ERRORS[case]
    engine = _InputDrivenEngine(["hello", " world"], **engine_kwargs)
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    response = _post(serving, stream="true", response_format=response_format)

    assert response.status_code == 200
    assert response.text.rstrip().endswith("data: [DONE]")
    *sent, error = _sse_events(response.text)
    assert error["error"]["code"] == code
    assert error["error"]["param"] == param
    if response_format == "json":
        assert _sse_delta_contents(response.text) == sent_texts
        assert _sse_finish_reasons(response.text) == [None] * len(sent_texts)
    else:
        assert [
            event["text"] for event in sent if event["type"].endswith("segment")
        ] == sent_texts
        assert not any(event["type"].endswith("done") for event in sent)


# --- The route learns of a stream's admission before its response starts ----

# How core refuses the file's stream before the stream reads its first input:
# the `_InputDrivenEngine` refusal, its HTTP status and the `param` of the error.
_REFUSALS: dict[str, tuple[Callable[[], Exception], int, str | None]] = {
    "active_limit": (lambda: StreamAdmissionError("active_limit"), 503, None),
    "engine_paused": (lambda: StreamAdmissionError("engine_paused"), 503, None),
    "refused_field": (
        lambda: VLLMValidationError(
            "temperature is not supported for this model", parameter="temperature"
        ),
        400,
        "temperature",
    ),
}


def _tasks_left() -> set[asyncio.Task]:
    return asyncio.all_tasks() - {asyncio.current_task()}


@contextlib.contextmanager
def _loop_errors():
    """Collect what the running loop reports to its exception handler, such as
    an exception that no one retrieved, in place of logging it."""
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    errors: list[dict] = []
    loop.set_exception_handler(lambda _, context: errors.append(context))
    try:
        yield errors
    finally:
        loop.set_exception_handler(previous)


async def _settle() -> None:
    """Let pending callbacks run, then free what no one references, so that the
    loop reports any exception that no one retrieved."""
    await _let_ready_tasks_run()
    gc.collect()
    await _let_ready_tasks_run()


@pytest.mark.asyncio
async def test_stream_returns_once_admitted_before_its_first_output(monkeypatch):
    """With `stream`, the route returns its response once the stream reads its
    first input, which `AsyncLLM` does only after core admits the stream,
    without waiting for the first output; the response then sends the
    outputs, and its end leaves no task behind."""
    report_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"], report_gate=report_gate, num_reports=0
    )
    serving = _input_driven_serving(engine)
    chunk_prompts = _preprocess_into_chunks(serving, monkeypatch)

    response = await asyncio.wait_for(
        _create(serving, stream=True, response_format="json"), timeout=5
    )

    assert [item.prompt for item in engine.inputs] == chunk_prompts[:1]
    report_gate.set()
    sse = await asyncio.wait_for(_sse_body(response), timeout=5)
    assert "".join(_sse_delta_contents(sse)) == "hello world"
    assert engine.closed
    assert _tasks_left() == set()


@pytest.mark.parametrize("refusal", ["admission_refused", "first_read_cancelled"])
@pytest.mark.asyncio
async def test_route_waits_for_a_refusal_that_arrives_later(refusal, monkeypatch):
    """The route waits while core has not answered the admission, then raises
    the refusal, or the cancellation of the stream's first read, with no
    exception left unretrieved and no task left."""
    expected = (
        StreamAdmissionError("active_limit")
        if refusal == "admission_refused"
        else asyncio.CancelledError()
    )
    admission_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"], refusal=expected, admission_gate=admission_gate
    )
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        route = asyncio.create_task(
            _create(serving, stream=True, response_format="json")
        )
        await asyncio.wait_for(engine.admitting.wait(), timeout=5)
        assert not route.done()
        admission_gate.set()

        with pytest.raises(type(expected)):
            await asyncio.wait_for(route, timeout=5)
        await _settle()

        assert _tasks_left() == set()
        assert errors == []


@pytest.mark.parametrize("refusal_races_the_cancel", [False, True])
@pytest.mark.asyncio
async def test_cancel_while_admitting_cancels_the_stream(
    refusal_races_the_cancel, monkeypatch
):
    """Cancelling the route while the stream waits for its admission, alone or
    in the same step as core refuses it, ends the stream's first read and
    closes the stream, so `AsyncLLM` aborts it; the route aborts the request,
    re-raises the cancellation and leaves no task and no unretrieved
    exception behind."""
    admission_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        admission_gate=admission_gate,
        refusal=StreamAdmissionError("active_limit")
        if refusal_races_the_cancel
        else None,
    )
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        route = asyncio.create_task(
            _create(serving, stream=True, response_format="json")
        )
        await asyncio.wait_for(engine.admitting.wait(), timeout=5)
        if refusal_races_the_cancel:
            admission_gate.set()
        route.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(route, timeout=5)
        await _settle()

        if not refusal_races_the_cancel:
            assert engine.cancelled
            assert engine.closed
        cast(AsyncMock, serving.engine_client.abort).assert_awaited_once()
        assert _tasks_left() == set()
        assert errors == []


@pytest.mark.asyncio
async def test_cancellation_wins_over_a_failed_close(monkeypatch):
    """If the caller that closes the response at an event is cancelled while
    the stream closes, and the stream's close then fails, the caller gets the
    cancellation, and the close's exception is not left unretrieved."""
    _parse_diarized_incrementally(monkeypatch)
    teardown_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        teardown_gate=teardown_gate,
        teardown_failure=RuntimeError("close failed"),
    )
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        try:
            response = await _create(
                serving, stream=True, response_format="diarized_json"
            )
            await asyncio.wait_for(anext(response), timeout=5)
            closer = asyncio.create_task(response.aclose())
            await asyncio.wait_for(engine.tearing_down.wait(), timeout=5)
            closer.cancel()
            await _let_ready_tasks_run()

            assert not closer.done()
            teardown_gate.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closer, timeout=5)
            await _settle()

            assert engine.closed
            assert _tasks_left() == set()
            assert errors == []
        finally:
            teardown_gate.set()


@pytest.mark.parametrize("num_read", [0, 1])
@pytest.mark.parametrize("by_scope", [False, True])
@pytest.mark.asyncio
async def test_cancelled_read_ends_only_after_the_stream(
    by_scope, num_read, monkeypatch
):
    """Cancelling a read of the response, the first or a later one, cancels the
    stream's own read once, so that nothing interrupts the engine's abort. The
    response's read ends only after the stream has, even if a task cancels it
    again or a cancel scope, which repeats its cancellation, cancelled it."""
    report_gate = asyncio.Event()
    teardown_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        report_gate=report_gate,
        num_reports=num_read,
        teardown_gate=teardown_gate,
    )
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)
    scope = CancelScope()

    async def read():
        with scope:
            await anext(response)
        assert scope.cancelled_caught

    with _loop_errors() as errors:
        try:
            response = await asyncio.wait_for(
                _create(serving, stream=True, response_format="json"), timeout=5
            )
            for _ in range(num_read):
                await asyncio.wait_for(anext(response), timeout=5)
            reader = asyncio.create_task(read())
            await _let_ready_tasks_run()
            assert not reader.done()
            cancel = scope.cancel if by_scope else reader.cancel
            cancel()
            await asyncio.wait_for(engine.tearing_down.wait(), timeout=5)
            cancel()
            await _let_ready_tasks_run()

            assert not reader.done()
            # The close is shielded from the scope, which stops cancelling.
            assert reader.cancelling() == (1 if by_scope else 2)
            teardown_gate.set()
            if by_scope:
                await asyncio.wait_for(reader, timeout=5)
            else:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(reader, timeout=5)
            await _settle()

            assert engine.cancelled
            assert engine.closed
            assert _tasks_left() == set()
            assert errors == []
        finally:
            report_gate.set()
            teardown_gate.set()


@pytest.mark.asyncio
async def test_failure_of_an_unread_response_is_retrieved(monkeypatch):
    """A failure after the admission is dropped with a body that is never read."""
    engine = _InputDrivenEngine(
        ["hello"], failure=GenerationError("model failure"), num_reports=0
    )
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        response = await _create(serving, stream=True, response_format="json")
        await _let_ready_tasks_run()
        assert engine.closed
        del response
        await _settle()

        assert _tasks_left() == set()
        assert errors == []


@pytest.mark.parametrize("texts", [[], ["early"]])
@pytest.mark.asyncio
async def test_stream_that_ends_unread_is_admitted(texts, monkeypatch):
    """A stream that ends before it reads an input, with no output or with
    one, admits the route's response, which sends that output, if any, and
    ends without an error."""
    engine = _InputDrivenEngine([], unread_texts=texts)
    serving = _input_driven_serving(engine)
    _preprocess_into_chunks(serving, monkeypatch)

    response = await asyncio.wait_for(
        _create(serving, stream=True, response_format="json"), timeout=5
    )
    sse = await asyncio.wait_for(_sse_body(response), timeout=5)

    assert not any("error" in event for event in _sse_events(sse))
    assert _sse_delta_contents(sse) == texts
    assert sse.rstrip().endswith("data: [DONE]")
    assert _tasks_left() == set()


@_SERVING_CLASSES
@pytest.mark.parametrize(
    ("fields", "param"),
    [
        # Beam search would send each chunk as plain requests.
        ({"use_beam_search": "true"}, "use_beam_search"),
        # `verbose_json` sets `logprobs`, which `generate` refuses.
        ({"response_format": "verbose_json"}, "logprobs"),
    ],
)
def test_file_refuses_an_unsupported_field(serving_cls, fields, param, monkeypatch):
    serving = _input_driven_serving(
        _InputDrivenEngine(["hello", " world"]), serving_cls=serving_cls
    )
    _preprocess_into_chunks(serving, monkeypatch)

    response = _post(serving, **fields)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["message"].startswith(f"{param} is not supported for this model")
    assert error["param"] == param


# --- How a file's audio splits into chunks, and when each prompt renders -----

_CHUNK = 4


def _exact_split_model(
    render: Callable[[SpeechToTextParams], None] = lambda params: None,
    **config,
) -> type[_StubInputDrivenModel]:
    """A model with exact-sample chunks of `_CHUNK` samples, or the
    speech-to-text `config`, that calls `render` with the parameters of each
    prompt. A prompt holds its chunk's length and whether it is the last."""
    config = config or dict(max_audio_clip_s=None, stream_chunk_samples=_CHUNK)

    class Model(_StubInputDrivenModel):
        @classmethod
        def get_speech_to_text_config(cls, model_config, task_type):
            return SpeechToTextConfig(sample_rate=16000, **config)

        @classmethod
        def get_generation_prompt(cls, stt_params) -> dict:
            render(stt_params)
            return {"prompt_token_ids": [len(stt_params.audio), stt_params.is_final]}

    return Model


def _decode_to(monkeypatch: pytest.MonkeyPatch, num_samples: int) -> np.ndarray:
    """Make the decoder return `num_samples` distinct samples for any file."""
    audio = np.arange(num_samples, dtype=np.float32)
    monkeypatch.setattr(f"{_BASE_SERVING}.load_audio", lambda *_, **__: (audio, 16000))
    return audio


@pytest.mark.parametrize("stream", ["false", "true"])
@pytest.mark.parametrize(
    ("num_samples", "lengths"),
    [(9, [4, 4, 1]), (8, [4, 4, 0]), (3, [3]), (0, [0])],
    ids=["remainder", "multiple", "shorter", "no_samples"],
)
def test_exact_split_sends_whole_chunks_then_the_remainder(
    stream, num_samples, lengths, monkeypatch
):
    """One `DELTA` stream, and no other request, sends the chunks' prompts. The
    chunks are consecutive views of the decoded audio, each of exactly
    `stream_chunk_samples` samples but the last, which may be empty and alone
    is final; a file that decodes to no samples is one empty chunk. A request
    without a language renders with the one that `validate_language` returns."""
    rendered: list[SpeechToTextParams] = []
    engine = _InputDrivenEngine(["a"] * len(lengths))
    model_cls = _exact_split_model(rendered.append)
    serving = _input_driven_serving(engine, model_cls)
    audio = _decode_to(monkeypatch, num_samples)

    response = _post(serving, stream=stream, response_format="json", language="")

    assert response.status_code == 200
    assert "error" not in response.text
    assert [len(params.audio) for params in rendered] == lengths
    np.testing.assert_array_equal(np.concatenate([p.audio for p in rendered]), audio)
    assert all(params.audio.base is audio for params in rendered)
    finals = [False] * (len(lengths) - 1) + [True]
    assert [params.is_final for params in rendered] == finals
    assert {params.language for params in rendered} == {"auto"}
    [(_, sampling_params, _)] = engine.calls
    assert sampling_params.output_kind == RequestOutputKind.DELTA
    assert engine.ended
    assert [item.prompt for item in engine.inputs] == [
        tokens_input([length, final]) for length, final in zip(lengths, finals)
    ]


def test_file_stream_carries_the_request_headers_and_adapter(monkeypatch):
    engine = _InputDrivenEngine(["a"])
    serving = _input_driven_serving(engine, _exact_split_model())
    adapter = LoRARequest("adapter", 1, "/adapter")
    serving.models.lora_requests = {"adapter": adapter}
    trace_headers = {"traceparent": "00-1-2-01"}
    _decode_to(monkeypatch, 1)

    with TestClient(_app(serving)) as client:
        response = client.post(
            **_form(serving, model="adapter"),
            headers={"X-data-parallel-rank": "1", **trace_headers},
        )

    assert response.status_code == 200
    [(_, _, kwargs)] = engine.calls
    assert kwargs == dict(
        lora_request=adapter, trace_headers=trace_headers, data_parallel_rank=1
    )


@pytest.mark.parametrize("stream", ["false", "true"])
def test_undecodable_file_answers_400_and_opens_no_stream(stream):
    """The posted bytes are no audio, so the real decoder raises `ValueError`."""
    engine = _InputDrivenEngine([])
    serving = _input_driven_serving(engine, _exact_split_model())

    response = _post(serving, stream=stream, response_format="json")

    assert response.status_code == 400
    assert "audio data" in response.json()["error"]["message"]
    assert engine.calls == []


@pytest.mark.parametrize(
    ("stream_mode", "max_audio_clip_s", "message"),
    [
        ("turn", None, "requires persistent_state_stream_mode 'input_driven'"),
        ("input_driven", 30, "requires max_audio_clip_s to be None, got 30"),
    ],
)
def test_server_refuses_an_exact_split_it_cannot_serve(
    stream_mode, max_audio_clip_s, message
):
    """At startup, when the server builds the serving object."""
    model_cls = _exact_split_model(
        max_audio_clip_s=max_audio_clip_s, stream_chunk_samples=_CHUNK
    )
    with pytest.raises(ValueError, match=f"stream_chunk_samples.* {message}"):
        _input_driven_serving(_InputDrivenEngine([]), model_cls, stream_mode)


def test_config_refuses_stream_chunk_samples_below_one():
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        SpeechToTextConfig(max_audio_clip_s=None, stream_chunk_samples=0)


@_SERVING_CLASSES
@pytest.mark.parametrize("stream", ["false", "true"])
def test_model_refusal_of_a_request_answers_before_the_admission(
    serving_cls, stream, monkeypatch
):
    """The route renders the first chunk's prompt before it opens the stream,
    so the model's refusal is an HTTP status with `stream` as well."""

    def refuse(params: SpeechToTextParams) -> None:
        raise VLLMValidationError(
            "prompt is not supported for this model", parameter="prompt"
        )

    engine = _InputDrivenEngine([])
    serving = _input_driven_serving(
        engine, _exact_split_model(refuse), serving_cls=serving_cls
    )
    _decode_to(monkeypatch, 9)

    response = _post(serving, stream=stream, response_format="json")

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "prompt"
    assert engine.calls == []


@pytest.mark.parametrize(
    ("serving_cls", "stream", "response_format"),
    [
        (OpenAIServingTranscription, "false", "json"),
        (OpenAIServingTranscription, "true", "json"),
        (OpenAIServingTranscription, "true", "diarized_json"),
        (OpenAIServingTranslation, "false", "json"),
        (OpenAIServingTranslation, "true", "json"),
    ],
)
@pytest.mark.parametrize("case", list(_REFUSALS))
def test_refused_stream_answers_with_its_status_before_the_response(
    serving_cls, stream, response_format, case, monkeypatch
):
    """The route waits for the stream's admission before its response starts,
    with `stream` as well, so a refusal answers with its HTTP status and error
    and no event. By then only the first chunk is rendered, and none is logged."""
    make_refusal, status, param = _REFUSALS[case]
    rendered: list[SpeechToTextParams] = []
    engine = _InputDrivenEngine([], refusal=make_refusal())
    model_cls = _exact_split_model(rendered.append)
    serving = _input_driven_serving(engine, model_cls, serving_cls=serving_cls)
    serving.request_logger = MagicMock()
    _decode_to(monkeypatch, 9)

    response = _post(serving, stream=stream, response_format=response_format)

    assert response.status_code == status
    body = response.json()
    assert body["error"]["code"] == status
    assert body["error"]["param"] == param
    assert len(engine.calls) == 1
    assert len(rendered) == 1
    serving.request_logger.log_inputs.assert_not_called()


@pytest.mark.parametrize("stream_mode", ["turn", "input_driven"])
@pytest.mark.parametrize(
    ("max_audio_clip_s", "num_chunks"), [(1, 3), (None, 1)], ids=["clips", "no_split"]
)
@pytest.mark.asyncio
async def test_model_without_an_exact_split_renders_and_logs_every_chunk_first(
    max_audio_clip_s, num_chunks, stream_mode, monkeypatch
):
    """With `stream_chunk_samples` unset, `max_audio_clip_s` decides the chunks
    and the last alone is final. The route renders every prompt before it calls
    `generate`, and logs every prompt before it reads an output of a chunk or,
    for an input-driven model, before the engine admits the stream."""
    events: list[str] = []
    finals: list[bool] = []

    def render(params: SpeechToTextParams) -> None:
        events.append("render")
        finals.append(params.is_final)

    class Engine(_InputDrivenEngine):
        async def _stream(self, inputs, params):
            events.append("admit")
            async for output in super()._stream(inputs, params):
                yield output

        async def _plain(self, index, params):
            events.append("run")
            async for output in super()._plain(index, params):
                yield output

    engine = Engine(["a"] * num_chunks)
    model_cls = _exact_split_model(render, max_audio_clip_s=max_audio_clip_s)
    serving = _input_driven_serving(engine, model_cls, stream_mode)
    serving.request_logger = MagicMock()
    serving.request_logger.log_inputs.side_effect = lambda *_, **__: events.append(
        "log"
    )
    _decode_to(monkeypatch, 40000)

    response = await _create(serving, stream=False, response_format="json")

    assert not isinstance(response, ErrorResponse)
    runs = ["admit"] if stream_mode == "input_driven" else ["run"] * num_chunks
    assert events == ["render"] * num_chunks + ["log"] * num_chunks + runs
    assert finals == [False] * (num_chunks - 1) + [True]


# --- Over a real `AsyncLLM`: usage, credits, failures and a stream's release ---


class _DotPostProcessor(StreamingTranscriptionPostProcessor):
    """Returns text for each output of an `AsyncLLM` without a tokenizer."""

    def process_delta(self, text_delta: str, finished: bool) -> str:
        return "."


@pytest.mark.parametrize("at_stop", [False, True])
@pytest.mark.parametrize("response_format", ["json", "diarized_json"])
@pytest.mark.asyncio
async def test_stream_usage_counts_each_chunk_prompt_once(
    response_format, at_stop, monkeypatch
):
    """An output carries its own input's prompt, of two tokens here. The final
    output repeats the last one, unless the stream ended at a stop, where it
    takes the place of the input's report. `json` adds the file's audio tokens."""
    audio_tokens = 100
    for method, value in (
        ("get_streaming_post_processor_cls", _DotPostProcessor),
        ("get_num_audio_tokens", audio_tokens),
    ):
        monkeypatch.setattr(
            _StubInputDrivenModel, method, classmethod(lambda cls, *_, v=value: v)
        )
    llm = _state_llm(monkeypatch, **INPUT_DRIVEN)
    serving = _input_driven_serving(llm, _exact_split_model())
    _decode_to(monkeypatch, 2 * _CHUNK)

    response = await _create(
        serving,
        stream=True,
        response_format=response_format,
        stream_include_usage=True,
        stream_continuous_usage_stats=True,
    )
    await _until(lambda: len(_sent(llm)) == 4, "the chunks and the close")
    _emit(llm, _stream_id(llm), [5, 6], FinishReason.INPUT_COMPLETE)
    _emit(llm, _stream_id(llm), [], FinishReason.INPUT_COMPLETE)
    if at_stop:
        _emit(llm, _stream_id(llm), [7], FinishReason.STOP, terminal=True)
    else:
        _emit(llm, _stream_id(llm), [7], FinishReason.INPUT_COMPLETE)
        _emit(llm, _stream_id(llm), [], FinishReason.STOP, terminal=True)
    events = _sse_events(await asyncio.wait_for(_sse_body(response), timeout=5))

    usages = [event["usage"] for event in events if event.get("usage")]
    if response_format == "diarized_json":
        assert [(u["input_tokens"], u["output_tokens"]) for u in usages] == [(6, 3)]
    else:
        counts = [(2, 2), (4, 2), (6, 3)] + [(6, 3)] * (1 if at_stop else 2)
        assert [(u["prompt_tokens"], u["completion_tokens"]) for u in usages] == [
            (prompt + audio_tokens, completion) for prompt, completion in counts
        ]
    assert usages[-1]["total_tokens"] == (
        9 if response_format == "diarized_json" else 9 + audio_tokens
    )


@pytest.mark.asyncio
async def test_exact_split_renders_and_logs_only_the_chunks_it_has_credits_for(
    monkeypatch,
):
    """`AsyncLLM` reads a chunk only with a credit in hand, so the route holds
    at most `max_pending_stream_inputs` prompts not yet reported, and renders
    the next once the client has received a chunk's output."""
    rendered: list[SpeechToTextParams] = []
    llm = _state_llm(monkeypatch, max_pending=2, **INPUT_DRIVEN)
    model_cls = _exact_split_model(rendered.append)
    serving = _input_driven_serving(llm, model_cls)
    serving.request_logger = MagicMock()
    _decode_to(monkeypatch, 5 * _CHUNK)

    response = await _create(serving, stream=True, response_format="json")
    reader = asyncio.create_task(_sse_body(response))
    num_rendered = []
    for _ in range(6):
        await _let_ready_tasks_run()
        num_rendered.append(len(rendered))
        assert serving.request_logger.log_inputs.call_count == len(rendered)
        _emit(llm, _stream_id(llm), [5], FinishReason.INPUT_COMPLETE)
    _emit(llm, _stream_id(llm), [], FinishReason.STOP, terminal=True)

    assert "error" not in await asyncio.wait_for(reader, timeout=5)
    assert num_rendered == [2, 3, 4, 5, 6, 6]


@pytest.mark.parametrize(
    ("error", "status"), [(ValueError("bad"), 400), (RuntimeError("bad"), 500)]
)
@pytest.mark.parametrize("stream", ["false", "true"])
@pytest.mark.asyncio
async def test_failure_to_render_a_later_chunk_ends_the_transcription(
    stream, error, status, monkeypatch
):
    """The engine still runs the chunk sent before it and gets the close, and
    the client gets the failure's status, in an error frame with `stream`."""
    rendered: list[SpeechToTextParams] = []

    def render(params: SpeechToTextParams) -> None:
        rendered.append(params)
        if len(rendered) == 2:
            raise error

    llm = _state_llm(monkeypatch, **INPUT_DRIVEN)

    async def run(request) -> None:
        reason = FinishReason.INPUT_COMPLETE if request.resumable else FinishReason.STOP
        _emit(llm, request.request_id, [], reason, terminal=not request.resumable)

    llm.engine_core.add_request_async.side_effect = run
    serving = _input_driven_serving(llm, _exact_split_model(render))
    _decode_to(monkeypatch, 5 * _CHUNK)

    # As the API server does, answer an exception that no handler maps.
    transport = httpx.ASGITransport(_app(serving), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await asyncio.wait_for(
            client.post(**_form(serving, stream=stream, response_format="json")),
            timeout=5,
        )

    assert len(rendered) == 2
    assert [request.resumable for request in _sent(llm)] == [True, False]
    if stream == "true":
        assert response.status_code == 200
        assert response.text.rstrip().endswith("data: [DONE]")
        [event] = _sse_events(response.text)
        assert event["error"]["code"] == status
    else:
        assert response.status_code == status
        assert "text" not in response.json()


def _connect(
    serving: SpeechToTextBaseServing, leave_at: str | None, **fields: str
) -> tuple[asyncio.Task, asyncio.Event]:
    """Post a file as an ASGI client that disconnects when the returned event is
    set, or when the server sends a message of type `leave_at`, whose send then
    never ends. Return the task of the server's call, and the event."""
    form = _form(serving, stream="true", **fields)
    request = httpx.Request("POST", **{**form, "url": f"http://t{form['url']}"})
    messages = [{"type": "http.request", "body": request.read()}]
    left = asyncio.Event()

    async def receive() -> dict:
        if messages:
            return messages.pop()
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message) -> None:
        if message["type"] == leave_at:
            left.set()
            await asyncio.Event().wait()

    scope = {
        "type": "http",
        "method": "POST",
        "path": form["url"],
        "query_string": b"",
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
    }
    return asyncio.create_task(_app(serving)(scope, receive, send)), left


@pytest.mark.asyncio
async def test_failed_stream_is_aborted_while_its_exception_is_held(monkeypatch):
    """A log record of the failure refers to frames that refer to the stream's
    outputs, so only an explicit close ends the stream before the response."""
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append

    class Failing(StreamingTranscriptionPostProcessor):
        def process_delta(self, text_delta: str, finished: bool) -> str:
            raise RuntimeError("bad output")

    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_post_processor_cls",
        classmethod(lambda cls: Failing),
    )
    llm = _state_llm(monkeypatch, max_pending=1, **INPUT_DRIVEN)
    serving = _input_driven_serving(llm, _exact_split_model())
    _decode_to(monkeypatch, 5 * _CHUNK)
    stt_logger = logging.getLogger(_BASE_SERVING)
    stt_logger.addHandler(handler)
    try:
        response = await _create(serving, stream=True, response_format="json")
        _emit(llm, _stream_id(llm), [5], FinishReason.INPUT_COMPLETE)
        sse = await asyncio.wait_for(_sse_body(response), timeout=5)
    finally:
        stt_logger.removeHandler(handler)

    [event] = _sse_events(sse)
    assert event["error"]["code"] == 500
    assert any(record.exc_info for record in records)
    assert _aborted(llm) == [_stream_id(llm)]
    assert not llm.output_processor.request_states


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize(
    ("serving_cls", "response_format", "during"),
    [
        *(
            (OpenAIServingTranscription, response_format, during)
            for response_format in ("json", "diarized_json")
            for during in (
                "headers",
                "first_output",
                "body",
                "next_output",
                "rendering",
            )
        ),
        (OpenAIServingTranslation, "json", "headers"),
    ],
)
@pytest.mark.asyncio
async def test_client_disconnect_aborts_the_stream_and_releases_the_audio(
    serving_cls, response_format, during, cancelled, monkeypatch
):
    """A client may leave while the server sends the headers, before the
    response's body is first read, or an event, while the response waits for an
    output, or while a later chunk's prompt renders. The stream is then aborted
    without waiting for an output or for garbage collection, its later chunks
    are never rendered, and nothing holds the decoded audio. The response ends
    only after the abort, even if its task is cancelled meanwhile, and then
    raises the cancellation."""
    _parse_diarized_incrementally(monkeypatch)
    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_post_processor_cls",
        classmethod(lambda cls: _DotPostProcessor),
    )
    num_rendered = 0

    async def render(prompts):
        nonlocal num_rendered
        num_rendered += 1
        if during == "rendering" and num_rendered == 2:
            await asyncio.Event().wait()
        return [tokens_input(prompt["prompt_token_ids"]) for prompt in prompts]

    abort_gate = asyncio.Event()
    abort_ended = False

    async def abort(request_ids) -> None:
        nonlocal abort_ended
        # Bounded, so that a failed test does not wait for the gate forever.
        await asyncio.wait_for(abort_gate.wait(), timeout=5)
        abort_ended = True

    llm = _state_llm(monkeypatch, max_pending=1, **INPUT_DRIVEN)
    llm.engine_core.abort_requests_async.side_effect = abort
    serving = _input_driven_serving(llm, _exact_split_model(), serving_cls=serving_cls)
    monkeypatch.setattr(serving.renderer, "render_cmpl_async", render)
    # A reference to the generator of the chunks must not keep the audio.
    render_on_demand = serving._render_on_demand
    chunks = []
    monkeypatch.setattr(
        serving,
        "_render_on_demand",
        lambda *args: chunks.append(render_on_demand(*args)) or chunks[-1],
    )
    decoded = [np.zeros(5 * _CHUNK, dtype=np.float32)]
    audio = weakref.ref(decoded[0])
    monkeypatch.setattr(
        f"{_BASE_SERVING}.load_audio", lambda *_, **__: (decoded.pop(), 16000)
    )

    leave_at = {"headers": "http.response.start", "body": "http.response.body"}
    call, left = _connect(
        serving, leave_at.get(during), response_format=response_format
    )
    if during not in ("headers", "first_output"):
        await _until(lambda: len(_sent(llm)) == 1, "the first chunk")
        _emit(llm, _stream_id(llm), [5], FinishReason.INPUT_COMPLETE)
        await _until(lambda: num_rendered == 2, "the second chunk")
    elif during == "first_output":
        await _until(lambda: len(_sent(llm)) == 1, "the first chunk")
    if during not in leave_at:
        await _let_ready_tasks_run()
        assert audio() is not None
        left.set()
    await asyncio.wait_for(left.wait(), timeout=5)
    for _ in range(2):
        await _let_ready_tasks_run()
        assert llm.engine_core.abort_requests_async.called
        assert not call.done()
        if cancelled:
            call.cancel()
    await _let_ready_tasks_run()
    abort_gate.set()
    with pytest.raises(asyncio.CancelledError) if cancelled else nullcontext():
        await asyncio.wait_for(call, timeout=5)

    assert abort_ended
    assert _aborted(llm) == [_stream_id(llm)]
    await _let_ready_tasks_run()
    assert audio() is None
    assert num_rendered == (1 if during in ("headers", "first_output") else 2)
