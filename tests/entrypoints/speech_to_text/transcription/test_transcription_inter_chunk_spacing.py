# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ASR inter-chunk spacing: `asr_inter_chunk_separator` and transcription
serving (mocked).

Unit tests cover the helper and `SupportsTranscription.no_space_languages`.
Integration-style tests exercise `OpenAIServingTranscription` streaming and
`create_transcription` without loading a model, and the speech-to-text routes
of an input-driven model, which send a whole file as one stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
from collections.abc import AsyncGenerator, Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config import ModelConfig
from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, OpenAIBaseModel
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.speech_to_text.base.serving import (
    SpeechToTextBaseServing,
    asr_inter_chunk_separator,
)
from vllm.entrypoints.speech_to_text.transcription.api_router import (
    router as transcription_router,
)
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
    TranscriptionResponse,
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
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensInput, tokens_input
from vllm.model_executor.models.interfaces import (
    DiarizedTranscriptionSegment,
    StreamingDiarizedTranscriptParser,
    StreamingTranscriptionPostProcessor,
    SupportsTranscription,
)
from vllm.model_executor.models.qwen3_asr import Qwen3ASRForConditionalGeneration
from vllm.outputs import CompletionOutput, RequestError, RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.exceptions import StreamAdmissionError

# --- Unit: helper + protocol -------------------------------------------------


def test_default_no_space_languages_includes_zh_and_ja():
    assert SupportsTranscription.no_space_languages == {"ja", "zh"}


@pytest.mark.parametrize(
    ("language", "expected_sep"),
    [
        ("en", " "),
        ("EN", " "),
        ("zh", ""),
        ("ZH", ""),
        ("ja", ""),
        (None, " "),
    ],
)
def test_asr_inter_chunk_separator_matches_protocol(language, expected_sep):
    sep = asr_inter_chunk_separator(language, SupportsTranscription.no_space_languages)
    assert sep == expected_sep


def test_qwen3_asr_stream_processor_passes_plain_text_without_prefix():
    post_processor = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()()
    )

    assert post_processor.process_delta("Hello", False) == "Hello"
    assert post_processor.process_delta(" world", True) == " world"


def test_qwen3_asr_stream_processor_buffers_prefix_with_leading_space():
    post_processor = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()()
    )

    assert post_processor.process_delta(" language Eng", False) == ""
    assert post_processor.process_delta("lish<asr", False) == ""
    assert post_processor.process_delta("_text>Hello", True) == "Hello"


def test_qwen3_asr_stream_processor_keeps_independent_state():
    processor_cls = Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()
    first_processor = processor_cls()
    second_processor = processor_cls()

    assert first_processor.process_delta(" language Eng", False) == ""
    assert second_processor.process_delta("plain text", True) == "plain text"
    assert first_processor.process_delta("lish<asr_text>Hello", True) == "Hello"


def test_qwen3_asr_stream_processor_emits_finished_incomplete_prefix():
    post_processor = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()()
    )

    assert (
        post_processor.process_delta(" language English", True) == " language English"
    )


def test_qwen3_asr_stream_processor_stops_buffering_long_plain_prefix():
    post_processor = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()()
    )
    text = " language " + ("x" * 50)

    assert post_processor.process_delta(text, False) == text


def test_qwen3_asr_stream_processor_stops_buffering_prefix_with_newline():
    post_processor = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()()
    )
    text = " language English\nhello"

    assert post_processor.process_delta(text, False) == text


def test_joined_chunks_english_has_space_between():
    sep = asr_inter_chunk_separator("en", SupportsTranscription.no_space_languages)
    assert sep.join(["hello", "world"]) == "hello world"


def test_joined_chunks_chinese_has_no_space_between():
    sep = asr_inter_chunk_separator("zh", SupportsTranscription.no_space_languages)
    assert sep.join(["你好", "世界"]) == "你好世界"


# --- Integration: serving (no model) -----------------------------------------


class _StubTranscriptionModel:
    """Minimal stand-in for a SupportsTranscription implementation (no torch)."""

    no_space_languages: set[str] = {"ja", "zh"}
    supports_segment_timestamp = False

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        return SpeechToTextConfig(
            sample_rate=16000.0,
            max_audio_clip_s=5.0,
        )

    @classmethod
    def post_process_output(cls, text: str, model_config) -> str:
        return text

    @classmethod
    def get_streaming_post_processor_cls(
        cls,
    ) -> type[StreamingTranscriptionPostProcessor]:
        return StreamingTranscriptionPostProcessor


def _request_output(
    text: str, finish_reason: str | None = "stop", *, finished: bool = True
) -> RequestOutput:
    return RequestOutput(
        request_id="rid",
        prompt=None,
        prompt_token_ids=None,
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=(1, 2, 3),
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
            )
        ],
        finished=finished,
    )


def _sse_delta_contents(sse_body: str) -> list[str]:
    """Extract `choices[0].delta.content` from each `data:` line (streaming API)."""
    contents: list[str] = []
    for line in sse_body.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ").strip()
        if payload == "[DONE]":
            continue
        obj = json.loads(payload)
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            if "content" in delta:
                contents.append(delta["content"])
    return contents


@pytest.mark.asyncio
async def test_transcription_stream_generator_english_inserts_space_between_chunks():
    """Online streaming: first output per audio chunk is prefixed with *separator*."""

    async def gen_hello() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("hello")

    async def gen_world() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("world")

    serving = OpenAIServingTranscription.__new__(OpenAIServingTranscription)
    serving.enable_force_include_usage = False
    serving.model_cls = _StubTranscriptionModel
    serving.streaming_post_processor_cls = (
        _StubTranscriptionModel.get_streaming_post_processor_cls()
    )
    serving.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    request = SimpleNamespace(
        model="stub-model",
        stream_include_usage=False,
        stream_continuous_usage_stats=False,
    )
    sep = asr_inter_chunk_separator("en", _StubTranscriptionModel.no_space_languages)
    assert sep == " "

    out_lines: list[str] = []
    agen = OpenAIServingTranscription.transcription_stream_generator(
        serving,
        request=request,
        result_generator=[gen_hello(), gen_world()],
        request_id="test-req",
        request_metadata=RequestResponseMetadata(request_id="test-req"),
        audio_duration_s=1.0,
        separator=sep,
    )
    async for line in agen:
        out_lines.append(line)
    sse = "".join(out_lines)
    combined = "".join(_sse_delta_contents(sse))
    assert combined.strip() == "hello world"


@pytest.mark.asyncio
async def test_transcription_stream_generator_chinese_no_space_between_chunks():
    async def gen_a() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("你好")

    async def gen_b() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("世界")

    serving = OpenAIServingTranscription.__new__(OpenAIServingTranscription)
    serving.enable_force_include_usage = False
    serving.model_cls = _StubTranscriptionModel
    serving.streaming_post_processor_cls = (
        _StubTranscriptionModel.get_streaming_post_processor_cls()
    )
    serving.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    request = SimpleNamespace(
        model="stub-model",
        stream_include_usage=False,
        stream_continuous_usage_stats=False,
    )
    sep = asr_inter_chunk_separator("zh", _StubTranscriptionModel.no_space_languages)
    assert sep == ""

    out_lines: list[str] = []
    agen = OpenAIServingTranscription.transcription_stream_generator(
        serving,
        request=request,
        result_generator=[gen_a(), gen_b()],
        request_id="test-req-zh",
        request_metadata=RequestResponseMetadata(request_id="test-req-zh"),
        audio_duration_s=1.0,
        separator=sep,
    )
    async for line in agen:
        out_lines.append(line)
    combined = "".join(_sse_delta_contents("".join(out_lines)))
    assert combined == "你好世界"


@pytest.mark.asyncio
async def test_transcription_stream_generator_strips_qwen3_asr_prefix_per_chunk():
    async def gen_hello() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("language Eng", finish_reason=None)
        yield _request_output("lish<asr", finish_reason=None)
        yield _request_output("_text>Hello", finish_reason=None)
        yield _request_output("")

    async def gen_world() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output(" language Eng", finish_reason=None)
        yield _request_output("lish<asr_text>world")

    serving = OpenAIServingTranscription.__new__(OpenAIServingTranscription)
    serving.enable_force_include_usage = False
    # The interface protocols' optional members (NotImplementedError bodies,
    # bare annotations) make mypy deem every real model class abstract.
    serving.model_cls = Qwen3ASRForConditionalGeneration  # type: ignore[type-abstract]
    serving.streaming_post_processor_cls = (
        Qwen3ASRForConditionalGeneration.get_streaming_post_processor_cls()
    )
    serving.task_type = "transcribe"  # type: ignore[misc]  # Final, set in __init__
    request = SimpleNamespace(
        model="stub-qwen3-asr",
        stream_include_usage=False,
        stream_continuous_usage_stats=False,
    )

    out_lines: list[str] = []
    agen = OpenAIServingTranscription.transcription_stream_generator(
        serving,
        request=request,
        result_generator=[gen_hello(), gen_world()],
        request_id="test-qwen3-asr",
        request_metadata=RequestResponseMetadata(request_id="test-qwen3-asr"),
        audio_duration_s=1.0,
        separator=" ",
    )
    async for line in agen:
        out_lines.append(line)

    combined = "".join(_sse_delta_contents("".join(out_lines)))
    assert combined == "Hello world"


@pytest.mark.asyncio
async def test_create_transcription_non_streaming_joins_chunks_by_language():
    """`create_transcription` uses the same separator logic as the helper."""

    async def gen_hello() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("hello")

    async def gen_world() -> AsyncGenerator[RequestOutput, None]:
        yield _request_output("world")

    engine_client = MagicMock()
    engine_client.model_config = MagicMock()
    engine_client.model_config.get_diff_sampling_param.return_value = {
        "max_tokens": 256,
        "temperature": 0.0,
    }
    engine_client.model_config.max_model_len = 8192
    engine_client.errored = False
    engine_client.generate.side_effect = [gen_hello(), gen_world()]

    models = MagicMock(spec=OpenAIServingModels)
    models.lora_requests = {}
    models.is_base_model.return_value = True

    preprocess_mock = AsyncMock(
        return_value=([MagicMock(), MagicMock()], 1.0, [0.0, 29.5])
    )

    with (
        patch(
            "vllm.model_executor.model_loader.get_model_cls",
            return_value=_StubTranscriptionModel,
        ),
        patch.object(
            SpeechToTextBaseServing, "_preprocess_speech_to_text", preprocess_mock
        ),
    ):
        serving = OpenAIServingTranscription(engine_client, models, request_logger=None)

        req_en = TranscriptionRequest.model_construct(
            file=MagicMock(),
            model="stub-model",
            language="en",
            stream=False,
            response_format="json",
        )
        out_en = await serving.create_transcription(
            b"\x00\x00", req_en, raw_request=None
        )
        assert not isinstance(out_en, ErrorResponse)
        assert isinstance(out_en, TranscriptionResponse)
        assert out_en.text == "hello world"

        async def gen_nihao() -> AsyncGenerator[RequestOutput, None]:
            yield _request_output("你好")

        async def gen_shijie() -> AsyncGenerator[RequestOutput, None]:
            yield _request_output("世界")

        engine_client.generate.side_effect = [gen_nihao(), gen_shijie()]

        req_zh = TranscriptionRequest.model_construct(
            file=MagicMock(),
            model="stub-model",
            language="zh",
            stream=False,
            response_format="json",
        )
        out_zh = await serving.create_transcription(
            b"\x00\x00", req_zh, raw_request=None
        )
        assert not isinstance(out_zh, ErrorResponse)
        assert isinstance(out_zh, TranscriptionResponse)
        assert out_zh.text == "你好世界"


# --- Integration: input-driven model, one stream per file --------------------

_BASE_SERVING = "vllm.entrypoints.speech_to_text.base.serving"
_ROUTES: dict[type[SpeechToTextBaseServing], tuple[type[OpenAIBaseModel], str]] = {
    OpenAIServingTranscription: (TranscriptionRequest, "create_transcription"),
    OpenAIServingTranslation: (TranslationRequest, "create_translation"),
}
_SERVING_CLASSES = pytest.mark.parametrize(
    "serving_cls", [OpenAIServingTranscription, OpenAIServingTranslation]
)


class _StubInputDrivenModel(_StubTranscriptionModel):
    """`_StubTranscriptionModel` with every response format and language
    detection; `post_process_output` brackets the text it receives."""

    supports_segment_timestamp = True
    supports_diarized_transcription = True
    supports_explicit_language_detection = True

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
        return language

    @classmethod
    def get_language_detection_prompt(cls, audio, stt_config) -> dict:
        return {"prompt": "detect"}

    @classmethod
    def get_language_token_ids(cls, tokenizer) -> list[int]:
        return [1]

    @classmethod
    def parse_language_detection_output(cls, token_ids, tokenizer) -> str:
        return "en"

    @classmethod
    def get_generation_prompt(cls, stt_params) -> dict:
        return {"prompt": "chunk"}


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
    it refuses `logprobs` for the model (PSTATE-DECL-024).

    Args:
        texts: The text of each input's report, or of each plain request.
        terminal_reason: The finish reason of the stream's terminal output.
        terminal_text: The text of the stream's terminal output.
        failure: Raised in place of the terminal output, after the reports, as
            `AsyncLLM.generate` raises the exception of a failed row or a
            refused input.
        refusal: Raised before the stream reads its first input, as an
            admission refusal is.
        admission_gate: Awaited before the refusal and before the stream reads
            its first input, as an admission that core has not answered yet
            is; `admitting` is set while the stream waits on it.
        first_failure: Raised after the stream reads its first input and
            before its first output, as the exception of a row that fails or
            of an input that core refuses after the admission is.
        first_reason: The finish reason of the first input's report.
        first_output_gate: Awaited after the stream reads its first input and
            before its first output, as a first output that core has not sent
            yet is.
        end_unread: End the stream before it reads its first input.
        unread_text: With `end_unread`, the text of one report the stream
            sends before it ends.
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
        failure: Exception | None = None,
        refusal: Exception | None = None,
        admission_gate: asyncio.Event | None = None,
        first_failure: Exception | None = None,
        first_reason: str = "stop",
        first_output_gate: asyncio.Event | None = None,
        end_unread: bool = False,
        unread_text: str | None = None,
        teardown_gate: asyncio.Event | None = None,
        teardown_failure: Exception | None = None,
    ) -> None:
        self.texts = texts
        self.terminal_reason = terminal_reason
        self.terminal_text = terminal_text
        self.failure = failure
        self.refusal = refusal
        self.admission_gate = admission_gate
        self.first_failure = first_failure
        self.first_reason = first_reason
        self.first_output_gate = first_output_gate
        self.end_unread = end_unread
        self.unread_text = unread_text
        self.teardown_gate = teardown_gate
        self.teardown_failure = teardown_failure
        self.tearing_down = asyncio.Event()
        self.admitting = asyncio.Event()
        self.calls: list[tuple[object, SamplingParams, str]] = []
        self.inputs: list[StreamingInput] = []
        self.ended = False
        self.cancelled = False
        self.closed = False
        self._num_plain = 0

    def generate(
        self, prompt, sampling_params: SamplingParams, request_id: str, **kwargs
    ) -> AsyncGenerator[RequestOutput, None]:
        self.calls.append((prompt, sampling_params, request_id))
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
            if self.end_unread:
                if self.unread_text is not None:
                    yield _request_output(self.unread_text, finished=False)
                return
            async for item in inputs:
                self.inputs.append(item)
                reason = "stop"
                if len(self.inputs) == 1:
                    if self.first_failure is not None:
                        raise self.first_failure
                    if self.first_output_gate is not None:
                        await self.first_output_gate.wait()
                    reason = self.first_reason
                yield _request_output(
                    self.texts[len(self.inputs) - 1], reason, finished=False
                )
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
    serving_cls: type[SpeechToTextBaseServing], engine: _InputDrivenEngine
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
    engine_client.model_config.persistent_state_stream_mode = "input_driven"
    engine_client.model_config.persistent_state_max_row_output_tokens = 3
    engine_client.errored = False
    engine_client.generate = engine.generate
    engine_client.abort = AsyncMock()

    models = MagicMock(spec=OpenAIServingModels)
    models.lora_requests = {}
    models.is_base_model.return_value = True

    with (
        patch(
            "vllm.model_executor.model_loader.get_model_cls",
            return_value=_StubInputDrivenModel,
        ),
        patch(f"{_BASE_SERVING}.get_tokenizer", return_value=MagicMock()),
    ):
        return serving_cls(engine_client, models, request_logger=None)


def _preprocess_into_two_chunks(
    serving: SpeechToTextBaseServing, monkeypatch: pytest.MonkeyPatch
) -> list[TokensInput]:
    """Make `serving` preprocess any file into two chunk prompts."""
    chunk_prompts = [tokens_input([11]), tokens_input([12])]
    monkeypatch.setattr(
        serving,
        "_preprocess_speech_to_text",
        AsyncMock(return_value=(chunk_prompts, 10.0, [0.0, 5.0])),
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


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_file_is_one_stream_of_its_chunk_prompts(
    serving_cls, monkeypatch
):
    """The route sends a file as one `generate` call whose `DELTA` stream
    yields the chunk prompts in order and then ends, and no plain request."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(serving_cls, engine)
    chunk_prompts = _preprocess_into_two_chunks(serving, monkeypatch)

    await _create(serving, stream=False, response_format="json")

    assert len(engine.calls) == 1
    prompt, sampling_params, _ = engine.calls[0]
    assert isinstance(prompt, AsyncGenerator)
    assert all(isinstance(item, StreamingInput) for item in engine.inputs)
    assert [item.prompt for item in engine.inputs] == chunk_prompts
    assert engine.ended
    assert sampling_params.output_kind == RequestOutputKind.DELTA


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.parametrize("response_format", ["text", "json"])
@pytest.mark.asyncio
async def test_input_driven_file_post_processes_the_unseparated_text_once(
    serving_cls, response_format, monkeypatch
):
    """Without `stream`, the outputs' texts join with no separator and
    `post_process_output` runs once, on the joined text."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = await _create(serving, stream=False, response_format=response_format)

    assert response.text == "[hello world]"


# @spec PSTATE-INPUT-029
@pytest.mark.asyncio
async def test_input_driven_diarized_file_parses_the_raw_text_once(monkeypatch):
    """Without `stream`, `diarized_json` parses the outputs' raw texts, joined
    with no separator, once."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = await _create(serving, stream=False, response_format="diarized_json")

    assert isinstance(response, TranscriptionResponseDiarized)
    assert [segment.text for segment in response.segments] == ["hello world"]


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_stream_passes_every_output_to_one_post_processor(
    serving_cls, monkeypatch
):
    """With `stream`, one streaming post-processor sees each output's text in
    order, with `finished` only for the output that finishes the request."""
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
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    sse = await _sse_body(await _create(serving, stream=True, response_format="json"))

    assert deltas_per_processor == [[("hello", False), (" world", False), ("", True)]]
    assert "".join(_sse_delta_contents(sse)) == "hello world"


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.parametrize("terminal_reason", ["stop", "length"])
@pytest.mark.asyncio
async def test_input_driven_stream_sends_finish_reason_only_with_finishing_output(
    serving_cls, terminal_reason, monkeypatch
):
    """Completion reports show `"stop"` but do not finish the request, so the
    route sends one `finish_reason`, that of the output that finishes it."""
    engine = _InputDrivenEngine(["hello", " world"], terminal_reason=terminal_reason)
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    sse = await _sse_body(await _create(serving, stream=True, response_format="json"))

    assert _sse_finish_reasons(sse) == [None, None, terminal_reason]


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.parametrize("response_format", ["text", "json"])
@pytest.mark.asyncio
async def test_input_driven_stream_skips_an_empty_completion_report(
    serving_cls, response_format, monkeypatch
):
    """A completion report with empty text does not finish the request, so the
    route sends no chunk for it; the only `finish_reason` is that of the
    output that finishes the request."""
    engine = _InputDrivenEngine(["hello", "", " world"], terminal_reason="length")
    serving = _input_driven_serving(serving_cls, engine)
    monkeypatch.setattr(
        serving,
        "_preprocess_speech_to_text",
        AsyncMock(
            return_value=(
                [tokens_input([11]), tokens_input([12]), tokens_input([13])],
                15.0,
                [0.0, 5.0, 10.0],
            )
        ),
    )

    sse = await _sse_body(
        await _create(serving, stream=True, response_format=response_format)
    )

    assert _sse_finish_reasons(sse) == [None, None, "length"]
    assert _sse_delta_contents(sse) == ["hello", " world", ""]


# @spec PSTATE-INPUT-029
@pytest.mark.asyncio
async def test_input_driven_diarized_stream_parses_the_raw_text_once(monkeypatch):
    """With `stream`, `diarized_json` feeds each output's raw text to one
    streaming parser and finishes it once, after the finishing output."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    sse = await _sse_body(
        await _create(serving, stream=True, response_format="diarized_json")
    )

    segment_texts = [
        event["text"]
        for event in _sse_events(sse)
        if event.get("type") == "transcript.text.segment"
    ]
    assert segment_texts == ["hello world"]


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_language_detection_stays_a_plain_request(
    serving_cls, monkeypatch
):
    """A request that names no language detects it with a plain request, then
    sends the file as one stream."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(serving_cls, engine)
    audio = np.zeros(16000, dtype=np.float32)
    monkeypatch.setattr(
        serving,
        "_decode_and_chunk_speech_async",
        AsyncMock(return_value=([audio, audio], 2.0)),
    )
    monkeypatch.setattr(
        serving.renderer,
        "render_cmpl_async",
        AsyncMock(return_value=[tokens_input([11]), tokens_input([12])]),
    )

    await _create(serving, language=None, stream=False, response_format="json")

    assert [isinstance(prompt, AsyncGenerator) for prompt, _, _ in engine.calls] == [
        False,
        True,
    ]
    detect_prompt, _, detect_request_id = engine.calls[0]
    assert detect_prompt == {"prompt": "detect"}
    assert detect_request_id.endswith("-lang_detect")


# @spec PSTATE-INPUT-029
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_verbose_json_is_refused_through_its_logprobs(
    serving_cls, monkeypatch
):
    """`verbose_json` sets `logprobs` on the file's stream, which the model
    refuses; the refusal reaches the caller with the field's message."""
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    # The API server maps a raised `VLLMValidationError` to HTTP 400, as it
    # sends an `ErrorResponse`; the route may take either path.
    try:
        response = await _create(serving, stream=False, response_format="verbose_json")
    except VLLMValidationError as e:
        message = str(e)
    else:
        assert isinstance(response, ErrorResponse)
        message = response.error.message

    assert "logprobs is not supported for this model" in message
    assert len(engine.calls) == 1
    assert engine.calls[0][1].logprobs == 1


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
_STREAM_ERRORS: dict[str, tuple[Callable[[], dict], int, str | None, list[str]]] = {
    "model_failure": (
        lambda: {
            "failure": RequestError(
                code="model_failure",
                message="model could not advance the request's state",
            ).to_exception()
        },
        500,
        None,
        ["hello", " world"],
    ),
    "row_bound_exceeded": (
        lambda: {
            "failure": RequestError(
                code="row_bound_exceeded", message="row output bound exceeded"
            ).to_exception()
        },
        500,
        None,
        ["hello", " world"],
    ),
    "error_finish_reason": (
        lambda: {"terminal_reason": "error", "terminal_text": "tail"},
        500,
        None,
        ["hello", " world"],
    ),
    "refused_input": (
        lambda: {
            "failure": VLLMValidationError(
                "temperature is not supported for this model",
                parameter="temperature",
            )
        },
        400,
        "temperature",
        ["hello", " world"],
    ),
    "retryable": (
        lambda: {
            "failure": RequestError(
                code="multimodal_cache_miss",
                message="Multi-modal processor cache miss.",
                retryable=True,
            ).to_exception()
        },
        503,
        None,
        ["hello", " world"],
    ),
    "first_output_failure": (
        lambda: {
            "first_failure": RequestError(
                code="model_failure",
                message="model could not advance the request's state",
            ).to_exception()
        },
        500,
        None,
        [],
    ),
    "first_input_refused": (
        lambda: {
            "first_failure": VLLMValidationError(
                "temperature is not supported for this model",
                parameter="temperature",
            )
        },
        400,
        "temperature",
        [],
    ),
    "first_output_error_finish": (lambda: {"first_reason": "error"}, 500, None, []),
}


def _post(serving: SpeechToTextBaseServing, **fields: str) -> httpx.Response:
    """Post a file with form `fields` to the route that `serving` serves, in
    an app with the API server's exception handlers."""
    path, state_name = _HTTP_ROUTES[type(serving)]
    app = FastAPI()
    app.state.args = SimpleNamespace(log_error_stack=False)
    setattr(app.state, state_name, serving)
    init_exception_handler(app)
    app.include_router(transcription_router)
    app.include_router(translation_router)
    with TestClient(app) as client:
        return client.post(
            path,
            files={"file": ("audio.wav", b"\x00\x00", "audio/wav")},
            data={"model": "stub-model", "language": "en", **fields},
        )


# @spec PSTATE-INPUT-030
@_SERVING_CLASSES
@pytest.mark.parametrize("case", list(_STREAM_ERRORS))
def test_input_driven_file_error_answers_with_its_status_and_no_transcript(
    serving_cls, case, monkeypatch
):
    """Without `stream`, an exception that ends the file's stream, or an
    `"error"` finish, answers before any header with the exception's HTTP
    status and `param`, and with no transcript."""
    make_engine_kwargs, status, param, _ = _STREAM_ERRORS[case]
    engine = _InputDrivenEngine(["hello", " world"], **make_engine_kwargs())
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = _post(serving, stream="false", response_format="json")

    assert response.status_code == status
    body = response.json()
    assert "text" not in body
    assert body["error"]["code"] == status
    assert body["error"]["param"] == param


# @spec PSTATE-INPUT-030
@_SERVING_CLASSES
@pytest.mark.parametrize("case", list(_STREAM_ERRORS))
def test_input_driven_stream_error_sends_one_error_frame_then_done(
    serving_cls, case, monkeypatch
):
    """With `stream`, the response has started when the stream ends in error,
    so the route sends, after the chunks already sent, one error frame with
    the exception's code and `param`, then `[DONE]`, and no chunk with a
    `finish_reason`."""
    make_engine_kwargs, code, param, sent_texts = _STREAM_ERRORS[case]
    engine = _InputDrivenEngine(["hello", " world"], **make_engine_kwargs())
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = _post(serving, stream="true", response_format="json")

    assert response.status_code == 200
    data_lines = [line for line in response.text.splitlines() if line]
    assert data_lines[-1] == "data: [DONE]"
    events = _sse_events(response.text)
    assert [("error" in event) for event in events] == [False] * len(sent_texts) + [
        True
    ]
    assert events[-1]["error"]["code"] == code
    assert events[-1]["error"]["param"] == param
    assert _sse_delta_contents(response.text) == sent_texts
    assert _sse_finish_reasons(response.text) == [None] * len(sent_texts)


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
    await asyncio.sleep(0)
    gc.collect()
    await asyncio.sleep(0)


class _IncrementalDiarizedParser:
    """Returns a segment for each non-empty text, so that `diarized_json`
    sends an event as each output arrives."""

    def __init__(self, model_cls, model_config) -> None:
        pass

    def process_delta(self, text_delta: str, finished: bool):
        if text_delta:
            yield DiarizedTranscriptionSegment(
                start=0.0, end=1.0, speaker="A", text=text_delta
            )


# @spec PSTATE-ADMIT-026 PSTATE-INPUT-030 PSTATE-INPUT-031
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
def test_input_driven_refusal_answers_with_its_status_before_the_response(
    serving_cls, stream, response_format, case, monkeypatch
):
    """The route waits for the stream's admission before its response starts,
    with `stream` as well, so a refusal answers with its HTTP status and
    error and no event."""
    make_refusal, status, param = _REFUSALS[case]
    engine = _InputDrivenEngine(["hello", " world"], refusal=make_refusal())
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = _post(serving, stream=stream, response_format=response_format)

    assert response.status_code == status
    body = response.json()
    assert body["error"]["code"] == status
    assert body["error"]["param"] == param
    assert len(engine.calls) == 1


# @spec PSTATE-INPUT-030
@pytest.mark.parametrize("case", ["first_output_failure", "refused_input"])
def test_input_driven_diarized_stream_error_after_admission_sends_an_error_event(
    case, monkeypatch
):
    """With `stream`, `diarized_json` answers a failure after the admission,
    before the first output or after the last report, with HTTP 200, the
    events already sent, one error event with the exception's code and
    `param`, then `[DONE]`, and no `transcript.text.done` event."""
    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_diarized_parser_cls",
        classmethod(lambda cls: _IncrementalDiarizedParser),
    )
    make_engine_kwargs, code, param, sent_texts = _STREAM_ERRORS[case]
    engine = _InputDrivenEngine(["hello", " world"], **make_engine_kwargs())
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = _post(serving, stream="true", response_format="diarized_json")

    assert response.status_code == 200
    assert [line for line in response.text.splitlines() if line][-1] == ("data: [DONE]")
    events = _sse_events(response.text)
    segment_texts = [
        event["text"]
        for event in events
        if event.get("type") == "transcript.text.segment"
    ]
    assert segment_texts == sent_texts
    assert [("error" in event) for event in events].count(True) == 1
    assert events[-1]["error"]["code"] == code
    assert events[-1]["error"]["param"] == param
    assert not any(event.get("type") == "transcript.text.done" for event in events)


# @spec PSTATE-INPUT-031
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_stream_returns_once_admitted_before_its_first_output(
    serving_cls, monkeypatch
):
    """With `stream`, the route returns its response once the stream reads its
    first input, which `AsyncLLM` does only after core admits the stream,
    without waiting for the first output; the response then sends the
    outputs, and its end leaves no task behind."""
    first_output_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"], first_output_gate=first_output_gate
    )
    serving = _input_driven_serving(serving_cls, engine)
    chunk_prompts = _preprocess_into_two_chunks(serving, monkeypatch)

    response = await asyncio.wait_for(
        _create(serving, stream=True, response_format="json"), timeout=5
    )

    assert [item.prompt for item in engine.inputs] == chunk_prompts[:1]
    first_output_gate.set()
    sse = await asyncio.wait_for(_sse_body(response), timeout=5)
    assert "".join(_sse_delta_contents(sse)) == "hello world"
    assert engine.closed
    assert _tasks_left() == set()


# @spec PSTATE-INPUT-031
@pytest.mark.parametrize("refusal", ["admission_refused", "first_read_cancelled"])
@pytest.mark.asyncio
async def test_input_driven_route_waits_for_a_refusal_that_arrives_later(
    refusal, monkeypatch
):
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
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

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


# @spec PSTATE-INPUT-031
@pytest.mark.parametrize("refusal_races_the_cancel", [False, True])
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_cancel_while_admitting_cancels_the_stream(
    serving_cls, refusal_races_the_cancel, monkeypatch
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
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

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


# @spec PSTATE-INPUT-031
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_cancelled_route_waits_for_the_stream_to_end(
    serving_cls, monkeypatch
):
    """A route cancelled while the stream waits for its admission re-raises
    the cancellation only after the cancelled stream has ended and closed,
    even if it is cancelled again meanwhile."""
    admission_gate = asyncio.Event()
    teardown_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        admission_gate=admission_gate,
        teardown_gate=teardown_gate,
    )
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    try:
        route = asyncio.create_task(
            _create(serving, stream=True, response_format="json")
        )
        await asyncio.wait_for(engine.admitting.wait(), timeout=5)
        route.cancel()
        await asyncio.wait_for(engine.tearing_down.wait(), timeout=5)
        route.cancel()
        # Enough steps for the route's own abort and re-raise to finish.
        for _ in range(20):
            await asyncio.sleep(0)

        assert not route.done()
        teardown_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(route, timeout=5)
        assert engine.closed
        assert _tasks_left() == set()
    finally:
        # A failed assertion must not leave the stream waiting on a gate, or
        # closing the loop would wait for it forever.
        admission_gate.set()
        teardown_gate.set()


# @spec PSTATE-INPUT-031
@pytest.mark.asyncio
async def test_input_driven_closing_the_response_early_closes_the_stream(monkeypatch):
    """Closing the response after its first event, as the API server does when
    the client disconnects, closes the stream before its end and leaves no
    task behind."""
    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_diarized_parser_cls",
        classmethod(lambda cls: _IncrementalDiarizedParser),
    )
    engine = _InputDrivenEngine(["hello", " world"])
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = await _create(serving, stream=True, response_format="diarized_json")
    first_event = await asyncio.wait_for(anext(response), timeout=5)
    await asyncio.wait_for(response.aclose(), timeout=5)

    assert "hello" in first_event
    assert engine.closed
    assert not engine.ended
    assert _tasks_left() == set()


# @spec PSTATE-INPUT-031
@pytest.mark.asyncio
async def test_input_driven_cancellation_wins_over_a_failed_close(monkeypatch):
    """If the caller that closes the response is cancelled while the stream
    closes, and the stream's close then fails, the caller gets the
    cancellation, and the close's exception is not left unretrieved."""
    monkeypatch.setattr(
        _StubInputDrivenModel,
        "get_streaming_diarized_parser_cls",
        classmethod(lambda cls: _IncrementalDiarizedParser),
    )
    teardown_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        teardown_gate=teardown_gate,
        teardown_failure=RuntimeError("close failed"),
    )
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        try:
            response = await _create(
                serving, stream=True, response_format="diarized_json"
            )
            await asyncio.wait_for(anext(response), timeout=5)
            closer = asyncio.create_task(response.aclose())
            await asyncio.wait_for(engine.tearing_down.wait(), timeout=5)
            closer.cancel()
            for _ in range(3):
                await asyncio.sleep(0)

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


# @spec PSTATE-INPUT-031
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_cancelling_the_response_first_read_cancels_the_stream(
    serving_cls, monkeypatch
):
    """Cancelling the response's first read while the first output has not
    arrived cancels the stream's first read once and closes the stream; the
    read re-raises the cancellation only after the stream has ended, even if
    it is cancelled again meanwhile, and leaves no task and no unretrieved
    exception behind."""
    first_output_gate = asyncio.Event()
    teardown_gate = asyncio.Event()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        first_output_gate=first_output_gate,
        teardown_gate=teardown_gate,
    )
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        try:
            response = await asyncio.wait_for(
                _create(serving, stream=True, response_format="json"), timeout=5
            )
            reader = asyncio.create_task(anext(response))
            for _ in range(3):
                await asyncio.sleep(0)
            assert not reader.done()
            reader.cancel()
            await asyncio.wait_for(engine.tearing_down.wait(), timeout=5)
            reader.cancel()
            # Enough steps for an unshielded read to re-raise.
            for _ in range(20):
                await asyncio.sleep(0)

            assert not reader.done()
            teardown_gate.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(reader, timeout=5)
            await asyncio.wait_for(response.aclose(), timeout=5)
            await _settle()

            assert engine.cancelled
            assert engine.closed
            assert _tasks_left() == set()
            assert errors == []
        finally:
            first_output_gate.set()
            teardown_gate.set()


# @spec PSTATE-INPUT-031
@pytest.mark.parametrize("ending", ["refusal", "failure_read", "failure_dropped"])
@pytest.mark.asyncio
async def test_input_driven_stream_error_leaves_no_unretrieved_exception(
    ending, monkeypatch
):
    """A refusal raises out of the route; a failure after the admission
    reaches the response's body, or is dropped with a body that is never
    read. Either way no exception is left unretrieved and no task is left."""
    error = RequestError(code="model_failure", message="failed").to_exception()
    engine = _InputDrivenEngine(
        ["hello", " world"],
        refusal=StreamAdmissionError("active_limit") if ending == "refusal" else None,
        first_failure=None if ending == "refusal" else error,
    )
    serving = _input_driven_serving(OpenAIServingTranscription, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    with _loop_errors() as errors:
        if ending == "refusal":
            with pytest.raises(StreamAdmissionError):
                await _create(serving, stream=True, response_format="json")
        else:
            response = await _create(serving, stream=True, response_format="json")
            if ending == "failure_read":
                events = _sse_events(await _sse_body(response))
                assert [("error" in event) for event in events] == [True]
            del response
        await _settle()

        assert len(engine.inputs) == (0 if ending == "refusal" else 1)
        assert _tasks_left() == set()
        assert errors == []


# @spec PSTATE-INPUT-031
@pytest.mark.parametrize("unread_text", [None, "early"])
@_SERVING_CLASSES
@pytest.mark.asyncio
async def test_input_driven_stream_that_ends_unread_is_admitted(
    serving_cls, unread_text, monkeypatch
):
    """A stream that ends before it reads an input, with no output or with
    one, admits the route's response, which sends that output, if any, and
    ends without an error."""
    engine = _InputDrivenEngine(
        ["hello", " world"], end_unread=True, unread_text=unread_text
    )
    serving = _input_driven_serving(serving_cls, engine)
    _preprocess_into_two_chunks(serving, monkeypatch)

    response = await asyncio.wait_for(
        _create(serving, stream=True, response_format="json"), timeout=5
    )
    sse = await asyncio.wait_for(_sse_body(response), timeout=5)

    assert not any("error" in event for event in _sse_events(sse))
    assert _sse_delta_contents(sse) == ([] if unread_text is None else [unread_text])
    assert sse.rstrip().endswith("data: [DONE]")
    assert _tasks_left() == set()
