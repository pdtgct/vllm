# Persistent-State Support

This page is for a model that keeps per-request state its tokens cannot rebuild, such as the caches of a streaming encoder. It lists the facts such a model declares, what core does with each, and what a model in the input-driven stream mode must provide. [Input-Driven Streams](../../features/input_driven_streams.md) describes that mode from the caller's side.

## Declare the state

The model keeps its state in a KV cache group whose `ManagerConfig.recomputable` is false, one page per request. The state layer returns a `MambaSpec` whose `mamba_type` is `MambaAttentionBackendEnum.PERSISTENT_STATE` and registers it with `MambaManager.layer_config(spec, recomputable=False)`. `MambaSpec.initial_values` gives each state tensor's value before the page's first read; `None` means zeros.

The model class implements [SupportsPersistentState][vllm.model_executor.models.interfaces.SupportsPersistentState]. Core requires the interface and the group together and fails at startup if a model has one without the other.

Core cannot rebuild the state, so it never preempts a request that holds a page, and at startup it requires the KV cache to hold a page for every request that can be active (`max_num_active_seqs`, or `max_num_seqs` when that is unset). For such a model core also refuses prefix caching, KV and encoder connectors, speculative decoding, pipeline, data and tensor parallelism above 1, M-RoPE, and `request_failure_policy="recompute"`, each with the message `<option> is not supported for this model`.

`SupportsPersistentState` carries these class attributes, which `ModelConfig` exposes as properties of the same names:

| Attribute | Default | What core does with it |
| --------- | ------- | ---------------------- |
| `persistent_state_stream_mode` | `"turn"` | Sets the mode of every request that holds state: `"turn"` or `"input_driven"` ([Stream modes](#stream-modes)). |
| `persistent_state_max_row_output_tokens` | `None` | The row bound of an input-driven model: the most tokens one row returns. The input-driven mode requires a value of at least 1. |
| `persistent_state_reads_positions` | `True` | The forward reads `positions`, so core offsets them by the tokens it drops from a request's history. With `False`, core adds no offset. |
| `persistent_state_accepts_synthetic_warmup` | `True` | Startup may run warmup and sizing requests through the model. With `False`, startup skips them, and core refuses `enable_fault_tolerance` and `enable_elastic_ep`, which rerun them. |
| `persistent_state_resumable_stops` | `frozenset({"eos"})` | In the turn mode, the stops (`"eos"`, `"max_tokens"`) at which a stream takes its next input instead of ending. Core does not read it in the input-driven mode. |
| `persistent_state_chunked_prefill` | `False` | The forward gives the same output and page for any split of an input into prefill chunks. Without it, core turns chunked prefill off and refuses `enable_chunked_prefill`. |

## Stream modes

A request that holds state becomes a stream when its caller passes an async generator of `StreamingInput` to `AsyncLLM.generate`. Both modes keep the request's page from one input to the next.

- In `"turn"`, a stream ends each input with a resumable stop (`persistent_state_resumable_stops`), and core appends the next input to the request.
- In `"input_driven"`, a stream stays resident on the worker and takes each input in place, and the tokens it emits never become input. Each input runs whole in one row, one request's part of one step, and core reports each input's completion. Under async scheduling, core schedules a stream's next input while earlier rows of the stream are still in flight.

## Input-driven models

Core refuses at startup an input-driven model that has a recomputable KV cache group, declares `persistent_state_chunked_prefill`, or leaves `persistent_state_max_row_output_tokens` unset or below 1.

The model runner calls `ModelState.add_request` once per stream, with the stream's first input, and `ModelState.remove_request` once, when the stream ends; a later input reaches the model runner without either call. Core tests each token a row returns, in order, against the EOS token, unless `ignore_eos` is set, and against `stop_token_ids`; the first match ends the stream. A model that never ends a stream on its own emits neither. An input that would take the stream's positions past `max_model_len` ends the stream with `finish_reason` `"length"`. With `persistent_state_reads_positions`, a stream's positions continue from one input to the next; without it, they restart with each input.

Core cannot check the following duties, so the model must meet them:

| Duty | What the model does |
| ---- | ------------------- |
| Input independence | A row's state update and tokens depend only on the request's page and the row's input. |
| Row output | The model state installs its own sampler through `ModelState.custom_sampler`. The sampler returns a `SamplerOutput` whose `sampled_token_ids` has one row per request, as wide as the row bound, and whose `num_sampled` gives each row's count, from 0 to the row bound. A row returns every token the model emits for its input. |
| Row bound | A row that would need more tokens than the row bound sets its failure flag and returns a count above the bound. Core ends its request with the `RequestError` code `row_bound_exceeded`. Core also ends a request with that code when a count falls outside 0 to the row bound without the flag. |
| Failure flag | `SamplerOutput.failed`, one boolean per row, marks a row whose state the model could not advance, and core ends its request with the code `model_failure`. `ModelState.take_failed_requests()` still reports failures the model knows on the host when it issues the step. The model writes a row's flag only in the work of the step that runs the row: its forward pass, its sampler or `ModelState.postprocess_state`. The flag must not change until core processes that step's output. At most `max_concurrent_batches` steps are in flight, so a model whose flags need fixed device addresses, for a captured graph, keeps that many flag buffers and takes them in launch order. |
| No change after a failure | After the model reports a row failed, no later row of that request commits state or emits tokens, including rows launched before core has collected the failure. The model keeps the failure where those rows read it on the device, for example in the request's page. |
| Realtime | A model that implements [SupportsRealtime][vllm.model_executor.models.interfaces.SupportsRealtime] sets `realtime_feeds_output_tokens = False`, so `/v1/realtime` does not queue its output token ids for `buffer_realtime_audio`. |
| Language detection | For a model that sets `supports_explicit_language_detection`, the speech-to-text routes send the detection prompt as one request with `max_tokens=1`, which core ignores in this mode. The row the model returns for that prompt must be one that `parse_language_detection_output` accepts. |

[Model-State Graphs and Lifecycle Hooks](../../design/model_runner_v2.md#model-state-graphs-and-lifecycle-hooks) describes the `ModelState` hooks for a model's own working memory and CUDA graphs.

## Example in-tree

`StubInputDrivenPersistentStateForCausalLM` in [tests/plugins/vllm_add_dummy_model/vllm_add_dummy_model/my_persistent_state.py](../../../tests/plugins/vllm_add_dummy_model/vllm_add_dummy_model/my_persistent_state.py) is a minimal input-driven model. Its sampler returns each row's tokens, count and failure flag from the state layer, and keeps the flags in `max_concurrent_batches` buffers.
