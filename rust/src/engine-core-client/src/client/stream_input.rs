// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use bytes::Bytes;
use tracing::trace;

use crate::Result;
use crate::client::imp::ClientInner;
use crate::coordinator::CoordinatorHandle;
use crate::protocol::encode_msgpack;
use crate::protocol::request::EngineCoreRequest;
use crate::protocol::request::EngineCoreRequestType;
use crate::transport::EngineId;

/// Sending half of an admitted persistent-state stream, bound to the engine
/// that holds the stream's state.
///
/// The engine reports the completion of each input on the stream's
/// [`EngineCoreOutputStream`](super::EngineCoreOutputStream) with a finished,
/// non-terminal output. It takes a bounded number of inputs it has not
/// reported yet (`--max-pending-stream-inputs`) and ends the stream at one
/// more, so the caller sends an input only with a completion in hand.
// TODO: carry the engine's bound in the ready response and count the credits
// here, as Python's `AsyncLLM` does.
pub struct EngineCoreStreamInput {
    pub(super) inner: Arc<ClientInner>,
    pub(super) coordinator: Option<CoordinatorHandle>,
    pub(super) engine_id: EngineId,
    pub(super) request_id: String,
    pub(super) client_index: u32,
}

impl EngineCoreStreamInput {
    /// Return the engine-core `request_id` of the stream.
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Send one input of the stream.
    pub async fn send(&self, mut input: EngineCoreRequest) -> Result<()> {
        input.resumable = true;
        self.add(input).await
    }

    /// Send the close signal: the engine finishes the inputs it holds, then
    /// ends the stream with its terminal output. `close` carries the stream's
    /// parameters and no content.
    pub async fn close(self, mut close: EngineCoreRequest) -> Result<()> {
        close.resumable = false;
        self.add(close).await
    }

    async fn add(&self, mut req: EngineCoreRequest) -> Result<()> {
        req.request_id.clone_from(&self.request_id);
        req.client_index = self.client_index;
        req.continuation = true;
        req.validate()?;
        if let Some(coordinator) = &self.coordinator {
            req.current_wave = coordinator.snapshot().current_wave;
        }
        trace!(request_id = %req.request_id, request = ?req, "sending stream input");
        let aux_frames = req.extract_aux_frames(self.inner.msgpack_zero_copy_threshold());
        let payload = Bytes::from(encode_msgpack(&req)?);
        self.inner
            .send_encoded_to_engine(
                &self.engine_id,
                EngineCoreRequestType::Add,
                payload,
                aux_frames,
            )
            .await
    }
}
