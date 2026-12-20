// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! What a model implements to transcribe live audio on `/v1/realtime`.
//!
//! The Python frontend asks the model class to pack the audio into prompts
//! (`SupportsRealtime.buffer_realtime_audio`). A model family does that work
//! here, in Rust, and the route owns the WebSocket protocol.

use async_trait::async_trait;

/// Why a transcription was refused or failed. The message reaches the client.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct RealtimeError {
    pub message: String,
}

impl RealtimeError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// The text of one engine output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RealtimeText {
    pub text: String,
    /// The tokens the engine generated for it.
    pub tokens: usize,
}

/// The end of a transcription.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RealtimeEnd {
    /// The text of the engine's finished output.
    pub last: RealtimeText,
    /// The prompt tokens of the transcription's usage.
    pub prompt_tokens: usize,
}

/// What a transcription produces, one per engine output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealtimeOutput {
    /// An unfinished output. The route adds its text to the transcript and,
    /// as in Python, sends a delta only when it carries tokens.
    Text(RealtimeText),
    /// The finished output, which always sends a delta. No output follows.
    End(RealtimeEnd),
}

/// One transcription: the audio between a commit and its final commit.
/// Dropping it before its [`RealtimeOutput::End`] aborts its engine request.
///
/// Audio goes in and text comes out independently, as in the Python route,
/// where a generation task reads the audio queue and the route sends a delta
/// for each engine output. The route waits on [`Self::next_output`] beside
/// the socket, so a delta does not wait for the client's next message.
#[async_trait]
pub trait RealtimeTranscription: Send {
    /// Hand over 16 kHz mono samples. The call queues them and returns at
    /// once; a failure reaches the route through [`Self::next_output`].
    fn feed(&mut self, samples: Vec<f32>);

    /// End the audio. [`Self::next_output`] returns the rest of the
    /// transcript, then its end. No audio follows.
    fn end(&mut self);

    /// Wait for the next output. The route drops the wait when a client
    /// message arrives and calls again later, so an output must be lost
    /// only by being returned. After an error, or after the end, the route
    /// drops the transcription.
    async fn next_output(&mut self) -> Result<RealtimeOutput, RealtimeError>;
}

/// A model that transcribes live audio.
#[async_trait]
pub trait RealtimeModel: Send + Sync + 'static {
    /// The language a `session.update` selects, as Python's
    /// `validate_language`.
    fn validate_language(&self, language: Option<&str>) -> Result<Option<String>, RealtimeError>;

    /// Start a transcription with the session's language and prompt.
    async fn open(
        &self,
        language: Option<&str>,
        prompt: &str,
    ) -> Result<Box<dyn RealtimeTranscription>, RealtimeError>;
}
