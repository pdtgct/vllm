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

/// The text a call added to the transcript.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RealtimeText {
    pub text: String,
    /// The tokens the engine generated for it.
    pub tokens: usize,
}

/// The end of a transcription.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RealtimeEnd {
    pub last: RealtimeText,
    /// The prompt tokens of the transcription's usage.
    pub prompt_tokens: usize,
}

/// One transcription: the audio between a commit and its final commit.
/// Dropping it before [`Self::finish`] aborts its engine request.
#[async_trait]
pub trait RealtimeTranscription: Send {
    /// Hand over 16 kHz mono samples.
    async fn feed(&mut self, samples: &[f32]) -> Result<RealtimeText, RealtimeError>;

    /// End the audio and wait for the rest of the transcript.
    async fn finish(self: Box<Self>) -> Result<RealtimeEnd, RealtimeError>;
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
