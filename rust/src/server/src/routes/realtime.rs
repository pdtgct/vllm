// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The realtime transcription WebSocket, as Python's `/v1/realtime`.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code};
use axum::response::Response;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use tracing::debug;
use uuid::Uuid;

use crate::error::sanitize_message;
use crate::realtime::{
    RealtimeEnd, RealtimeError, RealtimeModel, RealtimeOutput, RealtimeText, RealtimeTranscription,
};
use crate::routes::openai::utils::types::Usage;
use crate::state::AppState;

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ClientEvent {
    /// Configure model, language and prompt.
    #[serde(rename = "session.update")]
    SessionUpdate {
        model: Option<String>,
        /// ISO-639-1 language of the input audio, as in the Transcriptions API.
        language: Option<String>,
        /// Text to guide the model, as in the Transcriptions API.
        #[serde(default)]
        prompt: String,
    },
    /// Append audio chunk to buffer: base64-encoded PCM16 @ 16kHz.
    #[serde(rename = "input_audio_buffer.append")]
    Append { audio: String },
    /// Process accumulated audio buffer; `final` signals that the audio is
    /// finished.
    #[serde(rename = "input_audio_buffer.commit")]
    Commit {
        #[serde(default, rename = "final")]
        is_final: bool,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum ServerEvent<'a> {
    #[serde(rename = "session.created")]
    SessionCreated { id: String, created: u64 },
    #[serde(rename = "transcription.delta")]
    Delta { delta: &'a str },
    #[serde(rename = "transcription.done")]
    Done { text: &'a str, usage: Usage },
    #[serde(rename = "error")]
    Error { error: &'a str, code: &'a str },
}

/// The connection ended: the client left or the socket failed.
struct Gone;

/// A transcription in progress.
struct Generation {
    transcription: Box<dyn RealtimeTranscription>,
    /// The text sent so far.
    text: String,
    completion_tokens: usize,
    /// The final commit has ended the audio.
    ended: bool,
}

impl Generation {
    /// End the audio.
    fn end(&mut self) {
        self.transcription.end();
        self.ended = true;
    }
}

/// What the connection acts on next.
enum Next {
    /// A text message from the client.
    Message(String),
    /// An output of the transcription in progress.
    Output(Result<RealtimeOutput, RealtimeError>),
}

struct Connection {
    socket: WebSocket,
    state: Arc<AppState>,
    model: Arc<dyn RealtimeModel>,
    /// Text messages received while a transcription was opened.
    received: VecDeque<String>,
    /// Set by a valid `session.update`: its language and prompt.
    session: Option<(Option<String>, String)>,
    /// Audio no transcription has taken; `None` marks the end of the audio.
    audio: VecDeque<Option<Vec<f32>>>,
    generation: Option<Generation>,
}

pub async fn realtime(State(state): State<Arc<AppState>>, upgrade: WebSocketUpgrade) -> Response {
    upgrade.on_upgrade(move |socket| async move {
        let draining = state.draining().clone();
        let model = Arc::clone(state.realtime_model().expect("the route needs a realtime model"));
        let mut connection = Connection {
            socket,
            state,
            model,
            received: VecDeque::new(),
            session: None,
            audio: VecDeque::new(),
            generation: None,
        };
        // An upgraded connection is outside the server's connection drain,
        // so it ends itself when the drain begins. A connection made during
        // the drain is accepted first, so the client gets a close code
        // rather than an HTTP error.
        let drained = tokio::select! {
            biased;
            () = draining.cancelled() => true,
            _ = connection.run() => false,
        };
        // Dropping the rest of the connection aborts a transcription in
        // progress and gives up the server's state before the close is sent.
        let mut socket = connection.into_socket();
        if drained {
            let frame = CloseFrame {
                code: close_code::AWAY,
                reason: "Server shutting down".into(),
            };
            // A client that has stopped reading does not hold the task.
            let close = socket.send(Message::Close(Some(frame)));
            let _ = tokio::time::timeout(CLOSE_TIMEOUT, close).await;
        }
        debug!("realtime connection closed");
    })
}

/// The longest the server waits for a client to take its close frame.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(1);

/// PCM16 bytes as float32 samples.
fn decode_audio(audio: &str) -> Option<Vec<f32>> {
    let bytes = STANDARD.decode(audio).ok()?;
    // TODO: bound the decoded size by `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`; the
    // WebSocket message limit is below its default today.
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    let samples = bytes
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0);
    Some(samples.collect())
}

impl Connection {
    /// The socket alone: everything else the connection holds is dropped.
    fn into_socket(self) -> WebSocket {
        self.socket
    }

    async fn run(&mut self) -> Result<(), Gone> {
        let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        self.send(&ServerEvent::SessionCreated {
            id: format!("sess-{}", Uuid::new_v4().simple()),
            created,
        })
        .await?;
        loop {
            let message = match self.next().await? {
                Next::Message(message) => message,
                Next::Output(output) => {
                    self.output(output).await?;
                    continue;
                }
            };
            let Ok(event) = serde_json::from_str::<serde_json::Value>(&message) else {
                self.error("Invalid JSON", "invalid_json").await?;
                continue;
            };
            let kind = event.get("type").and_then(|kind| kind.as_str().map(str::to_owned));
            let known = matches!(
                kind.as_deref(),
                Some("session.update" | "input_audio_buffer.append" | "input_audio_buffer.commit")
            );
            if !known {
                let kind = kind.as_deref().unwrap_or("None");
                self.error(&format!("Unknown event type: {kind}"), "unknown_event").await?;
                continue;
            }
            match serde_json::from_value(event) {
                Ok(event) => self.handle(event).await?,
                Err(error) => {
                    self.error(&sanitize_message(&error.to_string()), "processing_error").await?
                }
            }
        }
    }

    async fn handle(&mut self, event: ClientEvent) -> Result<(), Gone> {
        match event {
            ClientEvent::SessionUpdate {
                model,
                language,
                prompt,
            } => {
                let Some(model) = model else {
                    return self.error("Missing required field: model", "invalid_event").await;
                };
                if !self.state.base_model_names().accepts(Some(&model)) {
                    let message = format!("The model `{model}` does not exist.");
                    return self.error(&message, "model_not_found").await;
                }
                match self.model.validate_language(language.as_deref()) {
                    Ok(language) => self.session = Some((language, prompt)),
                    Err(error) => self.error(&error.message, "invalid_language").await?,
                }
            }
            ClientEvent::Append { audio } => match (decode_audio(&audio), &mut self.generation) {
                (Some(samples), Some(generation)) if !generation.ended => {
                    generation.transcription.feed(samples);
                }
                // Audio after the final commit waits in the queue, which the
                // end of the transcription clears.
                (Some(samples), _) => self.audio.push_back(Some(samples)),
                (None, _) => self.error("Invalid audio data", "invalid_audio").await?,
            },
            ClientEvent::Commit { is_final } => {
                let Some((language, prompt)) = self.session.clone() else {
                    let message = "Model not validated. Make sure to validate the model by \
                                   sending a session.update event.";
                    return self.error(message, "model_not_validated").await;
                };
                match (is_final, &mut self.generation) {
                    (true, Some(generation)) if !generation.ended => generation.end(),
                    (true, _) => self.audio.push_back(None),
                    // Generation already in progress: the commit is ignored.
                    (false, Some(_)) => {}
                    (false, None) => self.start(language.as_deref(), &prompt).await?,
                }
            }
        }
        Ok(())
    }

    /// Start a transcription and hand it the audio that waited for it.
    async fn start(&mut self, language: Option<&str>, prompt: &str) -> Result<(), Gone> {
        let model = Arc::clone(&self.model);
        let transcription = match self.during(model.open(language, prompt)).await? {
            Ok(transcription) => transcription,
            Err(error) => {
                return self.error(&sanitize_message(&error.message), "processing_error").await;
            }
        };
        let mut generation = Generation {
            transcription,
            text: String::new(),
            completion_tokens: 0,
            ended: false,
        };
        while !generation.ended {
            match self.audio.pop_front() {
                Some(Some(samples)) => generation.transcription.feed(samples),
                Some(None) => generation.end(),
                None => break,
            }
        }
        self.generation = Some(generation);
        Ok(())
    }

    /// Act on an output of the transcription in progress.
    async fn output(&mut self, output: Result<RealtimeOutput, RealtimeError>) -> Result<(), Gone> {
        match output {
            Ok(RealtimeOutput::Text(added)) => self.delta(added, false).await,
            Ok(RealtimeOutput::End(end)) => self.done(end).await,
            Err(error) => {
                self.generation = None;
                self.failed(error).await
            }
        }
    }

    /// Add an output's text to the transcript. An unfinished output that
    /// carries no token ids sends no delta.
    async fn delta(&mut self, added: RealtimeText, finished: bool) -> Result<(), Gone> {
        let generation = self.generation.as_mut().expect("a transcription is in progress");
        generation.text.push_str(&added.text);
        generation.completion_tokens += added.tokens;
        if added.tokens == 0 && !finished {
            return Ok(());
        }
        self.send(&ServerEvent::Delta { delta: &added.text }).await
    }

    async fn done(&mut self, end: RealtimeEnd) -> Result<(), Gone> {
        self.delta(end.last, true).await?;
        let generation = self.generation.take().expect("a transcription is in progress");
        let usage = Usage {
            prompt_tokens: end.prompt_tokens,
            total_tokens: end.prompt_tokens + generation.completion_tokens,
            completion_tokens: Some(generation.completion_tokens),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };
        self.send(&ServerEvent::Done {
            text: &generation.text,
            usage,
        })
        .await?;
        // Clear queue for next utterance
        self.audio.clear();
        Ok(())
    }

    /// A failure ends the transcription with one error event and no
    /// `transcription.done`.
    async fn failed(&mut self, error: RealtimeError) -> Result<(), Gone> {
        self.error(&sanitize_message(&error.message), "processing_error").await
    }

    /// Open a transcription, keeping the messages that arrive meanwhile and
    /// ending the call when the client leaves.
    async fn during<T>(&mut self, call: impl Future<Output = T>) -> Result<T, Gone> {
        tokio::pin!(call);
        loop {
            tokio::select! {
                output = &mut call => return Ok(output),
                message = Self::receive_from(&mut self.socket) => self.received.push_back(message?),
            }
        }
    }

    /// The next client message or, while a transcription runs, its next
    /// output, whichever comes first.
    async fn next(&mut self) -> Result<Next, Gone> {
        if let Some(message) = self.received.pop_front() {
            return Ok(Next::Message(message));
        }
        let Some(generation) = &mut self.generation else {
            return Ok(Next::Message(Self::receive_from(&mut self.socket).await?));
        };
        tokio::select! {
            message = Self::receive_from(&mut self.socket) => Ok(Next::Message(message?)),
            output = generation.transcription.next_output() => Ok(Next::Output(output)),
        }
    }

    /// The next text message. A binary message ends the connection, as in
    /// Python.
    async fn receive_from(socket: &mut WebSocket) -> Result<String, Gone> {
        loop {
            match socket.recv().await {
                Some(Ok(Message::Text(text))) => return Ok(text.to_string()),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(Message::Binary(_) | Message::Close(_))) | Some(Err(_)) | None => {
                    return Err(Gone);
                }
            }
        }
    }

    async fn send(&mut self, event: &ServerEvent<'_>) -> Result<(), Gone> {
        let json = serde_json::to_string(event).expect("events serialize");
        self.socket.send(Message::Text(json.into())).await.map_err(|_| Gone)
    }

    async fn error(&mut self, error: &str, code: &str) -> Result<(), Gone> {
        self.send(&ServerEvent::Error { error, code }).await
    }
}
