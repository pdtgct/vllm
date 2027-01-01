// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The `vllm-rs` command line, and the parts of it that another Rust
//! application can embed.
//!
//! An application that serves its own [`Llm`](vllm_server::LlmSource::Provided)
//! flattens [`ServerArgs`] and [`ListenerArgs`] into its own parser to take the
//! server flags of `vllm-rs serve`, and converts them with
//! [`ServerArgs::server_config`]. See `examples/provided_llm.rs`.

mod bench;
mod command;
mod frontend;
mod process;

use std::env;
use std::ffi::OsStr;
use std::process::ExitCode;

use anyhow::Result;
use thiserror_ext::AsReport as _;
use tokio_util::sync::CancellationToken;
use tracing::error;
use vllm_chat::ModelRegistry;
use vllm_server::Server;
use vllm_tracing::LogLevel;

use crate::command::{Cli, Command};
pub use crate::frontend::{ListenerArgs, ServerArgs, StructuredOutputsConfig};
pub use crate::process::{build_runtime, raise_nofile_limit, shutdown_signal};

/// Run the `vllm-rs` command line of this process.
pub fn run() -> ExitCode {
    run_with_frontend_extension(|_log_level| |server, _shutdown| Ok(server))
}

/// Run `vllm-rs`, configuring the Python-supervised frontend before it starts.
///
/// The initializer receives the resolved log level before the default tracing
/// subscriber is installed. An initializer that installs its own subscriber
/// also chooses the log stream and format. It returns a callback that
/// configures the server with its resolved settings and shutdown token, for
/// example by installing a [`Server::router_extension`]. Neither callback runs
/// for `frontend --dry-run` or other subcommands.
pub fn run_with_frontend_extension<F>(initialize: impl FnOnce(LogLevel) -> F) -> ExitCode
where
    F: FnOnce(Server, CancellationToken) -> Result<Server>,
{
    run_with_models_and_frontend_extension(|_registry| {}, initialize)
}

/// [`run_with_frontend_extension`], serving the model families `register_models`
/// adds beside the built-in ones. Unlike the initializer, it runs for every
/// subcommand that loads a model, `frontend --dry-run` included.
pub fn run_with_models_and_frontend_extension<F>(
    register_models: fn(&mut ModelRegistry),
    initialize: impl FnOnce(LogLevel) -> F,
) -> ExitCode
where
    F: FnOnce(Server, CancellationToken) -> Result<Server>,
{
    let process_label =
        match env::args_os().nth(1).as_deref().and_then(OsStr::to_str).unwrap_or_default() {
            "bench" => "Bench",
            "serve" | "frontend" => "RustFrontend",
            _ => "Rust",
        };
    // Parsing warns about no-op arguments before `--log-level` is known.
    let cli = {
        let _guard = vllm_tracing::set_default_tracing(process_label, LogLevel::from_env());
        Cli::parse()
    };
    run_cli(process_label, cli, register_models, initialize)
}

fn run_cli<F>(
    process_label: &str,
    cli: Cli,
    register_models: fn(&mut ModelRegistry),
    initialize: impl FnOnce(LogLevel) -> F,
) -> ExitCode
where
    F: FnOnce(Server, CancellationToken) -> Result<Server>,
{
    let result = match cli.command {
        Command::Frontend(command) => command.run(process_label, register_models, initialize),
        Command::Bench(command) => command.run(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!("process failed with error: {:#?}", error.as_report());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    mod frontend_extension;
}
