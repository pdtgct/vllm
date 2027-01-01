// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::cell::OnceCell;

use anyhow::bail;

use super::super::*;
use crate::frontend::{FrontendCommand, model_registry};

#[test]
fn serving_extension_receives_resolved_logging_config_and_shutdown() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "0",
        "--input-listener-fd",
        "1",
        "--output-listener-fd",
        "2",
        "--logging-config",
        r#"{"log_level":"ERROR"}"#,
        "--args-json",
        r#"{"model_tag":"unused","http_max_request_body_size":4096}"#,
    ])
    .unwrap();
    let observed_shutdown = OnceCell::new();
    let result = run_cli(
        "RustFrontend",
        cli,
        |_registry| {},
        |log_level| {
            assert_eq!(log_level, LogLevel::Error);
            let observed_shutdown = &observed_shutdown;
            move |server: Server, shutdown: CancellationToken| {
                assert_eq!(
                    server.config().api_server_options.request_body_limit_bytes,
                    Some(4096)
                );
                assert!(!shutdown.is_cancelled());
                observed_shutdown.set(shutdown).unwrap();
                bail!("extension refused startup")
            }
        },
    );
    assert_eq!(result, ExitCode::FAILURE);
    let shutdown = observed_shutdown.get().expect("server callback did not run");
    assert!(
        shutdown.is_cancelled(),
        "failed frontend startup must cancel extension tasks"
    );
}

#[test]
fn dry_run_checks_engine_compatibility_without_initializing_extension() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--dry-run",
        "--args-json",
        r#"{"model_tag":"unused","middleware":["custom.middleware"]}"#,
    ])
    .unwrap();
    let result = run_cli::<fn(Server, CancellationToken) -> Result<Server>>(
        "RustFrontend",
        cli,
        |_registry| {},
        |_log_level| panic!("dry run initialized the extension"),
    );
    assert_eq!(result, ExitCode::SUCCESS);
}

#[test]
fn dry_run_accepts_a_renderer_only_the_extension_registers() {
    let dry_run = |register_models| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--dry-run",
            "--args-json",
            r#"{"model_tag":"unused","tokenizer_mode":"extension_renderer"}"#,
        ])
        .unwrap();
        let config = match cli.command {
            Command::Frontend(FrontendCommand::Frontend(args)) => args.into_config().unwrap(),
            _ => unreachable!(),
        };
        let mut registry = model_registry();
        registry.register(register_models);
        config.server.validate(&registry).map_err(|error| error.to_string())
    };
    assert!(dry_run(|_registry| {}).unwrap_err().contains("unknown renderer"));
    dry_run(|registry| {
        registry.renderers.alias("extension_renderer", "hf");
    })
    .unwrap();
}
