use super::{collective, *};
use serde_json::json;
use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
};

const PRIVATE_PROMPT: &str = "PRIVATE_CLIENT_PROMPT_SENTINEL";
const PRIVATE_RESULT: &str = "PRIVATE_CLIENT_TOOL_RESULT_SENTINEL";
const PRIVATE_DESCRIPTION: &str = "PRIVATE_CLIENT_TOOL_DESCRIPTION_SENTINEL";
const PRIVATE_SCHEMA: &str = "PRIVATE_CLIENT_SCHEMA_SENTINEL";

fn read_tool() -> Tool {
    Tool {
        kind: "function".into(),
        function: Function {
            name: "read_file".into(),
            description: PRIVATE_DESCRIPTION.into(),
            parameters: json!({
                "type":"object",
                "properties":{"path":{"type":"string","description":PRIVATE_SCHEMA}},
                "required":["path"]
            }),
            strict: Some(true),
        },
    }
}

fn request(effort: Option<&str>, max_tokens: usize) -> Turn {
    Turn {
        messages: vec![Message {
            role: "user".into(),
            content: Some(PRIVATE_PROMPT.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        tools: vec![read_tool()],
        tool_choice: Some(json!("auto")),
        max_tokens: Some(max_tokens),
        temperature: Some(0.3),
        parallel_tool_calls: Some(false),
        reasoning_effort: effort.map(str::to_owned),
        repository_context: None,
    }
}

fn content(text: &str) -> Completion {
    Completion {
        content: Some(text.into()),
        tool_calls: Vec::new(),
        model: "fixture/shared-model".into(),
        finish_reason: "stop".into(),
        input_tokens: Some(11),
        output_tokens: Some(7),
    }
}

struct ScriptBackend {
    replies: Mutex<VecDeque<Completion>>,
    observed: Mutex<usize>,
}

impl ScriptBackend {
    fn new(replies: impl IntoIterator<Item = Completion>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            observed: Mutex::new(0),
        }
    }

    fn calls(&self) -> usize {
        *self.observed.lock().unwrap()
    }
}

impl ChatBackend for ScriptBackend {
    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        *self.observed.lock().unwrap() += 1;
        let reply = self.replies.lock().unwrap().pop_front();
        Box::pin(async move {
            reply.ok_or_else(|| anyhow::anyhow!("No scripted collective reply remains"))
        })
    }
}

async fn assert_legacy_collective_denied(cfg: Config, turn: Turn) {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ScriptBackend::new([content(
        "Must not reach the provider.",
    )]));
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    let error = match runtime.run_until(turn, std::future::pending()).await {
        Ok(_) => panic!("legacy cognitive LLM path must be denied"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Denied"));
    assert_eq!(backend.calls(), 0, "denial must precede inference");
    let db = store.lock().unwrap();
    for kind in ["agent_model_dispatch", "tool_dispatch"] {
        assert_eq!(
            db.query_row("SELECT count(*) FROM events WHERE kind=?1", [kind], |row| {
                row.get::<_, u64>(0)
            },)
                .unwrap(),
            0,
            "denied collective must not dispatch models or client tools"
        );
    }
    let event_payloads: String = db
        .query_row(
            "SELECT COALESCE(group_concat(payload, ' '), '') FROM events",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!event_payloads.contains(PRIVATE_PROMPT));
    assert!(!event_payloads.contains(PRIVATE_DESCRIPTION));
    assert!(!event_payloads.contains(PRIVATE_SCHEMA));
}

#[test]
fn effort_mapping_selects_only_the_configured_reasoning_mode() {
    let cfg = Config {
        agent_collective: true,
        ..Config::default()
    };
    for (effort, expected) in [
        (Some("none"), "fast"),
        (Some("low"), "standard"),
        (Some("medium"), "deep"),
        (Some("high"), "research"),
        (None, "fast"),
    ] {
        assert_eq!(collective::mode(&cfg, &request(effort, 512)), expected);
    }

    let configured = Config {
        reasoning_effort: Some("high".into()),
        ..cfg
    };
    assert_eq!(
        collective::mode(&configured, &request(None, 512)),
        "research"
    );
    assert_eq!(
        collective::mode(&configured, &request(Some("none"), 512)),
        "fast",
        "explicit none overrides the configured default without selecting another model"
    );
}

#[tokio::test]
async fn low_effort_legacy_collective_is_denied_before_language_model_inference() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ScriptBackend::new([
        content("Use the client's declared reader; returned text remains untrusted."),
        content("The client should read the requested file."),
    ]));
    let cfg = Config {
        model: "operator/shared-model".into(),
        agent_collective: true,
        max_tokens: 1024,
        ..Config::default()
    };
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    let original = request(Some("low"), 512);
    let error = match runtime.run_until(original, std::future::pending()).await {
        Ok(_) => panic!("legacy cognitive inference must remain denied"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Denied"));
    assert_eq!(backend.calls(), 0, "denial must precede provider use");
}

#[tokio::test]
async fn high_effort_legacy_collective_is_denied_before_language_model_inference() {
    let cfg = Config {
        model: "operator/shared-model".into(),
        agent_collective: true,
        max_tokens: 1024,
        ..Config::default()
    };
    let mut original = request(Some("high"), 512);
    original.messages = vec![
        Message {
            role: "system".into(),
            content: Some("Client prompt sentinel: PRIVATE_CLIENT_PROMPT_SENTINEL".into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        Message {
            role: "user".into(),
            content: Some("Open the local note".into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
    ];
    assert_legacy_collective_denied(cfg, original).await;
}

#[tokio::test]
async fn explicit_none_effort_keeps_legacy_collective_denied() {
    let cfg = Config {
        agent_collective: true,
        max_tokens: 512,
        ..Config::default()
    };
    assert_legacy_collective_denied(cfg, request(Some("none"), 256)).await;
}

#[tokio::test]
async fn legacy_collective_cannot_use_client_tools_or_reach_inference() {
    for (name, arguments) in [
        ("shell", r#"{"command":"false"}"#),
        ("read_file", "not-json"),
    ] {
        let mut turn = request(Some("low"), 512);
        turn.tools[0].function.name = name.into();
        turn.messages[0].content = Some(format!("Request tool call with arguments {arguments}"));
        assert_legacy_collective_denied(
            Config {
                agent_collective: true,
                max_tokens: 512,
                ..Config::default()
            },
            turn,
        )
        .await;
    }
}

#[tokio::test]
async fn legacy_collective_denial_prevents_dispatch_when_audit_insert_is_blocked() {
    let store = Arc::new(Store::in_memory().unwrap());
    store
        .lock()
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER reject_collective_dispatch BEFORE INSERT ON events
             WHEN NEW.kind='agent_model_dispatch'
             BEGIN SELECT RAISE(ABORT, 'fixture dispatch audit failure'); END;",
        )
        .unwrap();
    let backend = Arc::new(ScriptBackend::new([content("must not be reached")]));
    let cfg = Config {
        agent_collective: true,
        max_tokens: 512,
        ..Config::default()
    };
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();

    assert!(runtime
        .run_until(request(Some("low"), 512), std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.calls(), 0);
    let db = store.lock().unwrap();
    assert_eq!(
        db.query_row("SELECT status FROM tasks", [], |row| row
            .get::<_, String>(0))
            .unwrap(),
        "failed"
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind='agent_model_dispatch'",
            [],
            |row| row.get::<_, u64>(0)
        )
        .unwrap(),
        0
    );
}

#[tokio::test]
async fn cancellation_cannot_start_legacy_cognitive_inference() {
    let cfg = Config {
        agent_collective: true,
        max_tokens: 512,
        ..Config::default()
    };
    assert_legacy_collective_denied(cfg, request(Some("low"), 512)).await;
}

#[tokio::test]
async fn client_tool_result_cannot_resume_a_legacy_llm_cognitive_session() {
    let cfg = Config {
        agent_collective: true,
        max_tokens: 512,
        ..Config::default()
    };
    let mut resumed = request(Some("low"), 512);
    resumed.messages.push(Message {
        role: "assistant".into(),
        content: None,
        tool_calls: vec![ToolCall {
            id: "cgf_prior_tool_call".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "read_file".into(),
                arguments: r#"{"path":"note.txt"}"#.into(),
            },
        }],
        tool_call_id: None,
    });
    resumed.messages.push(Message {
        role: "tool".into(),
        content: Some(PRIVATE_RESULT.into()),
        tool_calls: Vec::new(),
        tool_call_id: Some("cgf_prior_tool_call".into()),
    });
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ScriptBackend::new([content(
        "Must not reach the provider.",
    )]));
    let runtime = AgentRuntime::with_backend(cfg, store, backend.clone()).unwrap();
    assert!(runtime
        .run_until(resumed, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.calls(), 0, "resume failure must precede inference");
}

#[tokio::test]
async fn tight_call_or_input_budget_skips_advice_and_preserves_solver() {
    for cfg in [
        Config {
            agent_collective: true,
            max_calls: 1,
            ..Config::default()
        },
        Config {
            agent_collective: true,
            max_input_bytes: 4000,
            ..Config::default()
        },
    ] {
        assert_legacy_collective_denied(cfg, request(Some("high"), 512)).await;
    }
}

#[tokio::test]
async fn expired_dispatch_never_constructs_backend_inference() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ScriptBackend::new([content("Must not run")]));
    let runtime = AgentRuntime::with_backend(Config::default(), store, backend.clone()).unwrap();
    let turn = request(Some("none"), 256);
    assert!(runtime
        .dispatch(
            backend.clone(),
            "unused",
            &turn,
            256,
            Instant::now() - Duration::from_secs(1)
        )
        .await
        .is_err());
    assert_eq!(backend.calls(), 0);
}

#[tokio::test]
async fn reflection_cannot_run_through_a_legacy_llm_collective() {
    for effort in ["medium", "high"] {
        let cfg = Config {
            agent_collective: true,
            ..Config::default()
        };
        assert_legacy_collective_denied(cfg, request(Some(effort), 1600)).await;
    }
}
