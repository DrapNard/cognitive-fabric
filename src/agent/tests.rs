use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
fn turn() -> Turn {
    serde_json::from_value(json!({"messages":[{"role":"user","content":"Read a test file"}],"tools":[{"type":"function","function":{"name":"read","description":"Read client workspace","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"tool_choice":"required","max_tokens":128})).unwrap()
}
fn completion() -> Completion {
    Completion {
        content: None,
        tool_calls: vec![ToolCall {
            id: "call_read_1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "read".into(),
                arguments: r#"{"path":"test.txt"}"#.into(),
            },
        }],
        model: "fixture/v1".into(),
        finish_reason: "tool_calls".into(),
        input_tokens: Some(20),
        output_tokens: Some(10),
    }
}
struct Fixed(AtomicUsize);
impl ChatBackend for Fixed {
    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(completion()) })
    }
}

struct ContentOnly(AtomicUsize);
impl ChatBackend for ContentOnly {
    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Ok(Completion {
                content: Some("Client-side workflow response".into()),
                tool_calls: vec![],
                model: "fixture/v1".into(),
                finish_reason: "stop".into(),
                input_tokens: Some(10),
                output_tokens: Some(5),
            })
        })
    }
}
#[tokio::test]
async fn public_legacy_agent_execution_is_denied_before_model_or_tool_dispatch() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Fixed(AtomicUsize::new(0)));
    let cfg = Config {
        max_tokens: 128,
        ..Config::default()
    };
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let task_id = store
        .lock()
        .unwrap()
        .query_row("SELECT id FROM tasks", [], |row| row.get::<_, String>(0))
        .unwrap();
    let trace = store.task(&task_id).unwrap();
    assert_eq!(trace["task"]["status"], "failed");
    assert!(!trace.to_string().contains("test.txt"));
    let db = store.lock().unwrap();
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind='tool_dispatch'",
            [],
            |r| r.get::<_, u64>(0)
        )
        .unwrap(),
        0
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind='agent_admission'",
            [],
            |r| r.get::<_, u64>(0)
        )
        .unwrap(),
        0
    );
}

#[tokio::test]
async fn plain_text_request_uses_only_the_language_interface_role() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ContentOnly(AtomicUsize::new(0)));
    let runtime =
        AgentRuntime::with_backend(Config::default(), store.clone(), backend.clone()).unwrap();
    let request = serde_json::from_value(json!({
        "messages":[{"role":"user","content":"Explain the verified result."}],
        "reasoning_effort":"high",
        "max_tokens":128
    }))
    .unwrap();
    let result = runtime
        .run_language_interface_until(request, std::future::pending())
        .await
        .unwrap();
    assert_eq!(
        result.completion.content.as_deref(),
        Some("Client-side workflow response")
    );
    assert_eq!(backend.0.load(Ordering::SeqCst), 1);
    let trace = store.task(&result.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    assert!(events.iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "interface"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == true
    }));
    assert!(events
        .iter()
        .any(|event| { event["kind"] == "agent_result" && event["source"] == "interface" }));
}

#[tokio::test]
async fn language_interface_rejects_tools_and_tool_history_before_admission() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ContentOnly(AtomicUsize::new(0)));
    let runtime =
        AgentRuntime::with_backend(Config::default(), store.clone(), backend.clone()).unwrap();
    let mut tool_history: Turn = serde_json::from_value(json!({
        "messages":[
            {"role":"user","content":"Read the file."},
            {"role":"assistant","tool_calls":[{"id":"call_read_1","type":"function","function":{"name":"read","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_read_1","content":"contents"}
        ],
        "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]
    }))
    .unwrap();
    tool_history.tool_choice = None;
    for request in [turn(), tool_history] {
        assert!(runtime
            .run_language_interface_until(request, std::future::pending())
            .await
            .is_err());
    }
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM tasks", [], |row| row.get::<_, u64>(0))
            .unwrap(),
        0
    );
}

#[tokio::test]
async fn denied_legacy_client_tool_catalog_is_not_logged_or_dispatched() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ContentOnly(AtomicUsize::new(0)));
    let runtime =
        AgentRuntime::with_backend(Config::default(), store.clone(), backend.clone()).unwrap();
    let mut first = turn();
    first.tool_choice = None;
    first.tools[0].function.description = "PRIVATE_DESCRIPTION_SENTINEL".into();
    first.tools[0].function.parameters = json!({
        "type":"object",
        "properties":{"secret_field":{"type":"string"}}
    });
    first.tools[0].function.strict = Some(true);
    assert!(runtime
        .run_until(first, std::future::pending())
        .await
        .is_err());

    let mut second = turn();
    second.tool_choice = None;
    second.tools.clear();
    second.tools.push(Tool {
        kind: "function".into(),
        function: Function {
            name: "search_web".into(),
            description: "PRIVATE_SECOND_DESCRIPTION".into(),
            parameters: json!({"type":"object","properties":{"PRIVATE_QUERY_PROPERTY_SENTINEL":{"type":"string"}}}),
            strict: None,
        },
    });
    second.tools.push(Tool {
        kind: "function".into(),
        function: Function {
            name: "fetch_page".into(),
            description: "PRIVATE_FETCH_DESCRIPTION".into(),
            parameters: json!({"type":"object","properties":{"PRIVATE_URL_PROPERTY_SENTINEL":{"type":"string"}}}),
            strict: None,
        },
    });
    second.messages = vec![
        Message {
            role: "user".into(),
            content: Some("Previous client turn".into()),
            tool_calls: vec![],
            tool_call_id: None,
        },
        Message {
            role: "assistant".into(),
            content: None,
            tool_calls: vec![ToolCall {
                id: "historical_call".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "removed_from_current_catalog".into(),
                    arguments: "{}".into(),
                },
            }],
            tool_call_id: None,
        },
        Message {
            role: "tool".into(),
            content: Some("PRIVATE_HISTORICAL_CLIENT_RESULT".into()),
            tool_calls: vec![],
            tool_call_id: Some("historical_call".into()),
        },
        Message {
            role: "user".into(),
            content: Some("Search the web now".into()),
            tool_calls: vec![],
            tool_call_id: None,
        },
    ];
    assert!(runtime
        .run_until(second, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let traces: String = store
        .lock()
        .unwrap()
        .query_row(
            "SELECT COALESCE(group_concat(payload, ' '), '') FROM events",
            [],
            |row| row.get(0),
        )
        .unwrap();
    for private_value in [
        "PRIVATE_DESCRIPTION_SENTINEL",
        "PRIVATE_SECOND_DESCRIPTION",
        "PRIVATE_FETCH_DESCRIPTION",
        "PRIVATE_HISTORICAL_CLIENT_RESULT",
        "secret_field",
        "PRIVATE_QUERY_PROPERTY_SENTINEL",
        "PRIVATE_URL_PROPERTY_SENTINEL",
        "removed_from_current_catalog",
    ] {
        assert!(!traces.contains(private_value));
    }
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM events WHERE kind='agent_client_capabilities' OR kind='tool_dispatch'",
                [],
                |row| row.get::<_, u64>(0),
            )
            .unwrap(),
        0
    );
}

#[tokio::test]
async fn legacy_denial_stops_before_client_capability_audit_or_backend_inference() {
    let store = Arc::new(Store::in_memory().unwrap());
    store
        .lock()
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER reject_client_capability_audit BEFORE INSERT ON events
             WHEN NEW.kind = 'agent_client_capabilities'
             BEGIN SELECT RAISE(ABORT, 'fixture capability audit failure'); END;",
        )
        .unwrap();
    let backend = Arc::new(Fixed(AtomicUsize::new(0)));
    let runtime =
        AgentRuntime::with_backend(Config::default(), store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let db = store.lock().unwrap();
    assert_eq!(
        db.query_row("SELECT status FROM tasks", [], |row| row
            .get::<_, String>(0))
            .unwrap(),
        "failed"
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind = 'agent_client_capabilities'",
            [],
            |row| row.get::<_, u64>(0),
        )
        .unwrap(),
        0
    );
}
#[test]
fn native_tool_protocol_rejects_forged_results_names_and_arguments() {
    let mut request = turn();
    request.validate().unwrap();
    let c = completion();
    c.validate(&request, 1).unwrap();
    assert!(c.validate(&request, 0).is_err());
    let mut bad = c.clone();
    bad.tool_calls[0].function.name = "shell".into();
    assert!(bad.validate(&request, 4).is_err());
    bad = c.clone();
    bad.tool_calls[0].function.arguments = "not json".into();
    assert!(bad.validate(&request, 4).is_err());
    request.messages.push(Message {
        role: "assistant".into(),
        content: None,
        tool_calls: c.tool_calls.clone(),
        tool_call_id: None,
    });
    assert!(request.validate().is_err());
    request.messages.push(Message {
        role: "tool".into(),
        content: Some("client result".into()),
        tool_calls: vec![],
        tool_call_id: Some("wrong_call".into()),
    });
    assert!(request.validate().is_err());
    request.messages.last_mut().unwrap().tool_call_id = Some("call_read_1".into());
    request.validate().unwrap();
    assert!(
        c.validate(&request, 4).is_err(),
        "A provider must not reuse a completed historical call ID"
    );
    let mut fresh = c.clone();
    fresh.tool_calls[0].id = "call_read_2".into();
    fresh.validate(&request, 4).unwrap();
    request.tool_choice = Some(json!("none"));
    assert!(c.validate(&request, 4).is_err());
}
struct Pending;
impl ChatBackend for Pending {
    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        Box::pin(std::future::pending())
    }
}
#[tokio::test]
async fn denied_legacy_agent_task_fails_closed_and_policy_never_grants_tools() {
    let store = Arc::new(Store::in_memory().unwrap());
    let runtime =
        AgentRuntime::with_backend(Config::default(), store.clone(), Arc::new(Pending)).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::ready(()))
        .await
        .is_err());
    let db = store.lock().unwrap();
    let (id, status): (String, String) = db
        .query_row("SELECT id,status FROM tasks", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(status, "failed");
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind='agent_model_dispatch'",
            [],
            |r| r.get::<_, u64>(0),
        )
        .unwrap(),
        0
    );
    let policy = TaskPolicy::agent(&id).unwrap();
    assert!(policy.authorize(&id, "noesis", "llm.generate").is_err());
    for capability in ["math.evaluate", "sql.query", "shell.execute", "file.write"] {
        assert!(policy.authorize(&id, "noesis", capability).is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn legacy_policy_denial_precedes_deadline_and_reservation() {
    let store = Arc::new(Store::in_memory().unwrap());
    let cfg = Config {
        max_wall_seconds: 1,
        ..Config::default()
    };
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), Arc::new(Pending)).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .is_err());
    let db = store.lock().unwrap();
    assert_eq!(
        db.query_row("SELECT status FROM tasks", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "failed"
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM events WHERE kind='agent_admission'",
            [],
            |r| r.get::<_, u64>(0)
        )
        .unwrap(),
        0
    );
}

#[tokio::test]
async fn registered_native_http_turn_pins_metadata_before_operator_disable() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
    let store = Arc::new(Store::in_memory().unwrap());
    let manifest = crate::models::Manifest {
        id: "agent.small".into(),
        version: "1.0.0".into(),
        model: "registered-native-model".into(),
        api_base: endpoint,
        source: "operator-local".into(),
        license: "Apache-2.0".into(),
        context_tokens: 4096,
        max_output_tokens: 256,
        weights_sha256: None,
    };
    let path =
        std::env::temp_dir().join(format!("fabric-native-model-{}.json", uuid::Uuid::new_v4()));
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    store.register_model(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let selection = crate::models::Selection {
        id: manifest.id.clone(),
        version: manifest.version.clone(),
    };
    let cfg = store
        .model_configuration(&Config::default(), &selection)
        .unwrap();
    let mut mismatch = cfg.clone();
    mismatch.model = "another-model".into();
    assert!(AgentRuntime::local(mismatch, store.clone()).is_err());
    let mut excessive = cfg.clone();
    excessive.max_tokens = 257;
    assert!(AgentRuntime::local(excessive, store.clone()).is_err());
    let runtime = AgentRuntime::local(cfg.clone(), store.clone()).unwrap();
    let mut request = turn();
    request.tools.clear();
    request.tool_choice = None;
    assert!(runtime
        .run_until(request, std::future::pending())
        .await
        .is_err());
    let task_id = store
        .lock()
        .unwrap()
        .query_row("SELECT id FROM tasks", [], |row| row.get::<_, String>(0))
        .unwrap();
    let trace = store.task(&task_id).unwrap();
    let saved = trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "model_registration")
        .unwrap();
    assert_eq!(
        saved["payload"]["registration"]["manifest"]["model"],
        "registered-native-model"
    );
    assert_eq!(saved["payload"]["registration"]["enabled"], true);
    assert_eq!(saved["payload"]["weight_identity_verified"], false);
    assert_eq!(trace["task"]["status"], "failed");
    store.set_model_enabled(&selection, false).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .is_err());
    assert!(AgentRuntime::local(cfg, store.clone()).is_err());
    assert!(
        tokio::time::timeout(Duration::from_millis(20), listener.accept())
            .await
            .is_err()
    );
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM tasks", [], |r| r.get::<_, u64>(0))
            .unwrap(),
        1
    );
}

#[tokio::test]
async fn already_cancelled_turn_never_constructs_backend_inference() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Fixed(AtomicUsize::new(0)));
    let runtime = AgentRuntime::with_backend(Config::default(), store, backend.clone()).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::ready(()))
        .await
        .is_err());
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn already_cancelled_managed_turn_does_not_launch_a_child() {
    let home = std::env::temp_dir().join(format!("fabric-native-cancel-{}", uuid::Uuid::new_v4()));
    let cfg = Config {
        home: home.clone(),
        backend: "openai-local".into(),
        inference_process: true,
        ..Config::default()
    };
    cfg.prepare().unwrap();
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let runtime = AgentRuntime::local(cfg, store.clone()).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::ready(()))
        .await
        .is_err());
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM events WHERE kind='native_worker_process_launch'",
                [],
                |r| r.get::<_, u64>(0)
            )
            .unwrap(),
        0
    );
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row("SELECT status FROM tasks", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "failed"
    );
    drop(runtime);
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}

#[tokio::test]
async fn oversized_native_frame_is_rejected_before_task_or_child_admission() {
    let home = std::env::temp_dir().join(format!("fabric-native-frame-{}", uuid::Uuid::new_v4()));
    let cfg = Config {
        home: home.clone(),
        backend: "openai-local".into(),
        inference_process: true,
        max_input_bytes: 1_000_000,
        ..Config::default()
    };
    cfg.prepare().unwrap();
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let runtime = AgentRuntime::local(cfg, store.clone()).unwrap();
    let mut request = turn();
    request.messages = vec![
        Message {
            role: "user".into(),
            content: Some("x".repeat(150000)),
            tool_calls: vec![],
            tool_call_id: None
        };
        2
    ];
    request.validate().unwrap();
    assert!(runtime
        .run_until(request, std::future::pending())
        .await
        .is_err());
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM tasks", [], |r| r.get::<_, u64>(0))
            .unwrap(),
        0
    );
    drop(runtime);
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}

fn resident_configuration(base: &str, model: &str) -> crate::resource_scheduler::Configuration {
    serde_json::from_value(json!({"settings":{"label":"gpu.native","capacity":{"compute_slots":1,"host_memory_bytes":100,"device_memory_bytes":100},"max_pending":4,"max_wait_ms":1000,"max_execution_ms":1000},"allocation":{"compute_slots":1,"host_memory_bytes":20,"device_memory_bytes":20},"residents":[{"id":"backbone.native","version":"1.0.0","weights_sha256":"a".repeat(64),"host_memory_bytes":60,"device_memory_bytes":60,"consumers":[{"api_base":base,"model":model}]}]})).unwrap()
}
#[tokio::test]
async fn cognitive_denial_precedes_native_target_admission_and_completion() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Fixed(AtomicUsize::new(0)));
    let cfg = Config {
        resource_admission: Some(resident_configuration("http://127.0.0.1:1234/v1", "listed")),
        ..Config::default()
    };
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .err()
        .unwrap()
        .to_string()
        .contains("Denied"));
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let id: String = store
        .lock()
        .unwrap()
        .query_row("SELECT id FROM tasks", [], |row| row.get(0))
        .unwrap();
    let trace = store.task(&id).unwrap();
    let events = trace["events"].as_array().unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|e| e["kind"] == "agent_admission")
            .count(),
        0
    );
    assert!(!events.iter().any(|e| e["kind"] == "resource_target"));
    assert!(!events
        .iter()
        .any(|e| e["kind"] == "resource_dispatch" || e["kind"] == "agent_result"));
}
#[tokio::test]
async fn cognitive_denial_prevents_local_provider_contact_before_target_resolution() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let store = Arc::new(Store::in_memory().unwrap());
    let cfg = Config {
        backend: "openai-local".into(),
        model: "unlisted".into(),
        api_base: base.clone(),
        resource_admission: Some(resident_configuration(&base, "listed")),
        ..Config::default()
    };
    let runtime = AgentRuntime::local(cfg, store).unwrap();
    assert!(runtime
        .run_until(turn(), std::future::pending())
        .await
        .err()
        .unwrap()
        .to_string()
        .contains("Denied"));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), listener.accept())
            .await
            .is_err()
    );
}
