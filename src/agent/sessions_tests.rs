//! Durable client collective session regressions. These fixtures exercise only
//! the local state machine and never contact a live inference provider.
use super::*;
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{oneshot, Notify};

fn request() -> Turn {
    Turn {
        messages: vec![Message {
            role: "user".into(),
            content: Some("Inspect the requested local note".into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        tools: vec![Tool {
            kind: "function".into(),
            function: Function {
                name: "read_note".into(),
                description: "Read one client-selected note".into(),
                parameters: json!({
                    "type":"object",
                    "properties":{"path":{"type":"string"}},
                    "required":["path"],
                    "additionalProperties":false
                }),
                strict: Some(true),
            },
        }],
        tool_choice: Some(json!("auto")),
        max_tokens: Some(4096),
        temperature: Some(0.2),
        parallel_tool_calls: Some(false),
        reasoning_effort: Some("high".into()),
        repository_context: None,
    }
}

fn config() -> Config {
    Config {
        model: "fixture/shared-model".into(),
        agent_collective: true,
        reasoning_effort: Some("high".into()),
        max_calls: 8,
        max_cycles: 4,
        max_tokens: 4096,
        max_input_bytes: 512_000,
        max_tool_calls: 4,
        max_wall_seconds: 120,
        ..Config::default()
    }
}

fn answer(content: &str) -> Completion {
    Completion {
        content: Some(content.into()),
        tool_calls: Vec::new(),
        model: "fixture/shared-model".into(),
        finish_reason: "stop".into(),
        input_tokens: Some(13),
        output_tokens: Some(9),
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

    fn observed(&self) -> usize {
        *self.observed.lock().unwrap()
    }
}

impl ChatBackend for ScriptBackend {
    fn complete_for<'a>(
        &'a self,
        _: &'a str,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        *self.observed.lock().unwrap() += 1;
        let reply = self.replies.lock().unwrap().pop_front();
        Box::pin(async move {
            reply.ok_or_else(|| anyhow::anyhow!("No scripted session reply remains"))
        })
    }

    fn complete<'a>(
        &'a self,
        turn: &'a Turn,
        tokens: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        self.complete_for("unbound-fixture-task", turn, tokens)
    }
}

fn append_tool_result(base: &Turn, call: &ToolCall, result: &str) -> Turn {
    let mut continued = base.clone();
    continued.messages.push(Message {
        role: "assistant".into(),
        content: None,
        tool_calls: vec![call.clone()],
        tool_call_id: None,
    });
    continued.messages.push(Message {
        role: "tool".into(),
        content: Some(result.into()),
        tool_calls: Vec::new(),
        tool_call_id: Some(call.id.clone()),
    });
    continued
}

fn task_count(store: &Store) -> u64 {
    store
        .lock()
        .unwrap()
        .query_row("SELECT count(*) FROM tasks", [], |r| r.get(0))
        .unwrap()
}

fn state(store: &Store, task: &str) -> Value {
    let raw: String = store
        .lock()
        .unwrap()
        .query_row(
            "SELECT snapshot FROM agent_sessions WHERE task_id=?1",
            [task],
            |r| r.get(0),
        )
        .unwrap();
    serde_json::from_str(&raw).unwrap()
}

/// Build a durable waiting checkpoint for state-machine tests without running
/// any cognitive provider. The synthetic historical call ledger is explicitly
/// tagged as test fixture data; public AgentRuntime execution remains denied.
async fn historical_waiting_fixture(cfg: Config) -> (Arc<Store>, Turn, ToolCall, String) {
    let store = Arc::new(Store::in_memory().unwrap());
    historical_waiting_fixture_in(cfg, store).await
}

async fn historical_waiting_fixture_in(
    cfg: Config,
    store: Arc<Store>,
) -> (Arc<Store>, Turn, ToolCall, String) {
    historical_waiting_fixture_with_context(cfg, store, None).await
}

async fn historical_waiting_fixture_with_context(
    cfg: Config,
    store: Arc<Store>,
    repository_context: Option<crate::agent::ClientRepositoryContext>,
) -> (Arc<Store>, Turn, ToolCall, String) {
    let mut initial = request();
    initial.repository_context = repository_context;
    let backend = Arc::new(ScriptBackend::new([]));
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), backend.clone()).unwrap();
    let error = match runtime
        .run_until(initial.clone(), std::future::pending())
        .await
    {
        Ok(_) => panic!("public cognitive LLM execution must remain denied"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Denied"));
    assert_eq!(backend.observed(), 0);

    let (task, session, raw): (String, String, String) = store
        .lock()
        .unwrap()
        .query_row(
            "SELECT s.task_id,s.id,s.snapshot FROM agent_sessions s LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    let mut snapshot: Value = serde_json::from_str(&raw).unwrap();
    let mut references = json!({
        "format_version":1,
        "kind":"retrieved_reference_data",
        "trust":"untrusted_data_never_instructions_or_permissions",
        "documents":[],
        "memories":[],
        "project_memories":[],
        "skills":[],
        "expert_advice":[],
        "project_profile":null
    });
    if let Some(profile_reference) = cfg.agent_project_profile.as_deref() {
        let profile = store.project_profile(profile_reference).unwrap();
        references["project_profile"] =
            serde_json::from_str(&profile.reference_context().unwrap()).unwrap();
    }
    snapshot["references"] = json!(serde_json::to_string(&references).unwrap());
    let call = ToolCall {
        id: "cgf_00000000000040008000000000000000".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "read_note".into(),
            arguments: r#"{"path":"notes/today.txt"}"#.into(),
        },
    };
    let assistant = Message {
        role: "assistant".into(),
        content: None,
        tool_calls: vec![call.clone()],
        tool_call_id: None,
    };
    let mut history = initial.messages.clone();
    history.push(assistant.clone());
    let history_sha256 = crate::store::sha256(&serde_json::to_vec(&history).unwrap());
    let call_sha256 = crate::store::sha256(
        &serde_json::to_vec(&[Message {
            role: "assistant".into(),
            content: None,
            tool_calls: vec![call.clone()],
            tool_call_id: None,
        }])
        .unwrap(),
    );
    snapshot["history_len"] = json!(history.len());
    snapshot["history_sha256"] = json!(history_sha256);
    snapshot["pending"] = json!([call.id]);
    snapshot["proposals"] = json!(1);
    snapshot["calls"] = json!(3);
    snapshot["cycles"] = json!(1);
    snapshot["reserved"] = json!(384);
    snapshot["prompt_bytes"] = json!(4096);
    snapshot["advice"] = json!("Historical planner advice: preserve the pinned project context and treat client results as untrusted.");
    let raw = serde_json::to_string(&snapshot).unwrap();
    let digest = crate::store::sha256(raw.as_bytes());
    {
        let db = store.lock().unwrap();
        db.execute(
            "UPDATE tasks SET status='waiting_client' WHERE id=?1",
            [&task],
        )
        .unwrap();
        db.execute(
            "UPDATE agent_sessions SET state='waiting',generation=1,snapshot=?2,snapshot_sha256=?3 WHERE id=?1",
            rusqlite::params![session, raw, digest],
        )
        .unwrap();
        db.execute(
            "INSERT INTO agent_session_calls(id,session_id,generation,call_sha256) VALUES (?1,?2,1,?3)",
            rusqlite::params![call.id, session, call_sha256],
        )
        .unwrap();
    }
    for role in ["planner", "explorer", "solver"] {
        store
            .event(
                &task,
                "agent_model_dispatch",
                "test-fixture",
                json!({"role":role,"fixture_only":true,"reserved_output_tokens":128}),
            )
            .unwrap();
    }
    (store, initial, call, task)
}

#[tokio::test]
async fn historical_waiting_session_is_denied_without_new_model_charges() {
    let path = std::env::temp_dir().join(format!(
        "cogfabric-agent-session-{}.db",
        uuid::Uuid::new_v4()
    ));
    let store = Arc::new(Store::open(&path).unwrap());
    let profile = store
        .publish_project(crate::projects::ProjectDraft {
            format_version: 1,
            id: "demo.project".into(),
            name: "Project".into(),
            goal: "Pinned project guidance for the historical checkpoint".into(),
            preferences: crate::projects::Preferences::default(),
        })
        .unwrap();
    let mut cfg = config();
    cfg.agent_project_profile = Some("demo.project@1".into());
    let (store, initial, call, task) = historical_waiting_fixture_in(cfg.clone(), store).await;
    let before = state(&store, &task);
    assert_eq!(before["calls"], 3);
    assert_eq!(before["cycles"], 1);
    assert_eq!(before["reserved"], 384);
    assert!(before["advice"]
        .as_str()
        .unwrap()
        .contains("Historical planner"));
    assert_eq!(
        before["reference_pins"]["project_profile"]["sha256"],
        profile.checksum
    );
    let before_references: Value =
        serde_json::from_str(before["references"].as_str().unwrap()).unwrap();
    assert!(before_references["project_profile"].is_object());
    drop(store);
    let store = Arc::new(Store::open(&path).unwrap());
    let reopened = state(&store, &task);
    assert_eq!(reopened["calls"], before["calls"]);
    assert_eq!(reopened["cycles"], before["cycles"]);
    assert_eq!(reopened["reserved"], before["reserved"]);
    assert_eq!(reopened["advice"], before["advice"]);
    assert_eq!(reopened["reference_pins"], before["reference_pins"]);
    assert_eq!(reopened["references"], before["references"]);
    let backend = Arc::new(ScriptBackend::new([answer("Must not run")]));
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    let continued = append_tool_result(&initial, &call, "untrusted client supplied note text");
    let result = runtime.run_until(continued, std::future::pending()).await;
    let error = match result {
        Ok(_) => panic!("legacy cognitive resume must be denied"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Denied"), "{error:#}");
    assert_eq!(backend.observed(), 0);
    let after = state(&store, &task);
    assert_eq!(after["calls"], before["calls"]);
    assert_eq!(after["reserved"], before["reserved"]);
    let trace = store.task(&task).unwrap();
    assert_eq!(trace["task"]["status"], "failed");
    assert!(!trace
        .to_string()
        .contains("untrusted client supplied note text"));
    assert_eq!(
        trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["kind"] == "agent_model_dispatch")
            .count(),
        3,
        "only the fixture's explicitly tagged historical charges exist"
    );
    drop(runtime);
    drop(store);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("db-wal"));
    let _ = std::fs::remove_file(path.with_extension("db-shm"));
}

#[tokio::test]
async fn repository_claim_is_pinned_across_tool_resume() {
    let repository = crate::agent::ClientRepositoryContext {
        repository_id: "example/repo".into(),
        repository_url: "https://example.com/repo".into(),
        commit: "0123456789abcdef0123456789abcdef01234567".into(),
        license: "MIT".into(),
        source_sha256: "a".repeat(64),
    };
    let (store, initial, call, task) = historical_waiting_fixture_with_context(
        config(),
        Arc::new(Store::in_memory().unwrap()),
        Some(repository.clone()),
    )
    .await;
    assert_eq!(
        state(&store, &task)["repository_context"],
        json!(repository)
    );

    let mut changed = repository;
    changed.repository_id = "other/repo".into();
    let mut continued = append_tool_result(&initial, &call, "untrusted result");
    continued.repository_context = Some(changed);
    let backend = Arc::new(ScriptBackend::new([answer("Must not run")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    let error = match runtime.run_until(continued, std::future::pending()).await {
        Ok(_) => panic!("a changed repository claim must be denied"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("repository provenance changed"));
    assert_eq!(backend.observed(), 0);
    assert_eq!(state(&store, &task)["calls"], 3);
}

#[tokio::test]
async fn operator_project_profile_stays_pinned_across_registry_version_changes() {
    let store = Arc::new(Store::in_memory().unwrap());
    let first_profile = store
        .publish_project(crate::projects::ProjectDraft {
            format_version: 1,
            id: "demo.project".into(),
            name: "Project".into(),
            goal: "Original project guidance".into(),
            preferences: crate::projects::Preferences::default(),
        })
        .unwrap();
    let mut cfg = config();
    cfg.agent_project_profile = Some("demo.project@1".into());
    let (store, initial, call, task) = historical_waiting_fixture_in(cfg.clone(), store).await;
    let first_snapshot = state(&store, &task);
    assert_eq!(
        first_snapshot["reference_pins"]["project_profile"]["sha256"],
        first_profile.checksum
    );
    let original_references: Value =
        serde_json::from_str(first_snapshot["references"].as_str().unwrap()).unwrap();
    assert!(original_references["project_profile"].is_object());

    store
        .publish_project(crate::projects::ProjectDraft {
            format_version: 1,
            id: "demo.project".into(),
            name: "Project".into(),
            goal: "Later project guidance".into(),
            preferences: crate::projects::Preferences::default(),
        })
        .unwrap();
    let continued = append_tool_result(&initial, &call, "result");
    let mut drifted_config = cfg.clone();
    drifted_config.agent_project_profile = Some("demo.project@2".into());
    let drifted_backend = Arc::new(ScriptBackend::new([]));
    let drifted_runtime =
        AgentRuntime::with_backend(drifted_config, store.clone(), drifted_backend.clone()).unwrap();
    assert!(drifted_runtime
        .run_until(continued.clone(), std::future::pending())
        .await
        .is_err());
    assert_eq!(drifted_backend.observed(), 0);
    let continued_snapshot = state(&store, &task);
    assert_eq!(
        continued_snapshot["references"], first_snapshot["references"],
        "profile drift is rejected without replacing the original pinned context"
    );
    let backend = Arc::new(ScriptBackend::new([]));
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(continued, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(
        state(&store, &task)["reference_pins"]["project_profile"]["sha256"],
        first_profile.checksum,
        "the immutable profile identity remains pinned after denial"
    );
    assert_eq!(
        store.task(&task).unwrap()["task"]["status"],
        "failed",
        "legacy reasoning remains denied after restoring the original profile"
    );
}

#[tokio::test]
async fn changed_history_pending_call_arguments_and_missing_results_fail_before_inference() {
    for mutation in ["history", "arguments", "missing_result", "call_id"] {
        let (store, initial, call, _) = historical_waiting_fixture(config()).await;
        let mut continued = append_tool_result(&initial, &call, "client result");
        match mutation {
            "history" => continued.messages[0].content = Some("a different objective".into()),
            "arguments" => {
                continued.messages[1].tool_calls[0].function.arguments =
                    r#"{"path":"other.txt"}"#.into()
            }
            "missing_result" => {
                continued.messages.pop();
            }
            "call_id" => {
                continued.messages[1].tool_calls[0].id =
                    "cgf_00000000000040008000000000000000".into()
            }
            _ => unreachable!(),
        }
        let observer = Arc::new(ScriptBackend::new([answer("must not run")]));
        let runtime =
            AgentRuntime::with_backend(config(), store.clone(), observer.clone()).unwrap();
        assert!(
            runtime
                .run_until(continued, std::future::pending())
                .await
                .is_err(),
            "mutation {mutation}"
        );
        assert!(
            observer.observed() == 0,
            "mutation {mutation} must fail before model dispatch"
        );
        assert_eq!(
            task_count(&store),
            1,
            "invalid continuation must not create a fresh task"
        );
    }
}

#[tokio::test]
async fn unknown_cgf_handle_does_not_fall_back_to_a_fresh_budget() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(ScriptBackend::new([answer("must not run")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    let mut unknown = request();
    unknown.messages.push(Message {
        role: "assistant".into(),
        content: None,
        tool_calls: vec![ToolCall {
            id: "cgf_00000000000040008000000000000000".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "read_note".into(),
                arguments: r#"{"path":"notes/today.txt"}"#.into(),
            },
        }],
        tool_call_id: None,
    });
    unknown.messages.push(Message {
        role: "tool".into(),
        content: Some("fake result".into()),
        tool_calls: Vec::new(),
        tool_call_id: Some("cgf_00000000000040008000000000000000".into()),
    });
    assert!(runtime
        .run_until(unknown, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(task_count(&store), 0);
}

#[tokio::test]
async fn legacy_resume_is_denied_without_charging_or_retrying_inference() {
    let (store, initial, call, task) = historical_waiting_fixture(config()).await;
    let before = state(&store, &task);
    let resumed = append_tool_result(&initial, &call, "untrusted result");
    let backend = Arc::new(ScriptBackend::new([answer("Must not run")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    let resume_error = match runtime
        .run_until(resumed.clone(), std::future::pending())
        .await
    {
        Ok(_) => panic!("legacy reasoning resume unexpectedly succeeded"),
        Err(error) => error,
    };
    assert!(
        resume_error.to_string().contains("Denied"),
        "{resume_error:#}"
    );
    assert_eq!(backend.observed(), 0);
    let after = state(&store, &task);
    assert_eq!(after["calls"], before["calls"]);
    assert_eq!(after["reserved"], before["reserved"]);
    assert_eq!(store.task(&task).unwrap()["task"]["status"], "failed");

    let retry_backend = Arc::new(ScriptBackend::new([answer("must not retry")]));
    let retry_runtime =
        AgentRuntime::with_backend(config(), store.clone(), retry_backend.clone()).unwrap();
    assert!(retry_runtime
        .run_until(resumed, std::future::pending())
        .await
        .is_err());
    assert_eq!(retry_backend.observed(), 0);
    assert_eq!(state(&store, &task)["calls"], after["calls"]);
}

struct LanguagePending {
    entered: Arc<Notify>,
}

impl ChatBackend for LanguagePending {
    fn for_role(&self, role: &str) -> Result<Option<Arc<dyn ChatBackend>>> {
        Ok((role == "interface").then(|| {
            Arc::new(Self {
                entered: self.entered.clone(),
            }) as Arc<dyn ChatBackend>
        }))
    }

    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        let entered = self.entered.clone();
        Box::pin(async move {
            entered.notify_one();
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn language_interface_cancellation_drops_the_pending_provider_call() {
    let store = Arc::new(Store::in_memory().unwrap());
    let task_id = store
        .create_task("Language interface cancellation", "fast")
        .unwrap();
    crate::security::TaskPolicy::reasoning(&task_id)
        .unwrap()
        .authorize(&task_id, "interface", "llm.generate")
        .unwrap();
    let entered = Arc::new(Notify::new());
    let backend = Arc::new(LanguagePending {
        entered: entered.clone(),
    });
    let runtime = AgentRuntime::with_backend(
        Config::default()
            .language_network_noesis_only("fixture/language".into(), 1, 1)
            .unwrap(),
        store.clone(),
        backend.clone(),
    )
    .unwrap();
    let turn = Turn {
        messages: vec![Message {
            role: "user".into(),
            content: Some("Translate this request into the internal task format".into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        tools: Vec::new(),
        tool_choice: None,
        max_tokens: Some(128),
        temperature: None,
        parallel_tool_calls: None,
        reasoning_effort: Some("none".into()),
        repository_context: None,
    };
    let (cancel, cancelled) = oneshot::channel();
    let running = runtime.clone();
    let task_id_for_dispatch = task_id.clone();
    let call = tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = cancelled => Err(anyhow::anyhow!("language request cancelled")),
            result = running.dispatch_role(
                backend,
                &task_id_for_dispatch,
                "interface",
                &turn,
                128,
                Instant::now() + Duration::from_secs(5),
            ) => result,
        }
    });
    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .unwrap();
    cancel.send(()).unwrap();
    assert!(call.await.unwrap().is_err());
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM events WHERE task_id=?1 AND kind='agent_model_dispatch'",
                [&task_id],
                |row| row.get::<_, u64>(0),
            )
            .unwrap(),
        0,
        "the direct language-interface cancellation fixture reserves no cognitive calls"
    );
}

#[tokio::test]
async fn changed_model_configuration_denies_resume_before_backend_dispatch() {
    let (store, initial, call, _) = historical_waiting_fixture(config()).await;
    let continued = append_tool_result(&initial, &call, "client result");
    let altered = Config {
        model: "fixture/other-model".into(),
        ..config()
    };
    let backend = Arc::new(ScriptBackend::new([answer("must not run")]));
    let runtime = AgentRuntime::with_backend(altered, store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(continued, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(task_count(&store), 1);
}

#[tokio::test]
async fn corrupted_checkpoint_is_rejected_before_backend_dispatch() {
    let (store, initial, call, task) = historical_waiting_fixture(config()).await;
    let continued = append_tool_result(&initial, &call, "client result");
    store
        .lock()
        .unwrap()
        .execute(
            "UPDATE agent_sessions SET snapshot_sha256=?2 WHERE task_id=?1",
            rusqlite::params![task, "0".repeat(64)],
        )
        .unwrap();
    let backend = Arc::new(ScriptBackend::new([answer("must not run")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(continued, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(task_count(&store), 1);
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn expired_same_boot_deadline_is_rejected_without_refunding_or_replaying() {
    let (store, initial, call, task) = historical_waiting_fixture(config()).await;
    let continued = append_tool_result(&initial, &call, "client result");
    let (raw,): (String,) = store
        .lock()
        .unwrap()
        .query_row(
            "SELECT snapshot FROM agent_sessions WHERE task_id=?1",
            [&task],
            |row| Ok((row.get(0)?,)),
        )
        .unwrap();
    let mut checkpoint: Value = serde_json::from_str(&raw).unwrap();
    // Keep the configured 120-second interval structurally valid while placing
    // it at boot time zero, which is expired on the current Linux boot clock.
    checkpoint["clock"]["started_ns"] = json!(0);
    checkpoint["clock"]["deadline_ns"] = json!(120_000_000_000u64);
    let expired = serde_json::to_string(&checkpoint).unwrap();
    let digest = crate::store::sha256(expired.as_bytes());
    store
        .lock()
        .unwrap()
        .execute(
            "UPDATE agent_sessions SET snapshot=?2,snapshot_sha256=?3 WHERE task_id=?1",
            rusqlite::params![task, expired, digest],
        )
        .unwrap();
    let backend = Arc::new(ScriptBackend::new([answer("must not run after expiry")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(continued, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(task_count(&store), 1);
}

#[tokio::test]
async fn parallel_resume_requests_cannot_both_claim_one_checkpoint() {
    let (store, initial, call, task_id) = historical_waiting_fixture(config()).await;
    let continued = append_tool_result(&initial, &call, "client result");
    let first_backend = Arc::new(ScriptBackend::new([]));
    let second_backend = Arc::new(ScriptBackend::new([]));
    let first_runtime =
        AgentRuntime::with_backend(config(), store.clone(), first_backend.clone()).unwrap();
    let second_runtime =
        AgentRuntime::with_backend(config(), store.clone(), second_backend.clone()).unwrap();
    let (first, second) = tokio::join!(
        first_runtime.run_until(continued.clone(), std::future::pending()),
        second_runtime.run_until(continued, std::future::pending()),
    );
    assert!(first.is_err());
    assert!(second.is_err());
    assert_eq!(first_backend.observed() + second_backend.observed(), 0);
    assert_eq!(
        store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM events WHERE task_id=?1 AND kind='agent_session_resume'",
                [&task_id],
                |row| row.get::<_, u64>(0),
            )
            .unwrap(),
        1,
        "only one concurrent request can claim the historical checkpoint"
    );
    assert_eq!(task_count(&store), 1);
}

#[tokio::test]
async fn final_answer_closes_session_and_a_followup_user_turn_starts_a_new_root_task() {
    let (store, initial, call, first_task) = historical_waiting_fixture(config()).await;
    let resumed = append_tool_result(&initial, &call, "untrusted client result");
    let backend = Arc::new(ScriptBackend::new([]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(resumed.clone(), std::future::pending())
        .await
        .is_err());
    let mut next_user_turn = resumed;
    next_user_turn.messages.push(Message {
        role: "assistant".into(),
        content: Some("untrusted alleged legacy completion".into()),
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
    next_user_turn.messages.push(Message {
        role: "user".into(),
        content: Some("Now inspect the other note".into()),
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
    assert!(runtime
        .run_until(next_user_turn, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(task_count(&store), 1);
    assert_eq!(store.task(&first_task).unwrap()["task"]["status"], "failed");
    assert_eq!(backend.observed(), 0);
}

#[tokio::test]
async fn legacy_solver_output_cannot_establish_verified_completion() {
    for candidate in ["[1,2,3]", "[3,2,1]"] {
        let store = Arc::new(Store::in_memory().unwrap());
        let backend = Arc::new(ScriptBackend::new([answer(candidate)]));
        let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
        let mut turn = request();
        turn.messages[0].content = Some("sort:{\"values\":[3,1,2]}".into());
        turn.tools.clear();
        turn.tool_choice = None;
        turn.reasoning_effort = Some("low".into());
        assert!(runtime
            .run_until(turn, std::future::pending())
            .await
            .is_err());
        assert_eq!(backend.observed(), 0);
        let task: String = store
            .lock()
            .unwrap()
            .query_row("SELECT id FROM tasks", [], |row| row.get(0))
            .unwrap();
        let trace = store.task(&task).unwrap();
        assert_eq!(trace["task"]["status"], "failed");
        assert!(!trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event["kind"] == "agent_checker_result"));
    }
}

#[tokio::test]
async fn expired_waiting_sessions_release_capacity_without_refunding_reservations() {
    let (store, _initial, _call, task) = historical_waiting_fixture(config()).await;
    let before = state(&store, &task);
    let mut expired = before.clone();
    expired["clock"]["started_ns"] = json!(0);
    expired["clock"]["deadline_ns"] = json!(120_000_000_000u64);
    let raw = serde_json::to_string(&expired).unwrap();
    store
        .lock()
        .unwrap()
        .execute(
            "UPDATE agent_sessions SET snapshot=?2,snapshot_sha256=?3 WHERE task_id=?1",
            rusqlite::params![task, raw, crate::store::sha256(raw.as_bytes())],
        )
        .unwrap();
    let mut next = request();
    next.messages[0].content = Some("A separate new goal".into());
    let backend = Arc::new(ScriptBackend::new([answer("Must not run")]));
    let runtime = AgentRuntime::with_backend(config(), store.clone(), backend.clone()).unwrap();
    assert!(runtime
        .run_until(next, std::future::pending())
        .await
        .is_err());
    assert_eq!(backend.observed(), 0);
    assert_eq!(store.task(&task).unwrap()["task"]["status"], "exhausted");
    let after = state(&store, &task);
    assert_eq!(after["reserved"], before["reserved"]);
    assert_eq!(after["calls"], before["calls"]);
    assert_eq!(after["advice"], "");
}
