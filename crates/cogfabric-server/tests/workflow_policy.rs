use axum::{extract::State, routing::post, Json, Router};
use cogfabric::{config::Config, store::Store};
use serde_json::{json, Value};
use std::{
    future::IntoFuture,
    os::unix::fs::DirBuilderExt,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

const KEY: &str = "workflow-policy-server-fixture-key-1234567890";
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct Owned(Child);
impl Drop for Owned {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn inference(State(calls): State<Arc<AtomicUsize>>, Json(_): Json<Value>) -> Json<Value> {
    calls.fetch_add(1, Ordering::SeqCst);
    Json(json!({
        "model":"language-fixture/v1",
        "choices":[{"message":{"role":"assistant","content":"Language Interface response"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":1,"completion_tokens":1}
    }))
}

#[tokio::test]
async fn workflow_and_collective_settings_do_not_authorize_cognitive_llm_calls() {
    let directory = std::env::temp_dir().join(format!(
        "fabric-http-language-boundary-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&directory)
        .unwrap();
    let home = directory.join("state");
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&home)
        .unwrap();

    let provider_calls = Arc::new(AtomicUsize::new(0));
    let provider_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let provider_address = provider_listener.local_addr().unwrap();
    let provider = tokio::spawn(
        axum::serve(
            provider_listener,
            Router::new()
                .route("/v1/chat/completions", post(inference))
                .with_state(provider_calls.clone()),
        )
        .into_future(),
    );
    let config = Config {
        home: home.clone(),
        backend: "openai-local".into(),
        model: "workflow-policy-fixture".into(),
        api_base: format!("http://{provider_address}/v1"),
        inference_auth_scope: Some(format!("http://{provider_address}/v1")),
        interpret_goals: false,
        max_calls: 6,
        timeout_seconds: 5,
        max_wall_seconds: 30,
        ..Config::default()
    };
    config.save().unwrap();
    let store = Store::open(&config.db()).unwrap();
    cogfabric::store::bootstrap(&store).unwrap();
    drop(store);

    let reserve = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = reserve.local_addr().unwrap();
    drop(reserve);
    let mut server = Owned(
        Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
            .arg("--home")
            .arg(&home)
            .arg("--bind")
            .arg(address.to_string())
            .env_clear()
            .env("COGFABRIC_SERVER_API_KEY", KEY)
            .env("COGFABRIC_INFERENCE_API_KEY", "upstream-fixture-key")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let base = format!("http://{address}");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if client
                .get(format!("{base}/v1/models"))
                .bearer_auth(KEY)
                .send()
                .await
                .is_ok()
            {
                break;
            }
            assert!(server.0.try_wait().unwrap().is_none());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();

    let cognitive = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({
            "model":"cogfabric-deep",
            "messages":[{"role":"user","content":"sort:{\"values\":[3,1,2]}"}]
        }))
        .send()
        .await
        .unwrap();
    let cognitive_status = cognitive.status();
    let cognitive_body: Value = cognitive.json().await.unwrap();
    assert!(cognitive_status.is_server_error(), "body={cognitive_body}");
    assert_eq!(provider_calls.load(Ordering::SeqCst), 0);

    let language: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({
            "model":"cogfabric-agent",
            "messages":[{"role":"user","content":"Say hello."}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        language["choices"][0]["message"]["content"],
        "Language Interface response"
    );
    assert_eq!(provider_calls.load(Ordering::SeqCst), 1);

    let language_id = language["id"]
        .as_str()
        .unwrap()
        .strip_prefix("chatcmpl-")
        .unwrap();
    let store = Store::open(&config.db()).unwrap();
    let trace = store.task(language_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    assert!(events.iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "interface"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == true
    }));
    assert!(!events.iter().any(|event| {
        matches!(
            event["source"].as_str(),
            Some("praxis" | "planner" | "explorer" | "solver" | "noesis")
        ) && event["kind"] == "agent_result"
    }));

    provider.abort();
    let _ = provider.await;
    drop(server);
    drop(store);
    std::fs::remove_dir_all(directory).unwrap();
}
