use std::{process::Command, time::Duration};

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
        .env_remove("COGFABRIC_SERVER_API_KEY")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn native_candidate_startup_requires_pinned_selection_and_explicit_approval() {
    let candidate = "00000000-0000-4000-8000-000000000000@1";
    let missing_approval = run(&["--native-noesis-candidate", candidate]);
    assert!(!missing_approval.status.success());
    assert!(String::from_utf8_lossy(&missing_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let missing_current_approval =
        run(&["--native-noesis-current-selection", "noesis.solver@solver"]);
    assert!(!missing_current_approval.status.success());
    assert!(String::from_utf8_lossy(&missing_current_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let pair_missing_approval = run(&["--native-noesis-pair-current-selection"]);
    assert!(!pair_missing_approval.status.success());
    assert!(String::from_utf8_lossy(&pair_missing_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let pair_with_role_selection = run(&[
        "--native-noesis-pair-current-selection",
        "--approve-native-noesis-candidates",
        "--native-noesis-current-selection",
        "noesis.solver@solver",
    ]);
    assert!(!pair_with_role_selection.status.success());

    let missing_selection = run(&["--approve-native-noesis-candidates"]);
    assert!(!missing_selection.status.success());
    assert!(String::from_utf8_lossy(&missing_selection.stderr)
        .contains("Native Noesis loading requires"));

    let pair_home = std::env::temp_dir().join(format!(
        "cgf-pair-selection-startup-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let missing_pair_selection = Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
        .env(
            "COGFABRIC_SERVER_API_KEY",
            "0123456789abcdef0123456789abcdef",
        )
        .arg("--home")
        .arg(&pair_home)
        .args([
            "--native-noesis-pair-current-selection",
            "--approve-native-noesis-candidates",
        ])
        .output()
        .unwrap();
    assert!(!missing_pair_selection.status.success());
    assert!(String::from_utf8_lossy(&missing_pair_selection.stderr)
        .contains("No current Noesis pair candidate selection exists"));
    let _ = std::fs::remove_dir_all(pair_home);

    let praxis_candidate = run(&["--native-praxis-candidate", candidate]);
    assert!(!praxis_candidate.status.success());
    assert!(String::from_utf8_lossy(&praxis_candidate.stderr)
        .contains("approve-native-praxis-candidates"));

    let praxis_current = run(&[
        "--native-praxis-current-selection",
        "praxis.orchestration@praxis",
    ]);
    assert!(!praxis_current.status.success());
    assert!(String::from_utf8_lossy(&praxis_current.stderr)
        .contains("approve-native-praxis-candidates"));

    let missing_praxis_selection = run(&["--approve-native-praxis-candidates"]);
    assert!(!missing_praxis_selection.status.success());
    assert!(String::from_utf8_lossy(&missing_praxis_selection.stderr)
        .contains("Native Praxis loading requires"));

    let reload_without_selection = run(&[
        "--approve-native-noesis-candidates",
        "--allow-native-noesis-reload",
    ]);
    assert!(!reload_without_selection.status.success());
    assert!(String::from_utf8_lossy(&reload_without_selection.stderr)
        .contains("Native Noesis reload requires a current single-role or pair selection"));

    let reload_without_approval = run(&[
        "--native-noesis-current-selection",
        "noesis.solver@solver",
        "--allow-native-noesis-reload",
    ]);
    assert!(!reload_without_approval.status.success());
    assert!(String::from_utf8_lossy(&reload_without_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let praxis_reload_without_selection = run(&[
        "--approve-native-praxis-candidates",
        "--allow-native-praxis-reload",
    ]);
    assert!(!praxis_reload_without_selection.status.success());
    assert!(
        String::from_utf8_lossy(&praxis_reload_without_selection.stderr)
            .contains("native-praxis-current-selection")
    );

    let praxis_reload_without_approval = run(&[
        "--native-praxis-current-selection",
        "praxis.orchestration@praxis",
        "--allow-native-praxis-reload",
    ]);
    assert!(!praxis_reload_without_approval.status.success());
    assert!(
        String::from_utf8_lossy(&praxis_reload_without_approval.stderr)
            .contains("approve-native-praxis-candidates")
    );
}

#[test]
fn experimental_jev_startup_requires_artifacts_and_explicit_approval() {
    let missing_approval = run(&["--experimental-jev-artifact", "praxis=/models/praxis.json"]);
    assert!(!missing_approval.status.success());
    assert!(String::from_utf8_lossy(&missing_approval.stderr)
        .contains("approve-experimental-jev-artifacts"));

    let missing_artifact = run(&["--approve-experimental-jev-artifacts"]);
    assert!(!missing_artifact.status.success());
    assert!(String::from_utf8_lossy(&missing_artifact.stderr).contains("experimental-jev-artifact"));
}

#[tokio::test]
async fn approved_experimental_jev_pair_starts_and_serves_native_graph_inference() {
    use cogfabric::jev_model::{
        checkpoint_bytes, cpu_device, ArtifactManifest, CognitiveRole, LoadedJevArtifact,
        NoesisModel, PersistentCognitiveState, PraxisModel,
    };
    use serde_json::{json, Value};
    use std::{fs, net::TcpListener};

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = std::env::temp_dir().join(format!("cgf-native-jev-http-{nonce}"));
    fs::create_dir(&home).unwrap();
    let praxis_path = home.join("praxis.manifest.json");
    let noesis_path = home.join("noesis.manifest.json");
    let device = cpu_device();
    let praxis = PraxisModel::new(3, 8, 4, 3, &device).unwrap();
    let noesis = NoesisModel::new(2, 8, 4, &device).unwrap();
    let praxis_bytes = checkpoint_bytes(&praxis).unwrap();
    let noesis_bytes = checkpoint_bytes(&noesis).unwrap();
    let praxis_manifest =
        ArtifactManifest::for_praxis("praxis.server-fixture.v1", &praxis, 1, &praxis_bytes);
    let noesis_manifest =
        ArtifactManifest::for_noesis("noesis.server-fixture.v1", &noesis, 1, &noesis_bytes);
    fs::write(&praxis_path, praxis_manifest.to_json_bytes().unwrap()).unwrap();
    fs::write(praxis_path.with_extension("bpk"), &praxis_bytes).unwrap();
    fs::write(&noesis_path, noesis_manifest.to_json_bytes().unwrap()).unwrap();
    fs::write(noesis_path.with_extension("bpk"), &noesis_bytes).unwrap();
    let praxis_loaded = LoadedJevArtifact::load_bytes(
        &praxis_manifest.to_json_bytes().unwrap(),
        &praxis_bytes,
        CognitiveRole::Praxis,
        device.clone(),
    )
    .unwrap();
    let noesis_loaded = LoadedJevArtifact::load_bytes(
        &noesis_manifest.to_json_bytes().unwrap(),
        &noesis_bytes,
        CognitiveRole::Noesis,
        device,
    )
    .unwrap();
    let state = PersistentCognitiveState::initialize_graph(
        &praxis_loaded,
        &noesis_loaded,
        vec!["task-a".into(), "task-b".into()],
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let key = "0123456789abcdef0123456789abcdef";
    let mut child = Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
        .env("COGFABRIC_SERVER_API_KEY", key)
        .arg("--home")
        .arg(&home)
        .arg("--bind")
        .arg(address.to_string())
        .arg("--experimental-jev-artifact")
        .arg(format!("praxis={}", praxis_path.display()))
        .arg("--experimental-jev-artifact")
        .arg(format!("noesis={}", noesis_path.display()))
        .arg("--approve-experimental-jev-artifacts")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let base = format!("http://{address}");
    let client = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..100 {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if client
            .get(format!("{base}/v1/models"))
            .bearer_auth(key)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let response: Option<Value> = if ready {
        match client
            .post(format!("{base}/v1/jev/graph-step"))
            .bearer_auth(key)
            .json(&json!({
                "schema_version":1,
                "praxis_observation":[0.1,0.2,0.3],
                "noesis_observations":[0.2,0.3,0.4,-0.1],
                "entity_ids":["task-a","task-b"],
                "attention_mask":[1,1,1,1],
                "state":state,
                "stream":false
            }))
            .send()
            .await
        {
            Ok(response) => match response.error_for_status() {
                Ok(response) => response.json::<Value>().await.ok(),
                Err(_) => None,
            },
            Err(_) => None,
        }
    } else {
        None
    };
    let response = response.expect("approved Jev pair service should complete graph inference");
    assert_eq!(response["status"], "unverified");
    assert_eq!(response["verified"], false);
    assert_eq!(response["calls"], 2);
    assert_eq!(response["state"]["cycle"], 1);

    let sessions_url = format!("{base}/v1/jev/praxis-noesis-sessions");
    let session_body = json!({"schema_version":1,"entity_ids":["task-a","task-b"]});
    let unauthorized = client
        .post(&sessions_url)
        .json(&session_body)
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);
    let created = client
        .post(&sessions_url)
        .bearer_auth(key)
        .json(&session_body)
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), reqwest::StatusCode::CREATED);
    let created: Value = created.json().await.unwrap();
    let session_id = created["session"]["id"].as_str().unwrap();
    assert_eq!(created["session"]["status"], "active");
    assert_eq!(created["session"]["cycle"], 0);

    let step_url = format!("{sessions_url}/{session_id}/step");
    let step_body = json!({
        "schema_version":1,
        "expected_revision":0,
        "praxis_observation":[0.1,0.2,0.3],
        "noesis_observations":[0.2,0.3,0.4,-0.1],
        "attention_mask":[1,1,1,1]
    });
    let stepped = client
        .post(&step_url)
        .bearer_auth(key)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    let stepped_status = stepped.status();
    let stepped_body = stepped.text().await.unwrap();
    assert_eq!(stepped_status, reqwest::StatusCode::OK, "{stepped_body}");
    let stepped: Value = serde_json::from_str(&stepped_body).unwrap();
    assert_eq!(stepped["result"]["state"]["cycle"], 1);
    assert_eq!(stepped["result"]["session_revision"], 2);
    let inspected = client
        .get(format!("{sessions_url}/{session_id}"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    let inspected: Value = inspected.json().await.unwrap();
    assert_eq!(inspected["session"]["steps"], 1);
    assert_eq!(inspected["session"]["status"], "active");

    // OpenCode's correlated tool output can enter both native roles directly.
    // The endpoint consumes opaque bytes and never asks the chat provider to
    // translate the result into a natural-language prompt.
    let native_session = client
        .post(&sessions_url)
        .bearer_auth(key)
        .json(&session_body)
        .send()
        .await
        .unwrap();
    let native_session: Value = native_session.json().await.unwrap();
    let native_id = native_session["session"]["id"].as_str().unwrap();
    let native_result = client
        .post(format!("{sessions_url}/{native_id}/native-input"))
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":0,
            "attention_mask":[1,1,1,1],
            "inputs":[
                {"input_id":"goal","modality":"source_code","target":{"role":"praxis"},"provenance":{"source":"opencode","source_id":"session-1","media_type":"text/x-rust"},"payload_base64":"Zm9vKCk7"},
                {"input_id":"tool-1","modality":"structured_tool_result","target":{"role":"noesis","entity_id":"task-a"},"provenance":{"source":"opencode","source_id":"tool.execute","tool_call_id":"call_abc","media_type":"application/json"},"payload_base64":"eyJvayI6dHJ1ZX0="},
                {"input_id":"tool-2","modality":"compiler_diagnostics","target":{"role":"noesis","entity_id":"task-b"},"provenance":{"source":"compiler","source_id":"rustc-fixture","tool_call_id":"call_abc","media_type":"application/octet-stream"},"payload_base64":"cnVzdGM6IG5vIGVycm9ycyI="}
            ]
        }))
        .send()
        .await
        .unwrap();
    let native_status = native_result.status();
    let native_body = native_result.text().await.unwrap();
    assert_eq!(native_status, reqwest::StatusCode::OK, "{native_body}");
    let native_result: Value = serde_json::from_str(&native_body).unwrap();
    assert_eq!(native_result["result"]["result"]["state"]["cycle"], 1);
    assert_eq!(native_result["result"]["provider_calls"], 0);
    assert_eq!(native_result["result"]["llm_calls"], 0);
    assert_eq!(native_result["result"]["learned_encoder"], false);
    assert_eq!(
        native_result["result"]["inputs"][1]["modality"],
        "structured_tool_result"
    );
    assert_eq!(
        native_result["result"]["inputs"][1]["provenance"]["tool_call_id"],
        "call_abc"
    );

    let failed_session = client
        .post(&sessions_url)
        .bearer_auth(key)
        .json(&session_body)
        .send()
        .await
        .unwrap();
    let failed_session: Value = failed_session.json().await.unwrap();
    let failed_id = failed_session["session"]["id"].as_str().unwrap();
    let failed_step = client
        .post(format!("{sessions_url}/{failed_id}/step"))
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":0,
            "praxis_observation":[0.1,0.2,0.3],
            "noesis_observations":[0.1],
            "attention_mask":[1,1,1,1]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(failed_step.status(), reqwest::StatusCode::CONFLICT);
    let interrupted = client
        .get(format!("{sessions_url}/{failed_id}"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    let interrupted: Value = interrupted.json().await.unwrap();
    assert_eq!(interrupted["session"]["status"], "interrupted");
    assert_eq!(interrupted["session"]["revision"], 1);
    let unconfirmed = client
        .post(format!("{sessions_url}/{failed_id}/recover"))
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":1,
            "operator_confirm_no_external_effects":false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unconfirmed.status(), reqwest::StatusCode::BAD_REQUEST);
    let recovered = client
        .post(format!("{sessions_url}/{failed_id}/recover"))
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":1,
            "operator_confirm_no_external_effects":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(recovered.status(), reqwest::StatusCode::OK);
    let recovered: Value = recovered.json().await.unwrap();
    assert_eq!(recovered["session"]["status"], "active");
    assert_eq!(recovered["session"]["revision"], 2);

    let closed = client
        .post(format!("{sessions_url}/{failed_id}/close"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);
    let after_close = client
        .post(format!("{sessions_url}/{failed_id}/step"))
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":2,
            "praxis_observation":[0.1,0.2,0.3],
            "noesis_observations":[0.2,0.3,0.4,-0.1],
            "attention_mask":[1,1,1,1]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(after_close.status(), reqwest::StatusCode::CONFLICT);

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&home);
}
