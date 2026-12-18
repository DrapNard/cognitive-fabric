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

    let developer_reload_without_selection = run(&["--allow-native-joint-developer-reload"]);
    assert!(!developer_reload_without_selection.status.success());
    assert!(
        String::from_utf8_lossy(&developer_reload_without_selection.stderr)
            .contains("native-joint-developer-current-selection")
    );

    let developer_reload_without_approval = run(&[
        "--native-joint-developer-current-selection",
        "--allow-native-joint-developer-reload",
    ]);
    assert!(!developer_reload_without_approval.status.success());
    assert!(
        String::from_utf8_lossy(&developer_reload_without_approval.stderr)
            .contains("approve-native-joint-developer-candidate")
    );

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
    use cogfabric_jev_model::{
        modality_encoder::training::{
            train_fixture as train_encoder_fixture, ModalityEncoderTrainingConfig,
        },
        native_decoder::{encode_native_decoder_artifact, NativeByteDecoder},
        RuntimeDevice,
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
    let train_encoder = |artifact: &str, modality: &str, width: usize| {
        train_encoder_fixture(
            ModalityEncoderTrainingConfig {
                artifact_id: artifact.into(),
                modality: modality.into(),
                output_width: width,
                embedding_width: 8,
                hidden_width: 16,
                max_sequence_length: 16,
                micro_batch_size: 1,
                updates: 1,
                learning_rate: 0.01,
                seed: 1,
            },
            &[b"fixture input one".to_vec(), b"fixture input two".to_vec()],
            &[vec![0.1; width], vec![-0.1; width]],
            RuntimeDevice::flex().autodiff(),
        )
        .unwrap()
    };
    let source_encoder = home.join("source-code.bundle");
    let tokens_encoder = home.join("tokens.bundle");
    let structured_two_encoder = home.join("structured-tool-result-2.bundle");
    let structured_three_encoder = home.join("structured-tool-result-3.bundle");
    let diagnostics_encoder = home.join("compiler-diagnostics.bundle");
    fs::write(
        &source_encoder,
        train_encoder("fixture.source", "source_code", 3),
    )
    .unwrap();
    fs::write(
        &tokens_encoder,
        train_encoder("fixture.tokens", "tokens", 3),
    )
    .unwrap();
    fs::write(
        &structured_two_encoder,
        train_encoder("fixture.tool.2", "structured_tool_result", 2),
    )
    .unwrap();
    fs::write(
        &structured_three_encoder,
        train_encoder("fixture.tool.3", "structured_tool_result", 3),
    )
    .unwrap();
    fs::write(
        &diagnostics_encoder,
        train_encoder("fixture.diagnostics", "compiler_diagnostics", 2),
    )
    .unwrap();
    let praxis = PraxisModel::new(3, 8, 4, 3, &device).unwrap();
    let noesis = NoesisModel::new(2, 8, 4, &device).unwrap();
    let praxis_bytes = checkpoint_bytes(&praxis).unwrap();
    let noesis_bytes = checkpoint_bytes(&noesis).unwrap();
    let praxis_manifest =
        ArtifactManifest::for_praxis("praxis.server-fixture.v1", &praxis, 1, &praxis_bytes);
    let noesis_manifest =
        ArtifactManifest::for_noesis("noesis.server-fixture.v1", &noesis, 1, &noesis_bytes);
    let decoder_path = home.join("native-decoder.manifest.json");
    let decoder = NativeByteDecoder::new(21, 8, 4, &device).unwrap();
    let (decoder_manifest, decoder_checkpoint) =
        encode_native_decoder_artifact("native.decoder.server-fixture", 1, 1, &decoder).unwrap();
    fs::write(&decoder_path, decoder_manifest).unwrap();
    fs::write(decoder_path.with_extension("bpk"), decoder_checkpoint).unwrap();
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
    let run_native_opencode = std::env::var("CGF_TEST_NATIVE_OPENCODE").as_deref() == Ok("1");
    if run_native_opencode {
        let server_config = cogfabric::config::Config {
            api_base: "http://127.0.0.1:9/v1".into(),
            ..Default::default()
        };
        // The server-level guard is the native-only boundary. Keep the
        // generic agent config unchanged to verify OpenCode does not depend
        // on the legacy typed-worker setting.
        fs::write(
            home.join("config.json"),
            serde_json::to_vec_pretty(&server_config).unwrap(),
        )
        .unwrap();
    }
    let mut server_command = Command::new(env!("CARGO_BIN_EXE_cogfabric-server"));
    server_command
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
        .arg("--native-decoder-artifact")
        .arg(&decoder_path)
        .arg("--approve-native-decoder-artifact")
        .arg("--native-encoder-artifact")
        .arg(format!("source_code={}", source_encoder.display()))
        .arg("--native-encoder-artifact")
        .arg(format!("tokens={}", tokens_encoder.display()))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "structured_tool_result={}",
            structured_two_encoder.display()
        ))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "structured_tool_result={}",
            structured_three_encoder.display()
        ))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "compiler_diagnostics={}",
            diagnostics_encoder.display()
        ))
        .arg("--approve-native-encoder-artifacts");
    if run_native_opencode {
        server_command.arg("--native-pipeline-only");
        server_command.env("CGF_NATIVE_TOOL_TRACE", "1");
    }
    if std::env::var("CGF_TEST_NATIVE_CUDA").as_deref() == Ok("1") {
        server_command.args(["--native-device", "cuda", "--cuda-device", "0"]);
    }
    let server_stderr = if run_native_opencode {
        std::process::Stdio::from(fs::File::create(home.join("native-server.trace.log")).unwrap())
    } else {
        std::process::Stdio::null()
    };
    let mut child = server_command
        .stdout(std::process::Stdio::null())
        .stderr(server_stderr)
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
    assert_eq!(native_result["result"]["learned_encoder"], true);
    assert_eq!(
        native_result["result"]["inputs"][1]["modality"],
        "structured_tool_result"
    );
    assert_eq!(
        native_result["result"]["inputs"][1]["provenance"]["tool_call_id"],
        "call_abc"
    );

    let chat_url = format!("{base}/v1/chat/completions");
    let read_sse = |text: &str| {
        text.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .filter_map(|data| serde_json::from_str::<Value>(data).ok())
            .collect::<Vec<_>>()
    };
    let code_stream = client
        .post(&chat_url)
        .bearer_auth(key)
        .json(&json!({
            "model":"cogfabric-agent",
            "messages":[{"role":"user","modality":"source_code","content":"fn main() {}"}],
            "native_output":"code",
            "max_tokens":8,
            "stream":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(code_stream.status(), reqwest::StatusCode::OK);
    let code_chunks = read_sse(&code_stream.text().await.unwrap());
    assert!(
        !code_chunks.iter().any(|chunk| chunk["error"].is_object()),
        "native source-code generation stream errored: {code_chunks:?}"
    );
    let native_session_id = code_chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["delta"]["native_session_id"].as_str())
        .expect("native SSE exposes its durable session ID")
        .to_owned();
    assert_eq!(
        code_chunks
            .iter()
            .find(|chunk| chunk["choices"][0]["delta"]["native_calls"].is_object())
            .unwrap()["choices"][0]["delta"]["native_calls"]["llm_calls"],
        0
    );
    let generated_code = code_chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect::<String>();
    assert!(
        !generated_code.is_empty(),
        "native decoder streamed code bytes"
    );
    assert!(
        code_chunks
            .iter()
            .filter(|chunk| chunk["choices"][0]["delta"]["content"].is_string())
            .count()
            > 1
    );

    let replayed_code = client
        .post(&chat_url)
        .bearer_auth(key)
        .json(&json!({
            "model":"cogfabric-agent",
            "native_session_id":native_session_id,
            "messages":[{"role":"user","modality":"source_code","content":"fn main() {}"}],
            "native_output":"code",
            "max_tokens":8,
            "stream":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(replayed_code.status(), reqwest::StatusCode::OK);
    let replayed_code_chunks = read_sse(&replayed_code.text().await.unwrap());
    let replayed_code_text = replayed_code_chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect::<String>();
    assert_eq!(
        replayed_code_text, generated_code,
        "native code replay stream: {replayed_code_chunks:?}"
    );
    assert!(replayed_code_chunks
        .iter()
        .any(|chunk| chunk["choices"][0]["finish_reason"] == "stop"));

    let tool_schema = json!({
        "type":"object",
        "properties":{"query":{"type":"string","minLength":1}},
        "required":["query"],
        "additionalProperties":false
    });
    let tool_response = client
        .post(&chat_url)
        .bearer_auth(key)
        .json(&json!({
            "model":"cogfabric-agent",
            "messages":[
                {"role":"user","modality":"source_code","content":"fn main() {}"},
                {"role":"assistant","content":generated_code},
                {"role":"user","modality":"source_code","content":"Run the test suite"}
            ],
            "tools":[{"type":"function","function":{"name":"run_tests","description":"Run the project tests","parameters":tool_schema}}],
            "tool_choice":"required",
            "max_tokens":32,
            "stream":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(tool_response.status(), reqwest::StatusCode::OK);
    let tool_chunks = read_sse(&tool_response.text().await.unwrap());
    let tool_session_id = tool_chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["delta"]["native_session_id"].as_str())
        .expect("OpenCode-compatible tool turn returns its durable native session ID")
        .to_owned();
    let tool_call_id = tool_chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"][0]["id"].as_str())
        .unwrap_or_else(|| {
            panic!("native decoder streams an OpenAI tool-call identity: {tool_chunks:?}")
        })
        .to_owned();
    let arguments = tool_chunks
        .iter()
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str()
        })
        .collect::<String>();
    let arguments_value: Value = serde_json::from_str(&arguments).unwrap();
    assert!(arguments_value["query"]
        .as_str()
        .is_some_and(|query| !query.is_empty()));
    assert_eq!(arguments_value.as_object().unwrap().len(), 1);
    assert!(tool_chunks
        .iter()
        .any(|chunk| chunk["choices"][0]["finish_reason"] == "tool_calls"));
    assert_eq!(
        tool_chunks
            .iter()
            .find(|chunk| chunk["choices"][0]["delta"]["native_calls"].is_object())
            .unwrap()["choices"][0]["delta"]["native_calls"]["provider_calls"],
        0
    );

    let replayed_tool = client
        .post(&chat_url)
        .bearer_auth(key)
        .json(&json!({
            "model":"cogfabric-agent",
            "native_session_id":tool_session_id,
            "messages":[
                {"role":"user","modality":"source_code","content":"fn main() {}"},
                {"role":"assistant","content":generated_code},
                {"role":"user","modality":"source_code","content":"Run the test suite"}
            ],
            "tools":[{"type":"function","function":{"name":"run_tests","description":"Run the project tests","parameters":tool_schema}}],
            "tool_choice":"required",
            "max_tokens":32,
            "stream":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(replayed_tool.status(), reqwest::StatusCode::OK);
    let replayed_tool_chunks = read_sse(&replayed_tool.text().await.unwrap());
    let replayed_tool_id = replayed_tool_chunks
        .iter()
        .find_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"][0]["id"].as_str())
        .expect("a replayed streamed tool call retains its ID");
    let replayed_tool_arguments = replayed_tool_chunks
        .iter()
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str()
        })
        .collect::<String>();
    assert_eq!(replayed_tool_id, tool_call_id);
    assert_eq!(replayed_tool_arguments, arguments);
    assert!(replayed_tool_chunks
        .iter()
        .any(|chunk| chunk["choices"][0]["finish_reason"] == "tool_calls"));

    let continued = client
        .post(&chat_url)
        .bearer_auth(key)
        .json(&json!({
            "model":"cogfabric-agent",
            "messages":[
                {"role":"user","modality":"source_code","content":"fn main() {}"},
                {"role":"assistant","content":generated_code},
                {"role":"user","modality":"source_code","content":"Run the test suite"},
                {"role":"assistant","content":null,"tool_calls":[{"id":tool_call_id,"type":"function","function":{"name":"run_tests","arguments":arguments}}]},
                {"role":"tool","tool_call_id":tool_call_id,"content":"{\"exit_code\":0,\"stdout\":\"tests passed\"}"}
            ],
            "max_tokens":8,
            "stream":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(continued.status(), reqwest::StatusCode::OK);
    let continuation_chunks = read_sse(&continued.text().await.unwrap());
    assert!(
        continuation_chunks
            .iter()
            .any(|chunk| chunk["choices"][0]["delta"]["native_calls"]["llm_calls"] == 0),
        "native tool-result continuation did not start: {continuation_chunks:?}"
    );
    assert!(!continuation_chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect::<String>()
        .is_empty());
    assert!(
        continuation_chunks
            .iter()
            .any(|chunk| chunk["choices"][0]["finish_reason"] == "stop"),
        "native tool-result continuation did not finish cleanly: {continuation_chunks:?}"
    );

    let retained = client
        .get(format!(
            "{sessions_url}/{tool_session_id}/data?from_cycle=1&limit=64"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    let retained: Value = retained.json().await.unwrap();
    assert!(retained["records"]
        .as_array()
        .unwrap()
        .iter()
        .any(|record| record["metadata"]["provenance"]["tool_call_id"] == tool_call_id));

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

    // A second server process must not recover a session while another process
    // owns its native inference lease. Once that process owner releases the
    // flock, the authenticated recovery route may perform the explicit replay.
    let session_store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let owned_session = session_store
        .inspect_jev_pair_session(&native_session_id)
        .unwrap();
    let session_lease = session_store
        .acquire_native_session_runtime_lease()
        .unwrap();
    let claimed = session_store
        .claim_jev_pair_session(
            &native_session_id,
            owned_session.revision,
            &owned_session.identity,
        )
        .unwrap();
    let second_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let second_address = second_listener.local_addr().unwrap();
    drop(second_listener);
    let mut second_command = Command::new(env!("CARGO_BIN_EXE_cogfabric-server"));
    second_command
        .env("COGFABRIC_SERVER_API_KEY", key)
        .arg("--home")
        .arg(&home)
        .arg("--bind")
        .arg(second_address.to_string())
        .arg("--experimental-jev-artifact")
        .arg(format!("praxis={}", praxis_path.display()))
        .arg("--experimental-jev-artifact")
        .arg(format!("noesis={}", noesis_path.display()))
        .arg("--approve-experimental-jev-artifacts")
        .arg("--native-decoder-artifact")
        .arg(&decoder_path)
        .arg("--approve-native-decoder-artifact")
        .arg("--native-encoder-artifact")
        .arg(format!("source_code={}", source_encoder.display()))
        .arg("--native-encoder-artifact")
        .arg(format!("tokens={}", tokens_encoder.display()))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "structured_tool_result={}",
            structured_two_encoder.display()
        ))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "structured_tool_result={}",
            structured_three_encoder.display()
        ))
        .arg("--native-encoder-artifact")
        .arg(format!(
            "compiler_diagnostics={}",
            diagnostics_encoder.display()
        ))
        .arg("--approve-native-encoder-artifacts");
    if run_native_opencode {
        second_command.arg("--native-pipeline-only");
    }
    let mut second_server = second_command
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let second_base = format!("http://{second_address}");
    let mut second_ready = false;
    for _ in 0..100 {
        if second_server.try_wait().unwrap().is_some() {
            break;
        }
        if client
            .get(format!("{second_base}/v1/models"))
            .bearer_auth(key)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            second_ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        second_ready,
        "second server did not start on the shared home"
    );
    let recovery_url =
        format!("{second_base}/v1/jev/praxis-noesis-sessions/{native_session_id}/recover");
    let denied_recovery = client
        .post(&recovery_url)
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":claimed.revision,
            "operator_confirm_no_external_effects":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(denied_recovery.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        session_store
            .inspect_jev_pair_session(&native_session_id)
            .unwrap()
            .status,
        "running"
    );
    drop(session_lease);
    let recovered_by_second = client
        .post(&recovery_url)
        .bearer_auth(key)
        .json(&json!({
            "schema_version":1,
            "expected_revision":claimed.revision,
            "operator_confirm_no_external_effects":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(recovered_by_second.status(), reqwest::StatusCode::OK);
    let recovered_by_second: Value = recovered_by_second.json().await.unwrap();
    assert_eq!(recovered_by_second["session"]["status"], "active");
    let second_session_data = client
        .get(format!(
            "{second_base}/v1/jev/praxis-noesis-sessions/{native_session_id}/data?from_cycle=1&limit=64"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    let second_session_data: Value = second_session_data.json().await.unwrap();
    assert!(second_session_data["records"]
        .as_array()
        .unwrap()
        .iter()
        .any(|record| record["kind"] == "generation" && record["payload_base64"].is_string()));
    let _ = second_server.kill();
    let _ = second_server.wait();
    drop(session_store);

    // Opt in to a real installed OpenCode v2.2+ MCP round trip. The server's
    // configured inference endpoint is deliberately unreachable; native-only
    // startup encodes plain OpenAI-compatible messages as token inputs and
    // serves them through the native decoder without provider fallback.
    if run_native_opencode {
        let provider_only = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(key)
            .json(&json!({
                "model":"cogfabric-agent",
                "messages":[{"role":"user","content":"Explain what a compiler does."}],
                "max_tokens":16,
                "stream":false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(provider_only.status(), reqwest::StatusCode::OK);
        let provider_only: Value = provider_only.json().await.unwrap();
        assert_eq!(provider_only["native_calls"]["provider_calls"], 0);
        assert_eq!(provider_only["native_calls"]["llm_calls"], 0);
        let warmup_session = provider_only["native_session_id"].as_str().unwrap();
        let warmup_data = client
            .get(format!(
                "{base}/v1/jev/praxis-noesis-sessions/{warmup_session}/data?from_cycle=0&limit=64"
            ))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(warmup_data.status(), reqwest::StatusCode::OK);
        let warmup_data: Value = warmup_data.json().await.unwrap();
        assert!(warmup_data["records"]
            .as_array()
            .unwrap()
            .iter()
            .any(|record| {
                record["kind"] == "input" && record["metadata"]["modality"] == "tokens"
            }));

        let opencode = std::env::var_os("OPENCODE_BIN").unwrap_or_else(|| "opencode".into());
        let version = Command::new(&opencode).arg("--version").output().unwrap();
        assert!(version.status.success(), "installed OpenCode is required");
        let version_text = String::from_utf8_lossy(&version.stdout);
        assert!(
            version_text.contains("2."),
            "expected OpenCode v2: {version_text}"
        );

        let work = home.join("opencode-work");
        fs::create_dir_all(&work).unwrap();
        for dir in ["home", "data", "config", "cache", "state"] {
            fs::create_dir_all(home.join("opencode").join(dir)).unwrap();
        }
        let mcp_server = home.join("fixture-mcp.py");
        fs::write(
            &mcp_server,
            r#"import json,sys
for line in sys.stdin:
 request=json.loads(line)
 method=request.get("method")
 result=None
 if method == "initialize":
  result={"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"fixture","version":"1"}}
 elif method == "tools/list":
                result={"tools":[{"name":"lookup","description":"Return a correlated fixture value","inputSchema":{"type":"object","properties":{"query":{"type":"string","enum":["native-roundtrip"]}},"required":["query"],"additionalProperties":False}}]}
 elif method == "tools/call":
  query=request["params"]["arguments"]["query"]
  result={"content":[{"type":"text","text":"MCP_RESULT:"+query}],"isError":False}
 if "id" in request:
  sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result})+"\n")
  sys.stdout.flush()
"#,
        )
        .unwrap();
        let opencode_config = json!({
            "model":"cogfabric/cogfabric-agent",
            "providers":{"cogfabric":{
                "name":"Native-only fixture",
                "package":"@opencode/ai/providers/openai-compatible",
                "settings":{"baseURL":format!("{base}/v1")},
                "env":["COGFABRIC_SERVER_API_KEY"],
                "models":{"cogfabric-agent":{
                    "capabilities":{"tools":true,"input":["text"],"output":["text"]},
                    "limit":{"context":32768,"output":1024}
                }}
            }},
            "agents":{"native-test":{
                "mode":"primary",
                "system":"Call the fixture lookup MCP tool exactly once with query native-roundtrip, then report its result.",
                "steps":3,
                "permissions":[
                    {"action":"*","resource":"*","effect":"deny"},
                    {"action":"fixture_lookup","resource":"*","effect":"allow"}
                ]
            }},
            "mcp":{"servers":{"fixture":{
                "type":"local",
                "command":["python3",mcp_server.display().to_string()],
                "enabled":true,
                "codemode":false
            }}},
            "compaction":{"auto":false}
        });
        fs::write(
            work.join("opencode.json"),
            serde_json::to_vec_pretty(&opencode_config).unwrap(),
        )
        .unwrap();
        let stdout_path = home.join("opencode.stdout");
        let stderr_path = home.join("opencode.stderr");
        let stdout = fs::File::create(&stdout_path).unwrap();
        let stderr = fs::File::create(&stderr_path).unwrap();
        let isolated = home.join("opencode");
        let mut opencode_child = Command::new(&opencode)
            .current_dir(&work)
            .args([
                "run",
                "--standalone",
                "--print-logs",
                "--agent",
                "native-test",
                "--model",
                "cogfabric/cogfabric-agent",
                "--title",
                "Native pipeline fixture",
                "--format",
                "json",
                "fn main() {}\nCall the fixture_lookup tool exactly once with query native-roundtrip, then report its result.",
            ])
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", isolated.join("home"))
            .env("XDG_DATA_HOME", isolated.join("data"))
            .env("XDG_CONFIG_HOME", isolated.join("config"))
            .env("XDG_CACHE_HOME", isolated.join("cache"))
            .env("XDG_STATE_HOME", isolated.join("state"))
            .env("COGFABRIC_SERVER_API_KEY", key)
            .env("NO_COLOR", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(stdout))
            .stderr(std::process::Stdio::from(stderr))
            .spawn()
            .expect("installed OpenCode v2.2+ should launch");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
        let status = loop {
            if let Some(status) = opencode_child.try_wait().unwrap() {
                break Some(status);
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = opencode_child.kill();
                let _ = opencode_child.wait();
                break None;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let output = fs::read_to_string(&stdout_path).unwrap_or_default();
        let errors = fs::read_to_string(&stderr_path).unwrap_or_default();
        assert!(
            status.is_some_and(|status| status.success()),
            "native OpenCode run failed/timed out. stdout: {output}\nstderr: {errors}"
        );
        let events: Vec<Value> = output
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect();
        let tool_event = events
            .iter()
            .find(|event| event["type"] == "tool_use")
            .unwrap_or_else(|| panic!("OpenCode did not stream a tool call: {output}\n{errors}"));
        assert_eq!(tool_event["part"]["tool"], "fixture_lookup");
        assert_eq!(tool_event["part"]["state"]["status"], "completed");
        assert!(tool_event["part"]["state"]["output"]
            .as_str()
            .is_some_and(|result| result.contains("MCP_RESULT:native-roundtrip")));
        assert!(events.iter().any(|event| event["type"] == "text"));
        assert!(events.iter().any(|event| event["type"] == "step_finish"));

        // A second stream is cancelled after OpenCode starts consuming it.
        // SIGINT exercises the installed client's normal disconnect path.
        let cancel_stdout_path = home.join("opencode-cancel.stdout");
        let cancel_out = fs::File::create(&cancel_stdout_path).unwrap();
        let cancel_err = fs::File::create(home.join("opencode-cancel.stderr")).unwrap();
        let mut cancelling = Command::new(&opencode)
            .current_dir(&work)
            .args([
                "run",
                "--standalone",
                "--agent",
                "native-test",
                "--model",
                "cogfabric/cogfabric-agent",
                "--title",
                "Native pipeline cancellation",
                "--format",
                "json",
                "Use the fixture lookup MCP tool for query cancel-me, then report the result.",
            ])
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", isolated.join("home"))
            .env("XDG_DATA_HOME", isolated.join("data"))
            .env("XDG_CONFIG_HOME", isolated.join("config"))
            .env("XDG_CACHE_HOME", isolated.join("cache"))
            .env("XDG_STATE_HOME", isolated.join("state"))
            .env("COGFABRIC_SERVER_API_KEY", key)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(cancel_out))
            .stderr(std::process::Stdio::from(cancel_err))
            .spawn()
            .unwrap();
        let cancel_stream_deadline = tokio::time::Instant::now() + Duration::from_secs(8);
        loop {
            let started = fs::read_to_string(&cancel_stdout_path)
                .unwrap_or_default()
                .contains("\"type\":\"step_start\"");
            if started || tokio::time::Instant::now() >= cancel_stream_deadline {
                break;
            }
            if cancelling.try_wait().unwrap().is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            cancelling.try_wait().unwrap().is_none(),
            "OpenCode cancellation fixture completed before a stream started"
        );
        assert!(
            fs::read_to_string(&cancel_stdout_path)
                .unwrap_or_default()
                .contains("\"type\":\"step_start\""),
            "OpenCode cancellation fixture did not enter a streamed step"
        );
        #[cfg(unix)]
        {
            let signal = Command::new("kill")
                .args(["-INT", &cancelling.id().to_string()])
                .status();
            assert!(
                signal.is_ok_and(|status| status.success()),
                "could not deliver SIGINT to OpenCode"
            );
        }
        let cancel_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while cancelling.try_wait().unwrap().is_none()
            && tokio::time::Instant::now() < cancel_deadline
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if cancelling.try_wait().unwrap().is_none() {
            let _ = cancelling.kill();
        }
        let cancelled_status = cancelling.wait().unwrap();
        assert!(
            !cancelled_status.success(),
            "OpenCode unexpectedly completed successfully after SIGINT cancellation"
        );
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(&home);
        return;
    }

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&home);
}
