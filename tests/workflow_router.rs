use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::{Engine, ExecutionProfile},
    routing::{
        empirical::{Evidence, EvidenceRouter, Measurement, Pair, Study, Thresholds},
        Descriptor, ExpertRouter, Request, TagRouter, WorkflowCandidate, WorkflowDiscoveryRequest,
        WorkflowRequest,
    },
    store::Store,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

const QUERY: &str = r#"sort:{"values":[3,1,2]}"#;

fn request() -> WorkflowRequest {
    WorkflowRequest {
        mode: "deep".into(),
        criterion: Some("integer_sort/v1".into()),
        configuration_sha256: "a".repeat(64),
        role_prompts_sha256: "b".repeat(64),
        runtime_sources_sha256: "c".repeat(64),
        evidence_sha256: "e".repeat(64),
        remaining_calls: 6,
        remaining_output_tokens: 3000,
        remaining_prompt_bytes: 30000,
        remaining_tool_calls: 4,
        remaining_ms: 10000,
        main_prompt_bytes: 200,
        candidates: vec![WorkflowCandidate {
            id: "sort.advice".into(),
            version: "1.0.0".into(),
            snapshot_sha256: "d".repeat(64),
            required_calls: 1,
            required_output_tokens: 192,
        }],
    }
}

fn evidence(request: &WorkflowRequest) -> Evidence {
    let candidate = &request.candidates[0];
    let sample = |verified, extra| Measurement {
        task_id: uuid::Uuid::new_v4().to_string(),
        verified,
        model_calls: 1 + u32::from(extra),
        reserved_output_tokens: 384 + if extra { 192 } else { 0 },
        prompt_bytes: 100 + if extra { 100 } else { 0 },
        tool_calls: 0,
        elapsed_ms: 10 + if extra { 10 } else { 0 },
    };
    Evidence {
        format_version: 1,
        mode: request.mode.clone(),
        criterion: request.criterion.clone().unwrap(),
        configuration_sha256: request.configuration_sha256.clone(),
        role_prompts_sha256: request.role_prompts_sha256.clone(),
        runtime_sources_sha256: request.runtime_sources_sha256.clone(),
        pinned_evidence_sha256: request.evidence_sha256.clone(),
        dataset_sha256: "f".repeat(64),
        source: "Synthetic paired fixture; no real utility evidence".into(),
        license: "CC0-1.0".into(),
        reviewer: "fixture.reviewer".into(),
        held_out_operator_attested: true,
        independent_outcomes_operator_attested: true,
        includes_failed_attempts_operator_attested: true,
        studies: vec![Study {
            workflow_id: candidate.id.clone(),
            workflow_version: candidate.version.clone(),
            workflow_sha256: candidate.snapshot_sha256.clone(),
            pairs: (0..4)
                .map(|index| Pair {
                    case_sha256: cogfabric::store::sha256(format!("case-{index}").as_bytes()),
                    baseline: sample(index == 3, false),
                    expert: sample(index < 3, true),
                })
                .collect(),
        }],
    }
}

fn thresholds(extra_tokens: u64) -> Thresholds {
    Thresholds {
        format_version: 1,
        min_pairs: 4,
        min_net_successes: 2,
        min_net_gain_per_mille: 500,
        max_extra_output_tokens_per_net_success: extra_tokens,
        main_solver_reserve_ms: 100,
    }
}

#[test]
fn evidence_router_admits_only_the_reviewed_resource_threshold() {
    let request = request();
    let evidence = evidence(&request);
    let allow = EvidenceRouter::from_json(&serde_json::to_vec(&evidence).unwrap(), thresholds(384))
        .unwrap();
    let decline =
        EvidenceRouter::from_json(&serde_json::to_vec(&evidence).unwrap(), thresholds(383))
            .unwrap();
    assert_eq!(allow.rank_workflows(&request).unwrap(), vec!["sort.advice"]);
    assert!(decline.rank_workflows(&request).unwrap().is_empty());
    assert_eq!(allow.summary()["permissions_granted"], false);
}

#[test]
fn workflow_study_cli_evaluates_without_installing_policy_or_creating_home() {
    let root = std::env::temp_dir().join(format!("fabric-workflow-study-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&root).unwrap();
    let home = root.join("unused-home");
    let study = root.join("study.json");
    let limits = root.join("thresholds.json");
    std::fs::write(&study, serde_json::to_vec(&evidence(&request())).unwrap()).unwrap();
    std::fs::write(&limits, serde_json::to_vec(&thresholds(384)).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .arg("workflow-study-evaluate")
        .arg(&study)
        .arg("--thresholds")
        .arg(&limits)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["installed"], false);
    assert_eq!(report["permissions_granted"], false);
    assert!(!home.exists());
    std::fs::remove_dir_all(root).unwrap();
}

struct CountCalls(AtomicUsize);
impl InferenceBackend for CountCalls {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("legacy reasoning LLM route was invoked") })
    }
}

struct CountingRouter(AtomicUsize);
impl ExpertRouter for CountingRouter {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "fixture.router".into(),
            version: "1.0.0".into(),
        }
    }
    fn select(&self, request: Request<'_>) -> Result<Vec<String>> {
        TagRouter.select(request)
    }
    fn rank_workflows(&self, _: &WorkflowRequest) -> Result<Vec<String>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(vec!["sort.advice".into()])
    }
}

struct DiscoveryRouter {
    candidates_seen: Arc<Mutex<Vec<String>>>,
}
impl ExpertRouter for DiscoveryRouter {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "fixture.discovery-router".into(),
            version: "1.0.0".into(),
        }
    }
    fn select(&self, request: Request<'_>) -> Result<Vec<String>> {
        TagRouter.select(request)
    }
    fn discover_workflows(&self, request: WorkflowDiscoveryRequest<'_>) -> Result<Vec<String>> {
        assert!(request.max_candidates > 0);
        assert!(!request.selected.contains(&"sort.zzz".to_owned()));
        Ok(vec!["sort.zzz".into()])
    }
    fn rank_workflows(&self, request: &WorkflowRequest) -> Result<Vec<String>> {
        *self.candidates_seen.lock().unwrap() = request
            .candidates
            .iter()
            .map(|candidate| candidate.id.clone())
            .collect();
        Ok(vec!["sort.zzz".into()])
    }
}

#[tokio::test]
async fn engine_adds_discovered_workflow_from_pinned_registry_before_evidence_ranking() {
    let store = Arc::new(Store::in_memory().unwrap());
    cogfabric::store::bootstrap(&store).unwrap();
    for id in ["sort.aaa", "sort.bbb", "sort.zzz"] {
        let manifest = cogfabric::registry::Manifest {
            id: id.into(),
            version: "1.0.0".into(),
            kind: "workflow".into(),
            checker: None,
            description: format!("Sorting workflow {id}"),
            tags: vec!["sort".into()],
            capabilities: Vec::new(),
            dependencies: Vec::new(),
            source: "fixture".into(),
            license: "CC0".into(),
            workflow: Some("Return a candidate ordering for independent verification.".into()),
            workflow_steps: None,
            model: None,
            provider: None,
        };
        cogfabric::registry::register(&store, &manifest).unwrap();
        cogfabric::registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    }
    let candidates_seen = Arc::new(Mutex::new(Vec::new()));
    let router = Arc::new(DiscoveryRouter {
        candidates_seen: candidates_seen.clone(),
    });
    let engine = Engine::with_backend(
        Config {
            backend: "openai-local".into(),
            interpret_goals: false,
            max_calls: 6,
            ..Config::default()
        },
        store.clone(),
        Arc::new(CountCalls(AtomicUsize::new(0))),
    )
    .with_expert_router(router)
    .unwrap();

    let outcome = engine
        .run_profile(QUERY, "deep", ExecutionProfile::Experts)
        .await
        .unwrap();
    let trace = store.task(&outcome.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let discovery = events
        .iter()
        .find(|event| event["kind"] == "workflow_discovery")
        .expect("Engine should audit the additional workflow discovery");
    assert_eq!(discovery["payload"]["discovered_workflows"][0], "sort.zzz");
    assert!(candidates_seen.lock().unwrap().contains(&"sort.zzz".into()));
    assert!(events.iter().any(|event| {
        event["kind"] == "workflow_routing" && event["payload"]["order"][0] == "sort.zzz"
    }));
}

#[tokio::test]
async fn engine_does_not_invoke_workflow_advice_through_a_legacy_llm_solver() {
    let cfg = Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        max_calls: 6,
        ..Config::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(CountCalls(AtomicUsize::new(0)));
    let router = Arc::new(CountingRouter(AtomicUsize::new(0)));
    let engine = Engine::with_backend(cfg, store.clone(), backend.clone())
        .with_expert_router(router.clone())
        .unwrap();
    let outcome = engine
        .run_profile(QUERY, "deep", ExecutionProfile::Experts)
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    assert_eq!(router.0.load(Ordering::SeqCst), 0);
    let trace = store.task(&outcome.task_id).unwrap();
    assert!(trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "noesis"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == false
    }));
}
