//! Working-profile schemas remain valid; legacy LLM cognitive roles never dispatch.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend, ModelTarget},
    config::Config,
    engine::{Engine, ExecutionProfile},
    resource_scheduler::{Allocation, Configuration, Settings, WorkingProfile},
    store::Store,
};
use serde_json::{json, Value};
use std::{
    future::Future,
    pin::Pin,
    process::{Command, Output},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

fn alloc(compute_slots: u32, host_memory_bytes: u64, device_memory_bytes: u64) -> Allocation {
    Allocation {
        compute_slots,
        host_memory_bytes,
        device_memory_bytes,
    }
}
fn target(api_base: &str, model: &str) -> ModelTarget {
    ModelTarget {
        api_base: api_base.into(),
        model: model.into(),
    }
}
fn configuration(capacity: Allocation, working_profiles: Vec<WorkingProfile>) -> Configuration {
    Configuration {
        settings: Settings {
            label: "profiled_pool".into(),
            capacity,
            max_pending: 4,
            max_wait_ms: 5_000,
            max_execution_ms: 5_000,
            scheduling: None,
        },
        allocation: alloc(1, 8, 8),
        residents: Vec::new(),
        working_profiles,
        gpu_observation: None,
    }
}
fn profile(
    id: &str,
    target: ModelTarget,
    roles: &[&str],
    allocation: Allocation,
) -> WorkingProfile {
    WorkingProfile {
        id: id.into(),
        target,
        roles: roles.iter().map(|role| (*role).into()).collect(),
        allocation,
    }
}

#[test]
fn profile_catalog_serialization_and_validation_remain_strict() {
    let base = "http://127.0.0.1:4321/v1";
    let empty = configuration(alloc(2, 100, 100), Vec::new());
    empty.validate().unwrap();
    let serialized = serde_json::to_value(&empty).unwrap();
    assert!(serialized.get("working_profiles").is_none());
    let legacy: Configuration = serde_json::from_value(json!({
        "settings": serialized["settings"], "allocation": serialized["allocation"], "residents": []
    }))
    .unwrap();
    assert!(legacy.working_profiles.is_empty());

    let good = profile(
        "solver.profile",
        target(base, "solver-model"),
        &["solver"],
        alloc(1, 20, 30),
    );
    configuration(alloc(2, 100, 100), vec![good.clone()])
        .validate()
        .unwrap();
    let overlap = profile(
        "second.profile",
        target(base, "solver-model"),
        &["solver"],
        alloc(1, 10, 10),
    );
    assert!(
        configuration(alloc(2, 100, 100), vec![good.clone(), overlap])
            .validate()
            .is_err()
    );
    let duplicate_id = profile(
        "solver.profile",
        target(base, "other"),
        &["critic"],
        alloc(1, 10, 10),
    );
    assert!(configuration(alloc(2, 100, 100), vec![good, duplicate_id])
        .validate()
        .is_err());
    let unknown = profile(
        "unknown.role",
        target(base, "other"),
        &["invented"],
        alloc(1, 10, 10),
    );
    assert!(configuration(alloc(2, 100, 100), vec![unknown])
        .validate()
        .is_err());
}

#[test]
fn cli_configures_and_roundtrips_profile_catalog_and_legacy_empty_shape() {
    fn cli(home: &std::path::Path, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_cogfabric"))
            .arg("--home")
            .arg(home)
            .arg("--json")
            .args(args)
            .env_clear()
            .output()
            .unwrap()
    }
    let root = std::env::temp_dir().join(format!("working-profile-cli-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let home = root.join("state");
    let input = root.join("resources.json");
    let resources = configuration(
        alloc(2, 100, 100),
        vec![profile(
            "solver.profile",
            target("http://127.0.0.1:4321/v1", "solver-model"),
            &["solver"],
            alloc(1, 20, 30),
        )],
    );
    std::fs::write(&input, serde_json::to_vec(&resources).unwrap()).unwrap();
    let configured = cli(&home, &["configure-resources", input.to_str().unwrap()]);
    assert!(
        configured.status.success(),
        "{}",
        String::from_utf8_lossy(&configured.stderr)
    );
    let loaded = Config::load(Some(home.clone()), None).unwrap();
    assert_eq!(
        loaded.resource_admission.unwrap().working_profiles,
        resources.working_profiles
    );
    assert!(cli(&home, &["config-show"]).status.success());

    let empty_home = root.join("empty");
    let empty_input = root.join("empty.json");
    std::fs::write(
        &empty_input,
        serde_json::to_vec(&configuration(alloc(2, 100, 100), Vec::new())).unwrap(),
    )
    .unwrap();
    let output = cli(
        &empty_home,
        &["configure-resources", empty_input.to_str().unwrap()],
    );
    assert!(output.status.success());
    let saved: Value =
        serde_json::from_slice(&std::fs::read(empty_home.join("config.json")).unwrap()).unwrap();
    assert!(saved["resource_admission"]
        .get("working_profiles")
        .is_none());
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
        Box::pin(async { anyhow::bail!("legacy cognitive model dispatch was attempted") })
    }
}

#[tokio::test]
async fn configured_solver_profile_does_not_authorize_legacy_llm_reasoning() {
    let resources = configuration(
        alloc(2, 100, 100),
        vec![profile(
            "solver.profile",
            target("http://127.0.0.1:4321/v1", "solver-model"),
            &["solver"],
            alloc(1, 20, 30),
        )],
    );
    let cfg = Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        resource_admission: Some(resources),
        ..Config::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(CountCalls(AtomicUsize::new(0)));
    let engine = Engine::with_backend(cfg, store.clone(), backend.clone());
    let result = engine
        .run_profile(
            r#"sort:{"values":[3,1,2]}"#,
            "deep",
            ExecutionProfile::Collective,
        )
        .await
        .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let trace = store.task(&result.task_id).unwrap();
    assert!(trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "noesis"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == false
    }));
}
