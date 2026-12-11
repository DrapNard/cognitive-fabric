//! Manual smoke test for artifacts emitted by the research runners.
//! Run with CGF_PRAXIS_MANIFEST and CGF_NOESIS_MANIFEST set to manifest paths.

use cogfabric::{
    config::Config,
    engine::Engine,
    jev::Role,
    store::{self, Store},
};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[tokio::test]
#[ignore = "requires real trained Praxis and Noesis artifacts; set both manifest environment variables"]
async fn loads_trained_roles_and_executes_one_engine_graph_cycle() {
    let praxis_path = PathBuf::from(std::env::var("CGF_PRAXIS_MANIFEST").unwrap());
    let noesis_path = PathBuf::from(std::env::var("CGF_NOESIS_MANIFEST").unwrap());
    let praxis_loaded = load_artifact(&praxis_path, cogfabric_jev_model::CognitiveRole::Praxis);
    let noesis_loaded = load_artifact(&noesis_path, cogfabric_jev_model::CognitiveRole::Noesis);
    let state = cogfabric_jev_model::PersistentCognitiveState::initialize_graph(
        &praxis_loaded,
        &noesis_loaded,
        vec!["task-root".into()],
    )
    .unwrap();
    let store = Arc::new(Store::in_memory().unwrap());
    store::bootstrap(&store).unwrap();
    let mut paths = BTreeMap::new();
    paths.insert(Role::Praxis, praxis_path);
    paths.insert(Role::Noesis, noesis_path);
    let engine = Engine::new(Config::default(), store)
        .with_experimental_jev_artifacts(paths, true)
        .unwrap();
    let result = engine
        .infer_experimental_jev_graph_pair(
            vec![0.0; praxis_loaded.manifest.observation_width],
            vec![0.0; noesis_loaded.manifest.observation_width],
            vec!["task-root".into()],
            vec![1],
            state,
            std::future::pending::<()>(),
        )
        .await
        .unwrap();
    assert_eq!(result.state.cycle, 1);
    assert_eq!(
        result.praxis.proposal_logits.len(),
        praxis_loaded.manifest.action_count
    );
    assert_eq!(result.noesis_entities.len(), 1);
    assert_eq!(result.status, "unverified");
    assert!(!result.verified);
}

fn load_artifact(
    manifest_path: &std::path::Path,
    role: cogfabric_jev_model::CognitiveRole,
) -> cogfabric_jev_model::LoadedJevArtifact {
    cogfabric_jev_model::LoadedJevArtifact::load_bytes(
        &std::fs::read(manifest_path).unwrap(),
        &std::fs::read(manifest_path.with_extension("bpk")).unwrap(),
        role,
        cogfabric_jev_model::cpu_device(),
    )
    .unwrap()
}
