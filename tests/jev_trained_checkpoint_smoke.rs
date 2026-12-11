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

#[tokio::test]
#[ignore = "requires real trained Praxis and Noesis artifacts; set both manifest environment variables"]
async fn executes_a_complete_coloring_task_with_persistent_engine_state() {
    use cogfabric_jev_model::{NoesisObservationField as Field, NoesisObservationV2};

    let praxis_path = PathBuf::from(std::env::var("CGF_PRAXIS_MANIFEST").unwrap());
    let noesis_path = PathBuf::from(std::env::var("CGF_NOESIS_MANIFEST").unwrap());
    let praxis_loaded = load_artifact(&praxis_path, cogfabric_jev_model::CognitiveRole::Praxis);
    let noesis_loaded = load_artifact(&noesis_path, cogfabric_jev_model::CognitiveRole::Noesis);
    assert_eq!(noesis_loaded.manifest.observation_width, 25);
    assert_eq!(praxis_loaded.manifest.observation_width, 20);

    const NODES: usize = 6;
    const CYCLES: usize = 8;
    let entity_ids = (0..NODES)
        .map(|node| format!("color-node-{node}"))
        .collect::<Vec<_>>();
    let mut attention = vec![0_u8; NODES * NODES];
    let mut edges = Vec::new();
    for node in 0..NODES {
        attention[node * NODES + node] = 1;
        if node > 0 {
            attention[node * NODES + node - 1] = 1;
            attention[(node - 1) * NODES + node] = 1;
            edges.push((node - 1, node));
        }
    }

    let mut observations = vec![0.0_f32; NODES * 25];
    for node in 0..NODES {
        let start = node * 25;
        let mut typed = NoesisObservationV2::from_slice(&observations[start..start + 25]).unwrap();
        typed.set(Field::TaskConstraintColoring, 1.0).unwrap();
        typed.set(Field::SourceNode, f32::from(node == 0)).unwrap();
        typed.set(Field::ActiveEntity, 1.0).unwrap();
        observations[start..start + 25].copy_from_slice(typed.as_slice());
    }
    let mut state = cogfabric_jev_model::PersistentCognitiveState::initialize_graph(
        &praxis_loaded,
        &noesis_loaded,
        entity_ids.clone(),
    )
    .unwrap();
    let store = Arc::new(Store::in_memory().unwrap());
    store::bootstrap(&store).unwrap();
    let mut paths = BTreeMap::new();
    paths.insert(Role::Praxis, praxis_path);
    paths.insert(Role::Noesis, noesis_path);
    let engine = Engine::new(
        Config {
            max_calls: CYCLES * 2,
            max_cycles: CYCLES,
            ..Config::default()
        },
        store,
    )
    .with_experimental_jev_artifacts(paths, true)
    .unwrap();

    let mut candidate = vec![0.0_f32; NODES];
    let mut final_output = None;
    for cycle in 0..CYCLES {
        for (node, previous_candidate) in candidate.iter().enumerate() {
            let start = node * 25;
            let mut typed =
                NoesisObservationV2::from_slice(&observations[start..start + 25]).unwrap();
            typed
                .set(Field::PreviousCandidate, *previous_candidate)
                .unwrap();
            observations[start..start + 25].copy_from_slice(typed.as_slice());
        }
        let mut praxis_observation = vec![0.0_f32; praxis_loaded.manifest.observation_width];
        praxis_observation[1] = 1.0; // constraint-solving task family
        praxis_observation[9] = cycle as f32 / CYCLES as f32; // bounded progress
        praxis_observation[18] = cycle as f32 / CYCLES as f32; // reasoning step
        let result = engine
            .infer_experimental_jev_graph_pair(
                praxis_observation,
                observations.clone(),
                entity_ids.clone(),
                attention.clone(),
                state,
                std::future::pending::<()>(),
            )
            .await
            .unwrap();
        assert_eq!(result.state.cycle, (cycle + 1) as u64);
        assert_eq!(result.noesis_entities.len(), NODES);
        candidate = result
            .noesis_entities
            .iter()
            .map(|entity| f32::from(entity.reachability_logits[0] >= 0.0))
            .collect();
        assert!(result.praxis.proposal_logits.iter().all(|v| v.is_finite()));
        assert!(candidate.iter().all(|v| *v == 0.0 || *v == 1.0));
        state = result.state.clone();
        final_output = Some(result);
    }

    let valid = candidate[0] == 0.0
        && edges
            .iter()
            .all(|(left, right)| candidate[*left] != candidate[*right]);
    let result = final_output.unwrap();
    println!(
        "trained Engine coloring evaluation: valid={valid}, nodes={NODES}, cycles={CYCLES}, praxis_actions={}, noesis_assignment={candidate:?}",
        result.praxis.proposal_logits.len()
    );
    assert_eq!(result.status, "unverified");
    assert!(!result.verified);
    assert!(
        valid,
        "trained Noesis candidate did not satisfy the coloring constraints"
    );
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
