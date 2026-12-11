//! Manual deployment smoke for artifacts written by `noesis_roles`.
//!
//! Set `CGF_NOESIS_ROLE_DIR` to one seed's artifact directory, for example
//! `/tmp/jev-noesis-role-artifacts/seed-101`, then run with `--ignored`.

use cogfabric::{
    config::Config,
    engine::Engine,
    jev_model::modular_noesis::{
        ModularNoesisInput, ModularNoesisManifest, NoesisMechanism, StructuredValue,
        TypedHypothesis,
    },
    store::Store,
};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[tokio::test]
#[ignore = "requires trained role artifacts from the isolated noesis_roles experiment"]
async fn loads_and_executes_all_trained_noesis_roles_through_engine() {
    let directory =
        PathBuf::from(std::env::var_os("CGF_NOESIS_ROLE_DIR").expect("set CGF_NOESIS_ROLE_DIR"));
    let mut paths = BTreeMap::new();
    for mechanism in [
        NoesisMechanism::Solver,
        NoesisMechanism::Critic,
        NoesisMechanism::Explorer,
        NoesisMechanism::Planner,
        NoesisMechanism::Reflector,
    ] {
        let path = directory.join(format!("{}.manifest.json", mechanism.canonical_name()));
        assert!(
            path.is_file(),
            "missing trained artifact {}",
            path.display()
        );
        paths.insert(mechanism, path);
    }
    let store = Arc::new(Store::in_memory().unwrap());
    cogfabric::store::bootstrap(&store).unwrap();
    let engine = Engine::new(
        Config {
            max_cycles: 8,
            ..Config::default()
        },
        store,
    )
    .with_modular_noesis_artifacts(paths.clone(), true)
    .unwrap();

    for (mechanism, path) in paths {
        let manifest: ModularNoesisManifest =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(manifest.mechanism, mechanism);
        assert!(manifest.training_steps > 0);
        let entity_ids = (0..16).map(|id| format!("cell-{id}")).collect::<Vec<_>>();
        let state = engine
            .initialize_modular_noesis_state(mechanism, entity_ids.clone())
            .unwrap();
        let input = ModularNoesisInput::new(
            vec![0.0; entity_ids.len() * manifest.observation_width],
            vec![0.0; entity_ids.len() * manifest.candidate_width],
        )
        .with_candidate(TypedHypothesis {
            id: "smoke.candidate".into(),
            values: vec![StructuredValue::IntegerVector(
                (0..16).map(|id| id as i64).collect(),
            )],
            confidence: 0.5,
            origin: NoesisMechanism::Solver,
        });
        let mut attention = vec![0; entity_ids.len() * entity_ids.len()];
        for id in 0..entity_ids.len() {
            attention[id * entity_ids.len() + id] = 1;
        }
        let result = engine
            .infer_modular_noesis(
                mechanism,
                input,
                attention,
                vec![0.0; manifest.message_width],
                state,
                1,
                1.0,
                std::future::pending::<()>(),
            )
            .await
            .unwrap();
        assert_eq!(result.mechanism, mechanism);
        assert_eq!(result.model_id, manifest.model_id);
        assert_eq!(result.state.cycle, 1);
        assert_eq!(result.status, "unverified");
        assert!(!result.verified);
    }
}
