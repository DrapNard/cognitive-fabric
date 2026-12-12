use cogfabric::{config::Config, engine::Engine, store};
use cogfabric_jev_model::modular_noesis::{
    ModularNoesisInput, ModularNoesisManifest, ModularNoesisPairContract, NoesisMechanism,
    StructuredValue, TypedHypothesis,
};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

fn required_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is required")))
}

#[tokio::test]
#[ignore = "requires actual Solver/Critic pair artifacts from noesis_roles --role solver_critic_pair"]
async fn loads_and_executes_a_trained_solver_critic_pair_through_engine() {
    let solver_manifest_path = required_path("CGF_NOESIS_SOLVER_MANIFEST");
    let critic_manifest_path = required_path("CGF_NOESIS_CRITIC_MANIFEST");
    let pair_contract_path = required_path("CGF_NOESIS_PAIR_CONTRACT");
    let solver_manifest: ModularNoesisManifest =
        serde_json::from_slice(&std::fs::read(&solver_manifest_path).unwrap()).unwrap();
    let critic_manifest: ModularNoesisManifest =
        serde_json::from_slice(&std::fs::read(&critic_manifest_path).unwrap()).unwrap();
    let contract =
        ModularNoesisPairContract::from_json_bytes(&std::fs::read(pair_contract_path).unwrap())
            .unwrap();
    contract
        .validate(&solver_manifest, &critic_manifest)
        .unwrap();

    let store = Arc::new(store::Store::in_memory().unwrap());
    store::bootstrap(&store).unwrap();
    let engine = Engine::new(
        Config {
            max_cycles: 8,
            ..Config::default()
        },
        store,
    )
    .with_modular_noesis_artifacts(
        BTreeMap::from([
            (NoesisMechanism::Solver, solver_manifest_path),
            (NoesisMechanism::Critic, critic_manifest_path),
        ]),
        true,
    )
    .unwrap();
    let entity_ids: Vec<String> = (0..16).map(|id| format!("maze-cell-{id}")).collect();
    let solver_state = engine
        .initialize_modular_noesis_state(NoesisMechanism::Solver, entity_ids.clone())
        .unwrap();
    let critic_state = engine
        .initialize_modular_noesis_state(NoesisMechanism::Critic, entity_ids)
        .unwrap();
    let mut attention_mask = vec![0; 16 * 16];
    for index in 0..16 {
        attention_mask[index * 16 + index] = 1;
    }
    let result = engine
        .infer_modular_noesis_solver_critic(
            &contract,
            ModularNoesisInput::new(
                vec![0.0; 16 * solver_manifest.observation_width],
                vec![0.0; 16 * solver_manifest.candidate_width],
            ),
            ModularNoesisInput::new(
                vec![0.0; 16 * critic_manifest.observation_width],
                vec![0.25; 16 * critic_manifest.candidate_width],
            )
            .with_candidate(TypedHypothesis {
                id: "smoke.candidate".into(),
                values: vec![StructuredValue::IntegerVector((0..16).collect())],
                confidence: 0.5,
                origin: NoesisMechanism::Solver,
            }),
            attention_mask,
            solver_state,
            critic_state,
            3,
            1.0,
            std::future::pending::<()>(),
        )
        .await
        .unwrap();
    assert_eq!(result.solver.mechanism, NoesisMechanism::Solver);
    assert_eq!(result.critic.mechanism, NoesisMechanism::Critic);
    assert_eq!(
        result.solver.next_peer_message.len(),
        contract.message_width
    );
    assert_eq!(
        result.pair_contract_sha256,
        contract.contract_sha256().unwrap()
    );
    assert_eq!(result.status, "unverified");
    assert!(!result.verified);
}
