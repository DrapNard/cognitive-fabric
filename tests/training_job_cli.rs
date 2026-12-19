use serde_json::Value;
use std::{fs, path::Path, process::Command};
use uuid::Uuid;

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

fn require_success(output: std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn approve_prepared_gap_requirement(home: &Path, args: &[&str]) -> Value {
    let proposal = require_success(run(home, args));
    let mut approved_args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
    approved_args.extend([
        "--approve".to_owned(),
        "--expected-gap-event-id".to_owned(),
        proposal["gap_event_id"].as_i64().unwrap().to_string(),
        "--expected-gap-checksum".to_owned(),
        proposal["gap_checksum"].as_str().unwrap().to_owned(),
        "--expected-prepared-report-sha256".to_owned(),
        proposal["prepared_report_sha256"]
            .as_str()
            .unwrap()
            .to_owned(),
    ]);
    let approved_refs = approved_args.iter().map(String::as_str).collect::<Vec<_>>();
    require_success(run(home, &approved_refs))
}

#[test]
fn cli_requires_approval_and_rejects_a_runner_with_an_invalid_descriptor() {
    let home = std::env::temp_dir().join(format!("cgf-training-runner-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let binary = home.join("runner");
    fs::write(&binary, b"\x7fELF-reviewed-fixture").unwrap();
    let args = [
        "training-job",
        "register-runner",
        "jev_lab.noesis_roles",
        "0.1.1",
        binary.to_str().unwrap(),
    ];
    let denied = run(&home, &args);
    assert!(!denied.status.success());
    let unknown = run(
        &home,
        &[
            "training-job",
            "register-runner",
            "unreviewed.trainer",
            "0.1.1",
            binary.to_str().unwrap(),
            "--approve",
        ],
    );
    assert!(!unknown.status.success());

    let mut approved = args.to_vec();
    approved.push("--approve");
    let invalid_descriptor = run(&home, &approved);
    assert!(!invalid_descriptor.status.success());
    let runners = require_success(run(&home, &["training-job", "runners"]));
    assert_eq!(runners.as_array().unwrap().len(), 0);
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_persists_gap_bound_expert_requirement_and_requires_its_exact_runner() {
    let home = std::env::temp_dir().join(format!("cgf-expert-requirement-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a graph path Solver", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["path.solve"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("graph-path-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_noesis_graph_path_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_graph_path",
            "trainer_revision":"0.1.2",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "task_schema_id":"jev.noesis.graph64-shortest-path/v1",
            "role":"solver",
            "capability":"path.solve",
            "seed":48127,
            "train_graphs":8,
            "validation_graphs":4,
            "test_graphs":4,
            "epochs":2,
            "learning_rate":0.001,
            "max_optimizer_updates":16,
            "parameter_count":12731,
            "dataset":{
                "seed":48127,
                "train_graphs":8,
                "validation_graphs":4,
                "test_graphs":4,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        })
        .to_string(),
    )
    .unwrap();
    let proposal_args = [
        "training-job",
        "create-requirement-from-gap",
        &task,
        report.to_str().unwrap(),
        "--capability",
        "path.solve",
        "--source",
        "authored-fixture",
        "--license",
        "CC0",
    ];
    let proposal = require_success(run(&home, &proposal_args));
    assert_eq!(proposal["profile_id"], "noesis.graph_path.solver.v1");
    assert!(!proposal["automatic_promotion"].as_bool().unwrap());
    assert!(!proposal["permissions_granted"].as_bool().unwrap());
    assert!(require_success(run(
        &home,
        &["training-job", "requirements", "--capability", "path.solve"]
    ))
    .as_array()
    .unwrap()
    .is_empty());
    let approval_without_pins = run(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "path.solve",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
            "--approve",
        ],
    );
    assert!(!approval_without_pins.status.success());
    assert!(require_success(run(
        &home,
        &["training-job", "requirements", "--capability", "path.solve"]
    ))
    .as_array()
    .unwrap()
    .is_empty());

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "path.solve",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "path.solve");
    assert_eq!(requirement["version"], 1);
    assert_eq!(requirement["gap_task_id"], task);
    assert_eq!(
        require_success(run(
            &home,
            &["training-job", "requirements", "--capability", "path.solve",],
        ))[0]["id"],
        requirement["id"]
    );
    assert_eq!(
        require_success(run(
            &home,
            &[
                "training-job",
                "requirement",
                requirement["id"].as_str().unwrap(),
            ],
        ))["requirement_sha256"],
        requirement["requirement_sha256"]
    );
    let missing_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!missing_runner.status.success());
    assert!(String::from_utf8_lossy(&missing_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_creates_a_gap_bound_maze_solver_requirement_from_noesis_preparation() {
    let home = std::env::temp_dir().join(format!(
        "cgf-maze-solver-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a Maze4x4 Solver for this gap", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["maze.solve"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("maze-solver-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_modular_noesis_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":"0.1.6",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "selected_role":"solver",
            "seeds":[24680],
            "train_instances_per_seed":8,
            "validation_instances_per_seed":4,
            "test_instances_per_seed":4,
            "epochs":2,
            "preparation_optimizer_updates":0,
            "learning_rate":0.001,
            "dataset_identities":[{
                "seed":24680,
                "role":"solver",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }]
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "maze.solve",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "maze.solve");
    assert_eq!(requirement["spec"]["role"], "solver");
    assert_eq!(requirement["spec"]["trainer_id"], "jev_lab.noesis_roles");
    assert_eq!(requirement["spec"]["max_updates"], 16);
    assert_eq!(
        requirement["spec"]["max_trainable_parameters"],
        cogfabric::store::training_jobs::NOESIS_ROLE_PARAMETER_COUNT
    );
    assert_eq!(
        requirement["spec"]["trainer_config"]["kind"],
        "noesis_roles"
    );
    let missing_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!missing_runner.status.success());
    assert!(String::from_utf8_lossy(&missing_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_creates_a_gap_bound_noesis_pair_requirement_from_preparation() {
    let home = std::env::temp_dir().join(format!(
        "cgf-noesis-pair-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a Solver/Critic pair for a recorded gap", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":[cogfabric::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("noesis-pair-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_modular_noesis_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":"0.1.6",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "selected_role":"solver_critic_pair",
            "seeds":[991],
            "train_instances_per_seed":8,
            "validation_instances_per_seed":4,
            "test_instances_per_seed":4,
            "epochs":1,
            "preparation_optimizer_updates":8,
            "learning_rate":0.001,
            "pair_run_sha256":"9".repeat(64),
            "dataset_identities":[{
                "seed":991,"role":"solver_critic_pair",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64),
                "teacher_model_sha256":"3".repeat(64)
            }]
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            cogfabric::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY,
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(
        requirement["capability"],
        cogfabric::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY
    );
    assert_eq!(requirement["spec"]["role"], "solver_critic_pair");
    assert_eq!(requirement["spec"]["max_updates"], 24);
    assert_eq!(
        requirement["spec"]["trainer_config"]["pair_run_sha256"],
        "9".repeat(64)
    );
    let no_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!no_runner.status.success());
    assert!(String::from_utf8_lossy(&no_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_persists_a_praxis_dispatch_requirement_from_its_preparation_report() {
    let home = std::env::temp_dir().join(format!(
        "cgf-praxis-dispatch-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a maze executor dispatcher", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["maze.executor.dispatch.v1"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("praxis-maze-dispatch-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_praxis_maze_dispatch_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_maze_dispatch",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.maze_executor_dispatch/v1",
            "action_schema_id":"jev.praxis.maze_executor_dispatch.action/v1",
            "role":"praxis",
            "seed":8721,
            "train_examples":32,
            "validation_examples":8,
            "test_examples":8,
            "epochs":2,
            "learning_rate_micros":1000,
            "max_optimizer_updates":64,
            "parameter_count":6764,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_maze_dispatch",
                "generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "maze.executor.dispatch.v1",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "maze.executor.dispatch.v1");
    assert_eq!(
        requirement["spec"]["trainer_id"],
        "jev_lab.praxis_maze_dispatch"
    );
    assert_eq!(requirement["spec"]["max_updates"], 64);
    let listed = require_success(run(
        &home,
        &[
            "training-job",
            "requirements",
            "--capability",
            "maze.executor.dispatch.v1",
        ],
    ));
    assert_eq!(listed.as_array().unwrap().len(), 1);
    assert_eq!(listed[0]["id"], requirement["id"]);
    let missing_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!missing_runner.status.success());
    assert!(String::from_utf8_lossy(&missing_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_creates_a_gap_bound_praxis_orchestration_requirement_from_preparation() {
    let home = std::env::temp_dir().join(format!(
        "cgf-praxis-orchestration-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a Praxis orchestration expert", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["praxis.orchestration"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("praxis-orchestration-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_praxis_outcome_orchestration_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_orchestration",
            "trainer_revision":"0.1.4",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.orchestration.simulator/v1",
            "action_schema_id":"jev.praxis.orchestration.action/v1",
            "role":"praxis",
            "training_mode":"outcome",
            "objective":"actor_critic",
            "curriculum":false,
            "pretrain_epochs":0,
            "seed":7,
            "train_episodes":16,
            "validation_episodes":8,
            "test_episodes":8,
            "epochs":1,
            "learning_rate_micros":1000,
            "max_optimizer_updates":16,
            "parameter_count":21849,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_orchestration_environment",
                "generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "praxis.orchestration",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "praxis.orchestration");
    assert_eq!(requirement["spec"]["role"], "praxis");
    assert_eq!(
        requirement["spec"]["trainer_id"],
        "jev_lab.praxis_orchestration"
    );
    assert_eq!(requirement["spec"]["max_updates"], 16);
    let no_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!no_runner.status.success());
    assert!(String::from_utf8_lossy(&no_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_creates_a_gap_bound_waypoint_reflector_requirement_from_preparation() {
    let home = std::env::temp_dir().join(format!(
        "cgf-waypoint-reflector-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Revise a route through ordered waypoints", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["waypoint.reflect"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("waypoint-reflector-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_noesis_waypoint_reflector_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_waypoint_reflector",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "task_schema_id":"jev.noesis.grid36-waypoint-reflector/v1",
            "role":"reflector",
            "capability":"waypoint.reflect",
            "seed":17,
            "train_mazes":16,
            "validation_mazes":8,
            "test_mazes":8,
            "epochs":1,
            "learning_rate":0.001,
            "optimizer_updates":64,
            "max_optimizer_updates":64,
            "parameter_count":16564,
            "dataset":{
                "seed":17,
                "train_mazes":16,
                "validation_mazes":8,
                "test_mazes":8,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "waypoint.reflect",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "waypoint.reflect");
    assert_eq!(requirement["spec"]["role"], "reflector");
    assert_eq!(
        requirement["spec"]["trainer_id"],
        "jev_lab.noesis_waypoint_reflector"
    );
    assert_eq!(requirement["spec"]["max_updates"], 64);
    let no_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!no_runner.status.success());
    assert!(String::from_utf8_lossy(&no_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_persists_a_graph_dispatch_requirement_and_requires_its_exact_runner() {
    let home = std::env::temp_dir().join(format!(
        "cgf-praxis-graph-dispatch-requirement-cli-{}",
        Uuid::new_v4()
    ));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a graph-path executor dispatcher", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["path.executor.dispatch.v1"]}),
        )
        .unwrap();
    drop(store);

    let report = home.join("praxis-graph-dispatch-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_praxis_graph_path_dispatch_dataset_preparation_v2",
            "trainer_id":"jev_lab.praxis_graph_path_dispatch",
            "trainer_revision":"0.1.1",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.graph_path_executor_dispatch/v1",
            "action_schema_id":"jev.praxis.graph_path_executor_dispatch.action/v1",
            "role":"praxis",
            "seed":8722,
            "train_examples":32,
            "validation_examples":8,
            "test_examples":8,
            "epochs":2,
            "learning_rate_micros":1000,
            "max_optimizer_updates":64,
            "parameter_count":5516,
            "train_action_counts":{"native_solver":11,"solver_critic_pair":11,"reject":10},
            "validation_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
            "test_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_graph_path_dispatch",
                "generator_revision":"2",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        })
        .to_string(),
    )
    .unwrap();

    let requirement = approve_prepared_gap_requirement(
        &home,
        &[
            "training-job",
            "create-requirement-from-gap",
            &task,
            report.to_str().unwrap(),
            "--capability",
            "path.executor.dispatch.v1",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    );
    assert_eq!(requirement["capability"], "path.executor.dispatch.v1");
    assert_eq!(
        requirement["spec"]["trainer_id"],
        "jev_lab.praxis_graph_path_dispatch"
    );
    assert_eq!(requirement["spec"]["max_updates"], 64);
    assert_eq!(
        requirement["spec"]["trainer_config"]["kind"],
        "praxis_graph_dispatch"
    );

    let missing_runner = run(
        &home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    );
    assert!(!missing_runner.status.success());
    assert!(String::from_utf8_lossy(&missing_runner.stderr).contains("trainer is not installed"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn native_candidate_cli_lists_registry_and_refuses_unknown_jobs() {
    let home = std::env::temp_dir().join(format!("cgf-native-candidate-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let listed = require_success(run(&home, &["native-candidate", "list"]));
    assert_eq!(listed.as_array().unwrap().len(), 0);
    let pairs = require_success(run(&home, &["native-candidate", "pairs"]));
    assert_eq!(pairs.as_array().unwrap().len(), 0);
    let pair_selection =
        require_success(run(&home, &["native-candidate", "current-pair-selection"]));
    assert!(pair_selection.is_null());
    let pair_history = require_success(run(&home, &["native-candidate", "pair-selection-history"]));
    assert_eq!(pair_history.as_array().unwrap().len(), 0);
    let unknown = run(
        &home,
        &[
            "native-candidate",
            "register",
            "00000000-0000-4000-8000-000000000000",
        ],
    );
    assert!(!unknown.status.success());
    let listed = require_success(run(&home, &["native-candidate", "list"]));
    assert_eq!(listed.as_array().unwrap().len(), 0);
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn native_candidate_disposition_cli_requires_approval_and_a_valid_action() {
    let home = std::env::temp_dir().join(format!("cgf-native-disposition-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let candidate_id = Uuid::new_v4().to_string();
    let unapproved = run(
        &home,
        &[
            "native-candidate",
            "dispose",
            &candidate_id,
            "rejected",
            "--reason",
            "failed held-out evaluation",
        ],
    );
    assert!(!unapproved.status.success());
    assert!(String::from_utf8_lossy(&unapproved.stderr).contains("--approve"));

    let invalid_action = run(
        &home,
        &[
            "native-candidate",
            "dispose",
            &candidate_id,
            "unknown",
            "--reason",
            "operator review",
            "--approve",
        ],
    );
    assert!(!invalid_action.status.success());
    assert!(String::from_utf8_lossy(&invalid_action.stderr).contains("must be rejected or retired"));
    assert!(require_success(run(
        &home,
        &["native-candidate", "disposition", &candidate_id],
    ))
    .is_null());
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn native_candidate_evaluation_cli_requires_the_evaluator_binary() {
    let home = std::env::temp_dir().join(format!("cgf-evaluation-binary-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let report = home.join("report.json");
    fs::write(&report, b"{}").unwrap();
    let output = run(
        &home,
        &[
            "native-candidate",
            "record-evaluation",
            "00000000-0000-4000-8000-000000000000",
            report.to_str().unwrap(),
            "--approve",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--evaluator-binary"));
    let evaluator = home.join("evaluator");
    fs::write(&evaluator, b"unexecuted evaluator fixture").unwrap();
    let unapproved_execution = run(
        &home,
        &[
            "native-candidate",
            "run-praxis-evaluation",
            "00000000-0000-4000-8000-000000000000",
            "--evaluator-binary",
            evaluator.to_str().unwrap(),
        ],
    );
    assert!(!unapproved_execution.status.success());
    assert!(String::from_utf8_lossy(&unapproved_execution.stderr).contains("--approve"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn native_candidate_gap_selection_requires_approval_and_an_exact_gap_option() {
    let home = std::env::temp_dir().join(format!("cgf-gap-dispatch-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a maze Solver for a recorded gap", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["maze.solve"]}),
        )
        .unwrap();
    drop(store);
    let candidate_id = Uuid::new_v4().to_string();
    let unapproved = run(
        &home,
        &[
            "native-candidate",
            "select-from-gap",
            &task,
            "maze.solve",
            &candidate_id,
            "--expected-current-revision",
            "0",
        ],
    );
    assert!(!unapproved.status.success());
    let mismatched = run(
        &home,
        &[
            "native-candidate",
            "select-from-gap",
            &task,
            "maze.solve",
            &candidate_id,
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    );
    assert!(!mismatched.status.success());
    assert!(String::from_utf8_lossy(&mismatched.stderr)
        .contains("Candidate is not an exact inactive option for this gap"));
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    assert!(store
        .native_candidate_selection_current("maze.solve", "solver")
        .unwrap()
        .is_none());
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn native_pair_candidate_gap_cli_requires_approval_and_an_exact_gap_option() {
    let home = std::env::temp_dir().join(format!("cgf-pair-gap-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let store = cogfabric::store::Store::open(&home.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Find a Solver/Critic pair for a recorded gap", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":[cogfabric::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY]}),
        )
        .unwrap();
    drop(store);
    let candidate_id = Uuid::new_v4().to_string();
    let unapproved = run(
        &home,
        &[
            "native-candidate",
            "select-pair-from-gap",
            &task,
            &candidate_id,
            "--expected-current-revision",
            "0",
        ],
    );
    assert!(!unapproved.status.success());
    let mismatched = run(
        &home,
        &[
            "native-candidate",
            "select-pair-from-gap",
            &task,
            &candidate_id,
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    );
    assert!(!mismatched.status.success());
    assert!(String::from_utf8_lossy(&mismatched.stderr)
        .contains("Pair candidate is not an exact inactive option for this gap"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_runs_durable_training_job_checkpoint_and_artifact_handoff() {
    let home = std::env::temp_dir().join(format!("cgf-training-job-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let spec = home.join("job.json");
    fs::write(
        &spec,
        serde_json::json!({
            "format_version":1,
            "capability":"noesis.solver",
            "role":"solver",
            "architecture_id":"arche.graph_recurrent",
            "architecture_revision":"0.1.0",
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":"0.1.0",
            "dataset_sha256":"a".repeat(64),
            "train_split_sha256":"b".repeat(64),
            "validation_split_sha256":"c".repeat(64),
            "test_split_sha256":"d".repeat(64),
            "source":"authored-fixture",
            "license":"CC0",
            "seed":17,
            "max_epochs":8,
            "max_updates":1000,
            "max_trainable_parameters":100000,
            "max_wall_seconds":3600,
            "max_cuda_vram_bytes":4294967296u64
        })
        .to_string(),
    )
    .unwrap();
    let created = require_success(run(
        &home,
        &["training-job", "create", spec.to_str().unwrap()],
    ));
    assert_eq!(created["state"], "queued");
    let id = created["id"].as_str().unwrap();
    let revision = created["revision"].as_u64().unwrap().to_string();
    let started = require_success(run(&home, &["training-job", "start", id, &revision]));
    assert_eq!(started["state"], "running");

    let checkpoint = home.join("checkpoint.bin");
    fs::write(&checkpoint, b"native model and optimizer checkpoint").unwrap();
    let revision = started["revision"].as_u64().unwrap().to_string();
    let saved = require_success(run(
        &home,
        &[
            "training-job",
            "checkpoint",
            id,
            &revision,
            "12",
            checkpoint.to_str().unwrap(),
        ],
    ));
    assert_eq!(saved["state"], "checkpointed");

    let revision = saved["revision"].as_u64().unwrap().to_string();
    let resumed = require_success(run(&home, &["training-job", "start", id, &revision]));
    assert_eq!(resumed["state"], "running");
    let artifact = home.join("model.safetensors");
    let evaluation = home.join("heldout.json");
    fs::write(&artifact, b"inactive model artifact fixture").unwrap();
    fs::write(
        &evaluation,
        serde_json::json!({
            "evaluator_id":"operator.fixture.v1",
            "held_out_examples":16,
            "metric_name":"exact_match",
            "metric_value":0.75
        })
        .to_string(),
    )
    .unwrap();
    let revision = resumed["revision"].as_u64().unwrap().to_string();
    let completed = require_success(run(
        &home,
        &[
            "training-job",
            "complete",
            id,
            &revision,
            artifact.to_str().unwrap(),
            evaluation.to_str().unwrap(),
        ],
    ));
    assert_eq!(completed["state"], "completed");

    let inspected = require_success(run(&home, &["training-job", "show", id]));
    assert_eq!(inspected["state"], "completed");
    assert_eq!(inspected["spec"]["dataset_sha256"], "a".repeat(64));
    let listed = require_success(run(&home, &["training-job", "list", "--limit", "8"]));
    assert_eq!(listed.as_array().unwrap().len(), 1);
    let events = require_success(run(&home, &["training-job", "events", id]));
    assert_eq!(events.as_array().unwrap().len(), 5);

    let mut valid_8gib: Value = serde_json::from_slice(&fs::read(&spec).unwrap()).unwrap();
    valid_8gib["max_cuda_vram_bytes"] = serde_json::json!(8_589_934_592u64);
    valid_8gib["seed"] = serde_json::json!(18);
    let spec_8gib = home.join("job-8gib.json");
    fs::write(&spec_8gib, valid_8gib.to_string()).unwrap();
    let accepted_8gib = require_success(run(
        &home,
        &["training-job", "create", spec_8gib.to_str().unwrap()],
    ));
    assert_eq!(
        accepted_8gib["spec"]["max_cuda_vram_bytes"],
        serde_json::json!(8_589_934_592u64)
    );

    let mut invalid: Value = serde_json::from_slice(&fs::read(&spec).unwrap()).unwrap();
    invalid["max_cuda_vram_bytes"] = serde_json::json!(8_589_934_593u64);
    fs::write(&spec, invalid.to_string()).unwrap();
    let rejected = run(&home, &["training-job", "create", spec.to_str().unwrap()]);
    assert!(!rejected.status.success());

    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_creates_a_bounded_role_job_from_a_preparation_report() {
    let home = std::env::temp_dir().join(format!("cgf-training-prepared-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let report = home.join("critic-preparation.json");
    fs::write(
        &report,
        serde_json::json!({
            "format_version":1,
            "experiment":"jev_modular_noesis_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":"0.1.4",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "selected_role":"critic",
            "seeds":[7],
            "train_instances_per_seed":8,
            "validation_instances_per_seed":4,
            "test_instances_per_seed":4,
            "epochs":1,
            "preparation_optimizer_updates":8,
            "learning_rate":0.001,
            "dataset_identities":[
                {
                    "seed":7,"role":"solver",
                    "train_split_sha256":"a".repeat(64),
                    "validation_split_sha256":"b".repeat(64),
                    "test_split_sha256":"c".repeat(64),
                    "dataset_sha256":"d".repeat(64),
                    "teacher_model_sha256":null
                },
                {
                    "seed":7,"role":"critic",
                    "train_split_sha256":"e".repeat(64),
                    "validation_split_sha256":"f".repeat(64),
                    "test_split_sha256":"1".repeat(64),
                    "dataset_sha256":"2".repeat(64),
                    "teacher_model_sha256":"3".repeat(64)
                }
            ]
        })
        .to_string(),
    )
    .unwrap();
    let created = require_success(run(
        &home,
        &[
            "training-job",
            "create-prepared",
            report.to_str().unwrap(),
            "--capability",
            "noesis.critic.navigation",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
            "--max-wall-seconds",
            "180",
        ],
    ));
    assert_eq!(created["state"], "queued");
    assert_eq!(created["spec"]["role"], "critic");
    assert_eq!(created["spec"]["seed"], 7);
    assert_eq!(created["spec"]["max_updates"], 16);
    assert_eq!(created["spec"]["dataset_sha256"], "2".repeat(64));
    assert_eq!(created["spec"]["max_cuda_vram_bytes"], 0);
    assert_eq!(
        require_success(run(&home, &["training-job", "list"]))[0]["id"],
        created["id"]
    );
    fs::remove_dir_all(home).unwrap();
}
