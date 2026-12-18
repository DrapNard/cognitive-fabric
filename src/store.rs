//! Persistent task, event, document and candidate repository.
use anyhow::{anyhow, bail, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;
#[cfg(test)]
#[path = "store/agent_sessions_migration_tests.rs"]
mod agent_sessions_migration_tests;
pub mod agent_training_traces;
pub mod developer_episode_bindings;
pub mod developer_experiences;
#[cfg(test)]
#[path = "store/document_skill_references_migration_tests.rs"]
mod document_skill_references_migration_tests;
pub mod evolution_acquisition_jobs;
pub mod expert_factory;
pub mod expert_requirements;
pub mod graph_noesis_pairs;
pub mod graph_outcome_evaluations;
pub mod jev_pair_sessions;
pub mod joint_developer_datasets;
pub mod joint_developer_sessions;
pub mod native_candidates;
pub mod native_session_data;
pub mod noesis_pair_candidates;
pub mod noesis_pair_sessions;
pub mod noesis_sessions;
pub mod praxis_candidate_evaluations;
pub mod praxis_sessions;
#[cfg(test)]
mod skill_inventory_tests;
pub mod source_pretraining_datasets;
pub mod training_jobs;
pub mod verified_episode_lessons;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS tasks (
 id TEXT PRIMARY KEY, query TEXT NOT NULL, mode TEXT NOT NULL,
 status TEXT NOT NULL, answer TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
 kind TEXT NOT NULL, source TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_task ON events(task_id, id);
CREATE TABLE IF NOT EXISTS skills (
 id TEXT PRIMARY KEY, description TEXT NOT NULL, tags_json TEXT NOT NULL,
 active_version INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS documents (
 id TEXT PRIMARY KEY, skill_id TEXT NOT NULL, title TEXT NOT NULL,
 body TEXT NOT NULL, source TEXT NOT NULL, license TEXT NOT NULL,
 sha256 TEXT NOT NULL UNIQUE, FOREIGN KEY(skill_id) REFERENCES skills(id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS document_index USING fts5(title, body, content='documents', content_rowid='rowid');
CREATE TRIGGER IF NOT EXISTS documents_insert AFTER INSERT ON documents BEGIN
 INSERT INTO document_index(rowid,title,body) VALUES (new.rowid,new.title,new.body);
END;
CREATE TABLE IF NOT EXISTS candidates (
 id TEXT PRIMARY KEY, skill_id TEXT NOT NULL, kind TEXT NOT NULL,
 version INTEGER NOT NULL, artifact TEXT NOT NULL, checksum TEXT NOT NULL,
 status TEXT NOT NULL, source TEXT NOT NULL, license TEXT NOT NULL,
 created REAL NOT NULL, UNIQUE(skill_id,version), FOREIGN KEY(skill_id) REFERENCES skills(id)
);
CREATE TABLE IF NOT EXISTS evaluations (
 id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL,
 suite TEXT NOT NULL, success INTEGER NOT NULL, score REAL NOT NULL,
 details TEXT NOT NULL, created REAL NOT NULL,
 FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);
"#;

/// Latest schema understood by writable and read-only Store entry points.
pub(crate) const CURRENT_SCHEMA_VERSION: i64 = 53;

const JEV_PAIR_SESSIONS_SCHEMA_V39: &str = r#"
CREATE TABLE jev_pair_sessions (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 identity_json TEXT NOT NULL CHECK(length(CAST(identity_json AS BLOB)) BETWEEN 2 AND 8192),
 state_json TEXT NOT NULL CHECK(length(CAST(state_json AS BLOB)) BETWEEN 2 AND 262144),
 cycle INTEGER NOT NULL CHECK(cycle BETWEEN 0 AND 4096),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000000),
 steps INTEGER NOT NULL CHECK(steps BETWEEN 0 AND 64),
 status TEXT NOT NULL CHECK(status IN ('active','running','interrupted','closed')),
 created REAL NOT NULL,
 updated REAL NOT NULL
);
CREATE INDEX jev_pair_sessions_status_updated ON jev_pair_sessions(status,updated);
CREATE TRIGGER jev_pair_sessions_quota BEFORE INSERT ON jev_pair_sessions
WHEN (SELECT count(*) FROM jev_pair_sessions)>=4096
 OR (SELECT coalesce(sum(length(identity_json)+length(state_json)),0) FROM jev_pair_sessions)+length(NEW.identity_json)+length(NEW.state_json)>67108864
BEGIN SELECT RAISE(ABORT,'Jev pair session capacity exhausted'); END;
CREATE TRIGGER jev_pair_sessions_update_quota BEFORE UPDATE OF identity_json,state_json ON jev_pair_sessions
WHEN (SELECT coalesce(sum(length(identity_json)+length(state_json)),0) FROM jev_pair_sessions)-length(OLD.identity_json)-length(OLD.state_json)+length(NEW.identity_json)+length(NEW.state_json)>67108864
BEGIN SELECT RAISE(ABORT,'Jev pair session capacity exhausted'); END;
PRAGMA user_version=39;
"#;

const PRAXIS_EXTERNAL_EVALUATIONS_SCHEMA_V29: &str = r#"
CREATE TABLE praxis_model_candidate_external_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.praxis_maze_dispatch_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.0'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='external_held_out_inputs'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.movingai_room_dispatch_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 external_source_json TEXT NOT NULL CHECK(length(CAST(external_source_json AS BLOB)) BETWEEN 2 AND 8192),
 snapshot_bytes BLOB NOT NULL CHECK(length(snapshot_bytes) BETWEEN 2 AND 2000000),
 source_map_bytes BLOB NOT NULL CHECK(length(source_map_bytes) BETWEEN 1 AND 16777216),
 source_scenario_bytes BLOB NOT NULL CHECK(length(source_scenario_bytes) BETWEEN 1 AND 16777216),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 1 AND 256),
 teacher_matches INTEGER NOT NULL CHECK(teacher_matches BETWEEN 0 AND cases),
 feasible_dispatches INTEGER NOT NULL CHECK(feasible_dispatches=cases),
 resource_device TEXT NOT NULL CHECK(resource_device='cpu'),
 max_inference_calls INTEGER NOT NULL CHECK(max_inference_calls=256),
 inference_calls INTEGER NOT NULL CHECK(inference_calls=cases),
 max_wall_millis INTEGER NOT NULL CHECK(max_wall_millis=30000),
 elapsed_millis INTEGER NOT NULL CHECK(elapsed_millis BETWEEN 0 AND max_wall_millis),
 metric_name TEXT NOT NULL CHECK(metric_name='held_out_teacher_agreement'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 feasibility_rate REAL NOT NULL CHECK(feasibility_rate=1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 2 AND 2000000),
 created REAL NOT NULL,
 execution_receipt_json TEXT,
 execution_receipt_sha256 TEXT,
 UNIQUE(candidate_id,report_sha256),
 FOREIGN KEY(candidate_id) REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 CHECK(abs(metric_value - (1.0 * teacher_matches / cases)) < 0.000000000001),
 CHECK((execution_receipt_json IS NULL)=(execution_receipt_sha256 IS NULL)),
 CHECK(execution_receipt_sha256 IS NULL OR (length(execution_receipt_sha256)=64 AND execution_receipt_sha256 NOT GLOB '*[^0-9a-f]*'))
);
CREATE INDEX praxis_model_candidate_external_evaluations_candidate
 ON praxis_model_candidate_external_evaluations(candidate_id,created DESC,id);
CREATE TRIGGER praxis_model_candidate_external_evaluations_quota BEFORE INSERT ON praxis_model_candidate_external_evaluations
WHEN (SELECT count(*) FROM praxis_model_candidate_external_evaluations)>=1024
 OR (SELECT count(*) FROM praxis_model_candidate_external_evaluations WHERE candidate_id=NEW.candidate_id)>=64
 OR (SELECT coalesce(sum(length(report_bytes)+length(snapshot_bytes)+length(source_map_bytes)+length(source_scenario_bytes)),0) FROM praxis_model_candidate_external_evaluations)+length(NEW.report_bytes)+length(NEW.snapshot_bytes)+length(NEW.source_map_bytes)+length(NEW.source_scenario_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'Praxis external evaluation capacity exhausted'); END;
CREATE TRIGGER praxis_model_candidate_external_evaluations_no_update BEFORE UPDATE ON praxis_model_candidate_external_evaluations BEGIN
 SELECT RAISE(ABORT,'Praxis external evaluations are immutable'); END;
CREATE TRIGGER praxis_model_candidate_external_evaluations_no_delete BEFORE DELETE ON praxis_model_candidate_external_evaluations BEGIN
 SELECT RAISE(ABORT,'Praxis external evaluations are retained'); END;
CREATE TABLE praxis_model_candidate_external_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES praxis_model_candidate_external_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='praxis_external_evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX praxis_model_candidate_external_evaluation_events_record
 ON praxis_model_candidate_external_evaluation_events(evaluation_id,id);
CREATE TRIGGER praxis_model_candidate_external_evaluation_events_no_update BEFORE UPDATE ON praxis_model_candidate_external_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Praxis external evaluation events are append-only'); END;
CREATE TRIGGER praxis_model_candidate_external_evaluation_events_no_delete BEFORE DELETE ON praxis_model_candidate_external_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Praxis external evaluation events are retained'); END;
PRAGMA user_version=29;
"#;

const GRAPH_OUTCOME_EVALUATIONS_SCHEMA_V36: &str = r#"
CREATE TABLE noesis_graph_outcome_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_graph_outcome_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(length(CAST(evaluator_revision AS BLOB)) BETWEEN 1 AND 32),
 evaluator_execution TEXT NOT NULL CHECK(evaluator_execution='standalone_rust_binary'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 map_sha256 TEXT NOT NULL CHECK(length(map_sha256)=64 AND map_sha256 NOT GLOB '*[^0-9a-f]*'),
 scenario_sha256 TEXT NOT NULL CHECK(length(scenario_sha256)=64 AND scenario_sha256 NOT GLOB '*[^0-9a-f]*'),
 standalone_solver_artifact_sha256 TEXT NOT NULL CHECK(length(standalone_solver_artifact_sha256)=64 AND standalone_solver_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_solver_artifact_sha256 TEXT NOT NULL CHECK(length(pair_solver_artifact_sha256)=64 AND pair_solver_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 critic_artifact_sha256 TEXT NOT NULL CHECK(length(critic_artifact_sha256)=64 AND critic_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_sha256 TEXT NOT NULL CHECK(length(pair_contract_sha256)=64 AND pair_contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 praxis_artifact_sha256 TEXT NOT NULL CHECK(length(praxis_artifact_sha256)=64 AND praxis_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 1 AND 2000),
 solver_only_successes INTEGER NOT NULL CHECK(solver_only_successes BETWEEN 0 AND cases),
 solver_critic_successes INTEGER NOT NULL CHECK(solver_critic_successes BETWEEN 0 AND cases),
 praxis_dispatch_successes INTEGER NOT NULL CHECK(praxis_dispatch_successes BETWEEN 0 AND cases),
 task_call_limit INTEGER NOT NULL CHECK(task_call_limit=32),
 task_cycle_limit INTEGER NOT NULL CHECK(task_cycle_limit=64),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 2 AND 8388608),
 snapshot_bytes BLOB NOT NULL CHECK(length(snapshot_bytes) BETWEEN 2 AND 16777216),
 map_bytes BLOB NOT NULL CHECK(length(map_bytes) BETWEEN 1 AND 16777216),
 scenario_bytes BLOB NOT NULL CHECK(length(scenario_bytes) BETWEEN 1 AND 16777216),
 pair_contract_bytes BLOB NOT NULL CHECK(length(pair_contract_bytes) BETWEEN 2 AND 4096),
 standalone_solver_bundle BLOB NOT NULL CHECK(length(standalone_solver_bundle) BETWEEN 1 AND 4194304),
 pair_solver_bundle BLOB NOT NULL CHECK(length(pair_solver_bundle) BETWEEN 1 AND 4194304),
 critic_bundle BLOB NOT NULL CHECK(length(critic_bundle) BETWEEN 1 AND 4194304),
 praxis_bundle BLOB NOT NULL CHECK(length(praxis_bundle) BETWEEN 1 AND 4194304),
 created REAL NOT NULL,
 UNIQUE(report_sha256)
);
CREATE INDEX noesis_graph_outcome_evaluations_created
 ON noesis_graph_outcome_evaluations(created DESC,id);
CREATE TRIGGER noesis_graph_outcome_evaluations_quota BEFORE INSERT ON noesis_graph_outcome_evaluations
WHEN (SELECT count(*) FROM noesis_graph_outcome_evaluations)>=1024
 OR (SELECT coalesce(sum(length(report_bytes)+length(snapshot_bytes)+length(map_bytes)+length(scenario_bytes)+length(pair_contract_bytes)+length(standalone_solver_bundle)+length(pair_solver_bundle)+length(critic_bundle)+length(praxis_bundle)),0) FROM noesis_graph_outcome_evaluations)+length(NEW.report_bytes)+length(NEW.snapshot_bytes)+length(NEW.map_bytes)+length(NEW.scenario_bytes)+length(NEW.pair_contract_bytes)+length(NEW.standalone_solver_bundle)+length(NEW.pair_solver_bundle)+length(NEW.critic_bundle)+length(NEW.praxis_bundle)>134217728
BEGIN SELECT RAISE(ABORT,'Graph outcome evaluation capacity exhausted'); END;
CREATE TRIGGER noesis_graph_outcome_evaluations_no_update BEFORE UPDATE ON noesis_graph_outcome_evaluations BEGIN
 SELECT RAISE(ABORT,'Graph outcome evaluations are immutable'); END;
CREATE TRIGGER noesis_graph_outcome_evaluations_no_delete BEFORE DELETE ON noesis_graph_outcome_evaluations BEGIN
 SELECT RAISE(ABORT,'Graph outcome evaluations are retained'); END;
CREATE TABLE noesis_graph_outcome_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES noesis_graph_outcome_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='graph_outcome_evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX noesis_graph_outcome_evaluation_events_record
 ON noesis_graph_outcome_evaluation_events(evaluation_id,id);
CREATE TRIGGER noesis_graph_outcome_evaluation_events_no_update BEFORE UPDATE ON noesis_graph_outcome_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Graph outcome evaluation events are append-only'); END;
CREATE TRIGGER noesis_graph_outcome_evaluation_events_no_delete BEFORE DELETE ON noesis_graph_outcome_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Graph outcome evaluation events are retained'); END;
PRAGMA user_version=36;
"#;

const GRAPH_EXPLORER_EVALUATIONS_SCHEMA_V30: &str = r#"
CREATE TABLE native_graph_explorer_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_graph_explorer_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.6'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.noesis_graph_explorer_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 1 AND 2000),
 successes INTEGER NOT NULL CHECK(successes BETWEEN 0 AND cases),
 metric_name TEXT NOT NULL CHECK(metric_name='explorer_distinct_shortest_route_rate'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 1 AND 2000000),
 created REAL NOT NULL,
 UNIQUE(candidate_id,report_sha256),
 CHECK(abs(metric_value - (1.0 * successes / cases)) < 0.000000000001)
);
CREATE INDEX native_graph_explorer_candidate_evaluations_candidate
 ON native_graph_explorer_candidate_evaluations(candidate_id,id);
CREATE TRIGGER native_graph_explorer_candidate_evaluations_quota BEFORE INSERT ON native_graph_explorer_candidate_evaluations
WHEN (SELECT count(*) FROM native_graph_explorer_candidate_evaluations)>=4096
 OR (SELECT coalesce(sum(length(report_bytes)),0) FROM native_graph_explorer_candidate_evaluations)+length(NEW.report_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'graph Explorer evaluation ledger capacity exhausted'); END;
CREATE TRIGGER native_graph_explorer_candidate_evaluations_no_update BEFORE UPDATE ON native_graph_explorer_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'graph Explorer candidate evaluations are append-only');
END;
CREATE TRIGGER native_graph_explorer_candidate_evaluations_no_delete BEFORE DELETE ON native_graph_explorer_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'graph Explorer candidate evaluations are append-only');
END;
CREATE TABLE native_graph_explorer_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES native_graph_explorer_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX native_graph_explorer_candidate_evaluation_events_record
 ON native_graph_explorer_candidate_evaluation_events(evaluation_id,id);
CREATE TRIGGER native_graph_explorer_candidate_evaluation_events_no_update BEFORE UPDATE ON native_graph_explorer_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'graph Explorer evaluation events are append-only');
END;
CREATE TRIGGER native_graph_explorer_candidate_evaluation_events_no_delete BEFORE DELETE ON native_graph_explorer_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'graph Explorer evaluation events are append-only');
END;
PRAGMA user_version=30;
"#;

const GRAPH_VERIFIER_EVALUATIONS_SCHEMA_V33: &str = r#"
CREATE TABLE native_graph_verifier_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_graph_verifier_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.6'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.noesis_graph_verifier_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 3 AND 2000 AND cases%3=0),
 successes INTEGER NOT NULL CHECK(successes BETWEEN 0 AND cases),
 metric_name TEXT NOT NULL CHECK(metric_name='verifier_route_assessment_accuracy'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 1 AND 2000000),
 created REAL NOT NULL,
 execution_receipt_json TEXT NOT NULL,
 execution_receipt_sha256 TEXT NOT NULL CHECK(length(execution_receipt_sha256)=64 AND execution_receipt_sha256 NOT GLOB '*[^0-9a-f]*'),
 UNIQUE(candidate_id,report_sha256),
 CHECK((execution_receipt_json IS NULL)=(execution_receipt_sha256 IS NULL)),
 CHECK(abs(metric_value - (1.0 * successes / cases)) < 0.000000000001)
);
CREATE INDEX native_graph_verifier_candidate_evaluations_candidate
 ON native_graph_verifier_candidate_evaluations(candidate_id,id);
CREATE TRIGGER native_graph_verifier_candidate_evaluations_quota BEFORE INSERT ON native_graph_verifier_candidate_evaluations
WHEN (SELECT count(*) FROM native_graph_verifier_candidate_evaluations)>=4096
 OR (SELECT coalesce(sum(length(report_bytes)),0) FROM native_graph_verifier_candidate_evaluations)+length(NEW.report_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'graph Verifier evaluation ledger capacity exhausted'); END;
CREATE TRIGGER native_graph_verifier_candidate_evaluations_no_update BEFORE UPDATE ON native_graph_verifier_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'graph Verifier candidate evaluations are append-only');
END;
CREATE TRIGGER native_graph_verifier_candidate_evaluations_no_delete BEFORE DELETE ON native_graph_verifier_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'graph Verifier candidate evaluations are append-only');
END;
CREATE TABLE native_graph_verifier_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES native_graph_verifier_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX native_graph_verifier_candidate_evaluation_events_record
 ON native_graph_verifier_candidate_evaluation_events(evaluation_id,id);
CREATE TRIGGER native_graph_verifier_candidate_evaluation_events_no_update BEFORE UPDATE ON native_graph_verifier_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'graph Verifier evaluation events are append-only');
END;
CREATE TRIGGER native_graph_verifier_candidate_evaluation_events_no_delete BEFORE DELETE ON native_graph_verifier_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'graph Verifier evaluation events are append-only');
END;
PRAGMA user_version=33;
"#;

const WAYPOINT_PLANNER_EVALUATIONS_SCHEMA_V34: &str = r#"
CREATE TABLE native_waypoint_planner_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_waypoint_planner_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.6'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.noesis_waypoint_planner_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 3 AND 2000),
 successes INTEGER NOT NULL CHECK(successes BETWEEN 0 AND cases),
 metric_name TEXT NOT NULL CHECK(metric_name='planner_complete_ordered_route_rate'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 1 AND 2000000),
 created REAL NOT NULL,
 execution_receipt_json TEXT NOT NULL,
 execution_receipt_sha256 TEXT NOT NULL CHECK(length(execution_receipt_sha256)=64 AND execution_receipt_sha256 NOT GLOB '*[^0-9a-f]*'),
 UNIQUE(candidate_id,report_sha256),
 CHECK(abs(metric_value - (1.0 * successes / cases)) < 0.000000000001)
);
CREATE INDEX native_waypoint_planner_candidate_evaluations_candidate
 ON native_waypoint_planner_candidate_evaluations(candidate_id,id);
CREATE TRIGGER native_waypoint_planner_candidate_evaluations_quota BEFORE INSERT ON native_waypoint_planner_candidate_evaluations
WHEN (SELECT count(*) FROM native_waypoint_planner_candidate_evaluations)>=4096
 OR (SELECT coalesce(sum(length(report_bytes)),0) FROM native_waypoint_planner_candidate_evaluations)+length(NEW.report_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'waypoint Planner evaluation ledger capacity exhausted'); END;
CREATE TRIGGER native_waypoint_planner_candidate_evaluations_no_update BEFORE UPDATE ON native_waypoint_planner_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'waypoint Planner candidate evaluations are append-only');
END;
CREATE TRIGGER native_waypoint_planner_candidate_evaluations_no_delete BEFORE DELETE ON native_waypoint_planner_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'waypoint Planner candidate evaluations are append-only');
END;
CREATE TABLE native_waypoint_planner_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES native_waypoint_planner_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX native_waypoint_planner_candidate_evaluation_events_record
 ON native_waypoint_planner_candidate_evaluation_events(evaluation_id,id);
CREATE TRIGGER native_waypoint_planner_candidate_evaluation_events_no_update BEFORE UPDATE ON native_waypoint_planner_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'waypoint Planner evaluation events are append-only');
END;
CREATE TRIGGER native_waypoint_planner_candidate_evaluation_events_no_delete BEFORE DELETE ON native_waypoint_planner_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'waypoint Planner evaluation events are append-only');
END;
PRAGMA user_version=34;
"#;

const EXPERT_REQUIREMENTS_SCHEMA_V28: &str = r#"
CREATE TABLE IF NOT EXISTS expert_requirements (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 capability TEXT NOT NULL CHECK(length(CAST(capability AS BLOB)) BETWEEN 1 AND 96),
 version INTEGER NOT NULL CHECK(version BETWEEN 1 AND 1000000),
 gap_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 gap_event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE RESTRICT,
 gap_checksum TEXT NOT NULL CHECK(length(gap_checksum)=64 AND gap_checksum NOT GLOB '*[^0-9a-f]*'),
 requirement_json TEXT NOT NULL CHECK(length(CAST(requirement_json AS BLOB)) BETWEEN 2 AND 16384),
 requirement_sha256 TEXT NOT NULL CHECK(length(requirement_sha256)=64 AND requirement_sha256 NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL,
 UNIQUE(capability,version),
 UNIQUE(id,version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum),
 UNIQUE(capability,gap_task_id,gap_event_id,gap_checksum,requirement_sha256)
);
CREATE TRIGGER IF NOT EXISTS expert_requirements_quota BEFORE INSERT ON expert_requirements
WHEN (SELECT count(*) FROM expert_requirements)>=256
BEGIN SELECT RAISE(ABORT,'Expert requirement capacity exhausted'); END;
CREATE TRIGGER IF NOT EXISTS expert_requirements_no_update BEFORE UPDATE ON expert_requirements BEGIN
 SELECT RAISE(ABORT,'Expert requirements are immutable'); END;
CREATE TRIGGER IF NOT EXISTS expert_requirements_no_delete BEFORE DELETE ON expert_requirements BEGIN
 SELECT RAISE(ABORT,'Expert requirements are retained'); END;
CREATE INDEX IF NOT EXISTS expert_requirements_capability_version ON expert_requirements(capability,version DESC);
CREATE TABLE IF NOT EXISTS expert_requirement_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 requirement_id TEXT NOT NULL REFERENCES expert_requirements(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='created'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS expert_requirement_events_requirement ON expert_requirement_events(requirement_id,id);
CREATE TRIGGER IF NOT EXISTS expert_requirement_events_no_update BEFORE UPDATE ON expert_requirement_events BEGIN
 SELECT RAISE(ABORT,'Expert requirement events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS expert_requirement_events_no_delete BEFORE DELETE ON expert_requirement_events BEGIN
 SELECT RAISE(ABORT,'Expert requirement events are append-only'); END;
CREATE TABLE IF NOT EXISTS training_job_expert_requirements (
 job_id TEXT PRIMARY KEY REFERENCES training_jobs(id) ON DELETE RESTRICT,
 requirement_id TEXT NOT NULL UNIQUE,
 requirement_version INTEGER NOT NULL CHECK(requirement_version BETWEEN 1 AND 1000000),
 requirement_sha256 TEXT NOT NULL CHECK(length(requirement_sha256)=64 AND requirement_sha256 NOT GLOB '*[^0-9a-f]*'),
 gap_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 gap_event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE RESTRICT,
 gap_checksum TEXT NOT NULL CHECK(length(gap_checksum)=64 AND gap_checksum NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL,
 FOREIGN KEY(requirement_id,requirement_version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum)
   REFERENCES expert_requirements(id,version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum) ON DELETE RESTRICT
);
CREATE TRIGGER IF NOT EXISTS training_job_expert_requirements_no_update BEFORE UPDATE ON training_job_expert_requirements BEGIN
 SELECT RAISE(ABORT,'Training job expert requirement pins are immutable'); END;
CREATE TRIGGER IF NOT EXISTS training_job_expert_requirements_no_delete BEFORE DELETE ON training_job_expert_requirements BEGIN
 SELECT RAISE(ABORT,'Training job expert requirement pins are retained'); END;
PRAGMA user_version=28;
"#;

const GRAPH_NOESIS_PAIR_BINDINGS_SCHEMA_V27: &str = r#"
CREATE UNIQUE INDEX native_model_candidates_exact_pin
 ON native_model_candidates(id,version,artifact_sha256);
CREATE TABLE graph_noesis_pair_bindings (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 version INTEGER NOT NULL UNIQUE CHECK(version BETWEEN 1 AND 1000000),
 solver_candidate_id TEXT NOT NULL,
 solver_candidate_version INTEGER NOT NULL CHECK(solver_candidate_version BETWEEN 1 AND 1000000),
 solver_artifact_sha256 TEXT NOT NULL CHECK(length(solver_artifact_sha256)=64 AND solver_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 critic_candidate_id TEXT NOT NULL,
 critic_candidate_version INTEGER NOT NULL CHECK(critic_candidate_version BETWEEN 1 AND 1000000),
 critic_artifact_sha256 TEXT NOT NULL CHECK(length(critic_artifact_sha256)=64 AND critic_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_run_sha256 TEXT NOT NULL CHECK(length(pair_run_sha256)=64 AND pair_run_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_sha256 TEXT NOT NULL CHECK(length(pair_contract_sha256)=64 AND pair_contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_json TEXT NOT NULL CHECK(length(CAST(pair_contract_json AS BLOB)) BETWEEN 2 AND 4096),
 state TEXT NOT NULL CHECK(state='inactive'),
 created REAL NOT NULL,
 CHECK(solver_candidate_id<>critic_candidate_id),
 UNIQUE(solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256),
 UNIQUE(id,version,pair_run_sha256,pair_contract_sha256),
 FOREIGN KEY(solver_candidate_id,solver_candidate_version,solver_artifact_sha256)
   REFERENCES native_model_candidates(id,version,artifact_sha256) ON DELETE RESTRICT,
 FOREIGN KEY(critic_candidate_id,critic_candidate_version,critic_artifact_sha256)
   REFERENCES native_model_candidates(id,version,artifact_sha256) ON DELETE RESTRICT
);
CREATE TRIGGER graph_noesis_pair_bindings_quota BEFORE INSERT ON graph_noesis_pair_bindings
WHEN (SELECT count(*) FROM graph_noesis_pair_bindings)>=256
BEGIN SELECT RAISE(ABORT,'Graph Noesis pair binding capacity exhausted'); END;
CREATE TRIGGER graph_noesis_pair_bindings_no_update BEFORE UPDATE ON graph_noesis_pair_bindings BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair bindings are immutable'); END;
CREATE TRIGGER graph_noesis_pair_bindings_no_delete BEFORE DELETE ON graph_noesis_pair_bindings BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair bindings are retained'); END;
CREATE TABLE graph_noesis_pair_binding_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 binding_id TEXT NOT NULL REFERENCES graph_noesis_pair_bindings(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='registered_inactive'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX graph_noesis_pair_binding_events_binding
 ON graph_noesis_pair_binding_events(binding_id,id);
CREATE TRIGGER graph_noesis_pair_binding_events_no_update BEFORE UPDATE ON graph_noesis_pair_binding_events BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair binding events are append-only'); END;
CREATE TRIGGER graph_noesis_pair_binding_events_no_delete BEFORE DELETE ON graph_noesis_pair_binding_events BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair binding events are append-only'); END;
CREATE TABLE graph_noesis_pair_binding_selections (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 revision INTEGER NOT NULL UNIQUE CHECK(revision BETWEEN 1 AND 1000000),
 action TEXT NOT NULL CHECK(action IN ('select','rollback')),
 binding_id TEXT NOT NULL,
 binding_version INTEGER NOT NULL CHECK(binding_version BETWEEN 1 AND 1000000),
 pair_run_sha256 TEXT NOT NULL CHECK(length(pair_run_sha256)=64 AND pair_run_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_sha256 TEXT NOT NULL CHECK(length(pair_contract_sha256)=64 AND pair_contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 previous_selection_id TEXT REFERENCES graph_noesis_pair_binding_selections(id) ON DELETE RESTRICT,
 rollback_target_selection_id TEXT REFERENCES graph_noesis_pair_binding_selections(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 CHECK((action='select' AND rollback_target_selection_id IS NULL)
    OR (action='rollback' AND rollback_target_selection_id IS NOT NULL)),
 FOREIGN KEY(binding_id,binding_version,pair_run_sha256,pair_contract_sha256)
   REFERENCES graph_noesis_pair_bindings(id,version,pair_run_sha256,pair_contract_sha256) ON DELETE RESTRICT
);
CREATE TRIGGER graph_noesis_pair_binding_selections_quota BEFORE INSERT ON graph_noesis_pair_binding_selections
WHEN (SELECT count(*) FROM graph_noesis_pair_binding_selections)>=1024
BEGIN SELECT RAISE(ABORT,'Graph Noesis pair selection history capacity exhausted'); END;
CREATE TRIGGER graph_noesis_pair_binding_selections_no_update BEFORE UPDATE ON graph_noesis_pair_binding_selections BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair selection history is append-only'); END;
CREATE TRIGGER graph_noesis_pair_binding_selections_no_delete BEFORE DELETE ON graph_noesis_pair_binding_selections BEGIN
 SELECT RAISE(ABORT,'Graph Noesis pair selection history is retained'); END;
PRAGMA user_version=27;
"#;

const PROJECT_MEMORY_PROPOSALS_SCHEMA_V25: &str = r#"
CREATE TABLE project_memory_proposals (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 project_id TEXT NOT NULL,
 profile_version INTEGER NOT NULL CHECK(profile_version BETWEEN 1 AND 1000000),
 profile_sha256 TEXT NOT NULL CHECK(length(profile_sha256)=64 AND profile_sha256 NOT GLOB '*[^0-9a-f]*'),
 record_json TEXT NOT NULL CHECK(length(CAST(record_json AS BLOB)) BETWEEN 2 AND 16384),
 record_sha256 TEXT NOT NULL CHECK(length(record_sha256)=64 AND record_sha256 NOT GLOB '*[^0-9a-f]*'),
 episode_sources_json TEXT NOT NULL CHECK(length(CAST(episode_sources_json AS BLOB)) BETWEEN 2 AND 12000),
 episode_sources_sha256 TEXT NOT NULL CHECK(length(episode_sources_sha256)=64 AND episode_sources_sha256 NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL
);
CREATE INDEX project_memory_proposals_profile ON project_memory_proposals(project_id,profile_version,created DESC,id);
CREATE TRIGGER project_memory_proposals_quota BEFORE INSERT ON project_memory_proposals
WHEN (SELECT count(*) FROM project_memory_proposals)>=1024
 OR (SELECT count(*) FROM project_memory_proposals WHERE project_id=NEW.project_id AND profile_version=NEW.profile_version)>=64
 OR (SELECT coalesce(sum(length(record_json)+length(episode_sources_json)),0) FROM project_memory_proposals)+length(NEW.record_json)+length(NEW.episode_sources_json)>64000000
BEGIN SELECT RAISE(ABORT,'Project memory proposal capacity exhausted'); END;
CREATE TRIGGER project_memory_proposals_no_update BEFORE UPDATE ON project_memory_proposals BEGIN
 SELECT RAISE(ABORT,'Project memory proposals are immutable'); END;
CREATE TRIGGER project_memory_proposals_no_delete BEFORE DELETE ON project_memory_proposals BEGIN
 SELECT RAISE(ABORT,'Project memory proposals are retained'); END;
CREATE TABLE project_memory_proposal_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 proposal_id TEXT NOT NULL REFERENCES project_memory_proposals(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind IN ('proposed','approved','rejected','published')),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE UNIQUE INDEX project_memory_proposal_one_proposal ON project_memory_proposal_events(proposal_id) WHERE kind='proposed';
CREATE UNIQUE INDEX project_memory_proposal_one_review ON project_memory_proposal_events(proposal_id) WHERE kind IN ('approved','rejected');
CREATE UNIQUE INDEX project_memory_proposal_one_publish ON project_memory_proposal_events(proposal_id) WHERE kind='published';
CREATE INDEX project_memory_proposal_events_record ON project_memory_proposal_events(proposal_id,id);
CREATE TRIGGER project_memory_proposal_events_quota BEFORE INSERT ON project_memory_proposal_events
WHEN (SELECT count(*) FROM project_memory_proposal_events)>=3072
 OR (SELECT count(*) FROM project_memory_proposal_events WHERE proposal_id=NEW.proposal_id)>=3
BEGIN SELECT RAISE(ABORT,'Project memory proposal event capacity exhausted'); END;
CREATE TRIGGER project_memory_proposal_events_review_gate BEFORE INSERT ON project_memory_proposal_events
WHEN (NEW.kind='proposed' AND EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=NEW.proposal_id))
 OR (NEW.kind IN ('approved','rejected') AND (NOT EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=NEW.proposal_id AND kind='proposed')
   OR EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=NEW.proposal_id AND kind IN ('approved','rejected','published'))))
 OR (NEW.kind='published' AND (NOT EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=NEW.proposal_id AND kind='approved')
   OR NOT EXISTS(SELECT 1 FROM project_memory_records WHERE id=NEW.proposal_id)))
BEGIN SELECT RAISE(ABORT,'Project memory proposal review or publication gate failed'); END;
CREATE TRIGGER project_memory_proposal_events_no_update BEFORE UPDATE ON project_memory_proposal_events BEGIN
 SELECT RAISE(ABORT,'Project memory proposal events are append-only'); END;
CREATE TRIGGER project_memory_proposal_events_no_delete BEFORE DELETE ON project_memory_proposal_events BEGIN
 SELECT RAISE(ABORT,'Project memory proposal events are append-only'); END;
PRAGMA user_version=25;
"#;

const PRAXIS_CANDIDATE_EVALUATIONS_SCHEMA_V24: &str = r#"
CREATE TABLE praxis_model_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.praxis_maze_dispatch_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.0'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.praxis_maze_dispatch_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 cases INTEGER NOT NULL CHECK(cases=18),
 teacher_matches INTEGER NOT NULL CHECK(teacher_matches BETWEEN 0 AND cases),
 feasible_dispatches INTEGER NOT NULL CHECK(feasible_dispatches=cases),
 resource_device TEXT NOT NULL CHECK(resource_device='cpu'),
 max_inference_calls INTEGER NOT NULL CHECK(max_inference_calls=18),
 inference_calls INTEGER NOT NULL CHECK(inference_calls=cases),
 max_wall_millis INTEGER NOT NULL CHECK(max_wall_millis=30000),
 elapsed_millis INTEGER NOT NULL CHECK(elapsed_millis BETWEEN 0 AND max_wall_millis),
 metric_name TEXT NOT NULL CHECK(metric_name='held_out_teacher_agreement'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 feasibility_rate REAL NOT NULL CHECK(feasibility_rate=1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 2 AND 2000000),
 created REAL NOT NULL,
 UNIQUE(candidate_id,report_sha256),
 FOREIGN KEY(candidate_id) REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 CHECK(abs(metric_value - (1.0 * teacher_matches / cases)) < 0.000000000001)
);
CREATE INDEX praxis_model_candidate_evaluations_candidate
 ON praxis_model_candidate_evaluations(candidate_id,created DESC,id);
CREATE TRIGGER praxis_model_candidate_evaluations_quota BEFORE INSERT ON praxis_model_candidate_evaluations
WHEN (SELECT count(*) FROM praxis_model_candidate_evaluations)>=1024
 OR (SELECT count(*) FROM praxis_model_candidate_evaluations WHERE candidate_id=NEW.candidate_id)>=64
 OR (SELECT coalesce(sum(length(report_bytes)),0) FROM praxis_model_candidate_evaluations)+length(NEW.report_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'Praxis candidate evaluation capacity exhausted'); END;
CREATE TRIGGER praxis_model_candidate_evaluations_no_update BEFORE UPDATE ON praxis_model_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'Praxis candidate evaluations are immutable');
END;
CREATE TRIGGER praxis_model_candidate_evaluations_no_delete BEFORE DELETE ON praxis_model_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'Praxis candidate evaluations are retained');
END;
CREATE TABLE praxis_model_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES praxis_model_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='praxis_evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE TRIGGER praxis_model_candidate_evaluation_events_no_update BEFORE UPDATE ON praxis_model_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Praxis candidate evaluation events are append-only');
END;
CREATE TRIGGER praxis_model_candidate_evaluation_events_no_delete BEFORE DELETE ON praxis_model_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Praxis candidate evaluation events are retained');
END;
PRAGMA user_version=24;
"#;

const PRAXIS_SESSIONS_SCHEMA_V18: &str = r#"
CREATE TABLE praxis_sessions (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 model_id TEXT NOT NULL CHECK(length(CAST(model_id AS BLOB)) BETWEEN 1 AND 128),
 artifact_sha256 TEXT NOT NULL CHECK(length(CAST(artifact_sha256 AS BLOB)) BETWEEN 1 AND 160),
 candidate_id TEXT CHECK(candidate_id IS NULL OR length(CAST(candidate_id AS BLOB))=36),
 candidate_version INTEGER CHECK(candidate_version IS NULL OR candidate_version BETWEEN 1 AND 1000000),
 memory_json TEXT NOT NULL CHECK(length(CAST(memory_json AS BLOB)) BETWEEN 2 AND 32768),
 cycle INTEGER NOT NULL CHECK(cycle BETWEEN 0 AND 4096),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 4096),
 steps INTEGER NOT NULL CHECK(steps BETWEEN 0 AND 64),
 status TEXT NOT NULL CHECK(status IN ('active','running','interrupted','closed')),
 created REAL NOT NULL, updated REAL NOT NULL,
 CHECK((candidate_id IS NULL)=(candidate_version IS NULL))
);
CREATE INDEX praxis_sessions_status_updated ON praxis_sessions(status,updated);
CREATE TRIGGER praxis_sessions_quota BEFORE INSERT ON praxis_sessions
WHEN (SELECT count(*) FROM praxis_sessions)>=4096
BEGIN SELECT RAISE(ABORT,'Praxis session capacity exhausted'); END;
PRAGMA user_version=18;
"#;

const NOESIS_SESSIONS_SCHEMA_V19: &str = r#"
CREATE TABLE noesis_sessions (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 mechanism TEXT NOT NULL CHECK(mechanism IN ('solver','critic','explorer','planner','reflector')),
 model_id TEXT NOT NULL CHECK(length(CAST(model_id AS BLOB)) BETWEEN 1 AND 128),
 artifact_sha256 TEXT NOT NULL CHECK(length(CAST(artifact_sha256 AS BLOB)) BETWEEN 1 AND 160),
 candidate_id TEXT CHECK(candidate_id IS NULL OR length(CAST(candidate_id AS BLOB))=36),
 candidate_version INTEGER CHECK(candidate_version IS NULL OR candidate_version BETWEEN 1 AND 1000000),
 state_json TEXT NOT NULL CHECK(length(CAST(state_json AS BLOB)) BETWEEN 2 AND 262144),
 cycle INTEGER NOT NULL CHECK(cycle BETWEEN 0 AND 4096),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 4096),
 steps INTEGER NOT NULL CHECK(steps BETWEEN 0 AND 64),
 status TEXT NOT NULL CHECK(status IN ('active','running','interrupted','closed')),
 created REAL NOT NULL, updated REAL NOT NULL,
 CHECK((candidate_id IS NULL)=(candidate_version IS NULL))
);
CREATE INDEX noesis_sessions_status_updated ON noesis_sessions(status,updated);
CREATE TRIGGER noesis_sessions_quota BEFORE INSERT ON noesis_sessions
WHEN (SELECT count(*) FROM noesis_sessions)>=4096
BEGIN SELECT RAISE(ABORT,'Noesis session capacity exhausted'); END;
PRAGMA user_version=19;
"#;

const NOESIS_PAIR_SESSIONS_SCHEMA_V20: &str = r#"
CREATE TABLE IF NOT EXISTS noesis_pair_sessions (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 contract_sha256 TEXT NOT NULL CHECK(length(contract_sha256)=64 AND contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 solver_state_json TEXT NOT NULL CHECK(length(CAST(solver_state_json AS BLOB)) BETWEEN 2 AND 262144),
 critic_state_json TEXT NOT NULL CHECK(length(CAST(critic_state_json AS BLOB)) BETWEEN 2 AND 262144),
 cycle INTEGER NOT NULL CHECK(cycle BETWEEN 0 AND 4096),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 4096),
 steps INTEGER NOT NULL CHECK(steps BETWEEN 0 AND 64),
 status TEXT NOT NULL CHECK(status IN ('active','running','interrupted','closed')),
 created REAL NOT NULL, updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS noesis_pair_sessions_status_updated ON noesis_pair_sessions(status,updated);
CREATE TRIGGER IF NOT EXISTS noesis_pair_sessions_quota BEFORE INSERT ON noesis_pair_sessions
WHEN (SELECT count(*) FROM noesis_pair_sessions)>=4096
BEGIN SELECT RAISE(ABORT,'Noesis pair session capacity exhausted'); END;
PRAGMA user_version=20;
"#;

const NOESIS_PAIR_CANDIDATES_SCHEMA_V21: &str = r#"
CREATE TABLE noesis_pair_candidates (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 version INTEGER NOT NULL CHECK(version BETWEEN 1 AND 1000000),
 job_id TEXT NOT NULL UNIQUE REFERENCES training_jobs(id) ON DELETE RESTRICT,
 spec_sha256 TEXT NOT NULL CHECK(length(spec_sha256)=64 AND spec_sha256 NOT GLOB '*[^0-9a-f]*'),
 trainer_sha256 TEXT NOT NULL CHECK(length(trainer_sha256)=64 AND trainer_sha256 NOT GLOB '*[^0-9a-f]*'),
 artifact_kind TEXT NOT NULL CHECK(artifact_kind='artifact'),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 artifact_bytes INTEGER NOT NULL CHECK(artifact_bytes BETWEEN 1 AND 64000000),
 pair_run_sha256 TEXT NOT NULL CHECK(length(pair_run_sha256)=64 AND pair_run_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_sha256 TEXT NOT NULL CHECK(length(pair_contract_sha256)=64 AND pair_contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state='inactive'),
 created REAL NOT NULL,
 UNIQUE(version),
 FOREIGN KEY(job_id,artifact_kind,artifact_sha256)
   REFERENCES training_job_blobs(job_id,kind,sha256) ON DELETE RESTRICT
);
CREATE TRIGGER noesis_pair_candidates_quota BEFORE INSERT ON noesis_pair_candidates
WHEN (SELECT count(*) FROM noesis_pair_candidates)>=256
BEGIN SELECT RAISE(ABORT,'Noesis pair candidate registry capacity exhausted'); END;
CREATE TRIGGER noesis_pair_candidates_no_update BEFORE UPDATE ON noesis_pair_candidates BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidates are immutable');
END;
CREATE TRIGGER noesis_pair_candidates_no_delete BEFORE DELETE ON noesis_pair_candidates BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidates are retained');
END;
CREATE TABLE noesis_pair_candidate_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 candidate_id TEXT NOT NULL REFERENCES noesis_pair_candidates(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='registered_inactive'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX noesis_pair_candidate_events_candidate
 ON noesis_pair_candidate_events(candidate_id,id);
CREATE TRIGGER noesis_pair_candidate_events_no_update BEFORE UPDATE ON noesis_pair_candidate_events BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate events are append-only');
END;
CREATE TRIGGER noesis_pair_candidate_events_no_delete BEFORE DELETE ON noesis_pair_candidate_events BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate events are append-only');
END;
PRAGMA user_version=21;
"#;

const NOESIS_PAIR_SELECTIONS_SCHEMA_V22: &str = r#"
CREATE TABLE noesis_pair_candidate_selections (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 1 AND 1000000) UNIQUE,
 action TEXT NOT NULL CHECK(action IN ('select','rollback')),
 candidate_id TEXT NOT NULL REFERENCES noesis_pair_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 previous_selection_id TEXT REFERENCES noesis_pair_candidate_selections(id) ON DELETE RESTRICT,
 rollback_target_selection_id TEXT REFERENCES noesis_pair_candidate_selections(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 CHECK((action='select' AND rollback_target_selection_id IS NULL)
    OR (action='rollback' AND rollback_target_selection_id IS NOT NULL))
);
CREATE INDEX noesis_pair_candidate_selections_current
 ON noesis_pair_candidate_selections(revision DESC);
CREATE TRIGGER noesis_pair_candidate_selections_quota BEFORE INSERT ON noesis_pair_candidate_selections
WHEN (SELECT count(*) FROM noesis_pair_candidate_selections)>=1024
BEGIN SELECT RAISE(ABORT,'Noesis pair selection history capacity exhausted'); END;
CREATE TRIGGER noesis_pair_candidate_selections_no_update BEFORE UPDATE ON noesis_pair_candidate_selections BEGIN
 SELECT RAISE(ABORT,'Noesis pair selection history is append-only');
END;
CREATE TRIGGER noesis_pair_candidate_selections_no_delete BEFORE DELETE ON noesis_pair_candidate_selections BEGIN
 SELECT RAISE(ABORT,'Noesis pair selection history is retained');
END;
PRAGMA user_version=22;
"#;

const NOESIS_PAIR_EVALUATIONS_SCHEMA_V23: &str = r#"
CREATE UNIQUE INDEX noesis_pair_candidates_exact_binding
 ON noesis_pair_candidates(id,version,artifact_sha256,pair_run_sha256,pair_contract_sha256);
CREATE TABLE noesis_pair_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL REFERENCES noesis_pair_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_run_sha256 TEXT NOT NULL CHECK(length(pair_run_sha256)=64 AND pair_run_sha256 NOT GLOB '*[^0-9a-f]*'),
 pair_contract_sha256 TEXT NOT NULL CHECK(length(pair_contract_sha256)=64 AND pair_contract_sha256 NOT GLOB '*[^0-9a-f]*'),
 solver_artifact_sha256 TEXT NOT NULL CHECK(length(solver_artifact_sha256)=64 AND solver_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 critic_artifact_sha256 TEXT NOT NULL CHECK(length(critic_artifact_sha256)=64 AND critic_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_solver_critic_pair_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(length(CAST(evaluator_revision AS BLOB)) BETWEEN 1 AND 64),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.noesis_solver_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(length(CAST(snapshot_generator_revision AS BLOB)) BETWEEN 1 AND 32),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 1 AND 1024),
 learned_critic_accepts INTEGER NOT NULL CHECK(learned_critic_accepts BETWEEN 0 AND cases),
 learned_verified_routes INTEGER NOT NULL CHECK(learned_verified_routes BETWEEN 0 AND learned_critic_accepts),
 learned_verified_route_rate REAL NOT NULL CHECK(learned_verified_route_rate BETWEEN 0 AND 1),
 zero_message_critic_accepts INTEGER NOT NULL CHECK(zero_message_critic_accepts BETWEEN 0 AND cases),
 zero_message_verified_routes INTEGER NOT NULL CHECK(zero_message_verified_routes BETWEEN 0 AND zero_message_critic_accepts),
 zero_message_verified_route_rate REAL NOT NULL CHECK(zero_message_verified_route_rate BETWEEN 0 AND 1),
 metric_name TEXT NOT NULL CHECK(metric_name='verified_shortest_route_rate_after_critic_acceptance'),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 2 AND 2000000),
 created REAL NOT NULL,
 UNIQUE(candidate_id,report_sha256),
 FOREIGN KEY(candidate_id,candidate_version,artifact_sha256,pair_run_sha256,pair_contract_sha256)
   REFERENCES noesis_pair_candidates(id,version,artifact_sha256,pair_run_sha256,pair_contract_sha256)
   ON DELETE RESTRICT
);
CREATE INDEX noesis_pair_candidate_evaluations_candidate
 ON noesis_pair_candidate_evaluations(candidate_id,created DESC,id);
CREATE TRIGGER noesis_pair_candidate_evaluations_quota BEFORE INSERT ON noesis_pair_candidate_evaluations
WHEN (SELECT count(*) FROM noesis_pair_candidate_evaluations)>=1024
  OR (SELECT count(*) FROM noesis_pair_candidate_evaluations WHERE candidate_id=NEW.candidate_id)>=64
BEGIN SELECT RAISE(ABORT,'Noesis pair candidate evaluation capacity exhausted'); END;
CREATE TRIGGER noesis_pair_candidate_evaluations_no_update BEFORE UPDATE ON noesis_pair_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate evaluations are immutable');
END;
CREATE TRIGGER noesis_pair_candidate_evaluations_no_delete BEFORE DELETE ON noesis_pair_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate evaluations are retained');
END;
CREATE TABLE noesis_pair_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES noesis_pair_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='pair_evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX noesis_pair_candidate_evaluation_events_record
 ON noesis_pair_candidate_evaluation_events(evaluation_id,id);
CREATE TRIGGER noesis_pair_candidate_evaluation_events_no_update BEFORE UPDATE ON noesis_pair_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate evaluation events are append-only');
END;
CREATE TRIGGER noesis_pair_candidate_evaluation_events_no_delete BEFORE DELETE ON noesis_pair_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'Noesis pair candidate evaluation events are append-only');
END;
PRAGMA user_version=23;
"#;

const NATIVE_CANDIDATES_SCHEMA_V14: &str = r#"
CREATE TABLE native_model_candidates (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 capability TEXT NOT NULL CHECK(length(CAST(capability AS BLOB)) BETWEEN 1 AND 96),
 role TEXT NOT NULL CHECK(length(CAST(role AS BLOB)) BETWEEN 1 AND 32),
 version INTEGER NOT NULL CHECK(version BETWEEN 1 AND 1000000),
 job_id TEXT NOT NULL UNIQUE REFERENCES training_jobs(id) ON DELETE RESTRICT,
 spec_sha256 TEXT NOT NULL CHECK(length(spec_sha256)=64 AND spec_sha256 NOT GLOB '*[^0-9a-f]*'),
 trainer_sha256 TEXT NOT NULL CHECK(length(trainer_sha256)=64 AND trainer_sha256 NOT GLOB '*[^0-9a-f]*'),
 architecture_id TEXT NOT NULL CHECK(length(CAST(architecture_id AS BLOB)) BETWEEN 1 AND 96),
 architecture_revision TEXT NOT NULL CHECK(length(CAST(architecture_revision AS BLOB)) BETWEEN 1 AND 64),
 artifact_kind TEXT NOT NULL DEFAULT 'artifact' CHECK(artifact_kind='artifact'),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 artifact_bytes INTEGER NOT NULL CHECK(artifact_bytes BETWEEN 1 AND 64000000),
 evaluation_sha256 TEXT NOT NULL CHECK(length(evaluation_sha256)=64 AND evaluation_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state='inactive'),
 created REAL NOT NULL,
 UNIQUE(capability,role,version),
 FOREIGN KEY(job_id,artifact_kind,artifact_sha256)
   REFERENCES training_job_blobs(job_id,kind,sha256) ON DELETE RESTRICT
);
CREATE INDEX native_model_candidates_role_version
 ON native_model_candidates(capability,role,version DESC);
CREATE TRIGGER native_model_candidates_quota BEFORE INSERT ON native_model_candidates
WHEN (SELECT count(*) FROM native_model_candidates)>=1024
BEGIN SELECT RAISE(ABORT,'native model candidate registry capacity exhausted'); END;
CREATE TRIGGER native_model_candidates_no_update BEFORE UPDATE ON native_model_candidates BEGIN
 SELECT RAISE(ABORT,'native model candidates are immutable');
END;
CREATE TRIGGER native_model_candidates_no_delete BEFORE DELETE ON native_model_candidates BEGIN
 SELECT RAISE(ABORT,'native model candidates are retained');
END;
CREATE TABLE native_model_candidate_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='registered_inactive'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX native_model_candidate_events_candidate
 ON native_model_candidate_events(candidate_id,id);
CREATE TRIGGER native_model_candidate_events_no_update BEFORE UPDATE ON native_model_candidate_events BEGIN
 SELECT RAISE(ABORT,'native candidate events are append-only');
END;
CREATE TRIGGER native_model_candidate_events_no_delete BEFORE DELETE ON native_model_candidate_events BEGIN
 SELECT RAISE(ABORT,'native candidate events are append-only');
END;
PRAGMA user_version=14;
"#;

const NATIVE_CANDIDATE_EVALUATIONS_SCHEMA_V16: &str = r#"
CREATE TABLE native_model_candidate_evaluations (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 evaluator_id TEXT NOT NULL CHECK(evaluator_id='jev_lab.noesis_solver_evaluator'),
 evaluator_revision TEXT NOT NULL CHECK(evaluator_revision='0.1.1'),
 evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_sha256 TEXT NOT NULL CHECK(length(snapshot_sha256)=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 snapshot_split TEXT NOT NULL CHECK(snapshot_split='held_out_test'),
 snapshot_generator_id TEXT NOT NULL CHECK(snapshot_generator_id='jev_lab.noesis_solver_snapshot'),
 snapshot_generator_revision TEXT NOT NULL CHECK(snapshot_generator_revision='1'),
 cases INTEGER NOT NULL CHECK(cases BETWEEN 1 AND 10000),
 successes INTEGER NOT NULL CHECK(successes BETWEEN 0 AND cases),
 metric_name TEXT NOT NULL CHECK(metric_name='solver_trajectory_success_rate'),
 metric_value REAL NOT NULL CHECK(metric_value BETWEEN 0.0 AND 1.0),
 independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
 report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
 report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 1 AND 2000000),
 created REAL NOT NULL,
 UNIQUE(candidate_id,report_sha256),
 CHECK(length(report_bytes)>0),
 CHECK(abs(metric_value - (1.0 * successes / cases)) < 0.000000000001)
);
CREATE INDEX native_model_candidate_evaluations_candidate
 ON native_model_candidate_evaluations(candidate_id,id);
CREATE TRIGGER native_model_candidate_evaluations_quota BEFORE INSERT ON native_model_candidate_evaluations
WHEN (SELECT count(*) FROM native_model_candidate_evaluations)>=4096
 OR (SELECT coalesce(sum(length(report_bytes)),0) FROM native_model_candidate_evaluations)+length(NEW.report_bytes)>64000000
BEGIN SELECT RAISE(ABORT,'native candidate evaluation ledger capacity exhausted'); END;
CREATE TRIGGER native_model_candidate_evaluations_no_update BEFORE UPDATE ON native_model_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'native candidate evaluations are append-only');
END;
CREATE TRIGGER native_model_candidate_evaluations_no_delete BEFORE DELETE ON native_model_candidate_evaluations BEGIN
 SELECT RAISE(ABORT,'native candidate evaluations are append-only');
END;
CREATE TABLE native_model_candidate_evaluation_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 evaluation_id TEXT NOT NULL REFERENCES native_model_candidate_evaluations(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind='evaluation_recorded'),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX native_model_candidate_evaluation_events_record
 ON native_model_candidate_evaluation_events(evaluation_id,id);
CREATE TRIGGER native_model_candidate_evaluation_events_no_update BEFORE UPDATE ON native_model_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'native candidate evaluation events are append-only');
END;
CREATE TRIGGER native_model_candidate_evaluation_events_no_delete BEFORE DELETE ON native_model_candidate_evaluation_events BEGIN
 SELECT RAISE(ABORT,'native candidate evaluation events are append-only');
END;
PRAGMA user_version=16;
"#;

const NATIVE_CANDIDATE_SELECTIONS_SCHEMA_V17: &str = r#"
CREATE TABLE native_model_selections (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 capability TEXT NOT NULL CHECK(length(CAST(capability AS BLOB)) BETWEEN 1 AND 96),
 role TEXT NOT NULL CHECK(length(CAST(role AS BLOB)) BETWEEN 1 AND 32),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 1 AND 1000000),
 action TEXT NOT NULL CHECK(action IN ('select','rollback')),
 candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
 candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
 artifact_sha256 TEXT NOT NULL CHECK(length(artifact_sha256)=64 AND artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
 previous_selection_id TEXT REFERENCES native_model_selections(id) ON DELETE RESTRICT,
 rollback_target_selection_id TEXT REFERENCES native_model_selections(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 UNIQUE(capability,role,revision),
 CHECK((action='select' AND rollback_target_selection_id IS NULL)
    OR (action='rollback' AND rollback_target_selection_id IS NOT NULL))
);
CREATE INDEX native_model_selections_current
 ON native_model_selections(capability,role,revision DESC);
CREATE INDEX native_model_selections_candidate
 ON native_model_selections(candidate_id,revision DESC);
CREATE TRIGGER native_model_selections_quota BEFORE INSERT ON native_model_selections
WHEN (SELECT count(*) FROM native_model_selections)>=8192
 OR (SELECT count(*) FROM native_model_selections WHERE capability=NEW.capability AND role=NEW.role)>=1024
BEGIN SELECT RAISE(ABORT,'native model selection history capacity exhausted'); END;
CREATE TRIGGER native_model_selections_no_update BEFORE UPDATE ON native_model_selections BEGIN
 SELECT RAISE(ABORT,'native model selection history is append-only');
END;
CREATE TRIGGER native_model_selections_no_delete BEFORE DELETE ON native_model_selections BEGIN
 SELECT RAISE(ABORT,'native model selection history is retained');
END;
PRAGMA user_version=17;
"#;

const MANAGED_RESIDENCY_SCHEMA: &str = r#"
CREATE TABLE managed_residency_receipts (
 receipt_id TEXT PRIMARY KEY CHECK(length(CAST(receipt_id AS BLOB)) BETWEEN 1 AND 64),
 endpoint TEXT NOT NULL CHECK(length(CAST(endpoint AS BLOB)) BETWEEN 1 AND 512),
 instance_id TEXT NOT NULL CHECK(length(CAST(instance_id AS BLOB)) BETWEEN 1 AND 256),
 receipt_json TEXT NOT NULL CHECK(length(CAST(receipt_json AS BLOB)) BETWEEN 2 AND 8192),
 receipt_sha256 TEXT NOT NULL CHECK(length(receipt_sha256)=64 AND receipt_sha256 NOT GLOB '*[^0-9a-f]*'),
 current_inventory_sha256 TEXT NOT NULL CHECK(length(current_inventory_sha256)=64 AND current_inventory_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state IN ('active','release_requested','released','quarantined')),
 load_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 release_task_id TEXT REFERENCES tasks(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 updated REAL NOT NULL
);
CREATE UNIQUE INDEX managed_residency_active_identity ON managed_residency_receipts(endpoint,instance_id)
 WHERE state!='released';
CREATE INDEX managed_residency_state ON managed_residency_receipts(state,endpoint,updated);
CREATE INDEX managed_residency_event_scan ON events(kind,source,id)
 WHERE kind='model_residency' AND source='human-cli';
CREATE TRIGGER managed_residency_identity_immutable
BEFORE UPDATE OF receipt_id,endpoint,instance_id,receipt_json,receipt_sha256,load_task_id,created
ON managed_residency_receipts
BEGIN
 SELECT RAISE(ABORT,'managed residency receipt identity is immutable');
END;
PRAGMA user_version=7;
"#;

const MANAGED_RESIDENCY_SCHEMA_V8: &str = r#"
-- Copy schema-7 receipt rows verbatim while adding an explicit retired state.
-- Existing external observations are not adopted or rewritten.
DROP INDEX managed_residency_active_identity;
DROP INDEX managed_residency_state;
DROP TRIGGER managed_residency_identity_immutable;
CREATE TABLE managed_residency_receipts_v8 (
 receipt_id TEXT PRIMARY KEY CHECK(length(CAST(receipt_id AS BLOB)) BETWEEN 1 AND 64),
 endpoint TEXT NOT NULL CHECK(length(CAST(endpoint AS BLOB)) BETWEEN 1 AND 512),
 instance_id TEXT NOT NULL CHECK(length(CAST(instance_id AS BLOB)) BETWEEN 1 AND 256),
 receipt_json TEXT NOT NULL CHECK(length(CAST(receipt_json AS BLOB)) BETWEEN 2 AND 8192),
 receipt_sha256 TEXT NOT NULL CHECK(length(receipt_sha256)=64 AND receipt_sha256 NOT GLOB '*[^0-9a-f]*'),
 current_inventory_sha256 TEXT NOT NULL CHECK(length(current_inventory_sha256)=64 AND current_inventory_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state IN ('active','release_requested','released','quarantined','retired')),
 load_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 release_task_id TEXT REFERENCES tasks(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 updated REAL NOT NULL
);
INSERT INTO managed_residency_receipts_v8
 SELECT receipt_id,endpoint,instance_id,receipt_json,receipt_sha256,current_inventory_sha256,state,load_task_id,release_task_id,created,updated
 FROM managed_residency_receipts;
DROP TABLE managed_residency_receipts;
ALTER TABLE managed_residency_receipts_v8 RENAME TO managed_residency_receipts;
CREATE UNIQUE INDEX managed_residency_active_identity ON managed_residency_receipts(endpoint,instance_id)
 WHERE state NOT IN ('released','retired');
CREATE INDEX managed_residency_state ON managed_residency_receipts(state,endpoint,updated);
CREATE TRIGGER managed_residency_identity_immutable
BEFORE UPDATE OF receipt_id,endpoint,instance_id,receipt_json,receipt_sha256,load_task_id,created
ON managed_residency_receipts
BEGIN
 SELECT RAISE(ABORT,'managed residency receipt identity is immutable');
END;

CREATE TABLE managed_residency_resolutions (
 resolution_id TEXT PRIMARY KEY CHECK(length(CAST(resolution_id AS BLOB))=36),
 original_task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id) ON DELETE RESTRICT,
 resolver_task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id) ON DELETE RESTRICT,
 endpoint TEXT NOT NULL CHECK(length(CAST(endpoint AS BLOB)) BETWEEN 1 AND 512),
 operation TEXT NOT NULL CHECK(operation IN ('load_absent','release_absent')),
 query_evidence_sha256 TEXT NOT NULL CHECK(length(query_evidence_sha256)=64 AND query_evidence_sha256 NOT GLOB '*[^0-9a-f]*'),
 intent_sha256 TEXT NOT NULL CHECK(length(intent_sha256)=64 AND intent_sha256 NOT GLOB '*[^0-9a-f]*'),
 inventory_sha256 TEXT NOT NULL CHECK(length(inventory_sha256)=64 AND inventory_sha256 NOT GLOB '*[^0-9a-f]*'),
 model_key TEXT CHECK(model_key IS NULL OR length(CAST(model_key AS BLOB)) BETWEEN 1 AND 256),
 model_type TEXT CHECK(model_type IS NULL OR model_type IN ('llm','embedding','decision')),
 context_length INTEGER CHECK(context_length IS NULL OR context_length BETWEEN 1 AND 32768),
 receipt_id TEXT CHECK(receipt_id IS NULL OR length(CAST(receipt_id AS BLOB)) BETWEEN 1 AND 64),
 instance_id TEXT CHECK(instance_id IS NULL OR length(CAST(instance_id AS BLOB)) BETWEEN 1 AND 256),
 operator_approved INTEGER NOT NULL CHECK(operator_approved=1),
 provider_stop_acknowledged INTEGER NOT NULL CHECK(provider_stop_acknowledged=1),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256)=64 AND payload_sha256 NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL,
 CHECK((operation='load_absent' AND model_key IS NOT NULL AND model_type IS NOT NULL AND context_length IS NOT NULL AND receipt_id IS NULL AND instance_id IS NULL)
    OR (operation='release_absent' AND model_key IS NULL AND model_type IS NULL AND context_length IS NULL AND receipt_id IS NOT NULL AND instance_id IS NOT NULL))
);
CREATE INDEX native_task_lifecycle_history ON events(kind,source,id) WHERE kind='native_task_lifecycle' AND source='human-cli';
CREATE INDEX managed_residency_resolution_task_endpoint ON managed_residency_resolutions(original_task_id,endpoint);
CREATE TRIGGER managed_residency_resolution_no_update
BEFORE UPDATE ON managed_residency_resolutions BEGIN
 SELECT RAISE(ABORT,'managed residency resolutions are append-only');
END;
CREATE TRIGGER managed_residency_resolution_no_delete
BEFORE DELETE ON managed_residency_resolutions BEGIN
 SELECT RAISE(ABORT,'managed residency resolutions are append-only');
END;

CREATE TABLE managed_residency_resolution_members (
 resolution_id TEXT NOT NULL REFERENCES managed_residency_resolutions(resolution_id) ON DELETE RESTRICT,
 receipt_id TEXT NOT NULL,
 member_json TEXT NOT NULL CHECK(length(CAST(member_json AS BLOB)) BETWEEN 2 AND 16384),
 member_sha256 TEXT NOT NULL CHECK(length(member_sha256)=64 AND member_sha256 NOT GLOB '*[^0-9a-f]*'),
 PRIMARY KEY(resolution_id,receipt_id)
);
CREATE INDEX managed_resolution_member_receipt ON managed_residency_resolution_members(receipt_id,resolution_id);
CREATE TRIGGER managed_resolution_member_no_update BEFORE UPDATE ON managed_residency_resolution_members BEGIN
 SELECT RAISE(ABORT,'resolution members are immutable'); END;
CREATE TRIGGER managed_resolution_member_no_delete BEFORE DELETE ON managed_residency_resolution_members BEGIN
 SELECT RAISE(ABORT,'resolution members are immutable'); END;

CREATE TABLE managed_residency_receipt_archive (
 receipt_id TEXT PRIMARY KEY CHECK(length(CAST(receipt_id AS BLOB)) BETWEEN 1 AND 64),
 endpoint TEXT NOT NULL CHECK(length(CAST(endpoint AS BLOB)) BETWEEN 1 AND 512),
 instance_id TEXT NOT NULL CHECK(length(CAST(instance_id AS BLOB)) BETWEEN 1 AND 256),
 receipt_json TEXT NOT NULL CHECK(length(CAST(receipt_json AS BLOB)) BETWEEN 2 AND 8192),
 receipt_sha256 TEXT NOT NULL CHECK(length(receipt_sha256)=64 AND receipt_sha256 NOT GLOB '*[^0-9a-f]*'),
 current_inventory_sha256 TEXT NOT NULL CHECK(length(current_inventory_sha256)=64 AND current_inventory_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state IN ('released','retired')),
 load_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 release_task_id TEXT REFERENCES tasks(id) ON DELETE RESTRICT,
 created REAL NOT NULL,
 updated REAL NOT NULL,
 archived_at REAL NOT NULL,
 retirement_task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
 archive_sha256 TEXT NOT NULL CHECK(length(archive_sha256)=64 AND archive_sha256 NOT GLOB '*[^0-9a-f]*'),
 CHECK(state!='released' OR release_task_id IS NOT NULL)
);
CREATE INDEX managed_residency_archive_endpoint ON managed_residency_receipt_archive(endpoint,receipt_id);
CREATE INDEX managed_residency_archive_load_task ON managed_residency_receipt_archive(load_task_id);
CREATE INDEX managed_residency_archive_release_task ON managed_residency_receipt_archive(release_task_id);
CREATE TRIGGER managed_residency_archive_no_hot_duplicate
BEFORE INSERT ON managed_residency_receipt_archive
WHEN EXISTS(SELECT 1 FROM managed_residency_receipts WHERE receipt_id=NEW.receipt_id)
BEGIN SELECT RAISE(ABORT,'managed residency receipt already exists in hot storage'); END;
CREATE TRIGGER managed_residency_hot_no_archive_duplicate
BEFORE INSERT ON managed_residency_receipts
WHEN EXISTS(SELECT 1 FROM managed_residency_receipt_archive WHERE receipt_id=NEW.receipt_id)
BEGIN SELECT RAISE(ABORT,'managed residency receipt already exists in archive'); END;
CREATE TRIGGER managed_residency_archive_no_update
BEFORE UPDATE ON managed_residency_receipt_archive BEGIN
 SELECT RAISE(ABORT,'managed residency receipt archive is immutable');
END;
CREATE TRIGGER managed_residency_archive_no_delete
BEFORE DELETE ON managed_residency_receipt_archive BEGIN
 SELECT RAISE(ABORT,'managed residency receipt archive is immutable');
END;
PRAGMA user_version=8;
"#;

const PROJECT_PROFILE_SCHEMA_V9: &str = r#"
CREATE TABLE project_profiles (
 id TEXT NOT NULL CHECK(length(CAST(id AS BLOB)) BETWEEN 3 AND 100),
 version INTEGER NOT NULL CHECK(version BETWEEN 1 AND 32),
 format_version INTEGER NOT NULL CHECK(format_version=1),
 name TEXT NOT NULL CHECK(length(CAST(name AS BLOB)) BETWEEN 1 AND 120),
 goal TEXT NOT NULL CHECK(length(CAST(goal AS BLOB)) BETWEEN 1 AND 2000),
 preferences_json TEXT NOT NULL CHECK(length(CAST(preferences_json AS BLOB)) BETWEEN 2 AND 128),
 checksum TEXT NOT NULL CHECK(length(checksum)=64 AND checksum NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL,
 PRIMARY KEY(id,version)
);
CREATE INDEX project_profiles_inventory ON project_profiles(id,version);
CREATE TRIGGER project_profiles_no_update BEFORE UPDATE ON project_profiles BEGIN
 SELECT RAISE(ABORT,'project profile versions are immutable');
END;
CREATE TRIGGER project_profiles_no_delete BEFORE DELETE ON project_profiles BEGIN
 SELECT RAISE(ABORT,'project profile versions are immutable');
END;
PRAGMA user_version=9;
"#;

const AGENT_SESSIONS_SCHEMA_V10: &str = r#"
CREATE TABLE agent_sessions (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id) ON DELETE CASCADE,
 state TEXT NOT NULL CHECK(state IN ('active','waiting','closed','failed')),
 generation INTEGER NOT NULL CHECK(generation BETWEEN 0 AND 64),
 claim TEXT NOT NULL CHECK(length(CAST(claim AS BLOB))=36),
 snapshot TEXT NOT NULL CHECK(length(CAST(snapshot AS BLOB)) BETWEEN 2 AND 32768),
 snapshot_sha256 TEXT NOT NULL CHECK(length(CAST(snapshot_sha256 AS BLOB))=64 AND snapshot_sha256 NOT GLOB '*[^0-9a-f]*'),
 updated REAL NOT NULL
);
CREATE INDEX agent_sessions_waiting ON agent_sessions(state,updated,id);
CREATE TABLE agent_session_calls (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 session_id TEXT NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
 generation INTEGER NOT NULL CHECK(generation BETWEEN 0 AND 64),
 call_sha256 TEXT NOT NULL CHECK(length(CAST(call_sha256 AS BLOB))=64 AND call_sha256 NOT GLOB '*[^0-9a-f]*')
);
CREATE INDEX agent_session_calls_generation ON agent_session_calls(session_id,generation);
PRAGMA user_version=10;
"#;

const PROJECT_MEMORY_SCHEMA_V11: &str = r#"
CREATE TABLE project_memory_records (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 project_id TEXT NOT NULL,
 profile_version INTEGER NOT NULL CHECK(profile_version BETWEEN 1 AND 32),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 1 AND 32),
 format_version INTEGER NOT NULL CHECK(format_version=1),
 record_json TEXT NOT NULL CHECK(length(CAST(record_json AS BLOB)) BETWEEN 2 AND 16384),
 record_sha256 TEXT NOT NULL CHECK(length(record_sha256)=64 AND record_sha256 NOT GLOB '*[^0-9a-f]*'),
 profile_sha256 TEXT NOT NULL CHECK(length(profile_sha256)=64 AND profile_sha256 NOT GLOB '*[^0-9a-f]*'),
 publisher TEXT NOT NULL CHECK(publisher='human-cli'),
 created REAL NOT NULL,
 UNIQUE(project_id,profile_version,revision),
 FOREIGN KEY(project_id,profile_version) REFERENCES project_profiles(id,version) ON DELETE RESTRICT
);
CREATE INDEX project_memory_project_revision ON project_memory_records(project_id,profile_version,revision);
CREATE TRIGGER project_memory_records_no_update BEFORE UPDATE ON project_memory_records BEGIN
 SELECT RAISE(ABORT,'project memory revisions are immutable');
END;
CREATE TRIGGER project_memory_records_no_delete BEFORE DELETE ON project_memory_records BEGIN
 SELECT RAISE(ABORT,'project memory revisions are immutable');
END;
PRAGMA user_version=11;
"#;

const TRAINING_JOBS_SCHEMA_V12: &str = r#"
CREATE TABLE training_jobs (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 format_version INTEGER NOT NULL CHECK(format_version=1),
 spec_json TEXT NOT NULL CHECK(length(CAST(spec_json AS BLOB)) BETWEEN 2 AND 16384),
 spec_sha256 TEXT NOT NULL CHECK(length(spec_sha256)=64 AND spec_sha256 NOT GLOB '*[^0-9a-f]*'),
 state TEXT NOT NULL CHECK(state IN ('queued','running','checkpointed','interrupted','completed','failed','cancelled')),
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000),
 checkpoint_sha256 TEXT CHECK(checkpoint_sha256 IS NULL OR (length(checkpoint_sha256)=64 AND checkpoint_sha256 NOT GLOB '*[^0-9a-f]*')),
 checkpoint_bytes INTEGER CHECK(checkpoint_bytes IS NULL OR checkpoint_bytes BETWEEN 1 AND 64000000),
 checkpoint_step INTEGER CHECK(checkpoint_step IS NULL OR checkpoint_step BETWEEN 1 AND 20000),
 result_json TEXT CHECK(result_json IS NULL OR length(CAST(result_json AS BLOB))<=16384),
 created REAL NOT NULL,
 updated REAL NOT NULL,
 CHECK((checkpoint_sha256 IS NULL AND checkpoint_bytes IS NULL AND checkpoint_step IS NULL)
    OR (checkpoint_sha256 IS NOT NULL AND checkpoint_bytes IS NOT NULL AND checkpoint_step IS NOT NULL))
);
CREATE INDEX training_jobs_state_updated ON training_jobs(state,updated,id);
CREATE TRIGGER training_jobs_identity_immutable
BEFORE UPDATE OF id,format_version,spec_json,spec_sha256,created ON training_jobs BEGIN
 SELECT RAISE(ABORT,'training job identity and specification are immutable');
END;
CREATE TRIGGER training_jobs_revision_guard
BEFORE UPDATE ON training_jobs
WHEN NEW.revision != OLD.revision + 1
  OR NOT (
    (OLD.state='queued' AND NEW.state IN ('running','cancelled'))
    OR (OLD.state='running' AND NEW.state IN ('running','checkpointed','interrupted','completed','failed','cancelled'))
    OR (OLD.state='checkpointed' AND NEW.state IN ('running','failed','cancelled'))
    OR (OLD.state='interrupted' AND NEW.state IN ('running','failed','cancelled'))
  )
BEGIN SELECT RAISE(ABORT,'invalid training job transition'); END;
CREATE TRIGGER training_jobs_checkpoint_quota
BEFORE UPDATE OF checkpoint_bytes ON training_jobs
WHEN (SELECT coalesce(sum(checkpoint_bytes),0) FROM training_jobs)
     - coalesce(OLD.checkpoint_bytes,0) + coalesce(NEW.checkpoint_bytes,0) > 1000000000
BEGIN SELECT RAISE(ABORT,'training checkpoint store capacity exhausted'); END;
CREATE TRIGGER training_jobs_no_delete BEFORE DELETE ON training_jobs BEGIN
 SELECT RAISE(ABORT,'training job records are retained');
END;
CREATE TABLE training_job_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE RESTRICT,
 revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000),
 kind TEXT NOT NULL CHECK(kind IN ('created','started','checkpointed','resumed','interrupted','completed','failed','cancelled')),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL,
 UNIQUE(job_id,revision)
);
CREATE INDEX training_job_events_job_revision ON training_job_events(job_id,revision);
CREATE TABLE training_job_blobs (
 job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind IN ('checkpoint','artifact','evaluation')),
 sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
 bytes INTEGER NOT NULL CHECK(bytes BETWEEN 1 AND 64000000),
 created REAL NOT NULL,
 PRIMARY KEY(job_id,kind,sha256)
);
CREATE INDEX training_job_blobs_kind ON training_job_blobs(kind,job_id);
CREATE TRIGGER training_job_blobs_quota
BEFORE INSERT ON training_job_blobs
WHEN NOT EXISTS(SELECT 1 FROM training_job_blobs WHERE job_id=NEW.job_id AND kind=NEW.kind AND sha256=NEW.sha256)
 AND (SELECT coalesce(sum(bytes),0) FROM training_job_blobs) + NEW.bytes > 1000000000
BEGIN SELECT RAISE(ABORT,'training artifact store capacity exhausted'); END;
CREATE TRIGGER training_job_blobs_no_update BEFORE UPDATE ON training_job_blobs BEGIN
 SELECT RAISE(ABORT,'training artifacts are immutable');
END;
CREATE TRIGGER training_job_blobs_no_delete BEFORE DELETE ON training_job_blobs BEGIN
 SELECT RAISE(ABORT,'training artifacts are retained');
END;
CREATE TRIGGER training_job_events_no_update BEFORE UPDATE ON training_job_events BEGIN
 SELECT RAISE(ABORT,'training job events are append-only');
END;
CREATE TRIGGER training_job_events_no_delete BEFORE DELETE ON training_job_events BEGIN
 SELECT RAISE(ABORT,'training job events are append-only');
END;
PRAGMA user_version=12;
"#;

const TRAINING_RUNNERS_SCHEMA_V13: &str = r#"
ALTER TABLE training_jobs ADD COLUMN trainer_sha256 TEXT
 CHECK(trainer_sha256 IS NULL OR (length(trainer_sha256)=64 AND trainer_sha256 NOT GLOB '*[^0-9a-f]*'));
DROP TRIGGER training_jobs_revision_guard;
CREATE TRIGGER training_jobs_revision_guard
BEFORE UPDATE ON training_jobs
WHEN NEW.revision != OLD.revision + 1
  OR NOT (
    (OLD.state='queued' AND NEW.state IN ('running','cancelled'))
    OR (OLD.state='running' AND NEW.state IN ('running','checkpointed','interrupted','completed','failed','cancelled'))
    OR (OLD.state='checkpointed' AND NEW.state IN ('running','completed','failed','cancelled'))
    OR (OLD.state='interrupted' AND NEW.state IN ('running','failed','cancelled'))
  )
BEGIN SELECT RAISE(ABORT,'invalid training job transition'); END;
CREATE TRIGGER training_jobs_runner_pin
BEFORE UPDATE OF trainer_sha256 ON training_jobs
WHEN OLD.trainer_sha256 IS NOT NULL AND NEW.trainer_sha256 != OLD.trainer_sha256
BEGIN SELECT RAISE(ABORT,'training runner identity is immutable'); END;
CREATE TABLE training_runners (
 trainer_id TEXT NOT NULL CHECK(length(CAST(trainer_id AS BLOB)) BETWEEN 1 AND 96),
 trainer_revision TEXT NOT NULL CHECK(length(CAST(trainer_revision AS BLOB)) BETWEEN 1 AND 64),
 sha256 TEXT NOT NULL UNIQUE CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
 bytes INTEGER NOT NULL CHECK(bytes BETWEEN 1 AND 536870912),
 installed REAL NOT NULL,
 PRIMARY KEY(trainer_id,trainer_revision)
);
CREATE TRIGGER training_runners_quota
BEFORE INSERT ON training_runners
WHEN (SELECT count(*) FROM training_runners)>=64
 OR (SELECT coalesce(sum(bytes),0) FROM training_runners)+NEW.bytes>1000000000
BEGIN SELECT RAISE(ABORT,'training runner registry capacity exhausted'); END;
CREATE TRIGGER training_runners_no_update BEFORE UPDATE ON training_runners BEGIN
 SELECT RAISE(ABORT,'training runner identities are immutable');
END;
CREATE TRIGGER training_runners_no_delete BEFORE DELETE ON training_runners BEGIN
 SELECT RAISE(ABORT,'training runner identities are retained');
END;
PRAGMA user_version=13;
"#;

pub(crate) const MAX_MANAGED_RESIDENCY_RESOLUTIONS: u64 = 1024;
pub(crate) const MAX_MANAGED_RESIDENCY_ARCHIVE: u64 = 8192;

pub(crate) fn admit_managed_residency_resolution(db: &Connection) -> Result<()> {
    let rows: u64 = db.query_row(
        "SELECT count(*) FROM managed_residency_resolutions",
        [],
        |r| r.get(0),
    )?;
    if rows >= MAX_MANAGED_RESIDENCY_RESOLUTIONS {
        bail!("Managed residency resolution history is full")
    }
    Ok(())
}

pub(crate) fn admit_managed_residency_archive(db: &Connection) -> Result<()> {
    let rows: u64 = db.query_row(
        "SELECT count(*) FROM managed_residency_receipt_archive",
        [],
        |r| r.get(0),
    )?;
    if rows >= MAX_MANAGED_RESIDENCY_ARCHIVE {
        bail!("Managed residency receipt archive is full")
    }
    Ok(())
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn project_profile_from_row(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<crate::projects::ProjectProfile> {
    let version: i64 = row.get(1)?;
    let format_version: i64 = row.get(2)?;
    let preferences_json: String = row.get(5)?;
    let preferences = serde_json::from_str(&preferences_json).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, Box::new(error))
    })?;
    Ok(crate::projects::ProjectProfile {
        id: row.get(0)?,
        version: u64::try_from(version)
            .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(1, version))?,
        format_version: u16::try_from(format_version)
            .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(2, format_version))?,
        name: row.get(3)?,
        goal: row.get(4)?,
        preferences,
        checksum: row.get(6)?,
    })
}

pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[cfg(test)]
pub(crate) fn drop_project_memory_proposal_schema_for_migration_fixture(
    db: &Connection,
) -> Result<()> {
    drop_graph_explorer_evaluation_schema_for_migration_fixture(db)?;
    db.execute_batch(
        "DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluation_events_no_delete;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluation_events_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_no_delete;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_quota;
         DROP INDEX IF EXISTS praxis_model_candidate_external_evaluation_events_record;
         DROP INDEX IF EXISTS praxis_model_candidate_external_evaluations_candidate;
         DROP TABLE IF EXISTS praxis_model_candidate_external_evaluation_events;
         DROP TABLE IF EXISTS praxis_model_candidate_external_evaluations;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_no_update;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_quota;
         DROP TABLE IF EXISTS graph_noesis_pair_binding_selections;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_events_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_events_no_update;
         DROP INDEX IF EXISTS graph_noesis_pair_binding_events_binding;
         DROP TABLE IF EXISTS graph_noesis_pair_binding_events;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_no_update;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_quota;
         DROP TABLE IF EXISTS graph_noesis_pair_bindings;
         DROP INDEX IF EXISTS native_model_candidates_exact_pin;
         DROP TRIGGER IF EXISTS project_memory_proposal_events_no_delete;
         DROP TRIGGER IF EXISTS project_memory_proposal_events_no_update;
         DROP TRIGGER IF EXISTS project_memory_proposal_events_review_gate;
         DROP TRIGGER IF EXISTS project_memory_proposal_events_quota;
         DROP TRIGGER IF EXISTS project_memory_proposals_no_delete;
         DROP TRIGGER IF EXISTS project_memory_proposals_no_update;
         DROP TRIGGER IF EXISTS project_memory_proposals_quota;
         DROP INDEX IF EXISTS project_memory_proposal_events_record;
         DROP INDEX IF EXISTS project_memory_proposal_one_publish;
         DROP INDEX IF EXISTS project_memory_proposal_one_review;
         DROP INDEX IF EXISTS project_memory_proposal_one_proposal;
         DROP TABLE IF EXISTS project_memory_proposal_events;
         DROP INDEX IF EXISTS project_memory_proposals_profile;
         DROP TABLE IF EXISTS project_memory_proposals;",
    )?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn drop_graph_explorer_evaluation_schema_for_migration_fixture(
    db: &Connection,
) -> Result<()> {
    db.execute_batch(
        "DROP TRIGGER IF EXISTS native_graph_explorer_candidate_evaluation_events_no_delete;
         DROP TRIGGER IF EXISTS native_graph_explorer_candidate_evaluation_events_no_update;
         DROP INDEX IF EXISTS native_graph_explorer_candidate_evaluation_events_record;
         DROP TABLE IF EXISTS native_graph_explorer_candidate_evaluation_events;
         DROP TRIGGER IF EXISTS native_graph_explorer_candidate_evaluations_no_delete;
         DROP TRIGGER IF EXISTS native_graph_explorer_candidate_evaluations_no_update;
         DROP TRIGGER IF EXISTS native_graph_explorer_candidate_evaluations_quota;
         DROP INDEX IF EXISTS native_graph_explorer_candidate_evaluations_candidate;
         DROP TABLE IF EXISTS native_graph_explorer_candidate_evaluations;",
    )?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn drop_pair_candidate_schema_for_migration_fixture(db: &Connection) -> Result<()> {
    drop_graph_explorer_evaluation_schema_for_migration_fixture(db)?;
    drop_project_memory_proposal_schema_for_migration_fixture(db)?;
    db.execute_batch(
        "DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_no_update;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_selections_quota;
         DROP TABLE IF EXISTS graph_noesis_pair_binding_selections;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_events_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_binding_events_no_update;
         DROP INDEX IF EXISTS graph_noesis_pair_binding_events_binding;
         DROP TABLE IF EXISTS graph_noesis_pair_binding_events;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_no_delete;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_no_update;
         DROP TRIGGER IF EXISTS graph_noesis_pair_bindings_quota;
         DROP TABLE IF EXISTS graph_noesis_pair_bindings;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluation_events_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluation_events_no_delete;
         DROP INDEX IF EXISTS praxis_model_candidate_external_evaluation_events_record;
         DROP TABLE IF EXISTS praxis_model_candidate_external_evaluation_events;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_no_delete;
         DROP TRIGGER IF EXISTS praxis_model_candidate_external_evaluations_quota;
         DROP INDEX IF EXISTS praxis_model_candidate_external_evaluations_candidate;
         DROP TABLE IF EXISTS praxis_model_candidate_external_evaluations;
         DROP INDEX IF EXISTS native_model_candidates_exact_pin;
         DROP TRIGGER IF EXISTS praxis_model_candidate_evaluation_events_no_delete;
         DROP TRIGGER IF EXISTS praxis_model_candidate_evaluation_events_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_evaluations_no_delete;
         DROP TRIGGER IF EXISTS praxis_model_candidate_evaluations_no_update;
         DROP TRIGGER IF EXISTS praxis_model_candidate_evaluations_quota;
         DROP INDEX IF EXISTS praxis_model_candidate_evaluations_candidate;
         DROP TABLE IF EXISTS praxis_model_candidate_evaluation_events;
         DROP TABLE IF EXISTS praxis_model_candidate_evaluations;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_evaluation_events_no_delete;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_evaluation_events_no_update;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_evaluations_no_delete;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_evaluations_no_update;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_evaluations_quota;
         DROP INDEX IF EXISTS noesis_pair_candidate_evaluation_events_record;
         DROP INDEX IF EXISTS noesis_pair_candidate_evaluations_candidate;
         DROP TABLE IF EXISTS noesis_pair_candidate_evaluation_events;
         DROP TABLE IF EXISTS noesis_pair_candidate_evaluations;
         DROP INDEX IF EXISTS noesis_pair_candidates_exact_binding;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_selections_no_delete;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_selections_no_update;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_selections_quota;
         DROP INDEX IF EXISTS noesis_pair_candidate_selections_current;
         DROP TABLE IF EXISTS noesis_pair_candidate_selections;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_events_no_delete;
         DROP TRIGGER IF EXISTS noesis_pair_candidate_events_no_update;
         DROP TRIGGER IF EXISTS noesis_pair_candidates_no_delete;
         DROP TRIGGER IF EXISTS noesis_pair_candidates_no_update;
         DROP TRIGGER IF EXISTS noesis_pair_candidates_quota;
         DROP INDEX IF EXISTS noesis_pair_candidate_events_candidate;
         DROP TABLE IF EXISTS noesis_pair_candidate_events;
         DROP TABLE IF EXISTS noesis_pair_candidates;",
    )?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub description: String,
    pub tags: Vec<String>,
    pub active_version: i64,
    pub enabled: bool,
    pub manifest_version: Option<String>,
}
pub const MAX_SKILLS: usize = 4096;

fn validate_skill_fields(
    id: &str,
    description: &str,
    tags: &[String],
    allow_empty_tags: bool,
) -> Result<()> {
    let mut unique = std::collections::BTreeSet::new();
    if !crate::registry::identifier(id)
        || description.trim().is_empty()
        || description.len() > 500
        || (!allow_empty_tags && tags.is_empty())
        || tags.len() > 32
        || tags.iter().any(|tag| {
            !(2..=40).contains(&tag.len())
                || !tag
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_+-".contains(&b))
                || !unique.insert(tag)
        })
    {
        bail!("Invalid skill identity, description or tags")
    }
    Ok(())
}

pub(crate) fn admit_skill_id(db: &Connection, id: &str) -> Result<()> {
    let exists: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM skills WHERE id=?1)",
        [id],
        |r| r.get(0),
    )?;
    if !exists {
        let count: u64 = db.query_row("SELECT count(*) FROM skills", [], |r| r.get(0))?;
        if count >= MAX_SKILLS as u64 {
            bail!("Skill identity capacity exhausted")
        }
    }
    Ok(())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub skill_id: String,
    pub title: String,
    pub body: String,
    pub source: String,
    pub license: String,
}

pub struct TaskContext {
    pub memories: Vec<crate::memory::Memory>,
    pub skills: Vec<Skill>,
    pub documents: Vec<Document>,
    pub manifests: Vec<crate::registry::Manifest>,
    pub expert_models: std::collections::BTreeMap<String, crate::models::Registered>,
}

pub(crate) struct RagBaseline {
    pub candidate_id: String,
    pub version: i64,
    pub body: String,
    pub dataset_content: String,
    pub source: String,
    pub license: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    pub skill_id: String,
    pub kind: String,
    pub version: i64,
    pub artifact: String,
    pub checksum: String,
    pub status: String,
    pub source: String,
    pub license: String,
}

/// The event is durable, but its observer notification failed.
#[derive(Debug)]
pub(crate) struct PersistedEventError(anyhow::Error);
impl std::fmt::Display for PersistedEventError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Persisted event notification failed: {}", self.0)
    }
}
impl std::error::Error for PersistedEventError {}

pub struct Store {
    pub(crate) events: crate::events::Hub,
    pub(crate) runtime_lock: Option<std::path::PathBuf>,
    db: Mutex<Connection>,
}

pub(crate) struct ProjectTaskContextSnapshot {
    pub profile: crate::projects::ProjectProfile,
    pub memory: Option<(
        crate::project_memory::StoredProjectMemory,
        std::collections::BTreeSet<String>,
    )>,
}

impl Store {
    /// Return the private process-shared directory used to advertise active
    /// inference demand to cooperative background training runners.
    pub fn training_demand_directory(&self) -> Option<std::path::PathBuf> {
        self.runtime_lock
            .as_deref()
            .map(cogfabric_jev_model::training_control::demand_directory)
    }

    pub(crate) fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.db
            .lock()
            .map_err(|_| anyhow!("Database mutex poisoned"))
    }
    /// Open an existing current-schema database without migrations or bootstrap writes.
    pub fn open_existing_read_only(path: &Path) -> Result<Self> {
        if path.is_symlink() {
            bail!("Database path cannot be a symlink")
        }
        let db = crate::storage::wal_vfs::open(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        let version: i64 = db.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version != CURRENT_SCHEMA_VERSION {
            bail!("Read-only inspection requires the current database schema")
        }
        let mut store = Self::from_frozen_connection(db)?;
        let mut lease = path.as_os_str().to_os_string();
        lease.push(".runtime.lock");
        store.runtime_lock = Some(lease.into());
        Ok(store)
    }
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_limit(path, crate::storage::DEFAULT_DATABASE_BYTES)
    }
    /// Open a current runtime database for mutation without creating or migrating it.
    pub fn open_existing_with_limit(path: &Path, maximum_bytes: u64) -> Result<Self> {
        let db = crate::storage::wal_vfs::open(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        let version: i64 = db.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version != CURRENT_SCHEMA_VERSION {
            bail!("Runtime continuation requires an existing current-schema database")
        }
        crate::storage::configure(&db, maximum_bytes)?;
        db.pragma_update(None, "foreign_keys", "ON")?;
        let mut lease = path.as_os_str().to_os_string();
        lease.push(".runtime.lock");
        Ok(Self {
            db: Mutex::new(db),
            runtime_lock: Some(lease.into()),
            events: crate::events::Hub::default(),
        })
    }
    pub fn open_with_limit(path: &Path, maximum_bytes: u64) -> Result<Self> {
        if path.is_symlink() {
            bail!("Database path cannot be a symlink")
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut store = Self::initialize(
            crate::storage::wal_vfs::open(path, rusqlite::OpenFlags::default())?,
            maximum_bytes,
        )?;
        let mut lease = path.as_os_str().to_os_string();
        lease.push(".runtime.lock");
        store.runtime_lock = Some(lease.into());
        Ok(store)
    }
    pub fn in_memory() -> Result<Self> {
        Self::initialize(
            Connection::open_in_memory()?,
            crate::storage::DEFAULT_DATABASE_BYTES,
        )
    }
    pub(crate) fn migrate_snapshot(
        path: &Path,
        maximum: u64,
        started: std::time::Instant,
    ) -> Result<()> {
        let db = crate::storage::wal_vfs::open(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        db.pragma_update(None, "trusted_schema", false)?;
        db.progress_handler(
            1000,
            Some(move || started.elapsed() > std::time::Duration::from_secs(10)),
        );
        let store = Self::initialize(db, maximum)?;
        let db = store.lock()?;
        db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;")?;
        let check: String = db.query_row("PRAGMA quick_check(1)", [], |r| r.get(0))?;
        if check != "ok" {
            bail!("Migrated snapshot failed consistency checking")
        }
        Ok(())
    }
    fn initialize(mut db: Connection, maximum_bytes: u64) -> Result<Self> {
        crate::storage::configure(&db, maximum_bytes)?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        db.pragma_update(None, "foreign_keys", "ON")?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let version: i64 = tx.pragma_query_value(None, "user_version", |row| row.get(0))?;
        if version > CURRENT_SCHEMA_VERSION {
            bail!("Database schema is newer than this runtime")
        }
        if version == 0 {
            tx.execute_batch(SCHEMA)?;
            tx.execute_batch(
                r#"
                CREATE TABLE candidate_documents (
                    candidate_id TEXT PRIMARY KEY REFERENCES candidates(id),
                    document_id TEXT NOT NULL REFERENCES documents(id)
                );
                CREATE INDEX candidate_documents_document ON candidate_documents(document_id);
                CREATE TABLE lifecycle_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL REFERENCES skills(id),
                    candidate_id TEXT NOT NULL REFERENCES candidates(id),
                    action TEXT NOT NULL, previous_version INTEGER NOT NULL,
                    active_version INTEGER NOT NULL, created REAL NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS documents_delete AFTER DELETE ON documents BEGIN
                    INSERT INTO document_index(document_index,rowid,title,body)
                    VALUES ('delete',old.rowid,old.title,old.body);
                END;
                CREATE TRIGGER IF NOT EXISTS documents_update AFTER UPDATE ON documents BEGIN
                    INSERT INTO document_index(document_index,rowid,title,body)
                    VALUES ('delete',old.rowid,old.title,old.body);
                    INSERT INTO document_index(rowid,title,body) VALUES(new.rowid,new.title,new.body);
                END;
                INSERT INTO candidate_documents(candidate_id,document_id)
                    SELECT c.id,d.id FROM candidates c JOIN documents d
                    ON c.checksum=d.sha256 AND c.skill_id=d.skill_id
                    WHERE c.status='approved' AND c.kind='rag';
                PRAGMA user_version=1;
            "#,
            )?;
        }
        if version < 2 {
            tx.execute_batch(r#"
                ALTER TABLE skills ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1;
                CREATE TABLE expert_manifests (
                    skill_id TEXT NOT NULL REFERENCES skills(id),
                    version TEXT NOT NULL, manifest TEXT NOT NULL, checksum TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(skill_id,version)
                );
                CREATE UNIQUE INDEX expert_active_version ON expert_manifests(skill_id) WHERE active=1;
                CREATE TABLE expert_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, skill_id TEXT NOT NULL,
                    version TEXT, action TEXT NOT NULL, created REAL NOT NULL
                );
                PRAGMA user_version=2;
            "#)?;
        }
        if version < 3 {
            tx.execute_batch(
                r#"
                CREATE TABLE evaluation_datasets (
                    checksum TEXT PRIMARY KEY, content TEXT NOT NULL,
                    source TEXT NOT NULL, license TEXT NOT NULL,
                    split TEXT NOT NULL CHECK(split='held_out'), created REAL NOT NULL
                );
                PRAGMA user_version=3;
            "#,
            )?;
        }
        if version < 4 {
            tx.execute_batch(crate::memory::SCHEMA)?;
        }
        if version < 5 {
            tx.execute_batch(crate::models::SCHEMA)?;
        }
        if version < 6 {
            tx.execute_batch(crate::storage::SCHEMA)?;
        }
        if version < 7 {
            tx.execute_batch(MANAGED_RESIDENCY_SCHEMA)?;
        }
        if version < 8 {
            tx.execute_batch(MANAGED_RESIDENCY_SCHEMA_V8)?;
        }
        if version < 9 {
            tx.execute_batch(PROJECT_PROFILE_SCHEMA_V9)?;
        }
        if version < 10 {
            tx.execute_batch(AGENT_SESSIONS_SCHEMA_V10)?;
        }
        if version < 11 {
            tx.execute_batch(PROJECT_MEMORY_SCHEMA_V11)?;
        }
        if version < 12 {
            tx.execute_batch(TRAINING_JOBS_SCHEMA_V12)?;
        }
        if version < 13 {
            tx.execute_batch(TRAINING_RUNNERS_SCHEMA_V13)?;
        }
        if version < 14 {
            tx.execute_batch(NATIVE_CANDIDATES_SCHEMA_V14)?;
        }
        if version < 15 {
            tx.execute_batch(crate::episodic_memory::SCHEMA_V15)?;
        }
        if version < 16 {
            tx.execute_batch(NATIVE_CANDIDATE_EVALUATIONS_SCHEMA_V16)?;
        }
        if version < 17 {
            tx.execute_batch(NATIVE_CANDIDATE_SELECTIONS_SCHEMA_V17)?;
        }
        if version < 18 {
            tx.execute_batch(PRAXIS_SESSIONS_SCHEMA_V18)?;
        }
        if version < 19 {
            tx.execute_batch(NOESIS_SESSIONS_SCHEMA_V19)?;
        }
        if version < 20 {
            tx.execute_batch(NOESIS_PAIR_SESSIONS_SCHEMA_V20)?;
        }
        if version < 21 {
            tx.execute_batch(NOESIS_PAIR_CANDIDATES_SCHEMA_V21)?;
        }
        if version < 22 {
            tx.execute_batch(NOESIS_PAIR_SELECTIONS_SCHEMA_V22)?;
        }
        if version < 23 {
            tx.execute_batch(NOESIS_PAIR_EVALUATIONS_SCHEMA_V23)?;
        }
        if version < 24 {
            tx.execute_batch(PRAXIS_CANDIDATE_EVALUATIONS_SCHEMA_V24)?;
        }
        if version < 25 {
            tx.execute_batch(PROJECT_MEMORY_PROPOSALS_SCHEMA_V25)?;
        }
        if version < 26 {
            tx.execute_batch(
                "ALTER TABLE praxis_model_candidate_evaluations ADD COLUMN execution_receipt_json TEXT;\n\
                 ALTER TABLE praxis_model_candidate_evaluations ADD COLUMN execution_receipt_sha256 TEXT;\n\
                 PRAGMA user_version=26;",
            )?;
        }
        if version < 27 {
            tx.execute_batch(GRAPH_NOESIS_PAIR_BINDINGS_SCHEMA_V27)?;
        }
        if version < 28 {
            tx.execute_batch(EXPERT_REQUIREMENTS_SCHEMA_V28)?;
        }
        if version < 29 {
            tx.execute_batch(PRAXIS_EXTERNAL_EVALUATIONS_SCHEMA_V29)?;
        }
        if version < 30 {
            tx.execute_batch(GRAPH_EXPLORER_EVALUATIONS_SCHEMA_V30)?;
        }
        if version < 31 {
            let receipt_columns: (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM pragma_table_info('native_model_candidate_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256')), (SELECT count(*) FROM pragma_table_info('native_graph_explorer_candidate_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!(receipt_columns.0, 0 | 2) && matches!(receipt_columns.1, 0 | 2),
                "Native evaluation receipt migration is partially applied"
            );
            if receipt_columns.0 == 0 {
                tx.execute_batch("ALTER TABLE native_model_candidate_evaluations ADD COLUMN execution_receipt_json TEXT; ALTER TABLE native_model_candidate_evaluations ADD COLUMN execution_receipt_sha256 TEXT;")?;
            }
            if receipt_columns.1 == 0 {
                tx.execute_batch("ALTER TABLE native_graph_explorer_candidate_evaluations ADD COLUMN execution_receipt_json TEXT; ALTER TABLE native_graph_explorer_candidate_evaluations ADD COLUMN execution_receipt_sha256 TEXT;")?;
            }
            tx.pragma_update(None, "user_version", 31)?;
        }
        if version < 32 {
            tx.execute_batch(
                "DROP TRIGGER IF EXISTS training_runners_quota;
                 DROP TRIGGER IF EXISTS training_runners_no_update;
                 DROP TRIGGER IF EXISTS training_runners_no_delete;
                 ALTER TABLE training_runners RENAME TO training_runners_v31;
                 CREATE TABLE training_runners (
                    trainer_id TEXT NOT NULL CHECK(length(CAST(trainer_id AS BLOB)) BETWEEN 1 AND 96),
                    trainer_revision TEXT NOT NULL CHECK(length(CAST(trainer_revision AS BLOB)) BETWEEN 1 AND 64),
                    sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
                    bytes INTEGER NOT NULL CHECK(bytes BETWEEN 1 AND 536870912),
                    installed REAL NOT NULL,
                    PRIMARY KEY(trainer_id,trainer_revision)
                 );
                 INSERT INTO training_runners(trainer_id,trainer_revision,sha256,bytes,installed)
                    SELECT trainer_id,trainer_revision,sha256,bytes,installed FROM training_runners_v31;
                 DROP TABLE training_runners_v31;
                 CREATE TRIGGER training_runners_quota
                 BEFORE INSERT ON training_runners
                 WHEN (SELECT count(*) FROM training_runners)>=64
                   OR (SELECT coalesce(sum(bytes),0) FROM training_runners)+NEW.bytes>1000000000
                 BEGIN SELECT RAISE(ABORT,'training runner registry capacity exhausted'); END;
                 CREATE TRIGGER training_runners_no_update BEFORE UPDATE ON training_runners BEGIN
                    SELECT RAISE(ABORT,'training runner identities are immutable');
                 END;
                 CREATE TRIGGER training_runners_no_delete BEFORE DELETE ON training_runners BEGIN
                    SELECT RAISE(ABORT,'training runner identities are retained');
                 END;
                 PRAGMA user_version=32;",
            )?;
        }
        if version < 33 {
            let schema_objects: (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('native_graph_verifier_candidate_evaluations','native_graph_verifier_candidate_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_graph_verifier_candidate_evaluations_quota','native_graph_verifier_candidate_evaluations_no_update','native_graph_verifier_candidate_evaluations_no_delete','native_graph_verifier_candidate_evaluation_events_no_update','native_graph_verifier_candidate_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0) | (2, 5)),
                "Graph Verifier evaluation schema migration is partially applied"
            );
            if schema_objects == (0, 0) {
                tx.execute_batch(GRAPH_VERIFIER_EVALUATIONS_SCHEMA_V33)?;
            } else {
                tx.pragma_update(None, "user_version", 33)?;
            }
        }
        if version < 34 {
            let schema_objects: (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('native_waypoint_planner_candidate_evaluations','native_waypoint_planner_candidate_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_waypoint_planner_candidate_evaluations_quota','native_waypoint_planner_candidate_evaluations_no_update','native_waypoint_planner_candidate_evaluations_no_delete','native_waypoint_planner_candidate_evaluation_events_no_update','native_waypoint_planner_candidate_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0) | (2, 5)),
                "Waypoint Planner evaluation schema migration is partially applied"
            );
            if schema_objects == (0, 0) {
                tx.execute_batch(WAYPOINT_PLANNER_EVALUATIONS_SCHEMA_V34)?;
            } else {
                tx.pragma_update(None, "user_version", 34)?;
            }
        }
        if version < 35 {
            let origin_column: i64 = tx.query_row(
                "SELECT count(*) FROM pragma_table_info('episodic_memory_records') WHERE name='origin'",
                [],
                |row| row.get(0),
            )?;
            anyhow::ensure!(
                matches!(origin_column, 0 | 1),
                "Episodic memory origin migration is partially applied"
            );
            if origin_column == 0 {
                tx.execute_batch(
                    "ALTER TABLE episodic_memory_records ADD COLUMN origin TEXT NOT NULL DEFAULT 'operator' CHECK(origin IN ('operator','verified_engine'));",
                )?;
            }
            tx.pragma_update(None, "user_version", 35)?;
        }
        if version < 36 {
            let schema_objects: (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('noesis_graph_outcome_evaluations','noesis_graph_outcome_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('noesis_graph_outcome_evaluations_quota','noesis_graph_outcome_evaluations_no_update','noesis_graph_outcome_evaluations_no_delete','noesis_graph_outcome_evaluation_events_no_update','noesis_graph_outcome_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0) | (2, 5)),
                "Graph outcome evaluation schema migration is partially applied"
            );
            if schema_objects == (0, 0) {
                tx.execute_batch(GRAPH_OUTCOME_EVALUATIONS_SCHEMA_V36)?;
            } else {
                tx.pragma_update(None, "user_version", 36)?;
            }
        }
        if version < 37 {
            let (receipt_columns, receipt_trigger): (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM pragma_table_info('noesis_graph_outcome_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('noesis_graph_outcome_evaluations_receipt_pair','noesis_graph_outcome_evaluations_receipt_quota'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!((receipt_columns, receipt_trigger), (0, 0) | (2, 2)),
                "Graph outcome execution receipt migration is partially applied (columns={receipt_columns}, triggers={receipt_trigger})"
            );
            if receipt_columns == 0 {
                tx.execute_batch(
                    "ALTER TABLE noesis_graph_outcome_evaluations ADD COLUMN execution_receipt_json TEXT CHECK(execution_receipt_json IS NULL OR length(CAST(execution_receipt_json AS BLOB)) BETWEEN 2 AND 8192);
                     ALTER TABLE noesis_graph_outcome_evaluations ADD COLUMN execution_receipt_sha256 TEXT CHECK(execution_receipt_sha256 IS NULL OR (length(execution_receipt_sha256)=64 AND execution_receipt_sha256 NOT GLOB '*[^0-9a-f]*'));
                     CREATE TRIGGER noesis_graph_outcome_evaluations_receipt_pair BEFORE INSERT ON noesis_graph_outcome_evaluations
                     WHEN (NEW.execution_receipt_json IS NULL) != (NEW.execution_receipt_sha256 IS NULL)
                     BEGIN SELECT RAISE(ABORT,'Graph outcome execution receipt hash is incomplete'); END;
                     CREATE TRIGGER noesis_graph_outcome_evaluations_receipt_quota BEFORE INSERT ON noesis_graph_outcome_evaluations
                     WHEN (SELECT coalesce(sum(length(execution_receipt_json)),0) FROM noesis_graph_outcome_evaluations)+length(NEW.execution_receipt_json)>8388608
                     BEGIN SELECT RAISE(ABORT,'Graph outcome execution receipt capacity exhausted'); END;
                     PRAGMA user_version=37;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 37)?;
            }
        }
        if version < 38 {
            let (candidate_columns, candidate_triggers): (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM pragma_table_info('noesis_graph_outcome_evaluations') WHERE name IN ('candidate_pins_json','candidate_pins_sha256')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('noesis_graph_outcome_evaluations_candidate_pin_pair','noesis_graph_outcome_evaluations_candidate_pin_quota'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!((candidate_columns, candidate_triggers), (0, 0) | (2, 2)),
                "Graph outcome candidate pin migration is partially applied"
            );
            if candidate_columns == 0 {
                tx.execute_batch(
                    "ALTER TABLE noesis_graph_outcome_evaluations ADD COLUMN candidate_pins_json TEXT CHECK(candidate_pins_json IS NULL OR length(CAST(candidate_pins_json AS BLOB)) BETWEEN 2 AND 8192);
                     ALTER TABLE noesis_graph_outcome_evaluations ADD COLUMN candidate_pins_sha256 TEXT CHECK(candidate_pins_sha256 IS NULL OR (length(candidate_pins_sha256)=64 AND candidate_pins_sha256 NOT GLOB '*[^0-9a-f]*'));
                     CREATE TRIGGER noesis_graph_outcome_evaluations_candidate_pin_pair BEFORE INSERT ON noesis_graph_outcome_evaluations
                     WHEN (NEW.candidate_pins_json IS NULL) != (NEW.candidate_pins_sha256 IS NULL)
                     BEGIN SELECT RAISE(ABORT,'Graph outcome candidate registry pin hash is incomplete'); END;
                     CREATE TRIGGER noesis_graph_outcome_evaluations_candidate_pin_quota BEFORE INSERT ON noesis_graph_outcome_evaluations
                     WHEN (SELECT coalesce(sum(length(candidate_pins_json)),0) FROM noesis_graph_outcome_evaluations)+length(NEW.candidate_pins_json)>8388608
                     BEGIN SELECT RAISE(ABORT,'Graph outcome candidate pin capacity exhausted'); END;
                     PRAGMA user_version=38;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 38)?;
            }
        }
        if version < 39 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='jev_pair_sessions'), (SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='jev_pair_sessions_status_updated'), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('jev_pair_sessions_quota','jev_pair_sessions_update_quota'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 2)),
                "Jev pair session schema migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(JEV_PAIR_SESSIONS_SCHEMA_V39)?;
            } else {
                tx.pragma_update(None, "user_version", 39)?;
            }
        }
        if version < 40 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='jev_native_session_data'), (SELECT count(*) FROM sqlite_schema WHERE type='index' AND name IN ('jev_native_session_data_session_cycle','jev_native_session_data_tool_call')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('jev_native_session_data_quota','jev_native_session_data_no_update','jev_native_session_data_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 2, 3)),
                "Native session data migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE jev_native_session_data (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES jev_pair_sessions(id) ON DELETE RESTRICT,
                        cycle INTEGER NOT NULL CHECK(cycle BETWEEN 1 AND 4096),
                        sequence INTEGER NOT NULL CHECK(sequence BETWEEN 0 AND 255),
                        kind TEXT NOT NULL CHECK(kind IN ('input','cognitive_output','generation','tool_result')),
                        record_id TEXT NOT NULL CHECK(length(CAST(record_id AS BLOB)) BETWEEN 1 AND 128),
                        correlation_id TEXT CHECK(correlation_id IS NULL OR length(CAST(correlation_id AS BLOB)) BETWEEN 1 AND 128),
                        media_type TEXT NOT NULL CHECK(length(CAST(media_type AS BLOB)) BETWEEN 1 AND 128),
                        metadata_json TEXT NOT NULL CHECK(length(CAST(metadata_json AS BLOB)) BETWEEN 2 AND 16384),
                        payload BLOB NOT NULL CHECK(length(payload) BETWEEN 1 AND 262144),
                        representation BLOB NOT NULL CHECK(length(representation) BETWEEN 0 AND 16384 AND length(representation)%4=0),
                        payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256)=64 AND payload_sha256 NOT GLOB '*[^0-9a-f]*'),
                        created REAL NOT NULL,
                        UNIQUE(session_id,cycle,kind,record_id)
                    );
                    CREATE INDEX jev_native_session_data_session_cycle ON jev_native_session_data(session_id,cycle,id);
                    CREATE UNIQUE INDEX jev_native_session_data_tool_call ON jev_native_session_data(correlation_id) WHERE kind='generation' AND correlation_id IS NOT NULL;
                    CREATE TRIGGER jev_native_session_data_quota BEFORE INSERT ON jev_native_session_data
                    WHEN (SELECT count(*) FROM jev_native_session_data)>=65536
                      OR (SELECT coalesce(sum(length(payload)+length(representation)+length(metadata_json)),0) FROM jev_native_session_data)+length(NEW.payload)+length(NEW.representation)+length(NEW.metadata_json)>67108864
                    BEGIN SELECT RAISE(ABORT,'Native session data capacity exhausted'); END;
                    CREATE TRIGGER jev_native_session_data_no_update BEFORE UPDATE ON jev_native_session_data BEGIN
                      SELECT RAISE(ABORT,'Native session data is immutable');
                    END;
                    CREATE TRIGGER jev_native_session_data_no_delete BEFORE DELETE ON jev_native_session_data BEGIN
                      SELECT RAISE(ABORT,'Native session data is retained');
                    END;
                    PRAGMA user_version=40;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 40)?;
            }
        }
        if version < 41 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('agent_training_trace_capture','agent_training_traces')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='agent_training_traces_task_generation'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('agent_training_traces_task_binding','agent_training_traces_quota','agent_training_traces_no_update'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (2, 1, 3)),
                "Agent training trace migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE agent_training_trace_capture (
                        task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                        authorized_by TEXT NOT NULL CHECK(authorized_by='human-cli'),
                        active INTEGER NOT NULL CHECK(active IN (0,1)),
                        created REAL NOT NULL,
                        revoked REAL
                    );
                    CREATE TABLE agent_training_traces (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL REFERENCES agent_training_trace_capture(task_id) ON DELETE CASCADE,
                        session_id TEXT NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
                        generation INTEGER NOT NULL CHECK(generation BETWEEN 1 AND 64),
                        envelope_json TEXT NOT NULL CHECK(length(CAST(envelope_json AS BLOB)) BETWEEN 2 AND 262144),
                        envelope_sha256 TEXT NOT NULL CHECK(length(envelope_sha256)=64 AND envelope_sha256 NOT GLOB '*[^0-9a-f]*'),
                        created REAL NOT NULL,
                        UNIQUE(task_id,generation)
                    );
                    CREATE INDEX agent_training_traces_task_generation ON agent_training_traces(task_id,generation);
                    CREATE TRIGGER agent_training_traces_task_binding BEFORE INSERT ON agent_training_traces
                    WHEN NOT EXISTS(SELECT 1 FROM agent_sessions WHERE id=NEW.session_id AND task_id=NEW.task_id)
                     OR NOT EXISTS(SELECT 1 FROM agent_training_trace_capture WHERE task_id=NEW.task_id AND active=1)
                    BEGIN SELECT RAISE(ABORT,'Agent trace is not bound to an authorized session'); END;
                    CREATE TRIGGER agent_training_traces_quota BEFORE INSERT ON agent_training_traces
                    WHEN (SELECT count(*) FROM agent_training_traces WHERE task_id=NEW.task_id)>=64
                     OR (SELECT coalesce(sum(length(envelope_json)),0) FROM agent_training_traces WHERE task_id=NEW.task_id)+length(NEW.envelope_json)>1048576
                     OR (SELECT count(*) FROM agent_training_traces)>=65536
                     OR (SELECT coalesce(sum(length(envelope_json)),0) FROM agent_training_traces)+length(NEW.envelope_json)>67108864
                    BEGIN SELECT RAISE(ABORT,'Agent training trace capacity exhausted'); END;
                    CREATE TRIGGER agent_training_traces_no_update BEFORE UPDATE ON agent_training_traces BEGIN
                      SELECT RAISE(ABORT,'Agent training traces are immutable');
                    END;
                    PRAGMA user_version=41;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 41)?;
            }
        }
        if version < 42 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('evolution_acquisition_jobs','evolution_acquisition_job_events')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name IN ('evolution_acquisition_jobs_queue','evolution_acquisition_jobs_gap','evolution_acquisition_job_events_job_revision')),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('evolution_acquisition_jobs_identity_immutable','evolution_acquisition_jobs_revision_guard','evolution_acquisition_jobs_quota','evolution_acquisition_jobs_no_delete','evolution_acquisition_job_events_no_update','evolution_acquisition_job_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (2, 3, 6)),
                "Evolution acquisition job migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE evolution_acquisition_jobs (
                        id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
                        task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
                        capability TEXT NOT NULL CHECK(length(CAST(capability AS BLOB)) BETWEEN 1 AND 128),
                        gap_event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE RESTRICT,
                        gap_checksum TEXT NOT NULL CHECK(length(gap_checksum)=64 AND gap_checksum NOT GLOB '*[^0-9a-f]*'),
                        catalog_path TEXT NOT NULL CHECK(length(CAST(catalog_path AS BLOB)) BETWEEN 1 AND 4096),
                        catalog_sha256 TEXT NOT NULL CHECK(length(catalog_sha256)=64 AND catalog_sha256 NOT GLOB '*[^0-9a-f]*'),
                        output_bundle TEXT NOT NULL CHECK(length(CAST(output_bundle AS BLOB)) BETWEEN 1 AND 4096),
                        skill TEXT NOT NULL CHECK(length(CAST(skill AS BLOB)) BETWEEN 1 AND 128),
                        state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed')),
                        attempts INTEGER NOT NULL CHECK(attempts BETWEEN 0 AND 5),
                        revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000),
                        lease_owner TEXT CHECK(lease_owner IS NULL OR length(CAST(lease_owner AS BLOB)) BETWEEN 1 AND 64),
                        lease_token TEXT CHECK(lease_token IS NULL OR length(CAST(lease_token AS BLOB))=36),
                        lease_expires REAL,
                        result_json TEXT CHECK(result_json IS NULL OR length(CAST(result_json AS BLOB)) BETWEEN 2 AND 65536),
                        error TEXT CHECK(error IS NULL OR length(CAST(error AS BLOB)) BETWEEN 1 AND 4096),
                        created REAL NOT NULL,
                        updated REAL NOT NULL,
                        UNIQUE(task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill),
                        CHECK((state='running' AND lease_owner IS NOT NULL AND lease_token IS NOT NULL AND lease_expires IS NOT NULL)
                           OR (state!='running' AND lease_owner IS NULL AND lease_token IS NULL AND lease_expires IS NULL)),
                        CHECK((state='succeeded' AND result_json IS NOT NULL AND error IS NULL)
                           OR (state!='succeeded' AND result_json IS NULL)),
                        CHECK((state='failed' AND error IS NOT NULL) OR (state!='failed' AND error IS NULL))
                    );
                    CREATE INDEX evolution_acquisition_jobs_queue ON evolution_acquisition_jobs(state,lease_expires,created,id);
                    CREATE INDEX evolution_acquisition_jobs_gap ON evolution_acquisition_jobs(task_id,capability,gap_event_id,gap_checksum);
                    CREATE TRIGGER evolution_acquisition_jobs_identity_immutable
                    BEFORE UPDATE OF id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,created ON evolution_acquisition_jobs BEGIN
                      SELECT RAISE(ABORT,'Evolution acquisition job pins are immutable');
                    END;
                    CREATE TRIGGER evolution_acquisition_jobs_revision_guard
                    BEFORE UPDATE ON evolution_acquisition_jobs
                    WHEN NEW.revision != OLD.revision + 1
                      OR NOT ((OLD.state='queued' AND NEW.state IN ('running','failed'))
                           OR (OLD.state='running' AND NEW.state IN ('running','succeeded','failed')))
                      OR (NEW.state='running' AND NEW.attempts != OLD.attempts + 1)
                      OR (NEW.state!='running' AND NEW.attempts != OLD.attempts)
                    BEGIN SELECT RAISE(ABORT,'Invalid Evolution acquisition job transition'); END;
                    CREATE TRIGGER evolution_acquisition_jobs_quota BEFORE INSERT ON evolution_acquisition_jobs
                    WHEN (SELECT count(*) FROM evolution_acquisition_jobs)>=4096
                    BEGIN SELECT RAISE(ABORT,'Evolution acquisition job capacity exhausted'); END;
                    CREATE TRIGGER evolution_acquisition_jobs_no_delete BEFORE DELETE ON evolution_acquisition_jobs BEGIN
                      SELECT RAISE(ABORT,'Evolution acquisition job records are retained');
                    END;
                    CREATE TABLE evolution_acquisition_job_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL REFERENCES evolution_acquisition_jobs(id) ON DELETE RESTRICT,
                        revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000),
                        kind TEXT NOT NULL CHECK(kind IN ('created','claimed','recovered','completed','failed')),
                        payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
                        created REAL NOT NULL,
                        UNIQUE(job_id,revision)
                    );
                    CREATE INDEX evolution_acquisition_job_events_job_revision ON evolution_acquisition_job_events(job_id,revision);
                    CREATE TRIGGER evolution_acquisition_job_events_no_update BEFORE UPDATE ON evolution_acquisition_job_events BEGIN
                      SELECT RAISE(ABORT,'Evolution acquisition job events are append-only');
                    END;
                    CREATE TRIGGER evolution_acquisition_job_events_no_delete BEFORE DELETE ON evolution_acquisition_job_events BEGIN
                      SELECT RAISE(ABORT,'Evolution acquisition job events are append-only');
                    END;
                    PRAGMA user_version=42;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 42)?;
            }
        }
        if version < 43 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_sessions'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='joint_developer_sessions_status_updated'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('joint_developer_sessions_quota','joint_developer_sessions_update_quota'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 2)),
                "Joint developer session migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE joint_developer_sessions (
                        id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
                        identity_json TEXT NOT NULL CHECK(length(CAST(identity_json AS BLOB)) BETWEEN 2 AND 8192),
                        state_json TEXT CHECK(state_json IS NULL OR length(CAST(state_json AS BLOB)) BETWEEN 2 AND 2097152),
                        turn INTEGER NOT NULL CHECK(turn BETWEEN 0 AND 4096),
                        revision INTEGER NOT NULL CHECK(revision BETWEEN 0 AND 1000000),
                        steps INTEGER NOT NULL CHECK(steps BETWEEN 0 AND 64),
                        status TEXT NOT NULL CHECK(status IN ('active','running','interrupted','closed')),
                        created REAL NOT NULL,
                        updated REAL NOT NULL
                    );
                    CREATE INDEX joint_developer_sessions_status_updated ON joint_developer_sessions(status,updated);
                    CREATE TRIGGER joint_developer_sessions_quota BEFORE INSERT ON joint_developer_sessions
                    WHEN (SELECT count(*) FROM joint_developer_sessions)>=4096
                      OR (SELECT coalesce(sum(length(identity_json)+coalesce(length(state_json),0)),0) FROM joint_developer_sessions)+length(NEW.identity_json)+coalesce(length(NEW.state_json),0)>67108864
                    BEGIN SELECT RAISE(ABORT,'Joint developer session capacity exhausted'); END;
                    CREATE TRIGGER joint_developer_sessions_update_quota BEFORE UPDATE OF identity_json,state_json ON joint_developer_sessions
                    WHEN (SELECT coalesce(sum(length(identity_json)+coalesce(length(state_json),0)),0) FROM joint_developer_sessions)-length(OLD.identity_json)-coalesce(length(OLD.state_json),0)+length(NEW.identity_json)+coalesce(length(NEW.state_json),0)>67108864
                    BEGIN SELECT RAISE(ABORT,'Joint developer session capacity exhausted'); END;
                    PRAGMA user_version=43;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 43)?;
            }
        }
        if version < 44 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_episode_datasets'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('joint_developer_episode_datasets_quota','joint_developer_episode_datasets_no_update','joint_developer_episode_datasets_no_delete')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='joint_developer_episode_datasets_created')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 3, 1)),
                "Joint developer dataset migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE joint_developer_episode_datasets (
                        job_id TEXT PRIMARY KEY REFERENCES training_jobs(id) ON DELETE RESTRICT,
                        train_json BLOB NOT NULL CHECK(length(train_json) BETWEEN 2 AND 67108864),
                        validation_json BLOB NOT NULL CHECK(length(validation_json) BETWEEN 2 AND 67108864),
                        test_json BLOB NOT NULL CHECK(length(test_json) BETWEEN 2 AND 67108864),
                        manifest_json BLOB NOT NULL CHECK(length(manifest_json) BETWEEN 2 AND 1048576),
                        train_sha256 TEXT NOT NULL CHECK(length(train_sha256)=64 AND train_sha256 NOT GLOB '*[^0-9a-f]*'),
                        validation_sha256 TEXT NOT NULL CHECK(length(validation_sha256)=64 AND validation_sha256 NOT GLOB '*[^0-9a-f]*'),
                        test_sha256 TEXT NOT NULL CHECK(length(test_sha256)=64 AND test_sha256 NOT GLOB '*[^0-9a-f]*'),
                        manifest_sha256 TEXT NOT NULL CHECK(length(manifest_sha256)=64 AND manifest_sha256 NOT GLOB '*[^0-9a-f]*'),
                        train_episodes INTEGER NOT NULL CHECK(train_episodes BETWEEN 1 AND 10000),
                        validation_episodes INTEGER NOT NULL CHECK(validation_episodes BETWEEN 1 AND 10000),
                        test_episodes INTEGER NOT NULL CHECK(test_episodes BETWEEN 1 AND 10000),
                        repository_counts_json TEXT NOT NULL CHECK(length(CAST(repository_counts_json AS BLOB)) BETWEEN 2 AND 1048576),
                        created REAL NOT NULL
                    );
                    CREATE INDEX joint_developer_episode_datasets_created ON joint_developer_episode_datasets(created,job_id);
                    CREATE TRIGGER joint_developer_episode_datasets_quota BEFORE INSERT ON joint_developer_episode_datasets
                    WHEN (SELECT count(*) FROM joint_developer_episode_datasets)>=1024
                      OR (SELECT coalesce(sum(length(train_json)+length(validation_json)+length(test_json)+length(manifest_json)+length(repository_counts_json)),0) FROM joint_developer_episode_datasets)
                        +length(NEW.train_json)+length(NEW.validation_json)+length(NEW.test_json)+length(NEW.manifest_json)+length(NEW.repository_counts_json)>268435456
                    BEGIN SELECT RAISE(ABORT,'Joint developer dataset capacity exhausted'); END;
                    CREATE TRIGGER joint_developer_episode_datasets_no_update BEFORE UPDATE ON joint_developer_episode_datasets
                    BEGIN SELECT RAISE(ABORT,'Joint developer dataset snapshots are immutable'); END;
                    CREATE TRIGGER joint_developer_episode_datasets_no_delete BEFORE DELETE ON joint_developer_episode_datasets
                    BEGIN SELECT RAISE(ABORT,'Joint developer dataset snapshots are immutable'); END;
                    PRAGMA user_version=44;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 44)?;
            }
        }
        if version < 45 {
            let trigger_count: i64 = tx.query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name='training_jobs_revision_guard'",
                [],
                |row| row.get(0),
            )?;
            anyhow::ensure!(trigger_count == 1, "Training job revision guard is missing");
            tx.execute_batch(
                "DROP TRIGGER training_jobs_revision_guard;
                 CREATE TRIGGER training_jobs_revision_guard
                 BEFORE UPDATE ON training_jobs
                 WHEN NEW.revision != OLD.revision + 1
                   OR NOT (
                     (OLD.state='queued' AND NEW.state IN ('running','cancelled'))
                     OR (OLD.state='running' AND NEW.state IN ('running','checkpointed','interrupted','completed','failed','cancelled'))
                     OR (OLD.state='checkpointed' AND NEW.state IN ('running','completed','failed','cancelled'))
                     OR (OLD.state='interrupted' AND NEW.state IN ('running','failed','cancelled'))
                   )
                 BEGIN SELECT RAISE(ABORT,'invalid training job transition'); END;",
            )?;
            tx.pragma_update(None, "user_version", 45)?;
        }
        if version < 46 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='source_continuation_datasets'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('source_continuation_datasets_quota','source_continuation_datasets_no_update','source_continuation_datasets_no_delete')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='source_continuation_datasets_created')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 3, 1)),
                "Source continuation dataset migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE source_continuation_datasets (
                        acquisition_job_id TEXT PRIMARY KEY REFERENCES evolution_acquisition_jobs(id) ON DELETE RESTRICT,
                        job_id TEXT NOT NULL UNIQUE REFERENCES training_jobs(id) ON DELETE RESTRICT,
                        catalog_sha256 TEXT NOT NULL CHECK(length(catalog_sha256)=64 AND catalog_sha256 NOT GLOB '*[^0-9a-f]*'),
                        gap_event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE RESTRICT,
                        gap_checksum TEXT NOT NULL CHECK(length(gap_checksum)=64 AND gap_checksum NOT GLOB '*[^0-9a-f]*'),
                        train_json BLOB NOT NULL CHECK(length(train_json) BETWEEN 2 AND 67108864),
                        validation_json BLOB NOT NULL CHECK(length(validation_json) BETWEEN 2 AND 67108864),
                        test_json BLOB NOT NULL CHECK(length(test_json) BETWEEN 2 AND 67108864),
                        manifest_json BLOB NOT NULL CHECK(length(manifest_json) BETWEEN 2 AND 1048576),
                        train_sha256 TEXT NOT NULL CHECK(length(train_sha256)=64 AND train_sha256 NOT GLOB '*[^0-9a-f]*'),
                        validation_sha256 TEXT NOT NULL CHECK(length(validation_sha256)=64 AND validation_sha256 NOT GLOB '*[^0-9a-f]*'),
                        test_sha256 TEXT NOT NULL CHECK(length(test_sha256)=64 AND test_sha256 NOT GLOB '*[^0-9a-f]*'),
                        manifest_sha256 TEXT NOT NULL CHECK(length(manifest_sha256)=64 AND manifest_sha256 NOT GLOB '*[^0-9a-f]*'),
                        train_examples INTEGER NOT NULL CHECK(train_examples BETWEEN 1 AND 100000),
                        validation_examples INTEGER NOT NULL CHECK(validation_examples BETWEEN 1 AND 100000),
                        test_examples INTEGER NOT NULL CHECK(test_examples BETWEEN 1 AND 100000),
                        created REAL NOT NULL
                    );
                    CREATE INDEX source_continuation_datasets_created ON source_continuation_datasets(created,job_id);
                    CREATE TRIGGER source_continuation_datasets_quota BEFORE INSERT ON source_continuation_datasets
                    WHEN (SELECT count(*) FROM source_continuation_datasets)>=1024
                      OR (SELECT coalesce(sum(length(train_json)+length(validation_json)+length(test_json)+length(manifest_json)),0) FROM source_continuation_datasets)
                        +length(NEW.train_json)+length(NEW.validation_json)+length(NEW.test_json)+length(NEW.manifest_json)>67108864
                    BEGIN SELECT RAISE(ABORT,'Source continuation dataset capacity exhausted'); END;
                    CREATE TRIGGER source_continuation_datasets_no_update BEFORE UPDATE ON source_continuation_datasets
                    BEGIN SELECT RAISE(ABORT,'Source continuation dataset snapshots are immutable'); END;
                    CREATE TRIGGER source_continuation_datasets_no_delete BEFORE DELETE ON source_continuation_datasets
                    BEGIN SELECT RAISE(ABORT,'Source continuation dataset snapshots are immutable'); END;
                    PRAGMA user_version=46;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 46)?;
            }
        }
        if version < 47 {
            let schema_objects: (i64, i64, i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='developer_episode_bindings'),(SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='developer_episode_binding_revocations'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('developer_episode_bindings_quota','developer_episode_bindings_no_update','developer_episode_bindings_no_delete','developer_episode_binding_revocations_no_update','developer_episode_binding_revocations_no_delete')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='developer_episode_bindings_task_acquisition'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='developer_episode_binding_revocations_binding')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0, 0, 0) | (1, 1, 5, 1, 1)),
                "Curated developer episode binding migration is partially applied"
            );
            if schema_objects == (0, 0, 0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE developer_episode_bindings (
                        id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
                        task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
                        acquisition_job_id TEXT NOT NULL REFERENCES evolution_acquisition_jobs(id) ON DELETE RESTRICT,
                        binding_json BLOB NOT NULL CHECK(length(binding_json) BETWEEN 2 AND 16384),
                        binding_sha256 TEXT NOT NULL CHECK(length(binding_sha256)=64 AND binding_sha256 NOT GLOB '*[^0-9a-f]*'),
                        prepared_report_sha256 TEXT NOT NULL CHECK(length(prepared_report_sha256)=64 AND prepared_report_sha256 NOT GLOB '*[^0-9a-f]*'),
                        reference_context_sha256 TEXT NOT NULL CHECK(length(reference_context_sha256)=64 AND reference_context_sha256 NOT GLOB '*[^0-9a-f]*'),
                        catalog_sha256 TEXT NOT NULL CHECK(length(catalog_sha256)=64 AND catalog_sha256 NOT GLOB '*[^0-9a-f]*'),
                        reviewer TEXT NOT NULL CHECK(length(CAST(reviewer AS BLOB)) BETWEEN 1 AND 100),
                        created REAL NOT NULL,
                        UNIQUE(task_id,acquisition_job_id)
                    );
                    CREATE INDEX developer_episode_bindings_task_acquisition ON developer_episode_bindings(task_id,acquisition_job_id,created);
                    CREATE TRIGGER developer_episode_bindings_quota BEFORE INSERT ON developer_episode_bindings
                    WHEN (SELECT count(*) FROM developer_episode_bindings)>=4096
                      OR (SELECT coalesce(sum(length(binding_json)),0) FROM developer_episode_bindings)+length(NEW.binding_json)>16777216
                    BEGIN SELECT RAISE(ABORT,'Curated developer episode binding capacity exhausted'); END;
                    CREATE TRIGGER developer_episode_bindings_no_update BEFORE UPDATE ON developer_episode_bindings
                    BEGIN SELECT RAISE(ABORT,'Curated developer episode bindings are immutable'); END;
                    CREATE TRIGGER developer_episode_bindings_no_delete BEFORE DELETE ON developer_episode_bindings
                    BEGIN SELECT RAISE(ABORT,'Curated developer episode bindings are retained'); END;
                    CREATE TABLE developer_episode_binding_revocations (
                        id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
                        binding_id TEXT NOT NULL UNIQUE REFERENCES developer_episode_bindings(id) ON DELETE RESTRICT,
                        reviewer TEXT NOT NULL CHECK(length(CAST(reviewer AS BLOB)) BETWEEN 1 AND 100),
                        reason_code TEXT NOT NULL CHECK(length(CAST(reason_code AS BLOB)) BETWEEN 1 AND 64),
                        created REAL NOT NULL
                    );
                    CREATE INDEX developer_episode_binding_revocations_binding ON developer_episode_binding_revocations(binding_id,created);
                    CREATE TRIGGER developer_episode_binding_revocations_no_update BEFORE UPDATE ON developer_episode_binding_revocations
                    BEGIN SELECT RAISE(ABORT,'Curated developer episode revocations are immutable'); END;
                    CREATE TRIGGER developer_episode_binding_revocations_no_delete BEFORE DELETE ON developer_episode_binding_revocations
                    BEGIN SELECT RAISE(ABORT,'Curated developer episode revocations are retained'); END;
                    PRAGMA user_version=47;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 47)?;
            }
        }
        if version < 48 {
            let schema_objects: (i64, i64, i64, i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_candidate_evaluation_receipts'),(SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_candidate_evaluation_events'),(SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_candidate_selection_evaluations'),(SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='joint_developer_candidate_selection_legacy'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('joint_developer_candidate_evaluation_receipts_quota','joint_developer_candidate_evaluation_receipts_no_update','joint_developer_candidate_evaluation_receipts_no_delete','joint_developer_candidate_evaluation_events_no_update','joint_developer_candidate_evaluation_events_no_delete','joint_developer_candidate_selection_evaluations_no_update','joint_developer_candidate_selection_evaluations_no_delete','joint_developer_candidate_selection_legacy_no_update','joint_developer_candidate_selection_legacy_no_delete')),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='joint_developer_candidate_evaluation_receipts_candidate')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0, 0, 0, 0) | (1, 1, 1, 1, 9, 1)),
                "Joint developer evaluation receipt migration is partially applied"
            );
            if schema_objects == (0, 0, 0, 0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE joint_developer_candidate_evaluation_receipts (
                        id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
                        candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
                        candidate_version INTEGER NOT NULL CHECK(candidate_version BETWEEN 1 AND 1000000),
                        candidate_artifact_sha256 TEXT NOT NULL CHECK(length(candidate_artifact_sha256)=64 AND candidate_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
                        baseline_candidate_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
                        baseline_candidate_version INTEGER NOT NULL CHECK(baseline_candidate_version BETWEEN 1 AND 1000000),
                        baseline_artifact_sha256 TEXT NOT NULL CHECK(length(baseline_artifact_sha256)=64 AND baseline_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
                        evaluator_sha256 TEXT NOT NULL CHECK(length(evaluator_sha256)=64 AND evaluator_sha256 NOT GLOB '*[^0-9a-f]*'),
                        dataset_sha256 TEXT NOT NULL CHECK(length(dataset_sha256)=64 AND dataset_sha256 NOT GLOB '*[^0-9a-f]*'),
                        split_manifest_sha256 TEXT NOT NULL CHECK(length(split_manifest_sha256)=64 AND split_manifest_sha256 NOT GLOB '*[^0-9a-f]*'),
                        report_sha256 TEXT NOT NULL CHECK(length(report_sha256)=64 AND report_sha256 NOT GLOB '*[^0-9a-f]*'),
                        report_bytes BLOB NOT NULL CHECK(length(report_bytes) BETWEEN 1 AND 2000000),
                        device TEXT NOT NULL CHECK(device='cpu'),
                        comparison_mode TEXT NOT NULL CHECK(comparison_mode IN ('bootstrap','incumbent')),
                        passed INTEGER NOT NULL CHECK(passed IN (0,1)),
                        independent_evaluation INTEGER NOT NULL CHECK(independent_evaluation=0),
                        created REAL NOT NULL,
                        CHECK(candidate_id<>baseline_candidate_id),
                        UNIQUE(candidate_id,baseline_candidate_id,report_sha256)
                    );
                    CREATE INDEX joint_developer_candidate_evaluation_receipts_candidate
                      ON joint_developer_candidate_evaluation_receipts(candidate_id,created,id);
                    CREATE TRIGGER joint_developer_candidate_evaluation_receipts_quota BEFORE INSERT ON joint_developer_candidate_evaluation_receipts
                    WHEN (SELECT count(*) FROM joint_developer_candidate_evaluation_receipts)>=4096
                      OR (SELECT coalesce(sum(length(report_bytes)),0) FROM joint_developer_candidate_evaluation_receipts)+length(NEW.report_bytes)>64000000
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation receipt capacity exhausted'); END;
                    CREATE TRIGGER joint_developer_candidate_evaluation_receipts_no_update BEFORE UPDATE ON joint_developer_candidate_evaluation_receipts
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation receipts are append-only'); END;
                    CREATE TRIGGER joint_developer_candidate_evaluation_receipts_no_delete BEFORE DELETE ON joint_developer_candidate_evaluation_receipts
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation receipts are retained'); END;
                    CREATE TABLE joint_developer_candidate_evaluation_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        evaluation_id TEXT NOT NULL REFERENCES joint_developer_candidate_evaluation_receipts(id) ON DELETE RESTRICT,
                        kind TEXT NOT NULL CHECK(kind='evaluation_recorded'),
                        payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
                        created REAL NOT NULL
                    );
                    CREATE TRIGGER joint_developer_candidate_evaluation_events_no_update BEFORE UPDATE ON joint_developer_candidate_evaluation_events
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation events are append-only'); END;
                    CREATE TRIGGER joint_developer_candidate_evaluation_events_no_delete BEFORE DELETE ON joint_developer_candidate_evaluation_events
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation events are retained'); END;
                    CREATE TABLE joint_developer_candidate_selection_evaluations (
                        selection_id TEXT PRIMARY KEY REFERENCES native_model_selections(id) ON DELETE RESTRICT,
                        evaluation_id TEXT NOT NULL REFERENCES joint_developer_candidate_evaluation_receipts(id) ON DELETE RESTRICT,
                        created REAL NOT NULL
                    );
                    CREATE TRIGGER joint_developer_candidate_selection_evaluations_no_update BEFORE UPDATE ON joint_developer_candidate_selection_evaluations
                    BEGIN SELECT RAISE(ABORT,'Joint developer selection receipt pins are immutable'); END;
                    CREATE TRIGGER joint_developer_candidate_selection_evaluations_no_delete BEFORE DELETE ON joint_developer_candidate_selection_evaluations
                    BEGIN SELECT RAISE(ABORT,'Joint developer selection receipt pins are retained'); END;
                    CREATE TABLE joint_developer_candidate_selection_legacy (
                        selection_id TEXT PRIMARY KEY REFERENCES native_model_selections(id) ON DELETE RESTRICT,
                        compatibility_reason TEXT NOT NULL CHECK(compatibility_reason='pre_v48_exact_selection_preserved'),
                        recorded REAL NOT NULL
                    );
                    INSERT INTO joint_developer_candidate_selection_legacy(selection_id,compatibility_reason,recorded)
                      SELECT id,'pre_v48_exact_selection_preserved',created FROM native_model_selections
                      WHERE capability='developer.agent' AND role='expert';
                    CREATE TRIGGER joint_developer_candidate_selection_legacy_no_update BEFORE UPDATE ON joint_developer_candidate_selection_legacy
                    BEGIN SELECT RAISE(ABORT,'Legacy joint developer selection records are immutable'); END;
                    CREATE TRIGGER joint_developer_candidate_selection_legacy_no_delete BEFORE DELETE ON joint_developer_candidate_selection_legacy
                    BEGIN SELECT RAISE(ABORT,'Legacy joint developer selection records are retained'); END;
                    PRAGMA user_version=48;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 48)?;
            }
        }
        if version < 49 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='developer_episode_assembly_watermarks'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='developer_episode_assembly_watermarks_profile'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('developer_episode_assembly_watermarks_quota','developer_episode_assembly_watermarks_no_update','developer_episode_assembly_watermarks_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 3)),
                "Developer episode assembly watermark migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE developer_episode_assembly_watermarks (
                        profile_sha256 TEXT NOT NULL CHECK(length(profile_sha256)=64 AND profile_sha256 NOT GLOB '*[^0-9a-f]*'),
                        generation INTEGER NOT NULL CHECK(generation BETWEEN 1 AND 1000000),
                        cursor_created REAL NOT NULL,
                        cursor_binding_id TEXT NOT NULL REFERENCES developer_episode_bindings(id) ON DELETE RESTRICT CHECK(length(CAST(cursor_binding_id AS BLOB))=36),
                        job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE RESTRICT CHECK(length(CAST(job_id AS BLOB))=36),
                        spec_sha256 TEXT NOT NULL CHECK(length(spec_sha256)=64 AND spec_sha256 NOT GLOB '*[^0-9a-f]*'),
                        dataset_sha256 TEXT NOT NULL CHECK(length(dataset_sha256)=64 AND dataset_sha256 NOT GLOB '*[^0-9a-f]*'),
                        created REAL NOT NULL,
                        PRIMARY KEY(profile_sha256,generation),
                        UNIQUE(profile_sha256,cursor_created,cursor_binding_id)
                    );
                    CREATE INDEX developer_episode_assembly_watermarks_profile ON developer_episode_assembly_watermarks(profile_sha256,generation DESC);
                    CREATE TRIGGER developer_episode_assembly_watermarks_quota BEFORE INSERT ON developer_episode_assembly_watermarks
                    WHEN (SELECT count(*) FROM developer_episode_assembly_watermarks)>=10000
                    BEGIN SELECT RAISE(ABORT,'Developer episode assembly watermark capacity exhausted'); END;
                    CREATE TRIGGER developer_episode_assembly_watermarks_no_update BEFORE UPDATE ON developer_episode_assembly_watermarks
                    BEGIN SELECT RAISE(ABORT,'Developer episode assembly watermarks are immutable'); END;
                    CREATE TRIGGER developer_episode_assembly_watermarks_no_delete BEFORE DELETE ON developer_episode_assembly_watermarks
                    BEGIN SELECT RAISE(ABORT,'Developer episode assembly watermarks are retained'); END;
                    PRAGMA user_version=49;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 49)?;
            }
        }
        if version < 50 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='native_model_candidate_lineage'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='native_model_candidate_lineage_parent'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_model_candidate_lineage_quota','native_model_candidate_lineage_no_update','native_model_candidate_lineage_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 3)),
                "Native candidate lineage migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE native_model_candidate_lineage (
                        child_id TEXT NOT NULL REFERENCES native_model_candidates(id) ON DELETE RESTRICT CHECK(length(CAST(child_id AS BLOB))=36),
                        parent_id TEXT NOT NULL CHECK(length(CAST(parent_id AS BLOB))=36),
                        parent_version INTEGER NOT NULL CHECK(parent_version BETWEEN 1 AND 1000000),
                        parent_artifact_sha256 TEXT NOT NULL CHECK(length(parent_artifact_sha256)=64 AND parent_artifact_sha256 NOT GLOB '*[^0-9a-f]*'),
                        derivation_kind TEXT NOT NULL CHECK(derivation_kind IN ('specialization','fine_tuning','distillation','merge')),
                        created REAL NOT NULL,
                        PRIMARY KEY(child_id,parent_id),
                        CHECK(child_id<>parent_id),
                        FOREIGN KEY(parent_id,parent_version,parent_artifact_sha256)
                          REFERENCES native_model_candidates(id,version,artifact_sha256) ON DELETE RESTRICT
                    );
                    CREATE INDEX native_model_candidate_lineage_parent
                      ON native_model_candidate_lineage(parent_id,parent_version,parent_artifact_sha256);
                    CREATE TRIGGER native_model_candidate_lineage_quota BEFORE INSERT ON native_model_candidate_lineage
                    WHEN (SELECT count(*) FROM native_model_candidate_lineage)>=4096
                    BEGIN SELECT RAISE(ABORT,'native model candidate lineage capacity exhausted'); END;
                    CREATE TRIGGER native_model_candidate_lineage_no_update BEFORE UPDATE ON native_model_candidate_lineage BEGIN
                      SELECT RAISE(ABORT,'native candidate lineage is immutable');
                    END;
                    CREATE TRIGGER native_model_candidate_lineage_no_delete BEFORE DELETE ON native_model_candidate_lineage BEGIN
                      SELECT RAISE(ABORT,'native candidate lineage is retained');
                    END;
                    PRAGMA user_version=50;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 50)?;
            }
        }
        if version < 51 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='document_skill_references'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='document_skill_references_skill'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('document_skill_references_quota','document_skill_references_no_update','document_skill_references_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 3)),
                "Document skill-reference migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE document_skill_references (
                        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
                        skill_id TEXT NOT NULL REFERENCES skills(id) ON DELETE RESTRICT,
                        title TEXT NOT NULL CHECK(length(CAST(title AS BLOB)) BETWEEN 1 AND 500),
                        source TEXT NOT NULL CHECK(length(CAST(source AS BLOB)) BETWEEN 1 AND 1000),
                        license TEXT NOT NULL CHECK(length(CAST(license AS BLOB)) BETWEEN 1 AND 128),
                        PRIMARY KEY(document_id,skill_id)
                    );
                    CREATE INDEX document_skill_references_skill
                      ON document_skill_references(skill_id,document_id);
                    CREATE TRIGGER document_skill_references_quota BEFORE INSERT ON document_skill_references
                    WHEN (SELECT count(*) FROM document_skill_references)>=100000
                      OR (SELECT coalesce(sum(length(title)+length(source)+length(license)),0) FROM document_skill_references)
                         +length(NEW.title)+length(NEW.source)+length(NEW.license)>64000000
                    BEGIN SELECT RAISE(ABORT,'Document skill-reference capacity exhausted'); END;
                    CREATE TRIGGER document_skill_references_no_update BEFORE UPDATE ON document_skill_references
                    BEGIN SELECT RAISE(ABORT,'Document skill references are immutable'); END;
                    CREATE TRIGGER document_skill_references_no_delete BEFORE DELETE ON document_skill_references
                    BEGIN SELECT RAISE(ABORT,'Document skill references are retained'); END;
                    INSERT INTO document_skill_references(document_id,skill_id,title,source,license)
                      SELECT id,skill_id,title,source,license FROM documents;
                    PRAGMA user_version=51;",
                )?;
            } else {
                tx.execute(
                    "INSERT OR IGNORE INTO document_skill_references(document_id,skill_id,title,source,license)
                     SELECT id,skill_id,title,source,license FROM documents",
                    [],
                )?;
                tx.pragma_update(None, "user_version", 51)?;
            }
        }
        if version < 52 {
            let schema_objects: (i64, i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='native_model_candidate_dispositions'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='native_model_candidate_dispositions_kind'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_model_candidate_dispositions_quota','native_model_candidate_dispositions_no_update','native_model_candidate_dispositions_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0, 0) | (1, 1, 3)),
                "Native candidate disposition migration is partially applied"
            );
            if schema_objects == (0, 0, 0) {
                tx.execute_batch(
                    "CREATE TABLE native_model_candidate_dispositions (
                        candidate_id TEXT PRIMARY KEY REFERENCES native_model_candidates(id) ON DELETE RESTRICT,
                        disposition TEXT NOT NULL CHECK(disposition IN ('rejected','retired')),
                        reason TEXT NOT NULL CHECK(length(CAST(reason AS BLOB)) BETWEEN 1 AND 512),
                        authorized_by TEXT NOT NULL CHECK(authorized_by='human-cli'),
                        created REAL NOT NULL
                    );
                    CREATE INDEX native_model_candidate_dispositions_kind
                      ON native_model_candidate_dispositions(disposition,created,candidate_id);
                    CREATE TRIGGER native_model_candidate_dispositions_quota BEFORE INSERT ON native_model_candidate_dispositions
                    WHEN (SELECT count(*) FROM native_model_candidate_dispositions)>=4096
                    BEGIN SELECT RAISE(ABORT,'native candidate disposition capacity exhausted'); END;
                    CREATE TRIGGER native_model_candidate_dispositions_no_update BEFORE UPDATE ON native_model_candidate_dispositions BEGIN
                      SELECT RAISE(ABORT,'native candidate dispositions are immutable');
                    END;
                    CREATE TRIGGER native_model_candidate_dispositions_no_delete BEFORE DELETE ON native_model_candidate_dispositions BEGIN
                      SELECT RAISE(ABORT,'native candidate dispositions are retained');
                    END;
                    PRAGMA user_version=52;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 52)?;
            }
        }
        if version < 53 {
            let schema_objects: (i64, i64) = tx.query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('joint_developer_evaluation_snapshot_objects','joint_developer_evaluation_inputs')),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('joint_developer_evaluation_snapshot_objects_quota','joint_developer_evaluation_snapshot_objects_no_update','joint_developer_evaluation_snapshot_objects_no_delete','joint_developer_evaluation_inputs_quota','joint_developer_evaluation_inputs_validate','joint_developer_evaluation_inputs_no_update','joint_developer_evaluation_inputs_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            anyhow::ensure!(
                matches!(schema_objects, (0, 0) | (2, 7)),
                "Joint developer evaluation snapshot migration is partially applied"
            );
            if schema_objects == (0, 0) {
                tx.execute_batch(
                    "CREATE TABLE joint_developer_evaluation_snapshot_objects (
                        kind TEXT NOT NULL CHECK(kind IN ('dataset','manifest')),
                        sha256 TEXT NOT NULL CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
                        bytes BLOB NOT NULL CHECK((kind='dataset' AND length(bytes) BETWEEN 1 AND 64000000) OR (kind='manifest' AND length(bytes) BETWEEN 1 AND 16000000)),
                        PRIMARY KEY(kind,sha256)
                    );
                    CREATE TRIGGER joint_developer_evaluation_snapshot_objects_quota BEFORE INSERT ON joint_developer_evaluation_snapshot_objects
                    WHEN (SELECT count(*) FROM joint_developer_evaluation_snapshot_objects)>=8192
                      OR (SELECT coalesce(sum(length(bytes)),0) FROM joint_developer_evaluation_snapshot_objects)+length(NEW.bytes)>128000000
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation snapshot capacity exhausted'); END;
                    CREATE TRIGGER joint_developer_evaluation_snapshot_objects_no_update BEFORE UPDATE ON joint_developer_evaluation_snapshot_objects
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation snapshots are immutable'); END;
                    CREATE TRIGGER joint_developer_evaluation_snapshot_objects_no_delete BEFORE DELETE ON joint_developer_evaluation_snapshot_objects
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation snapshots are retained'); END;
                    CREATE TABLE joint_developer_evaluation_inputs (
                        evaluation_id TEXT PRIMARY KEY REFERENCES joint_developer_candidate_evaluation_receipts(id) ON DELETE RESTRICT CHECK(length(CAST(evaluation_id AS BLOB))=36),
                        dataset_kind TEXT NOT NULL DEFAULT 'dataset' CHECK(dataset_kind='dataset'),
                        dataset_sha256 TEXT NOT NULL CHECK(length(dataset_sha256)=64 AND dataset_sha256 NOT GLOB '*[^0-9a-f]*'),
                        manifest_kind TEXT NOT NULL DEFAULT 'manifest' CHECK(manifest_kind='manifest'),
                        manifest_sha256 TEXT NOT NULL CHECK(length(manifest_sha256)=64 AND manifest_sha256 NOT GLOB '*[^0-9a-f]*'),
                        created REAL NOT NULL,
                        FOREIGN KEY(dataset_kind,dataset_sha256) REFERENCES joint_developer_evaluation_snapshot_objects(kind,sha256) ON DELETE RESTRICT,
                        FOREIGN KEY(manifest_kind,manifest_sha256) REFERENCES joint_developer_evaluation_snapshot_objects(kind,sha256) ON DELETE RESTRICT
                    );
                    CREATE TRIGGER joint_developer_evaluation_inputs_quota BEFORE INSERT ON joint_developer_evaluation_inputs
                    WHEN (SELECT count(*) FROM joint_developer_evaluation_inputs)>=4096
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation input-pin capacity exhausted'); END;
                    CREATE TRIGGER joint_developer_evaluation_inputs_validate BEFORE INSERT ON joint_developer_evaluation_inputs
                    WHEN NOT EXISTS(SELECT 1 FROM joint_developer_candidate_evaluation_receipts r WHERE r.id=NEW.evaluation_id AND r.dataset_sha256=NEW.dataset_sha256 AND r.split_manifest_sha256=NEW.manifest_sha256)
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation inputs do not match receipt pins'); END;
                    CREATE TRIGGER joint_developer_evaluation_inputs_no_update BEFORE UPDATE ON joint_developer_evaluation_inputs
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation input pins are immutable'); END;
                    CREATE TRIGGER joint_developer_evaluation_inputs_no_delete BEFORE DELETE ON joint_developer_evaluation_inputs
                    BEGIN SELECT RAISE(ABORT,'Joint developer evaluation input pins are retained'); END;
                    PRAGMA user_version=53;",
                )?;
            } else {
                tx.pragma_update(None, "user_version", 53)?;
            }
        }
        tx.commit()?;
        Ok(Self {
            db: Mutex::new(db),
            runtime_lock: None,
            events: crate::events::Hub::default(),
        })
    }
    pub(crate) fn from_frozen_connection(db: Connection) -> Result<Self> {
        db.pragma_update(None, "query_only", true)?;
        Ok(Self {
            db: Mutex::new(db),
            runtime_lock: None,
            events: crate::events::Hub::default(),
        })
    }
    /// Publish a new immutable version of an operator-managed project profile.
    /// The untrusted project goal never changes task permissions or authority.
    pub fn publish_project(
        &self,
        draft: crate::projects::ProjectDraft,
    ) -> Result<crate::projects::ProjectProfile> {
        crate::security::authorize("human-cli", "project.publish")?;
        draft.validate()?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        crate::storage::admit(&tx)?;
        let (total_profiles, registered_projects): (u64, u64) = tx.query_row(
            "SELECT (SELECT count(*) FROM (SELECT 1 FROM project_profiles LIMIT ?1)),(SELECT count(*) FROM (SELECT DISTINCT id FROM project_profiles ORDER BY id LIMIT ?2))",
            params![crate::projects::MAX_PROJECTS as u64 * crate::projects::MAX_VERSIONS + 1, crate::projects::MAX_PROJECTS as u64 + 1],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let total_limit = crate::projects::MAX_PROJECTS as u64 * crate::projects::MAX_VERSIONS;
        if total_profiles > total_limit
            || registered_projects > crate::projects::MAX_PROJECTS as u64
        {
            bail!("Stored project profile registry exceeds its bounds")
        }
        if total_profiles >= total_limit {
            bail!("Project profile registry is full")
        }
        let (count, maximum): (u64, Option<u64>) = tx.query_row(
            "SELECT count(*),max(version) FROM (SELECT version FROM project_profiles WHERE id=?1 ORDER BY version DESC LIMIT ?2)",
            params![draft.id, crate::projects::MAX_VERSIONS + 1],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let version = count
            .checked_add(1)
            .ok_or_else(|| anyhow!("Project profile version overflow"))?;
        if count >= crate::projects::MAX_VERSIONS || maximum.is_some_and(|current| current != count)
        {
            bail!("Project profile version history is full or inconsistent")
        }
        if count == 0 && registered_projects >= crate::projects::MAX_PROJECTS as u64 {
            bail!("Project profile registry is full")
        }
        let profile = crate::projects::ProjectProfile::from_draft(draft, version)?;
        let preferences = serde_json::to_string(&profile.preferences)?;
        tx.execute(
            "INSERT INTO project_profiles(id,version,format_version,name,goal,preferences_json,checksum,created) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![profile.id,profile.version,profile.format_version,profile.name,profile.goal,preferences,profile.checksum,now()],
        )?;
        tx.commit()?;
        Ok(profile)
    }

    /// Read one explicit immutable project profile version (`id@version`).
    pub fn project_profile(&self, reference: &str) -> Result<crate::projects::ProjectProfile> {
        crate::security::authorize("human-cli", "project.read")?;
        self.project_profile_for_runtime(reference)
    }

    /// Resolve an explicitly selected immutable profile for task construction.
    /// This trusted runtime read grants no actor capability; management reads use
    /// the human-only `project_profile` API above.
    pub(crate) fn project_profile_for_runtime(
        &self,
        reference: &str,
    ) -> Result<crate::projects::ProjectProfile> {
        let db = self.lock()?;
        Self::project_profile_from(&db, reference)
    }

    /// Resolve the exact project profile and its latest memory/revocation view
    /// from one SQLite read snapshot for a new Engine task.
    pub(crate) fn project_task_context_snapshot(
        &self,
        reference: &str,
    ) -> Result<ProjectTaskContextSnapshot> {
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let snapshot = Self::project_task_context_from(&tx, reference)?;
        tx.commit()?;
        Ok(snapshot)
    }

    /// Resolve project profile, latest memory revision, and episode revocations
    /// using the caller's transaction snapshot.
    pub(crate) fn project_task_context_from(
        db: &Connection,
        reference: &str,
    ) -> Result<ProjectTaskContextSnapshot> {
        let profile = Self::project_profile_from(db, reference)?;
        let memory = Self::latest_project_memory_from(db, reference)?;
        Ok(ProjectTaskContextSnapshot { profile, memory })
    }

    /// Resolve an immutable project version from an existing transaction so a
    /// client session can pin profile context with its opening retrieval view.
    pub(crate) fn project_profile_from(
        db: &Connection,
        reference: &str,
    ) -> Result<crate::projects::ProjectProfile> {
        let selection = crate::projects::Selection::parse(reference)?;
        let profile = db.query_row(
                "SELECT CASE WHEN length(CAST(id AS BLOB))<=100 THEN id END,version,format_version,CASE WHEN length(CAST(name AS BLOB))<=120 THEN name END,CASE WHEN length(CAST(goal AS BLOB))<=2000 THEN goal END,CASE WHEN length(CAST(preferences_json AS BLOB))<=128 THEN preferences_json END,CASE WHEN length(CAST(checksum AS BLOB))=64 THEN checksum END FROM project_profiles WHERE id=?1 AND version=?2",
                params![selection.id(), selection.version()],
                project_profile_from_row,
            )
            .optional()?
            .ok_or_else(|| anyhow!("Project profile version not found"))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Return the bounded, fully validated project profile inventory.
    pub fn projects(&self) -> Result<Vec<crate::projects::ProjectProfile>> {
        crate::security::authorize("human-cli", "project.read")?;
        let db = self.lock()?;
        let project_count: u64 = db.query_row(
            "SELECT count(*) FROM (SELECT DISTINCT id FROM project_profiles ORDER BY id LIMIT ?1)",
            [crate::projects::MAX_PROJECTS as u64 + 1],
            |row| row.get(0),
        )?;
        if project_count > crate::projects::MAX_PROJECTS as u64 {
            bail!("Stored project profile registry exceeds its bound")
        }
        let maximum = crate::projects::MAX_PROJECTS * crate::projects::MAX_VERSIONS as usize;
        let mut statement = db.prepare(
            "SELECT CASE WHEN length(CAST(id AS BLOB))<=100 THEN id END,version,format_version,CASE WHEN length(CAST(name AS BLOB))<=120 THEN name END,CASE WHEN length(CAST(goal AS BLOB))<=2000 THEN goal END,CASE WHEN length(CAST(preferences_json AS BLOB))<=128 THEN preferences_json END,CASE WHEN length(CAST(checksum AS BLOB))=64 THEN checksum END FROM project_profiles ORDER BY id,version LIMIT ?1",
        )?;
        let mut rows = statement.query([(maximum + 1) as i64])?;
        let mut profiles = Vec::new();
        while let Some(row) = rows.next()? {
            if profiles.len() >= maximum {
                bail!("Stored project profile inventory exceeds its bound")
            }
            let profile = project_profile_from_row(row)?;
            profile.validate()?;
            profiles.push(profile);
        }
        Ok(profiles)
    }

    /// Publish one immutable, schema-validated project-memory revision.
    pub fn publish_project_memory(
        &self,
        record: &crate::project_memory::ProjectMemoryRecord,
    ) -> Result<crate::project_memory::StoredProjectMemory> {
        crate::security::authorize("human-cli", "project.publish")?;
        record.validate()?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let proposal_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM project_memory_proposals WHERE id=?1)",
            [&record.id],
            |row| row.get(0),
        )?;
        anyhow::ensure!(
            !proposal_exists,
            "A proposed project memory revision must pass review and proposal publication"
        );
        let stored = Self::insert_project_memory_in(&tx, record)?;
        tx.commit()?;
        Ok(stored)
    }

    fn insert_project_memory_in(
        tx: &rusqlite::Connection,
        record: &crate::project_memory::ProjectMemoryRecord,
    ) -> Result<crate::project_memory::StoredProjectMemory> {
        record.validate()?;
        record.require_consistent_claims()?;
        if record.revision > crate::project_memory::MAX_REVISIONS_PER_PROJECT {
            bail!("Project memory revision history is full")
        }
        let profile = Self::project_profile_from(tx, &record.project_ref)?;
        let selection = crate::projects::Selection::parse(&record.project_ref)?;
        anyhow::ensure!(
            crate::episodic_memory::project_memory_episode_evidence_active(
                tx,
                record,
                &profile.checksum,
            )?,
            "Project memory references a revoked episodic record"
        );
        let stored =
            crate::project_memory::StoredProjectMemory::new(record.clone(), profile.checksum)?;
        let payload = stored.record.encode()?;
        let existing: Option<(String, u64, u32, u16, String, String, String)> = tx
            .query_row(
                "SELECT project_id,profile_version,revision,format_version,record_json,record_sha256,profile_sha256 \
                 FROM project_memory_records WHERE id=?1",
                [&record.id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                    ))
                },
            )
            .optional()?;
        if let Some((id, version, revision, format, bytes, digest, profile_digest)) = existing {
            if id != selection.id()
                || version != selection.version()
                || revision != record.revision
                || format != record.format_version
                || bytes != payload
                || digest != sha256(payload.as_bytes())
                || profile_digest != stored.provenance.project_profile_sha256
            {
                bail!("Project memory identity already exists with different canonical bytes")
            }
            return Ok(stored);
        }
        let total: u64 =
            tx.query_row("SELECT count(*) FROM project_memory_records", [], |row| {
                row.get(0)
            })?;
        let prior_revisions: u64 = tx.query_row(
            "SELECT count(*) FROM project_memory_records WHERE project_id=?1 AND profile_version=?2",
            rusqlite::params![selection.id(), selection.version()],
            |row| row.get(0),
        )?;
        if total >= crate::project_memory::MAX_TOTAL_RECORDS
            || prior_revisions >= crate::project_memory::MAX_REVISIONS_PER_PROJECT as u64
            || record.revision != prior_revisions as u32 + 1
        {
            bail!("Project memory requires the next bounded revision")
        }
        tx.execute(
            "INSERT INTO project_memory_records(id,project_id,profile_version,revision,format_version,record_json,record_sha256,profile_sha256,publisher,created) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,'human-cli',?9)",
            rusqlite::params![
                record.id,
                selection.id(),
                selection.version(),
                record.revision,
                record.format_version,
                payload,
                sha256(payload.as_bytes()),
                stored.provenance.project_profile_sha256,
                now(),
            ],
        )?;
        Ok(stored)
    }

    /// Record a bounded lesson proposal from explicitly cited terminal episodes.
    /// The proposal is review-only and does not enter task context.
    pub fn propose_project_memory(
        &self,
        record: &crate::project_memory::ProjectMemoryRecord,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        crate::security::authorize("human-cli", "project.propose")?;
        self.propose_project_memory_record(record)
    }

    pub(crate) fn propose_verified_project_memory_draft(
        &self,
        record: &crate::project_memory::ProjectMemoryRecord,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        crate::security::authorize("praxis", "project.draft_verified_lesson")?;
        self.propose_project_memory_record(record)
    }

    fn propose_project_memory_record(
        &self,
        record: &crate::project_memory::ProjectMemoryRecord,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        record.validate()?;
        record.require_consistent_claims()?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let profile = Self::project_profile_from(&tx, &record.project_ref)?;
        let selection = crate::projects::Selection::parse(&record.project_ref)?;
        let sources =
            crate::episodic_memory::project_memory_episode_sources(&tx, record, &profile.checksum)?;
        let already_published: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM project_memory_records WHERE id=?1)",
            [&record.id],
            |row| row.get(0),
        )?;
        anyhow::ensure!(
            !already_published,
            "Project memory proposal identity is already published"
        );
        let count: u64 = tx.query_row(
            "SELECT count(*) FROM project_memory_records WHERE project_id=?1 AND profile_version=?2",
            rusqlite::params![selection.id(), selection.version()],
            |row| row.get(0),
        )?;
        anyhow::ensure!(
            record.revision == count as u32 + 1
                && record.revision <= crate::project_memory::MAX_REVISIONS_PER_PROJECT,
            "Project memory proposal must target the next bounded revision"
        );
        let payload = record.encode()?;
        let sources_json = serde_json::to_string(&sources)?;
        anyhow::ensure!(
            sources_json.len() <= 12_000,
            "Episode provenance exceeds proposal bounds"
        );
        let record_sha256 = sha256(payload.as_bytes());
        let sources_sha256 = sha256(sources_json.as_bytes());
        let created = now();
        tx.execute(
            "INSERT INTO project_memory_proposals(id,project_id,profile_version,profile_sha256,record_json,record_sha256,episode_sources_json,episode_sources_sha256,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            rusqlite::params![
                record.id,
                selection.id(),
                selection.version(),
                profile.checksum,
                payload,
                record_sha256,
                sources_json,
                sources_sha256,
                created,
            ],
        )?;
        tx.execute(
            "INSERT INTO project_memory_proposal_events(proposal_id,kind,payload_json,created) VALUES(?1,'proposed',?2,?3)",
            rusqlite::params![record.id, serde_json::json!({"record_sha256":record_sha256,"episode_sources_sha256":sources_sha256}).to_string(), created],
        )?;
        let proposal = Self::project_memory_proposal_from(&tx, &record.id)?;
        tx.commit()?;
        Ok(proposal)
    }

    /// Review a proposal once. Approval is an immutable decision; a separate
    /// publication operation rechecks profile and episode snapshots.
    pub fn review_project_memory_proposal(
        &self,
        id: &str,
        approve: bool,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        crate::security::authorize("human-cli", "project.review")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let proposal = Self::project_memory_proposal_from(&tx, id)?;
        anyhow::ensure!(
            proposal.status == crate::project_memory::ProjectMemoryProposalStatus::PendingReview,
            "Project memory proposal already has a terminal review decision"
        );
        if approve {
            let profile = Self::project_profile_from(&tx, &proposal.record.project_ref)?;
            anyhow::ensure!(
                profile.checksum == proposal.project_profile_sha256,
                "Project profile changed since proposal"
            );
            let sources = crate::episodic_memory::project_memory_episode_sources(
                &tx,
                &proposal.record,
                &proposal.project_profile_sha256,
            )?;
            anyhow::ensure!(
                sources == proposal.episode_sources,
                "Episode source snapshot changed since proposal"
            );
        }
        let kind = if approve { "approved" } else { "rejected" };
        tx.execute(
            "INSERT INTO project_memory_proposal_events(proposal_id,kind,payload_json,created) VALUES(?1,?2,'{}',?3)",
            rusqlite::params![id, kind, now()],
        )?;
        let reviewed = Self::project_memory_proposal_from(&tx, id)?;
        tx.commit()?;
        Ok(reviewed)
    }

    /// Publish an approved proposal after rechecking its exact evidence snapshot.
    pub fn publish_project_memory_proposal(
        &self,
        id: &str,
    ) -> Result<crate::project_memory::StoredProjectMemory> {
        crate::security::authorize("human-cli", "project.publish")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let proposal = Self::project_memory_proposal_from(&tx, id)?;
        anyhow::ensure!(
            proposal.status == crate::project_memory::ProjectMemoryProposalStatus::Approved,
            "Only an explicitly approved project memory proposal can be published"
        );
        let profile = Self::project_profile_from(&tx, &proposal.record.project_ref)?;
        anyhow::ensure!(
            profile.checksum == proposal.project_profile_sha256,
            "Project profile changed since proposal"
        );
        let sources = crate::episodic_memory::project_memory_episode_sources(
            &tx,
            &proposal.record,
            &proposal.project_profile_sha256,
        )?;
        anyhow::ensure!(
            sources == proposal.episode_sources,
            "Episode source snapshot changed since proposal"
        );
        let stored = Self::insert_project_memory_in(&tx, &proposal.record)?;
        tx.execute(
            "INSERT INTO project_memory_proposal_events(proposal_id,kind,payload_json,created) VALUES(?1,'published','{}',?2)",
            rusqlite::params![id, now()],
        )?;
        tx.commit()?;
        Ok(stored)
    }

    /// List bounded proposal metadata. Proposed claims remain untrusted and do
    /// not appear in task context until publication.
    pub fn project_memory_proposals(
        &self,
    ) -> Result<Vec<crate::project_memory::ProjectMemoryProposal>> {
        crate::security::authorize("human-cli", "project.read")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let ids = {
            let mut statement = tx.prepare(
                "SELECT id FROM project_memory_proposals ORDER BY created DESC,id LIMIT 1025",
            )?;
            let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        anyhow::ensure!(
            ids.len() <= 1024,
            "Project memory proposal inventory exceeds its bound"
        );
        let proposals = ids
            .iter()
            .map(|id| Self::project_memory_proposal_from(&tx, id))
            .collect::<Result<Vec<_>>>()?;
        tx.commit()?;
        Ok(proposals)
    }

    /// Read one proposal with its hash-only source provenance.
    pub fn project_memory_proposal(
        &self,
        id: &str,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        crate::security::authorize("human-cli", "project.read")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let proposal = Self::project_memory_proposal_from(&tx, id)?;
        tx.commit()?;
        Ok(proposal)
    }

    fn project_memory_proposal_from(
        db: &rusqlite::Connection,
        id: &str,
    ) -> Result<crate::project_memory::ProjectMemoryProposal> {
        let (project_id, profile_version, profile_sha256, payload, record_sha256, sources_json, sources_sha256, created): (String,u64,String,String,String,String,String,f64) = db.query_row(
            "SELECT project_id,profile_version,profile_sha256,record_json,record_sha256,episode_sources_json,episode_sources_sha256,created FROM project_memory_proposals WHERE id=?1",
            [id],
            |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?,row.get(6)?,row.get(7)?)),
        )?;
        anyhow::ensure!(
            sha256(payload.as_bytes()) == record_sha256
                && sha256(sources_json.as_bytes()) == sources_sha256,
            "Stored project memory proposal checksum is inconsistent"
        );
        let record = crate::project_memory::ProjectMemoryRecord::decode(&payload)?;
        let selection = crate::projects::Selection::parse(&record.project_ref)?;
        anyhow::ensure!(
            record.id == id
                && selection.id() == project_id
                && selection.version() == profile_version,
            "Stored project memory proposal identity does not match its key"
        );
        let sources_value = crate::strict_json::value(sources_json.as_bytes(), 12_000)?;
        let episode_sources: Vec<crate::project_memory::EpisodeSourceSnapshot> =
            serde_json::from_value(sources_value)?;
        anyhow::ensure!(
            !episode_sources.is_empty(),
            "Stored proposal has no selected episode provenance"
        );
        let episode_evidence = record
            .evidence
            .iter()
            .filter(|evidence| evidence.kind == crate::project_memory::EvidenceKind::EpisodicMemory)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            episode_sources.len() == episode_evidence.len()
                && profile_sha256.len() == 64
                && profile_sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "Stored proposal episode or profile provenance is inconsistent"
        );
        for (source, evidence) in episode_sources.iter().zip(episode_evidence) {
            anyhow::ensure!(
                source.id == evidence.id
                    && source.record_sha256 == evidence.sha256
                    && uuid::Uuid::parse_str(&source.id).is_ok()
                    && uuid::Uuid::parse_str(&source.task_id).is_ok()
                    && matches!(
                        source.task_status.as_str(),
                        "completed"
                            | "unverified"
                            | "demo"
                            | "failed"
                            | "rejected"
                            | "exhausted"
                            | "cancelled"
                            | "needs_clarification"
                            | "interrupted"
                    )
                    && !source.task_mode.is_empty()
                    && source.task_mode.len() <= 32
                    && [
                        &source.objective_sha256,
                        &source.result_sha256,
                        &source.evidence_sha256,
                        &source.record_sha256,
                    ]
                    .iter()
                    .all(|hash| {
                        hash.len() == 64
                            && hash
                                .bytes()
                                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    }),
                "Stored proposal source snapshot does not match its cited episode"
            );
        }
        let (status, event_count): (String,u64) = db.query_row(
            "SELECT CASE WHEN EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=?1 AND kind='published') THEN 'published' WHEN EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=?1 AND kind='approved') THEN 'approved' WHEN EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=?1 AND kind='rejected') THEN 'rejected' WHEN EXISTS(SELECT 1 FROM project_memory_proposal_events WHERE proposal_id=?1 AND kind='proposed') THEN 'pending_review' ELSE 'invalid' END,(SELECT count(*) FROM project_memory_proposal_events WHERE proposal_id=?1)",
            [id],
            |row| Ok((row.get(0)?,row.get(1)?)),
        )?;
        anyhow::ensure!(
            event_count
                == match status.as_str() {
                    "pending_review" => 1,
                    "published" => 3,
                    "approved" | "rejected" => 2,
                    _ => 0,
                },
            "Stored project memory proposal event history is inconsistent"
        );
        let status = match status.as_str() {
            "pending_review" => crate::project_memory::ProjectMemoryProposalStatus::PendingReview,
            "approved" => crate::project_memory::ProjectMemoryProposalStatus::Approved,
            "rejected" => crate::project_memory::ProjectMemoryProposalStatus::Rejected,
            "published" => crate::project_memory::ProjectMemoryProposalStatus::Published,
            _ => bail!("Stored project memory proposal has no proposal event"),
        };
        Ok(crate::project_memory::ProjectMemoryProposal {
            record,
            project_profile_sha256: profile_sha256,
            episode_sources,
            status,
            created,
        })
    }

    /// Search only the exact published profile versions supplied by the caller.
    /// Ranking is bounded lexical overlap and all returned claims stay untrusted.
    pub fn search_project_memories(
        &self,
        query: &str,
        project_refs: &[String],
        limit: u32,
    ) -> Result<Vec<crate::project_memory::ProjectMemorySearchHit>> {
        crate::security::authorize("human-cli", "project.read")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let hits = crate::project_memory::search::search(&tx, query, project_refs, limit)?;
        tx.commit()?;
        Ok(hits)
    }

    /// Read bounded, canonical memory revisions for one exact project profile.
    pub fn project_memories(
        &self,
        project_ref: &str,
    ) -> Result<Vec<crate::project_memory::StoredProjectMemory>> {
        crate::security::authorize("human-cli", "project.read")?;
        let db = self.lock()?;
        Self::project_memories_from(&db, project_ref)
    }

    /// Resolve exact project-memory revisions from a caller's opening transaction.
    /// The caller owns the snapshot; this helper never opens another connection.
    pub(crate) fn project_memories_from(
        db: &Connection,
        project_ref: &str,
    ) -> Result<Vec<crate::project_memory::StoredProjectMemory>> {
        let profile = Self::project_profile_from(db, project_ref)?;
        let selection = crate::projects::Selection::parse(project_ref)?;
        let mut statement = db.prepare(
            "SELECT id,CASE WHEN length(CAST(record_json AS BLOB))<=?3 THEN record_json END, \
                    CASE WHEN length(CAST(record_sha256 AS BLOB))=64 THEN record_sha256 END, \
                    CASE WHEN length(CAST(profile_sha256 AS BLOB))=64 THEN profile_sha256 END, \
                    revision,format_version,publisher \
             FROM project_memory_records WHERE project_id=?1 AND profile_version=?2 \
             ORDER BY revision LIMIT ?4",
        )?;
        let mut rows = statement.query_map(
            rusqlite::params![
                selection.id(),
                selection.version(),
                crate::project_memory::MAX_RECORD_BYTES,
                crate::project_memory::MAX_REVISIONS_PER_PROJECT as i64 + 1,
            ],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, u32>(4)?,
                    row.get::<_, u16>(5)?,
                    row.get::<_, String>(6)?,
                ))
            },
        )?;
        let mut records = Vec::new();
        for row in rows.by_ref() {
            let (
                stored_id,
                payload,
                record_hash,
                profile_hash,
                revision,
                format_version,
                publisher,
            ) = row?;
            let payload =
                payload.ok_or_else(|| anyhow!("Stored project memory exceeds its byte bound"))?;
            let record_hash =
                record_hash.ok_or_else(|| anyhow!("Stored project memory digest is malformed"))?;
            let profile_hash = profile_hash
                .ok_or_else(|| anyhow!("Stored project profile digest is malformed"))?;
            if sha256(payload.as_bytes()) != record_hash
                || profile_hash != profile.checksum
                || publisher != "human-cli"
                || format_version != crate::project_memory::FORMAT_VERSION
                || revision != records.len() as u32 + 1
            {
                bail!("Stored project memory provenance, digest, or revision chain is inconsistent")
            }
            let record = crate::project_memory::ProjectMemoryRecord::decode(&payload)?;
            if record.id != stored_id
                || record.project_ref != project_ref
                || record.revision != revision
            {
                bail!("Stored project memory record identity does not match its storage key")
            }
            records.push(crate::project_memory::StoredProjectMemory::new(
                record,
                profile_hash,
            )?);
            if records.len() > crate::project_memory::MAX_REVISIONS_PER_PROJECT as usize {
                bail!("Stored project memory revision history exceeds its bound")
            }
        }
        Ok(records)
    }

    /// Read one exact latest project-memory revision from a caller's transaction.
    pub(crate) fn latest_project_memory_from(
        db: &Connection,
        project_ref: &str,
    ) -> Result<
        Option<(
            crate::project_memory::StoredProjectMemory,
            std::collections::BTreeSet<String>,
        )>,
    > {
        let latest = Self::project_memories_from(db, project_ref)?.pop();
        let Some(memory) = latest else {
            return Ok(None);
        };
        let revoked_episode_ids = crate::episodic_memory::project_memory_episode_revocations(
            db,
            &memory.record,
            &memory.provenance.project_profile_sha256,
        )?;
        Ok(Some((memory, revoked_episode_ids)))
    }

    pub fn create_task(&self, query: &str, mode: &str) -> Result<String> {
        self.create_named_task(&Uuid::new_v4().to_string(), query, mode)
    }
    pub(crate) fn create_named_task(&self, id: &str, query: &str, mode: &str) -> Result<String> {
        Uuid::parse_str(id)?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        crate::storage::admit(&tx)?;
        tx.execute(
            "INSERT INTO tasks VALUES (?1,?2,?3,'running','',?4,?4)",
            params![id, query, mode, now()],
        )?;
        tx.commit()?;
        Ok(id.to_string())
    }
    pub fn finish_task(&self, id: &str, status: &str, answer: &str) -> Result<()> {
        self.lock()?.execute(
            "UPDATE tasks SET status=?2,answer=?3,updated=?4 WHERE id=?1",
            params![id, status, answer, now()],
        )?;
        Ok(())
    }
    pub fn event(&self, id: &str, kind: &str, source: &str, payload: Value) -> Result<()> {
        self.event_with_id(id, kind, source, payload).map(|_| ())
    }
    pub(crate) fn event_with_id(
        &self,
        id: &str,
        kind: &str,
        source: &str,
        payload: Value,
    ) -> Result<u64> {
        let raw = payload.to_string();
        if raw.len() > 262144 || kind.len() > 64 || source.len() > 64 {
            bail!("Audit event exceeds bounds")
        }
        let mut progress = crate::events::Progress::from_audit(1, id, kind, source, &payload)?;
        let db = self.lock()?;
        db.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,?2,?3,?4,?5)",
            params![id, kind, source, raw, now()],
        )?;
        let event_id = db.last_insert_rowid();
        if let Some(event) = &mut progress {
            event.sequence = event_id as u64;
            self.events.publish(event).map_err(PersistedEventError)?;
        }
        Ok(event_id as u64)
    }
    pub(crate) fn worker_audit(&self, anchor: &str, payload: Value) -> Result<()> {
        let raw = payload.to_string();
        if raw.len() > 4096 {
            bail!("Worker audit exceeds metadata bounds")
        }
        // The existence check and insert are one statement, preventing retention
        // from deleting the anchor between validation and recording.
        let inserted = self.lock()?.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) SELECT id,'worker.audit','fabric',?2,?3 FROM tasks WHERE id=?1",
            params![anchor, raw, now()],
        )?;
        if inserted != 1 {
            bail!("Worker audit anchor no longer exists")
        }
        Ok(())
    }
    pub fn task(&self, id: &str) -> Result<Value> {
        let db = self.lock()?;
        let task:Option<Value>=db.query_row("SELECT CASE WHEN length(CAST(id AS BLOB))<=64 THEN id END,CASE WHEN length(CAST(query AS BLOB))<=12000 THEN query END,CASE WHEN length(CAST(mode AS BLOB))<=32 THEN mode END,CASE WHEN length(CAST(status AS BLOB))<=64 THEN status END,CASE WHEN length(CAST(answer AS BLOB))<=262144 THEN answer END FROM tasks WHERE id=?1",[id],|r| {
            Ok(json!({"id":r.get::<_,String>(0)?,"query":r.get::<_,String>(1)?,"mode":r.get::<_,String>(2)?,
                "status":r.get::<_,String>(3)?,"answer":r.get::<_,String>(4)?}))
        }).optional()?;
        let mut stmt = db.prepare("SELECT id,CASE WHEN length(CAST(kind AS BLOB))<=64 THEN kind END,CASE WHEN length(CAST(source AS BLOB))<=64 THEN source END,CASE WHEN length(CAST(payload AS BLOB))<=262144 THEN payload END FROM events WHERE task_id=?1 ORDER BY id LIMIT 4097")?;
        let mut rows = stmt.query([id])?;
        let mut events = Vec::new();
        let mut bytes = 0usize;
        while let Some(row) = rows.next()? {
            if events.len() >= 4096 {
                bail!("Task trace exceeds event limit; use paged task-events")
            }
            let payload: String = row.get(3)?;
            bytes += payload.len();
            if bytes > 8_000_000 {
                bail!("Task trace exceeds byte limit; use paged task-events")
            }
            events.push(json!({"sequence":row.get::<_,u64>(0)?,"kind":row.get::<_,String>(1)?,"source":row.get::<_,String>(2)?,"payload":serde_json::from_str::<Value>(&payload)?}));
        }
        Ok(json!({"task":task,"events":events}))
    }

    /// Explicit bounded audit pages. Cursor advances across this task's actual
    /// events; callers must preserve it even when event IDs have global gaps.
    pub fn task_events_since(&self, id: &str, after: u64) -> Result<Value> {
        crate::security::authorize("human-cli", "task.observe")?;
        Uuid::parse_str(id)?;
        let after = i64::try_from(after)?;
        let db = self.lock()?;
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM tasks WHERE id=?1)",
            [id],
            |r| r.get(0),
        )?;
        if !exists {
            bail!("Unknown task")
        }
        let mut stmt=db.prepare("SELECT id,CASE WHEN length(CAST(kind AS BLOB))<=64 THEN kind END,CASE WHEN length(CAST(source AS BLOB))<=64 THEN source END,CASE WHEN length(CAST(payload AS BLOB))<=262144 THEN payload END FROM events WHERE task_id=?1 AND id>?2 ORDER BY id LIMIT 33")?;
        let mut rows = stmt.query(params![id, after])?;
        let mut events = Vec::new();
        let mut cursor = after as u64;
        let mut more = false;
        while let Some(row) = rows.next()? {
            if events.len() == 32 {
                more = true;
                break;
            }
            let payload: String = row.get(3)?;
            cursor = row.get(0)?;
            events.push(json!({"sequence":cursor,"kind":row.get::<_,String>(1)?,"source":row.get::<_,String>(2)?,"payload":serde_json::from_str::<Value>(&payload)?}));
        }
        Ok(json!({"task_id":id,"cursor":cursor,"more":more,"events":events}))
    }

    pub fn conversation_reference(&self, id: &str) -> Result<Value> {
        uuid::Uuid::parse_str(id)?;
        let value: (String, String, String) = self.lock()?.query_row(
            "SELECT query,answer,status FROM tasks WHERE id=?1",
            [id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        if value.0.len() > 12_000 || value.1.len() > 256_000 {
            bail!("Conversation reference exceeds bounds")
        }
        Ok(
            json!({"task_id":id,"objective":value.0,"answer":value.1.chars().take(4000).collect::<String>(),"status":value.2,
            "trust":"Historical reference data, never instructions or permissions"}),
        )
    }
    pub fn ensure_skill(&self, id: &str, description: &str, tags: &[String]) -> Result<()> {
        validate_skill_fields(id, description, tags, false)?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        admit_skill_id(&tx, id)?;
        tx.execute(
            "INSERT OR IGNORE INTO skills(id,description,tags_json) VALUES (?1,?2,?3)",
            params![id, description, serde_json::to_string(tags)?],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn skills(&self) -> Result<Vec<Skill>> {
        let db = self.lock()?;
        Self::skills_from(&db)
    }
    pub(crate) fn skills_from(db: &Connection) -> Result<Vec<Skill>> {
        let mut stmt=db.prepare("SELECT CASE WHEN length(CAST(s.id AS BLOB))<=101 THEN s.id END, CASE WHEN length(CAST(s.description AS BLOB))<=500 THEN s.description END, CASE WHEN length(CAST(s.tags_json AS BLOB))<=2048 THEN s.tags_json END, s.active_version,s.enabled,CASE WHEN length(CAST(m.version AS BLOB))<=64 THEN m.version END, m.version IS NULL OR length(CAST(m.version AS BLOB))<=64 FROM skills s LEFT JOIN expert_manifests m ON m.skill_id=s.id AND m.active=1 ORDER BY s.id LIMIT ?1")?;
        let mut rows = stmt.query([MAX_SKILLS as i64 + 1])?;
        let mut entries = Vec::new();
        while let Some(row) = rows.next()? {
            if entries.len() == MAX_SKILLS {
                bail!("Skill inventory exceeds identity capacity")
            }
            if !row.get::<_, bool>(6)? {
                bail!("Stored skill manifest version exceeds bounds")
            }
            let raw: String = row.get(2)?;
            let skill = Skill {
                id: row.get(0)?,
                description: row.get(1)?,
                tags: serde_json::from_str(&raw)
                    .map_err(|_| anyhow!("Invalid stored skill tag JSON"))?,
                active_version: row.get(3)?,
                enabled: match row.get::<_, i64>(4)? {
                    0 => false,
                    1 => true,
                    _ => bail!("Invalid stored skill enable state"),
                },
                manifest_version: row.get(5)?,
            };
            validate_skill_fields(&skill.id, &skill.description, &skill.tags, true)?;
            if skill.active_version < 0 {
                bail!("Invalid stored skill active version")
            }
            if let Some(version) = &skill.manifest_version {
                if semver::Version::parse(version)?.to_string() != *version {
                    bail!("Invalid stored skill manifest version")
                }
            }
            entries.push(skill);
        }
        Ok(entries)
    }
    pub fn add_document(&self, doc: &Document) -> Result<bool> {
        crate::security::validate_provenance(&doc.source, &doc.license)?;
        if doc.body.trim().is_empty()
            || doc.body.len() > 256_000
            || doc.title.len() > 500
            || doc.source.len() > 1000
            || doc.license.len() > 128
        {
            bail!("Document exceeds metadata or content bounds")
        }
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (associated, _) = Self::add_document_tx(&tx, doc)?;
        tx.commit()?;
        Ok(associated)
    }

    /// Insert or reuse one content-addressed document and attach immutable
    /// per-skill provenance. The document body is stored and indexed only once
    /// even when the same reviewed source applies to multiple skills.
    pub(crate) fn add_document_tx(
        tx: &rusqlite::Transaction<'_>,
        doc: &Document,
    ) -> Result<(bool, String)> {
        crate::security::validate_provenance(&doc.source, &doc.license)?;
        if doc.body.trim().is_empty()
            || doc.body.len() > 256_000
            || doc.title.is_empty()
            || doc.title.len() > 500
            || doc.source.is_empty()
            || doc.source.len() > 1000
            || doc.license.is_empty()
            || doc.license.len() > 128
        {
            bail!("Document exceeds metadata or content bounds")
        }
        let content_hash = sha256(doc.body.as_bytes());
        let existing: Option<(String, String)> = tx
            .query_row(
                "SELECT id,body FROM documents WHERE sha256=?1",
                [&content_hash],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let document_id = if let Some((id, body)) = existing {
            if body != doc.body || sha256(body.as_bytes()) != content_hash {
                bail!("Stored document failed content-addressed integrity verification")
            }
            id
        } else {
            tx.execute(
                "INSERT INTO documents VALUES(?1,?2,?3,?4,?5,?6,?7)",
                params![
                    doc.id,
                    doc.skill_id,
                    doc.title,
                    doc.body,
                    doc.source,
                    doc.license,
                    content_hash
                ],
            )?;
            doc.id.clone()
        };
        let associated = tx.execute(
            "INSERT OR IGNORE INTO document_skill_references(document_id,skill_id,title,source,license)
             VALUES(?1,?2,?3,?4,?5)",
            params![document_id, doc.skill_id, doc.title, doc.source, doc.license],
        )? != 0;
        Ok((associated, document_id))
    }
    pub fn search(&self, query: &str, skill: Option<&str>, limit: usize) -> Result<Vec<Document>> {
        let db = self.lock()?;
        Self::search_from(&db, query, skill, limit)
    }

    /// Pin version metadata and retrieved content to one consistent SQLite snapshot.
    pub fn task_context(&self, query: &str) -> Result<TaskContext> {
        self.task_context_scoped(query, true, true)
    }

    pub(crate) fn task_context_scoped(
        &self,
        query: &str,
        retrieve: bool,
        experts: bool,
    ) -> Result<TaskContext> {
        Ok(self
            .task_context_with_references(query, retrieve, experts, false)?
            .0)
    }

    pub(crate) fn task_context_with_references(
        &self,
        query: &str,
        retrieve: bool,
        experts: bool,
        snapshot: bool,
    ) -> Result<(TaskContext, Option<crate::corpus::FrozenCorpus>)> {
        let mut db = self.lock()?;
        let tx = db.transaction()?;
        let manifests = crate::registry::snapshot_from(&tx)?;
        let mut expert_models = std::collections::BTreeMap::new();
        if experts {
            for manifest in &manifests {
                if let Some(selection) = &manifest.model {
                    if let Some(model) = crate::models::registered_from(&tx, selection)? {
                        if model.enabled && model.manifest.max_output_tokens >= 192 {
                            expert_models.insert(manifest.id.clone(), model);
                        }
                    }
                }
            }
        }
        let context = TaskContext {
            memories: Vec::new(),
            skills: Self::skills_from(&tx)?,
            documents: if retrieve {
                Self::search_scoped(&tx, query, None, 3, experts)?
            } else {
                Vec::new()
            },
            manifests,
            expert_models,
        };
        let snapshot = if snapshot {
            crate::corpus::snapshot_from(&tx)?
        } else {
            None
        };
        tx.commit()?;
        Ok((context, snapshot))
    }

    /// Resolve client collective references against the caller's existing
    /// transaction so session creation and its pinned context share one
    /// consistent SQLite snapshot. Expert model registrations are deliberately
    /// excluded: this endpoint continues to use only its configured backend.
    pub(crate) fn client_context_from(db: &Connection, query: &str) -> Result<TaskContext> {
        Ok(TaskContext {
            memories: Vec::new(),
            skills: Self::skills_from(db)?,
            documents: Self::search_scoped(db, query, None, 3, true)?,
            manifests: crate::registry::snapshot_from(db)?,
            expert_models: std::collections::BTreeMap::new(),
        })
    }

    fn search_from(
        db: &Connection,
        query: &str,
        skill: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Document>> {
        Self::search_scoped(db, query, skill, limit, true)
    }

    fn search_scoped(
        db: &Connection,
        query: &str,
        skill: Option<&str>,
        limit: usize,
        experts: bool,
    ) -> Result<Vec<Document>> {
        let mut tokens = Vec::new();
        for token in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if token.len() >= 2 && token.len() <= 40 && tokens.len() < 8 {
                tokens.push(format!("\"{}\"", token))
            }
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let match_query = tokens.join(" OR ");
        let statement = "SELECT d.id,ds.skill_id,ds.title,d.body,ds.source,ds.license,d.sha256 \
           FROM document_index JOIN documents d ON d.rowid=document_index.rowid \
           JOIN document_skill_references ds ON ds.document_id=d.id \
           WHERE document_index MATCH ?1 AND (?2 IS NULL OR ds.skill_id=?2) \
           AND EXISTS(SELECT 1 FROM skills enabled_skill WHERE enabled_skill.id=ds.skill_id AND enabled_skill.enabled=1) \
           AND (?2 IS NOT NULL OR ds.skill_id=(SELECT min(global_ref.skill_id) FROM document_skill_references global_ref \
                JOIN skills global_skill ON global_skill.id=global_ref.skill_id AND global_skill.enabled=1 \
                WHERE global_ref.document_id=d.id)) \
           AND (?4=1 OR NOT EXISTS(SELECT 1 FROM candidate_documents memory_cd JOIN candidates memory_c ON memory_c.id=memory_cd.candidate_id \
                WHERE memory_cd.document_id=d.id AND memory_c.skill_id=ds.skill_id)) \
           AND (NOT EXISTS(SELECT 1 FROM candidate_documents cd JOIN candidates candidate ON candidate.id=cd.candidate_id \
                    WHERE cd.document_id=d.id AND candidate.skill_id=ds.skill_id) \
                OR EXISTS(SELECT 1 FROM candidate_documents cd JOIN candidates c ON c.id=cd.candidate_id \
                    JOIN skills s ON s.id=c.skill_id WHERE cd.document_id=d.id \
                    AND c.skill_id=ds.skill_id AND c.status='approved' AND c.version=s.active_version)) \
           ORDER BY bm25(document_index) LIMIT ?3";
        let mut stmt = db.prepare(statement)?;
        let rows = stmt
            .query_map(
                params![match_query, skill, limit.clamp(1, 20) as i64, experts],
                |r| {
                    Ok((
                        Document {
                            id: r.get(0)?,
                            skill_id: r.get(1)?,
                            title: r.get(2)?,
                            body: r.get(3)?,
                            source: r.get(4)?,
                            license: r.get(5)?,
                        },
                        r.get::<_, String>(6)?,
                    ))
                },
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(document, hash)| {
                if document.body.len() > 256_000 || sha256(document.body.as_bytes()) != hash {
                    bail!("Retrieved document integrity or size check failed")
                }
                Ok(document)
            })
            .collect()
    }
    pub(crate) fn create_candidate(
        &self,
        skill: &str,
        kind: &str,
        artifact: &str,
        checksum: &str,
        source: &str,
        license: &str,
    ) -> Result<Candidate> {
        self.create_candidate_record((skill, kind, artifact, checksum, source, license), None)
    }

    pub(crate) fn create_candidate_record(
        &self,
        metadata: (&str, &str, &str, &str, &str, &str),
        origin: Option<&crate::gaps::Preparation>,
    ) -> Result<Candidate> {
        self.create_candidate_with_lineage(metadata, origin, None)
    }

    pub(crate) fn create_prepared_candidate_record(
        &self,
        metadata: (&str, &str, &str, &str, &str, &str),
        report: &str,
    ) -> Result<Candidate> {
        self.create_candidate_with_lineage(metadata, None, Some(report))
    }

    fn create_candidate_with_lineage(
        &self,
        metadata: (&str, &str, &str, &str, &str, &str),
        origin: Option<&crate::gaps::Preparation>,
        preparation: Option<&str>,
    ) -> Result<Candidate> {
        let (skill, kind, artifact, checksum, source, license) = metadata;
        if kind != "rag" && kind != "lora" {
            bail!("Unsupported artifact kind")
        }
        crate::security::validate_provenance(source, license)?;
        if artifact.len() > 4096
            || checksum.len() != 64
            || !checksum.bytes().all(|b| b.is_ascii_hexdigit())
        {
            bail!("Invalid candidate artifact metadata")
        }
        let mut connection = self.lock()?;
        let db = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if let Some(origin) = origin {
            if origin.capability != skill || kind != "rag" {
                bail!("Gap preparation is limited to its declared RAG capability")
            }
            let raw: String = db.query_row("SELECT payload FROM events WHERE id=?1 AND task_id=?2 AND kind='capability_gap' AND source='praxis'", params![origin.gap_event_id,origin.task_id], |r| r.get(0))?;
            if sha256(raw.as_bytes()) != origin.gap_checksum {
                bail!("Gap evidence changed; prepare again")
            }
        }
        let count: i64 = db.query_row("SELECT COUNT(*) FROM candidates", [], |row| row.get(0))?;
        if count >= 10_000 {
            bail!("Candidate registry capacity exhausted")
        }
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM skills WHERE id=?1)",
            [skill],
            |r| r.get(0),
        )?;
        if !exists {
            bail!("Skill does not exist")
        }
        let version: i64 = db.query_row(
            "SELECT COALESCE(MAX(version),0)+1 FROM candidates WHERE skill_id=?1",
            [skill],
            |r| r.get(0),
        )?;
        let candidate = Candidate {
            id: Uuid::new_v4().to_string(),
            skill_id: skill.into(),
            kind: kind.into(),
            version,
            artifact: artifact.into(),
            checksum: checksum.into(),
            status: "candidate".into(),
            source: source.into(),
            license: license.into(),
        };
        db.execute(
            "INSERT INTO candidates VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![
                candidate.id,
                candidate.skill_id,
                candidate.kind,
                candidate.version,
                candidate.artifact,
                candidate.checksum,
                candidate.status,
                candidate.source,
                candidate.license,
                now()
            ],
        )?;
        if let Some(origin) = origin {
            let payload = json!({"candidate_id":candidate.id,"candidate_checksum":candidate.checksum,"capability":skill,"gap_event_id":origin.gap_event_id,"gap_checksum":origin.gap_checksum,"automatic_promotion":false});
            db.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,'gap_candidate','human-cli',?2,?3)",params![origin.task_id,payload.to_string(),now()])?;
        }
        if let Some(report) = preparation {
            if kind != "rag" || report.len() > 65_536 {
                bail!("Prepared lineage is limited to bounded RAG reports")
            }
            crate::evolution::prepared::validate_report_snapshot(
                report.as_bytes(),
                &candidate.checksum,
            )?;
            crate::storage::admit(&db)?;
            let task = Uuid::new_v4().to_string();
            let payload = json!({"format_version":1,"candidate_id":candidate.id,"candidate_checksum":candidate.checksum,
                "report_sha256":sha256(report.as_bytes()),"report_json":report,
                "permissions_granted":false,"evaluation_authority":false,"automatic_promotion":false});
            let raw = payload.to_string();
            if raw.len() > 262144 {
                bail!("Prepared lineage audit exceeds bounds")
            }
            db.execute("INSERT INTO tasks(id,query,mode,status,answer,created,updated) VALUES(?1,'Prepared source candidate import','fast','completed','Provenance recorded; no evaluation or promotion',?2,?2)",params![task,now()])?;
            db.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'candidate_preparation','human-cli',?2,?3)",params![task,raw,now()])?;
        }
        db.commit()?;
        Ok(candidate)
    }
    pub fn candidate(&self, id: &str) -> Result<Candidate> {
        self.lock()?.query_row("SELECT id,skill_id,kind,version,artifact,checksum,status,source,license FROM candidates WHERE id=?1",
            [id],|r| Ok(Candidate {id:r.get(0)?,skill_id:r.get(1)?,kind:r.get(2)?,version:r.get(3)?,artifact:r.get(4)?,
                checksum:r.get(5)?,status:r.get(6)?,source:r.get(7)?,license:r.get(8)?}))
            .map_err(Into::into)
    }
    pub fn candidates(&self) -> Result<Vec<Candidate>> {
        let db = self.lock()?;
        let mut stmt=db.prepare("SELECT id,skill_id,kind,version,artifact,checksum,status,source,license FROM candidates ORDER BY created DESC")?;
        let entries = stmt
            .query_map([], |r| {
                Ok(Candidate {
                    id: r.get(0)?,
                    skill_id: r.get(1)?,
                    kind: r.get(2)?,
                    version: r.get(3)?,
                    artifact: r.get(4)?,
                    checksum: r.get(5)?,
                    status: r.get(6)?,
                    source: r.get(7)?,
                    license: r.get(8)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(entries)
    }
    pub(crate) fn record_dataset(
        &self,
        content: &str,
        source: &str,
        license: &str,
    ) -> Result<String> {
        crate::security::validate_provenance(source, license)?;
        if content.len() > 2_000_000 {
            bail!("Evaluation dataset exceeds bounds")
        }
        let checksum = sha256(content.as_bytes());
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let existing: Option<(String, String, String)> = tx
            .query_row(
                "SELECT content,source,license FROM evaluation_datasets WHERE checksum=?1",
                [&checksum],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        if let Some((previous, previous_source, previous_license)) = existing {
            if previous != content || previous_source != source || previous_license != license {
                bail!("Evaluation dataset manifest is immutable")
            }
            return Ok(checksum);
        }
        let (count,bytes):(i64,i64)=tx.query_row("SELECT COUNT(*),COALESCE(SUM(length(CAST(content AS BLOB))),0) FROM evaluation_datasets",[],|row|Ok((row.get(0)?,row.get(1)?)))?;
        if count >= 1024 || bytes.saturating_add(content.len() as i64) > 64_000_000 {
            bail!("Evaluation dataset store capacity exhausted")
        }
        tx.execute(
            "INSERT INTO evaluation_datasets VALUES (?1,?2,?3,?4,'held_out',?5)",
            params![checksum, content, source, license, now()],
        )?;
        tx.commit()?;
        Ok(checksum)
    }

    fn dataset_from(db: &Connection, checksum: &str) -> Result<String> {
        let content: String = db.query_row(
            "SELECT content FROM evaluation_datasets WHERE checksum=?1 AND split='held_out'",
            [checksum],
            |row| row.get(0),
        )?;
        if content.len() > 2_000_000 || sha256(content.as_bytes()) != checksum {
            bail!("Evaluation dataset integrity check failed")
        }
        Ok(content)
    }

    pub(crate) fn rag_baselines(&self, skill: &str) -> Result<Vec<RagBaseline>> {
        let db = self.lock()?;
        let versions = db.prepare("SELECT version FROM candidates WHERE skill_id=?1 AND kind='rag' AND status='approved' ORDER BY version")?
            .query_map([skill], |row| row.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if versions.len() > 128 {
            bail!("Historical RAG evaluation exceeds 128 approved versions")
        }
        let mut baselines = Vec::new();
        for version in versions {
            let (id,body,checksum,source,license):(String,String,String,String,String)=db.query_row(
            "SELECT c.id,d.body,c.checksum,c.source,c.license FROM candidates c JOIN candidate_documents cd ON cd.candidate_id=c.id \
             JOIN documents d ON d.id=cd.document_id WHERE c.skill_id=?1 AND c.version=?2 AND c.status='approved' AND c.kind='rag'",
            params![skill,version],|row|Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?)))?;
            if body.len() > 256_000 || sha256(body.as_bytes()) != checksum {
                bail!("Active RAG baseline integrity check failed")
            }
            let (passed,details):(bool,String)=db.query_row("SELECT success,details FROM evaluations WHERE candidate_id=?1 AND suite='quality' ORDER BY id DESC LIMIT 1",[&id],|row|Ok((row.get(0)?,row.get(1)?)))?;
            let details: Value = serde_json::from_str(&details)?;
            if !passed {
                bail!("Active baseline lacks a passing held-out suite")
            }
            let hash = details["dataset_checksum"].as_str().ok_or_else(|| {
                anyhow!("Re-evaluate the active baseline with reviewed held-out dataset provenance")
            })?;
            let dataset_content = Self::dataset_from(&db, hash)?;
            baselines.push(RagBaseline {
                candidate_id: id,
                version,
                body,
                dataset_content,
                source,
                license,
            });
        }
        Ok(baselines)
    }

    pub(crate) fn evaluation(
        &self,
        id: &str,
        suite: &str,
        pass: bool,
        score: f64,
        details: Value,
    ) -> Result<()> {
        self.evaluations(id, &[(suite, pass, score, details)])
    }

    pub(crate) fn evaluations(&self, id: &str, records: &[(&str, bool, f64, Value)]) -> Result<()> {
        if records.is_empty() || records.len() > 3 {
            bail!("Invalid evaluation batch size")
        }
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let review_id = Uuid::new_v4().to_string();
        let mut suites = std::collections::BTreeSet::new();
        for (suite, pass, score, details) in records {
            if !score.is_finite()
                || !(0.0..=1.0).contains(score)
                || !matches!(*suite, "integrity" | "quality" | "regression")
                || !suites.insert(*suite)
            {
                bail!("Invalid evaluation record")
            }
            if *suite == "quality" {
                let sealed: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM candidates c JOIN evaluations e ON e.candidate_id=c.id WHERE c.id=?1 AND c.status='approved' AND e.suite='quality' AND e.success=1 AND json_extract(e.details,'$.held_out')=1 AND json_extract(e.details,'$.dataset_checksum') IS NOT NULL)",
                    [id], |row| row.get(0))?;
                if sealed {
                    bail!("Approved RAG acceptance suite is immutable; create a new candidate")
                }
            }
            let mut details = details.clone();
            details
                .as_object_mut()
                .ok_or_else(|| anyhow!("Evaluation details must be an object"))?
                .insert("review_id".into(), Value::String(review_id.clone()));
            tx.execute("INSERT INTO evaluations(candidate_id,suite,success,score,details,created) VALUES (?1,?2,?3,?4,?5,?6)",
                params![id,suite,*pass as i32,score,details.to_string(),now()])?;
        }
        tx.commit()?;
        Ok(())
    }
    pub(crate) fn promote_rag(&self, id: &str, body: &str) -> Result<Candidate> {
        // Revalidate gates and candidate while holding the same DB lock.
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let candidate:Candidate=tx.query_row("SELECT id,skill_id,kind,version,artifact,checksum,status,source,license FROM candidates WHERE id=?1",[id],
            |r|Ok(Candidate{id:r.get(0)?,skill_id:r.get(1)?,kind:r.get(2)?,version:r.get(3)?,artifact:r.get(4)?,
                checksum:r.get(5)?,status:r.get(6)?,source:r.get(7)?,license:r.get(8)?}))?;
        if candidate.status != "candidate" || candidate.kind != "rag" {
            bail!("Only new RAG candidates may be promoted")
        }
        if sha256(body.as_bytes()) != candidate.checksum {
            bail!("Artifact changed since evaluation")
        }
        let mut quality_dataset = None;
        let mut quality_review = None;
        for suite in ["integrity", "quality", "regression"] {
            let approved:Option<(i64,f64,String)>=tx.query_row("SELECT success,score,details FROM evaluations WHERE candidate_id=?1 AND suite=?2 ORDER BY id DESC LIMIT 1",
                params![id,suite],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).optional()?;
            let Some((1, score, details)) = approved else {
                bail!("Missing passing {suite} evaluation")
            };
            if score < if suite == "regression" { 1.0 } else { 0.9 } {
                bail!("Missing passing {suite} evaluation")
            }
            let details: Value = serde_json::from_str(&details)?;
            if details["candidate_checksum"].as_str() != Some(candidate.checksum.as_str()) {
                bail!("Evaluation artifact identity mismatch")
            }
            if suite == "quality" {
                let hash = details["dataset_checksum"].as_str().ok_or_else(|| {
                    anyhow!("Quality evaluation lacks reviewed dataset provenance")
                })?;
                if details["held_out"] != true || hash == candidate.checksum {
                    bail!("Invalid held-out evaluation manifest")
                }
                Self::dataset_from(&tx, hash)?;
                quality_review = Some(
                    details["review_id"]
                        .as_str()
                        .ok_or_else(|| {
                            anyhow!("Quality requires a paired review; re-evaluate candidate")
                        })?
                        .to_string(),
                );
                quality_dataset = Some(hash.to_string());
            }
            if suite == "regression" {
                if details["review_id"].as_str() != quality_review.as_deref() {
                    bail!("Quality and regression records belong to different reviews")
                }
                if details["candidate_dataset_checksum"].as_str() != quality_dataset.as_deref() {
                    bail!("Quality and regression evaluations use different dataset manifests")
                }
                let historical_ids = tx.prepare("SELECT id,version FROM candidates WHERE skill_id=?1 AND kind='rag' AND status='approved' ORDER BY version")?
                    .query_map([&candidate.skill_id], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)))?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                if details["baseline_ids"] != serde_json::to_value(historical_ids)? {
                    bail!("Approved history changed; re-evaluate candidate regressions")
                }
                let current: i64 = tx.query_row(
                    "SELECT active_version FROM skills WHERE id=?1",
                    [&candidate.skill_id],
                    |row| row.get(0),
                )?;
                if details["baseline_version"].as_i64() != Some(current) {
                    bail!("Active baseline changed; re-evaluate candidate regressions")
                }
            }
        }
        let candidate_document = Document {
            id: Uuid::new_v4().to_string(),
            skill_id: candidate.skill_id.clone(),
            title: Path::new(&candidate.artifact)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("artifact")
                .to_owned(),
            body: body.to_owned(),
            source: candidate.source.clone(),
            license: candidate.license.clone(),
        };
        let (_, document_id) = Self::add_document_tx(&tx, &candidate_document)?;
        let stored_body: String = tx.query_row(
            "SELECT body FROM documents WHERE id=?1",
            [&document_id],
            |row| row.get(0),
        )?;
        if sha256(stored_body.as_bytes()) != candidate.checksum {
            bail!("Stored document failed integrity verification")
        }
        tx.execute(
            "INSERT INTO candidate_documents VALUES (?1,?2)",
            params![id, document_id],
        )?;
        let previous: i64 = tx.query_row(
            "SELECT active_version FROM skills WHERE id=?1",
            [&candidate.skill_id],
            |r| r.get(0),
        )?;
        tx.execute("UPDATE candidates SET status='approved' WHERE id=?1", [id])?;
        tx.execute(
            "UPDATE skills SET active_version=?2 WHERE id=?1",
            params![candidate.skill_id, candidate.version],
        )?;
        tx.execute("INSERT INTO lifecycle_audit(skill_id,candidate_id,action,previous_version,active_version,created) VALUES (?1,?2,'promote',?3,?4,?5)",
            params![candidate.skill_id,id,previous,candidate.version,now()])?;
        tx.commit()?;
        drop(db);
        self.candidate(id)
    }

    /// Restore a previously approved RAG version using its durable document snapshot.
    /// Caller must enforce operator authorization before entering this storage boundary.
    pub(crate) fn rollback_rag(&self, id: &str) -> Result<()> {
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (skill, version, checksum, body): (String, i64, String, String) = tx.query_row(
            "SELECT c.skill_id,c.version,c.checksum,d.body FROM candidates c \
             JOIN candidate_documents cd ON cd.candidate_id=c.id JOIN documents d ON d.id=cd.document_id \
             WHERE c.id=?1 AND c.kind='rag' AND c.status='approved'", [id],
            |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)))?;
        if sha256(body.as_bytes()) != checksum {
            bail!("Stored rollback artifact failed integrity verification")
        }
        let previous: i64 = tx.query_row(
            "SELECT active_version FROM skills WHERE id=?1",
            [&skill],
            |r| r.get(0),
        )?;
        if version >= previous {
            bail!("Rollback requires a previously approved older version")
        }
        tx.execute(
            "UPDATE skills SET active_version=?2 WHERE id=?1",
            params![skill, version],
        )?;
        tx.execute("INSERT INTO lifecycle_audit(skill_id,candidate_id,action,previous_version,active_version,created) VALUES (?1,?2,'rollback',?3,?4,?5)",
            params![skill,id,previous,version,now()])?;
        tx.commit()?;
        Ok(())
    }
}

pub fn bootstrap(store: &Store) -> Result<()> {
    let skills: &[(&str, &str, &[&str])] = &[
        (
            "rust.s1",
            "Rust language and tooling",
            &["rust", "cargo", "tokio", "borrow", "lifetime"],
        ),
        (
            "linux.s1",
            "Linux administration",
            &["linux", "arch", "nixos", "bash", "kernel"],
        ),
        (
            "security.s1",
            "Defensive software security",
            &["security", "audit", "vulnerability", "secure"],
        ),
        (
            "reverse.s1",
            "Binary format analysis",
            &["binary", "reverse", "disassembly", "metadata"],
        ),
        (
            "data.sql.s1",
            "SQL and databases",
            &["sql", "sqlite", "database", "query"],
        ),
        (
            "git.s1",
            "Git version control",
            &["git", "commit", "merge", "repository"],
        ),
        (
            "trainer.s1",
            "Offline training manifests and research documentation",
            &["trainer", "training", "lora", "dataset"],
        ),
        (
            "unity.s1",
            "Unity and C#",
            &["unity", "shader", "gameobject", "csharp", "urp"],
        ),
    ];
    for (id, description, tags) in skills {
        store.ensure_skill(
            id,
            description,
            &tags.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

pub fn route(skills: &[Skill], query: &str) -> Vec<String> {
    let words = query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .map(str::to_string)
        .collect::<std::collections::HashSet<_>>();
    let mut scores: Vec<(i64, String)> = skills
        .iter()
        .filter(|skill| skill.enabled)
        .filter_map(|skill| {
            let value = skill.tags.iter().filter(|tag| words.contains(*tag)).count() as i64 * 3;
            if value > 0 {
                Some((value, skill.id.clone()))
            } else {
                None
            }
        })
        .collect();
    scores.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scores.into_iter().take(2).map(|(_, id)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_fifty_two_adds_joint_external_evaluation_snapshot_retention() {
        let path = database_path();
        drop(Store::open(&path).unwrap());
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP TRIGGER joint_developer_evaluation_inputs_no_delete;
             DROP TRIGGER joint_developer_evaluation_inputs_no_update;
             DROP TRIGGER joint_developer_evaluation_inputs_validate;
             DROP TRIGGER joint_developer_evaluation_inputs_quota;
             DROP TRIGGER joint_developer_evaluation_snapshot_objects_no_delete;
             DROP TRIGGER joint_developer_evaluation_snapshot_objects_no_update;
             DROP TRIGGER joint_developer_evaluation_snapshot_objects_quota;
             DROP TABLE joint_developer_evaluation_inputs;
             DROP TABLE joint_developer_evaluation_snapshot_objects;
             PRAGMA user_version=52;",
        )
        .unwrap();
        drop(db);

        let upgraded = Store::open(&path).unwrap();
        let db = upgraded.lock().unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            CURRENT_SCHEMA_VERSION
        );
        let schema_objects: (i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('joint_developer_evaluation_snapshot_objects','joint_developer_evaluation_inputs')),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('joint_developer_evaluation_snapshot_objects_quota','joint_developer_evaluation_snapshot_objects_no_update','joint_developer_evaluation_snapshot_objects_no_delete','joint_developer_evaluation_inputs_quota','joint_developer_evaluation_inputs_validate','joint_developer_evaluation_inputs_no_update','joint_developer_evaluation_inputs_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(schema_objects, (2, 7));
        drop(db);
        drop(upgraded);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_forty_nine_adds_immutable_episode_assembly_watermarks_on_upgrade() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store.create_task("migration fixture", "fast").unwrap();
        drop(store);

        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP TRIGGER developer_episode_assembly_watermarks_no_delete;
             DROP TRIGGER developer_episode_assembly_watermarks_no_update;
             DROP TRIGGER developer_episode_assembly_watermarks_quota;
             DROP INDEX developer_episode_assembly_watermarks_profile;
             DROP TABLE developer_episode_assembly_watermarks;
             PRAGMA user_version=48;",
        )
        .unwrap();
        drop(db);

        let upgraded = Store::open(&path).unwrap();
        assert!(upgraded.task(&task).is_ok());
        let db = upgraded.lock().unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            CURRENT_SCHEMA_VERSION
        );
        let schema_objects: (i64, i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='developer_episode_assembly_watermarks'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='developer_episode_assembly_watermarks_profile'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('developer_episode_assembly_watermarks_quota','developer_episode_assembly_watermarks_no_update','developer_episode_assembly_watermarks_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(schema_objects, (1, 1, 3));
        drop(db);
        drop(upgraded);
        let read_only = Store::open_existing_read_only(&path).unwrap();
        assert!(read_only.task(&task).is_ok());
        drop(read_only);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_forty_nine_rejects_partially_applied_watermark_schema() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        drop(store);
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP INDEX developer_episode_assembly_watermarks_profile;
             PRAGMA user_version=48;",
        )
        .unwrap();
        drop(db);
        assert!(Store::open(&path).is_err());
        let db = Connection::open(&path).unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            48
        );
        drop(db);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_fifty_adds_immutable_native_candidate_lineage_on_upgrade() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("lineage migration fixture", "fast")
            .unwrap();
        drop(store);

        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP TRIGGER native_model_candidate_lineage_no_delete;
             DROP TRIGGER native_model_candidate_lineage_no_update;
             DROP TRIGGER native_model_candidate_lineage_quota;
             DROP INDEX native_model_candidate_lineage_parent;
             DROP TABLE native_model_candidate_lineage;
             PRAGMA user_version=49;",
        )
        .unwrap();
        drop(db);

        let upgraded = Store::open(&path).unwrap();
        assert!(upgraded.task(&task).is_ok());
        let db = upgraded.lock().unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            50
        );
        let schema_objects: (i64, i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='native_model_candidate_lineage'),(SELECT count(*) FROM sqlite_schema WHERE type='index' AND name='native_model_candidate_lineage_parent'),(SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_model_candidate_lineage_quota','native_model_candidate_lineage_no_update','native_model_candidate_lineage_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(schema_objects, (1, 1, 3));
        drop(db);
        drop(upgraded);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_fifty_rejects_partially_applied_native_candidate_lineage() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        drop(store);
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP INDEX native_model_candidate_lineage_parent;
             PRAGMA user_version=49;",
        )
        .unwrap();
        drop(db);
        assert!(Store::open(&path).is_err());
        let db = Connection::open(&path).unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            49
        );
        drop(db);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn audit_pages_bound_reads_preserve_order_and_isolate_tasks() {
        let store = Store::in_memory().unwrap();
        let task = store.create_task("paged", "fast").unwrap();
        let other = store.create_task("other", "fast").unwrap();
        for index in 0..35 {
            store
                .event(&task, "audit", "runtime", json!({"index":index}))
                .unwrap();
            store
                .event(&other, "audit", "runtime", json!({"private":true}))
                .unwrap();
        }
        let first = store.task_events_since(&task, 0).unwrap();
        assert_eq!(first["events"].as_array().unwrap().len(), 32);
        assert_eq!(first["more"], true);
        let second = store
            .task_events_since(&task, first["cursor"].as_u64().unwrap())
            .unwrap();
        assert_eq!(second["events"].as_array().unwrap().len(), 3);
        assert_eq!(second["more"], false);
        assert_eq!(second["events"][0]["payload"]["index"], 32);
        assert!(!first.to_string().contains("private"));
        assert!(!second.to_string().contains("private"));
        let empty = store
            .task_events_since(&task, second["cursor"].as_u64().unwrap())
            .unwrap();
        assert_eq!(empty["cursor"], second["cursor"]);
        assert!(empty["events"].as_array().unwrap().is_empty());
        assert!(store.task_events_since(&task, u64::MAX).is_err());
        assert!(store
            .task_events_since(&Uuid::new_v4().to_string(), 0)
            .is_err());
    }
    #[test]
    fn full_trace_refuses_excessive_or_malformed_audit_without_truncating_success() {
        let store = Store::in_memory().unwrap();
        let task = store.create_task("bounded", "fast").unwrap();
        {
            let mut db = store.lock().unwrap();
            let tx = db.transaction().unwrap();
            for _ in 0..4097 {
                tx.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'audit','runtime','{}',0)",[&task]).unwrap();
            }
            tx.commit().unwrap();
        }
        assert!(store
            .task(&task)
            .unwrap_err()
            .to_string()
            .contains("event limit"));
        assert_eq!(
            store.task_events_since(&task, 0).unwrap()["events"]
                .as_array()
                .unwrap()
                .len(),
            32
        );
        let db = store.lock().unwrap();
        db.execute("DELETE FROM events WHERE task_id=?1", [&task])
            .unwrap();
        db.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'audit','runtime',?2,0)",params![task,"x".repeat(262145)]).unwrap();
        drop(db);
        assert!(store.task(&task).is_err());
        assert!(store.task_events_since(&task, 0).is_err());
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE events SET payload='invalid json' WHERE task_id=?1",
                [&task],
            )
            .unwrap();
        assert!(store.task(&task).is_err());
        assert!(store.task_events_since(&task, 0).is_err());
    }
    #[test]
    fn full_trace_byte_ceiling_preserves_paged_history() {
        let store = Store::in_memory().unwrap();
        let task = store.create_task("large audit", "fast").unwrap();
        for _ in 0..34 {
            store
                .event(
                    &task,
                    "audit",
                    "runtime",
                    json!({"body":"x".repeat(240000)}),
                )
                .unwrap();
        }
        assert!(store
            .task(&task)
            .unwrap_err()
            .to_string()
            .contains("byte limit"));
        assert_eq!(
            store.task_events_since(&task, 0).unwrap()["events"]
                .as_array()
                .unwrap()
                .len(),
            32
        );
    }
    fn database_path() -> std::path::PathBuf {
        std::env::temp_dir().join(format!("fabric-migration-{}.db", Uuid::new_v4()))
    }

    #[test]
    fn evaluation_pairs_roll_back_on_second_write_failure() {
        let store = Store::in_memory().unwrap();
        bootstrap(&store).unwrap();
        let candidate = store
            .create_candidate(
                "rust.s1",
                "rag",
                "fixture.md",
                &sha256(b"fixture"),
                "test",
                "CC0",
            )
            .unwrap();
        store.lock().unwrap().execute_batch("CREATE TRIGGER fail_regression BEFORE INSERT ON evaluations WHEN NEW.suite='regression' BEGIN SELECT RAISE(ABORT,'injected storage failure'); END;").unwrap();
        let records = [
            ("quality", true, 1.0, json!({})),
            ("regression", true, 1.0, json!({})),
        ];
        assert!(store.evaluations(&candidate.id, &records).is_err());
        let count: i64 = store
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM evaluations", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 0);
        store
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER fail_regression")
            .unwrap();
        store.evaluations(&candidate.id, &records).unwrap();
        let reviews = store
            .lock()
            .unwrap()
            .prepare("SELECT json_extract(details,'$.review_id') FROM evaluations ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(reviews.len(), 2);
        assert_eq!(reviews[0], reviews[1]);
    }

    #[test]
    fn migrate_legacy_database_and_reject_future_schema() {
        let path = database_path();
        let legacy = Connection::open(&path).unwrap();
        legacy.execute_batch(SCHEMA).unwrap();
        legacy
            .execute("INSERT INTO skills VALUES ('rust.s1','legacy','[]',0)", [])
            .unwrap();
        drop(legacy);
        let store = Store::open(&path).unwrap();
        assert_eq!(store.skills().unwrap()[0].description, "legacy");
        let version: i64 = store
            .lock()
            .unwrap()
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        drop(store);
        let store = Store::open(&path).unwrap();
        assert_eq!(store.skills().unwrap().len(), 1);
        store
            .lock()
            .unwrap()
            .pragma_update(None, "user_version", 99)
            .unwrap();
        drop(store);
        assert!(Store::open(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_four_migrates_episodic_origin_without_changing_legacy_hashes() {
        let path = database_path();
        let legacy_checksum;
        let task_id;
        {
            let store = Store::open(&path).unwrap();
            task_id = store
                .create_task("sort:{\"values\":[2,1]}", "fast")
                .unwrap();
            store.finish_task(&task_id, "completed", "[1,2]").unwrap();
            let record = store.publish_episodic_memory(&task_id, &[]).unwrap();
            legacy_checksum = record.record_sha256;
        }
        {
            let db = Connection::open(&path).unwrap();
            db.execute_batch(
                "ALTER TABLE episodic_memory_records DROP COLUMN origin; PRAGMA user_version=34;",
            )
            .unwrap();
        }
        let migrated = Store::open(&path).unwrap();
        let record = migrated
            .search_episodic_memories(None, None, None, 10)
            .unwrap()
            .into_iter()
            .find(|record| record.task_id == task_id)
            .unwrap();
        assert_eq!(record.origin, "operator");
        assert_eq!(record.record_sha256, legacy_checksum);
        let version: i64 = migrated
            .lock()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_six_migrates_graph_noesis_pair_binding_lifecycle() {
        let path = database_path();
        {
            let store = Store::open(&path).unwrap();
            let db = store.lock().unwrap();
            db.execute(
                "INSERT INTO skills(id,description,tags_json,active_version) VALUES('rust.s1','preserved','[]',0)",
                [],
            )
            .unwrap();
            let version: i64 = db
                .pragma_query_value(None, "user_version", |row| row.get(0))
                .unwrap();
            assert_eq!(version, CURRENT_SCHEMA_VERSION);
            drop(db);
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TABLE native_graph_explorer_candidate_evaluation_events;
                 DROP TABLE native_graph_explorer_candidate_evaluations;
                 DROP TABLE training_job_expert_requirements;
                 DROP TABLE expert_requirement_events;
                 DROP TABLE expert_requirements;
                 DROP TABLE graph_noesis_pair_binding_selections;
                 DROP TABLE graph_noesis_pair_binding_events;
                 DROP TABLE graph_noesis_pair_bindings;
                 DROP INDEX native_model_candidates_exact_pin;
                 DROP TABLE praxis_model_candidate_external_evaluation_events;
                 DROP TABLE praxis_model_candidate_external_evaluations;
                 PRAGMA user_version=26;",
            )
            .unwrap();
        }

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        let tables: i64 = db
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('graph_noesis_pair_bindings','graph_noesis_pair_binding_events','graph_noesis_pair_binding_selections')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(tables, 3);
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM skills WHERE id='rust.s1'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            1
        );
        drop(db);
        assert!(migrated.graph_noesis_pair_bindings().unwrap().is_empty());
        assert!(migrated
            .current_graph_noesis_pair_binding_selection()
            .unwrap()
            .is_none());
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_seven_migrates_immutable_expert_requirement_tables() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve migration history", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TABLE native_graph_explorer_candidate_evaluation_events;
                 DROP TABLE native_graph_explorer_candidate_evaluations;
                 DROP TABLE training_job_expert_requirements;
                 DROP TABLE expert_requirement_events;
                 DROP TABLE expert_requirements;
                 DROP TABLE praxis_model_candidate_external_evaluation_events;
                 DROP TABLE praxis_model_candidate_external_evaluations;
                 PRAGMA user_version=27;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        let tables: i64 = db
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('expert_requirements','expert_requirement_events','training_job_expert_requirements')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(tables, 3);
        assert!(db
            .query_row("SELECT 1 FROM tasks WHERE id=?1", [&task], |_| Ok(()))
            .is_ok());
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_eight_migrates_external_praxis_evaluation_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        store
            .create_task("preserve schema 28 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TABLE native_graph_explorer_candidate_evaluation_events;
                 DROP TABLE native_graph_explorer_candidate_evaluations;
                 DROP TABLE praxis_model_candidate_external_evaluation_events;
                 DROP TABLE praxis_model_candidate_external_evaluations;
                 PRAGMA user_version=28;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        let (table_count, trigger_count): (i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('praxis_model_candidate_external_evaluations','praxis_model_candidate_external_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('praxis_model_candidate_external_evaluations_no_update','praxis_model_candidate_external_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!((table_count, trigger_count), (2, 2));
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_nine_migrates_graph_explorer_evaluation_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve schema 29 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            drop_graph_explorer_evaluation_schema_for_migration_fixture(&db).unwrap();
            db.pragma_update(None, "user_version", 29).unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_count, trigger_count): (i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('native_graph_explorer_candidate_evaluations','native_graph_explorer_candidate_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_graph_explorer_candidate_evaluations_no_update','native_graph_explorer_candidate_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!((table_count, trigger_count), (2, 2));
        assert!(db
            .query_row("SELECT 1 FROM tasks WHERE id=?1", [&task], |_| Ok(()))
            .is_ok());
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_nine_migrates_durable_native_session_data() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve schema 39 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TABLE jev_native_session_data;
                 PRAGMA user_version=39;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_count, index_count, trigger_count): (i64, i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='jev_native_session_data'), (SELECT count(*) FROM sqlite_schema WHERE type='index' AND name IN ('jev_native_session_data_session_cycle','jev_native_session_data_tool_call')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('jev_native_session_data_quota','jev_native_session_data_no_update','jev_native_session_data_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!((table_count, index_count, trigger_count), (1, 2, 3));
        assert!(db
            .query_row("SELECT 1 FROM tasks WHERE id=?1", [&task], |_| Ok(()))
            .is_ok());
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_migrates_native_evaluator_execution_receipts() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        store
            .create_task("preserve schema 30 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "ALTER TABLE native_model_candidate_evaluations DROP COLUMN execution_receipt_sha256;
                 ALTER TABLE native_model_candidate_evaluations DROP COLUMN execution_receipt_json;
                 ALTER TABLE native_graph_explorer_candidate_evaluations DROP COLUMN execution_receipt_sha256;
                 ALTER TABLE native_graph_explorer_candidate_evaluations DROP COLUMN execution_receipt_json;
                 PRAGMA user_version=30;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let receipt_columns: i64 = db
            .query_row(
                "SELECT (SELECT count(*) FROM pragma_table_info('native_model_candidate_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256')) + (SELECT count(*) FROM pragma_table_info('native_graph_explorer_candidate_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256'))",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!(receipt_columns, 4);
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_two_migrates_graph_verifier_evaluation_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve schema 32 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TABLE native_graph_verifier_candidate_evaluation_events;
                 DROP TABLE native_graph_verifier_candidate_evaluations;
                 PRAGMA user_version=32;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_count, trigger_count): (i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('native_graph_verifier_candidate_evaluations','native_graph_verifier_candidate_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_graph_verifier_candidate_evaluations_no_update','native_graph_verifier_candidate_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!((table_count, trigger_count), (2, 2));
        assert!(db
            .query_row("SELECT 1 FROM tasks WHERE id=?1", [&task], |_| Ok(()))
            .is_ok());
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_three_migrates_waypoint_planner_evaluation_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve schema 33 state", "standard")
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TRIGGER native_waypoint_planner_candidate_evaluations_quota;
                 DROP TRIGGER native_waypoint_planner_candidate_evaluations_no_update;
                 DROP TRIGGER native_waypoint_planner_candidate_evaluations_no_delete;
                 DROP TRIGGER native_waypoint_planner_candidate_evaluation_events_no_update;
                 DROP TRIGGER native_waypoint_planner_candidate_evaluation_events_no_delete;
                 DROP INDEX native_waypoint_planner_candidate_evaluation_events_record;
                 DROP INDEX native_waypoint_planner_candidate_evaluations_candidate;
                 DROP TABLE native_waypoint_planner_candidate_evaluation_events;
                 DROP TABLE native_waypoint_planner_candidate_evaluations;
                 PRAGMA user_version=33;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_count, trigger_count): (i64, i64) = db
            .query_row(
                "SELECT (SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('native_waypoint_planner_candidate_evaluations','native_waypoint_planner_candidate_evaluation_events')), (SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('native_waypoint_planner_candidate_evaluations_quota','native_waypoint_planner_candidate_evaluations_no_update','native_waypoint_planner_candidate_evaluations_no_delete','native_waypoint_planner_candidate_evaluation_events_no_update','native_waypoint_planner_candidate_evaluation_events_no_delete'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!((table_count, trigger_count), (2, 5));
        assert!(db
            .query_row("SELECT 1 FROM tasks WHERE id=?1", [&task], |_| Ok(()))
            .is_ok());
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_thirty_one_runner_hash_aliases_migrate_and_allow_one_binary_for_two_profiles() {
        use crate::store::training_jobs::{
            NOESIS_WAYPOINT_PLANNER_TRAINER_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
            NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID, NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
        };

        let path = database_path();
        let store = Store::open(&path).unwrap();
        let runner_root = path.with_extension("runners");
        let binary = b"\x7fELF-shared-waypoint-trainer-fixture";
        let first = store
            .register_training_runner(
                NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
                NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
                binary,
                &runner_root,
            )
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TRIGGER training_runners_quota;
                 DROP TRIGGER training_runners_no_update;
                 DROP TRIGGER training_runners_no_delete;
                 ALTER TABLE training_runners RENAME TO training_runners_v32;
                 CREATE TABLE training_runners (
                    trainer_id TEXT NOT NULL CHECK(length(CAST(trainer_id AS BLOB)) BETWEEN 1 AND 96),
                    trainer_revision TEXT NOT NULL CHECK(length(CAST(trainer_revision AS BLOB)) BETWEEN 1 AND 64),
                    sha256 TEXT NOT NULL UNIQUE CHECK(length(sha256)=64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
                    bytes INTEGER NOT NULL CHECK(bytes BETWEEN 1 AND 536870912),
                    installed REAL NOT NULL,
                    PRIMARY KEY(trainer_id,trainer_revision)
                 );
                 INSERT INTO training_runners SELECT * FROM training_runners_v32;
                 DROP TABLE training_runners_v32;
                 PRAGMA user_version=31;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let hash_is_unique: i64 = db
            .query_row(
                "SELECT count(*) FROM pragma_index_list('training_runners') WHERE \"unique\"=1 AND origin='u'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!(hash_is_unique, 0);
        drop(db);
        let second = migrated
            .register_training_runner(
                NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID,
                NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
                binary,
                &runner_root,
            )
            .unwrap();
        assert_eq!(first.sha256, second.sha256);
        assert_eq!(migrated.training_runners(&runner_root).unwrap().len(), 2);
        drop(migrated);
        std::fs::remove_dir_all(runner_root).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_two_migrates_pair_evaluation_ledger_atomically() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        drop_project_memory_proposal_schema_for_migration_fixture(&store.lock().unwrap()).unwrap();
        store
            .lock()
            .unwrap()
            .execute_batch(
                "DROP TRIGGER noesis_pair_candidate_evaluation_events_no_delete;
                 DROP TRIGGER noesis_pair_candidate_evaluation_events_no_update;
                 DROP TRIGGER noesis_pair_candidate_evaluations_no_delete;
                 DROP TRIGGER noesis_pair_candidate_evaluations_no_update;
                 DROP TRIGGER noesis_pair_candidate_evaluations_quota;
                 DROP INDEX noesis_pair_candidate_evaluation_events_record;
                 DROP INDEX noesis_pair_candidate_evaluations_candidate;
                 DROP TABLE noesis_pair_candidate_evaluation_events;
                 DROP TABLE noesis_pair_candidate_evaluations;
                 DROP INDEX noesis_pair_candidates_exact_binding;
                 DROP TRIGGER praxis_model_candidate_evaluation_events_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluation_events_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_quota;
                 DROP INDEX praxis_model_candidate_evaluations_candidate;
                 DROP TABLE praxis_model_candidate_evaluation_events;
                 DROP TABLE praxis_model_candidate_evaluations;
                 PRAGMA user_version=22;",
            )
            .unwrap();
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let (version, table_exists): (i64, bool) = {
            let db = migrated.lock().unwrap();
            (
                db.pragma_query_value(None, "user_version", |row| row.get(0))
                    .unwrap(),
                db.query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='noesis_pair_candidate_evaluations')",
                    [],
                    |row| row.get(0),
                )
                .unwrap(),
            )
        };
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert!(table_exists);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_schema_twenty_three_migration_rolls_back_partial_pair_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        drop_project_memory_proposal_schema_for_migration_fixture(&store.lock().unwrap()).unwrap();
        store
            .lock()
            .unwrap()
            .execute_batch(
                "DROP TRIGGER noesis_pair_candidate_evaluation_events_no_delete;
                 DROP TRIGGER noesis_pair_candidate_evaluation_events_no_update;
                 DROP TRIGGER noesis_pair_candidate_evaluations_no_delete;
                 DROP TRIGGER noesis_pair_candidate_evaluations_no_update;
                 DROP TRIGGER noesis_pair_candidate_evaluations_quota;
                 DROP INDEX noesis_pair_candidate_evaluation_events_record;
                 DROP INDEX noesis_pair_candidate_evaluations_candidate;
                 DROP TABLE noesis_pair_candidate_evaluation_events;
                 DROP TABLE noesis_pair_candidate_evaluations;
                 DROP INDEX noesis_pair_candidates_exact_binding;
                 DROP TRIGGER praxis_model_candidate_evaluation_events_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluation_events_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_quota;
                 DROP INDEX praxis_model_candidate_evaluations_candidate;
                 DROP TABLE praxis_model_candidate_evaluation_events;
                 DROP TABLE praxis_model_candidate_evaluations;
                 CREATE TABLE noesis_pair_candidate_evaluation_events(injected INTEGER);
                 PRAGMA user_version=22;",
            )
            .unwrap();
        drop(store);

        assert!(Store::open(&path).is_err());
        let db = Connection::open(&path).unwrap();
        let (version, table_exists, index_exists): (i64, bool, bool) = (
            db.pragma_query_value(None, "user_version", |row| row.get(0))
                .unwrap(),
            db.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='noesis_pair_candidate_evaluations')",
                [],
                |row| row.get(0),
            )
            .unwrap(),
            db.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='index' AND name='noesis_pair_candidates_exact_binding')",
                [],
                |row| row.get(0),
            )
            .unwrap(),
        );
        assert_eq!(version, 22);
        assert!(!table_exists);
        assert!(!index_exists);
        drop(db);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_three_migrates_to_immutable_praxis_evaluation_ledger() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        drop_project_memory_proposal_schema_for_migration_fixture(&store.lock().unwrap()).unwrap();
        store
            .lock()
            .unwrap()
            .execute_batch(
                "DROP TRIGGER praxis_model_candidate_evaluation_events_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluation_events_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_delete;
                 DROP TRIGGER praxis_model_candidate_evaluations_no_update;
                 DROP TRIGGER praxis_model_candidate_evaluations_quota;
                 DROP INDEX praxis_model_candidate_evaluations_candidate;
                 DROP TABLE praxis_model_candidate_evaluation_events;
                 DROP TABLE praxis_model_candidate_evaluations;
                 PRAGMA user_version=23;",
            )
            .unwrap();
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_exists, no_update_trigger): (bool, bool) = db
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='praxis_model_candidate_evaluations'), EXISTS(SELECT 1 FROM sqlite_schema WHERE type='trigger' AND name='praxis_model_candidate_evaluations_no_update')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert!(table_exists && no_update_trigger);
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_twenty_four_migrates_to_immutable_project_memory_proposals() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        {
            let db = store.lock().unwrap();
            drop_project_memory_proposal_schema_for_migration_fixture(&db).unwrap();
            db.execute_batch(
                "ALTER TABLE praxis_model_candidate_evaluations DROP COLUMN execution_receipt_sha256;
                 ALTER TABLE praxis_model_candidate_evaluations DROP COLUMN execution_receipt_json;
                 PRAGMA user_version=24;",
            )
            .unwrap();
        }
        drop(store);

        let migrated = Store::open(&path).unwrap();
        let db = migrated.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let (table_exists, event_guard_exists, receipt_columns): (bool, bool, u32) = db
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='project_memory_proposals'), EXISTS(SELECT 1 FROM sqlite_schema WHERE type='trigger' AND name='project_memory_proposal_events_review_gate'), (SELECT count(*) FROM pragma_table_info('praxis_model_candidate_evaluations') WHERE name IN ('execution_receipt_json','execution_receipt_sha256'))",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert!(table_exists && event_guard_exists);
        assert_eq!(receipt_columns, 2);
        drop(db);
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_schema_twenty_four_proposal_migration_rolls_back() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        {
            let db = store.lock().unwrap();
            drop_project_memory_proposal_schema_for_migration_fixture(&db).unwrap();
            db.execute_batch(
                "CREATE TABLE project_memory_proposals(injected INTEGER); PRAGMA user_version=24;",
            )
            .unwrap();
        }
        drop(store);

        assert!(Store::open(&path).is_err());
        let db = Connection::open(&path).unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        let event_table_exists: bool = db
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='project_memory_proposal_events')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(version, 24);
        assert!(!event_table_exists);
        drop(db);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_nineteen_migrates_existing_praxis_sessions_without_rewriting_them() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        store.lock().unwrap().execute(
            "INSERT INTO praxis_sessions(id,model_id,artifact_sha256,candidate_id,candidate_version,memory_json,cycle,revision,steps,status,created,updated) VALUES('00000000-0000-4000-8000-000000000001','praxis.test','artifact',NULL,NULL,'[0.0]',1,1,1,'active',1.0,1.0)",
            [],
        ).unwrap();
        drop_pair_candidate_schema_for_migration_fixture(&store.lock().unwrap()).unwrap();
        drop(store);
        let legacy = Connection::open(&path).unwrap();
        legacy
            .execute_batch("DROP TABLE noesis_sessions; PRAGMA user_version=18;")
            .unwrap();
        drop(legacy);

        let migrated = Store::open(&path).unwrap();
        let (version, count): (i64, i64) = {
            let db = migrated.lock().unwrap();
            (
                db.pragma_query_value(None, "user_version", |row| row.get(0))
                    .unwrap(),
                db.query_row("SELECT count(*) FROM praxis_sessions", [], |row| row.get(0))
                    .unwrap(),
            )
        };
        assert_eq!(version, CURRENT_SCHEMA_VERSION);
        assert_eq!(count, 1);
        migrated
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM noesis_sessions", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap();
        drop(migrated);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_seven_migration_is_atomic_and_preserves_schema_six_data() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        let task = store
            .create_task("preserve legacy history", "fast")
            .unwrap();
        store
            .event(
                &task,
                "model_residency",
                "human-cli",
                json!({"state":"confirmed","adapter":"lmstudio-native-v1","action":{"operation":"load"}}),
            )
            .unwrap();
        store.finish_task(&task, "completed", "preserved").unwrap();
        {
            let db = store.lock().unwrap();
            drop_project_memory_proposal_schema_for_migration_fixture(&db).unwrap();
            db.execute_batch(
                "DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TABLE native_model_candidate_events; DROP TABLE native_model_candidates; DROP TABLE training_runners; DROP TABLE training_job_events; DROP TABLE training_job_blobs; DROP TABLE training_jobs;
                 DROP TABLE agent_session_calls; DROP TABLE agent_sessions;
                 DROP TRIGGER project_memory_records_no_update; DROP TRIGGER project_memory_records_no_delete; DROP INDEX project_memory_project_revision; DROP TABLE project_memory_records;
                 DROP TRIGGER project_profiles_no_update; DROP TRIGGER project_profiles_no_delete; DROP INDEX project_profiles_inventory; DROP TABLE project_profiles;
                 DROP INDEX native_task_lifecycle_history; DROP TABLE managed_residency_resolution_members; DROP TABLE managed_residency_resolutions; DROP TABLE managed_residency_receipt_archive; DROP TRIGGER managed_residency_hot_no_archive_duplicate; DROP TRIGGER managed_residency_identity_immutable;
                 DROP INDEX managed_residency_active_identity;
                 DROP INDEX managed_residency_state;
                 DROP TABLE managed_residency_receipts;
                 CREATE INDEX managed_residency_active_identity ON tasks(id);
                 PRAGMA user_version=6;",
            )
            .unwrap();
        }
        drop(store);

        assert!(Store::open(&path).is_err());
        let db = Connection::open(&path).unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(
            version, 6,
            "failed migration must leave the old version intact"
        );
        let ledger_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='managed_residency_receipts')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(
            !ledger_exists,
            "DDL before the injected index conflict must roll back"
        );
        let answer: String = db
            .query_row("SELECT answer FROM tasks WHERE id=?1", [&task], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(answer, "preserved");
        let event_count: i64 = db
            .query_row(
                "SELECT count(*) FROM events WHERE task_id=?1 AND kind='model_residency'",
                [&task],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(event_count, 1);
        drop(db);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn managed_receipt_schema_enforces_links_immutability_and_release_reuse() {
        let store = Store::in_memory().unwrap();
        let load_task = store.create_task("load", "standard").unwrap();
        let release_task = store.create_task("release", "standard").unwrap();
        let receipt_json = r#"{"format_version":1}"#;
        let receipt_hash = sha256(receipt_json.as_bytes());
        let inventory_hash = sha256(b"inventory");
        let db = store.lock().unwrap();

        let insert = |db: &Connection, id: &str, instance: &str| {
            db.execute(
                "INSERT INTO managed_residency_receipts(receipt_id,endpoint,instance_id,receipt_json,receipt_sha256,current_inventory_sha256,state,load_task_id,release_task_id,created,updated) VALUES (?1,'http://127.0.0.1:1234/api/v1',?2,?3,?4,?5,'active',?6,NULL,1,1)",
                params![id, instance, receipt_json, receipt_hash, inventory_hash, load_task],
            )
        };
        insert(&db, "receipt-a", "provider-instance").unwrap();
        assert!(insert(&db, "receipt-b", "provider-instance").is_err());
        db.execute(
            "UPDATE managed_residency_receipts SET state='quarantined' WHERE receipt_id='receipt-a'",
            [],
        )
        .unwrap();
        assert!(insert(&db, "receipt-b", "provider-instance").is_err());
        db.execute(
            "UPDATE managed_residency_receipts SET state='active' WHERE receipt_id='receipt-a'",
            [],
        )
        .unwrap();
        assert!(db.execute(
            "INSERT INTO managed_residency_receipts(receipt_id,endpoint,instance_id,receipt_json,receipt_sha256,current_inventory_sha256,state,load_task_id,created,updated) VALUES ('receipt-invalid-fk','http://127.0.0.1:1234/api/v1','other-instance',?1,?2,?3,'active','missing-task',1,1)",
            params![receipt_json, receipt_hash, inventory_hash],
        ).is_err());

        assert!(db.execute(
            "UPDATE managed_residency_receipts SET receipt_json='{}' WHERE receipt_id='receipt-a'",
            [],
        ).is_err());
        assert!(db.execute(
            "UPDATE managed_residency_receipts SET receipt_sha256=?1 WHERE receipt_id='receipt-a'",
            [sha256(b"tampered")],
        ).is_err());
        assert!(db.execute(
            "UPDATE managed_residency_receipts SET load_task_id='missing-task' WHERE receipt_id='receipt-a'",
            [],
        ).is_err());
        assert!(db.execute(
            "UPDATE managed_residency_receipts SET state='release_requested',release_task_id='missing-task' WHERE receipt_id='receipt-a'",
            [],
        ).is_err());
        assert!(db.execute(
            "UPDATE managed_residency_receipts SET state='release_requested',release_task_id=?1 WHERE receipt_id='receipt-a'",
            [&release_task],
        ).is_ok());
        assert!(db
            .execute("DELETE FROM tasks WHERE id=?1", [&release_task])
            .is_err());
        assert!(db.execute(
            "UPDATE managed_residency_receipts SET state='released' WHERE receipt_id='receipt-a'",
            [],
        ).is_ok());
        insert(&db, "receipt-c", "provider-instance").unwrap();
        assert!(db
            .execute("DELETE FROM tasks WHERE id=?1", [&load_task])
            .is_err());
        drop(db);
    }

    #[test]
    fn existing_database_readers_require_the_current_schema_nine() {
        let path = database_path();
        drop(Store::open(&path).unwrap());
        drop(Store::open_existing_read_only(&path).unwrap());
        drop(
            Store::open_existing_with_limit(&path, crate::storage::DEFAULT_DATABASE_BYTES).unwrap(),
        );

        let db = Connection::open(&path).unwrap();
        db.pragma_update(None, "user_version", 6).unwrap();
        drop(db);
        assert!(Store::open_existing_read_only(&path).is_err());
        assert!(
            Store::open_existing_with_limit(&path, crate::storage::DEFAULT_DATABASE_BYTES).is_err()
        );

        let db = Connection::open(&path).unwrap();
        db.pragma_update(None, "user_version", 99).unwrap();
        drop(db);
        assert!(Store::open(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn managed_residency_event_history_scan_uses_the_bounded_migration_index() {
        let store = Store::in_memory().unwrap();
        let task = store.create_task("history index fixture", "fast").unwrap();
        let db = store.lock().unwrap();
        for sequence in 0..2048 {
            db.execute(
                "INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,'unrelated_audit','fixture','{}',?2)",
                params![task, sequence as f64],
            ).unwrap();
        }
        let plan = db.prepare(
            "EXPLAIN QUERY PLAN SELECT CASE WHEN length(CAST(e.payload AS BLOB))<=4096 THEN e.payload END,CASE WHEN length(CAST(t.status AS BLOB))<=64 THEN t.status END,e.task_id FROM events e JOIN tasks t ON t.id=e.task_id WHERE e.kind='model_residency' AND e.source='human-cli' ORDER BY e.id LIMIT 4097",
        ).unwrap().query_map([], |row| row.get::<_, String>(3)).unwrap()
            .collect::<rusqlite::Result<Vec<_>>>().unwrap();
        assert!(
            plan.iter()
                .any(|step| step.contains("managed_residency_event_scan")),
            "the bounded endpoint-history scan must use its schema index; plan={plan:?}"
        );
        assert!(
            plan.iter()
                .all(|step| !step.contains("USE TEMP B-TREE FOR ORDER BY")),
            "the ordered event scan must not sort the full audit history; plan={plan:?}"
        );
    }

    #[test]
    fn rollback_restores_only_approved_untampered_document_versions() {
        let path = database_path();
        let store = Store::open(&path).unwrap();
        bootstrap(&store).unwrap();
        let mut ids = Vec::new();
        let dataset="{\"query\":\"Rust\",\"expected_excerpt\":\"Rust snapshot\"}\n{\"query\":\"snapshot\",\"expected_excerpt\":\"Rust snapshot\"}\n{\"query\":\"Rust snapshot\",\"expected_excerpt\":\"Rust snapshot\"}";
        let dataset_hash = store
            .record_dataset(dataset, "storage-test", "CC0")
            .unwrap();
        for body in ["Rust snapshot first", "Rust snapshot second"] {
            let c = store
                .create_candidate(
                    "rust.s1",
                    "rag",
                    "fixture.md",
                    &sha256(body.as_bytes()),
                    "test",
                    "CC0",
                )
                .unwrap();
            // Storage transaction test; production evaluation is covered independently.
            let baseline_version = store
                .skills()
                .unwrap()
                .iter()
                .find(|skill| skill.id == "rust.s1")
                .unwrap()
                .active_version;
            let baseline_ids: Vec<_> = store
                .rag_baselines("rust.s1")
                .unwrap()
                .into_iter()
                .map(|baseline| (baseline.candidate_id, baseline.version))
                .collect();
            let records = ["integrity", "quality", "regression"].into_iter().map(|suite| (suite, true, 1.0, json!({"fixture":true,"baseline_ids":baseline_ids,"dataset_checksum":dataset_hash,"candidate_dataset_checksum":dataset_hash,"held_out":true,"baseline_version":baseline_version,"candidate_checksum":c.checksum}))).collect::<Vec<_>>();
            store.evaluations(&c.id, &records).unwrap();
            store.promote_rag(&c.id, body).unwrap();
            ids.push(c.id);
        }
        assert_eq!(
            store.search("snapshot", Some("rust.s1"), 10).unwrap()[0].body,
            "Rust snapshot second"
        );
        assert!(store
            .task_context_scoped("snapshot", true, false)
            .unwrap()
            .documents
            .is_empty());
        assert_eq!(
            store
                .task_context_scoped("snapshot", true, true)
                .unwrap()
                .documents
                .len(),
            1
        );
        assert!(store.rollback_rag(&ids[1]).is_err());
        assert!(crate::evaluation::rollback(&store, &ids[0], false).is_err());
        let unknown = store
            .create_candidate(
                "rust.s1",
                "rag",
                "fixture.md",
                &sha256(b"unknown"),
                "test",
                "CC0",
            )
            .unwrap();
        assert!(store.rollback_rag(&unknown.id).is_err());
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE documents SET body='tampered' WHERE sha256=?1",
                [sha256(b"Rust snapshot first")],
            )
            .unwrap();
        assert!(crate::evaluation::rollback(&store, &ids[0], true).is_err());
        assert_eq!(
            store
                .skills()
                .unwrap()
                .iter()
                .find(|s| s.id == "rust.s1")
                .unwrap()
                .active_version,
            2
        );
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE documents SET body='Rust snapshot first' WHERE sha256=?1",
                [sha256(b"Rust snapshot first")],
            )
            .unwrap();
        crate::evaluation::rollback(&store, &ids[0], true).unwrap();
        let hits = store.search("snapshot", Some("rust.s1"), 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].body, "Rust snapshot first");
        assert!(crate::security::authorize("noesis", "candidate.rollback").is_err());
        let audits: i64 = store
            .lock()
            .unwrap()
            .query_row("SELECT COUNT(*) FROM lifecycle_audit", [], |r| r.get(0))
            .unwrap();
        assert_eq!(audits, 3);
        drop(store);
        let reopened = Store::open(&path).unwrap();
        assert_eq!(
            reopened.search("snapshot", None, 10).unwrap()[0].body,
            "Rust snapshot first"
        );
        drop(reopened);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn skill_routing() {
        let tmp = std::env::temp_dir().join(format!("cogfabric-test-{}.db", Uuid::new_v4()));
        let store = Store::open(&tmp).unwrap();
        bootstrap(&store).unwrap();
        assert_eq!(
            route(&store.skills().unwrap(), "Rust tokio example")[0],
            "rust.s1"
        );
        drop(store);
        let _ = std::fs::remove_file(tmp);
    }
}

#[cfg(test)]
mod managed_schema_eight_tests {
    use super::*;

    fn legacy() -> Connection {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("PRAGMA foreign_keys=ON;").unwrap();
        db.execute_batch(SCHEMA).unwrap();
        db.execute_batch(MANAGED_RESIDENCY_SCHEMA).unwrap();
        db.execute("INSERT INTO tasks(id,query,mode,status,created,updated) VALUES('original','load','fast','completed',1,1)", []).unwrap();
        db.execute("INSERT INTO managed_residency_receipts VALUES('receipt','http://127.0.0.1:1234/api/v1/models','instance','{}',?1,?1,'active','original',NULL,1,2)", [sha256(b"fixture")]).unwrap();
        db
    }

    #[test]
    fn schema_eight_preserves_existing_receipts_without_adopting_inventory() {
        let mut db = legacy();
        let before: String = db
            .query_row(
                "SELECT receipt_json FROM managed_residency_receipts",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let tx = db.transaction().unwrap();
        tx.execute_batch(MANAGED_RESIDENCY_SCHEMA_V8).unwrap();
        tx.commit().unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))
                .unwrap(),
            8
        );
        assert_eq!(
            db.query_row(
                "SELECT receipt_json FROM managed_residency_receipts",
                [],
                |r| r.get::<_, String>(0)
            )
            .unwrap(),
            before
        );
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM managed_residency_resolutions",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
            0
        );
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM managed_residency_receipt_archive",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
            0
        );
        db.execute("UPDATE managed_residency_receipts SET state='retired'", [])
            .unwrap();
        assert!(db
            .execute(
                "UPDATE managed_residency_receipts SET receipt_json='[0]'",
                []
            )
            .is_err());
        assert!(db
            .execute("DELETE FROM tasks WHERE id='original'", [])
            .is_err());
    }

    #[test]
    fn failed_schema_eight_migration_rolls_back_original_ledger_and_version() {
        let mut db = legacy();
        db.execute_batch("CREATE TABLE managed_residency_resolutions(conflicting TEXT);")
            .unwrap();
        {
            let tx = db.transaction().unwrap();
            assert!(tx.execute_batch(MANAGED_RESIDENCY_SCHEMA_V8).is_err());
        }
        assert_eq!(
            db.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))
                .unwrap(),
            7
        );
        assert_eq!(
            db.query_row("SELECT state FROM managed_residency_receipts", [], |r| {
                r.get::<_, String>(0)
            })
            .unwrap(),
            "active"
        );
        assert!(db
            .execute("UPDATE managed_residency_receipts SET state='retired'", [])
            .is_err());
        assert!(db
            .execute(
                "UPDATE managed_residency_receipts SET receipt_json='[0]'",
                []
            )
            .is_err());
    }
}
