//! Durable graph-path Solver/Critic bindings over independently registered roles.
//! Bindings remain inactive; selection records are explicit operator pins.

use super::{now, sha256, Store};
use crate::store::native_candidates::NativeModelCandidate;
use anyhow::{ensure, Context, Result};
use cogfabric_jev_model::modular_noesis::{
    decode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::Path;
use uuid::Uuid;

const MAX_GRAPH_PAIR_BINDINGS: u64 = 256;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphNoesisPairBinding {
    pub id: String,
    pub version: u32,
    pub solver_candidate_id: String,
    pub solver_candidate_version: u32,
    pub solver_artifact_sha256: String,
    pub critic_candidate_id: String,
    pub critic_candidate_version: u32,
    pub critic_artifact_sha256: String,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub state: String,
    pub created: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphNoesisPairBindingSelection {
    pub id: String,
    pub revision: u32,
    pub action: String,
    pub binding_id: String,
    pub binding_version: u32,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub previous_selection_id: Option<String>,
    pub rollback_target_selection_id: Option<String>,
    pub created: f64,
}

#[derive(Clone, Debug)]
pub struct GraphNoesisPairArtifacts {
    pub binding: GraphNoesisPairBinding,
    pub solver_candidate: NativeModelCandidate,
    pub critic_candidate: NativeModelCandidate,
    pub solver_bundle: Vec<u8>,
    pub critic_bundle: Vec<u8>,
    pub contract: ModularNoesisPairContract,
}

fn binding_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GraphNoesisPairBinding> {
    Ok(GraphNoesisPairBinding {
        id: row.get(0)?,
        version: row.get(1)?,
        solver_candidate_id: row.get(2)?,
        solver_candidate_version: row.get(3)?,
        solver_artifact_sha256: row.get(4)?,
        critic_candidate_id: row.get(5)?,
        critic_candidate_version: row.get(6)?,
        critic_artifact_sha256: row.get(7)?,
        pair_run_sha256: row.get(8)?,
        pair_contract_sha256: row.get(9)?,
        state: row.get(10)?,
        created: row.get(11)?,
    })
}

fn selection_from_row(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<GraphNoesisPairBindingSelection> {
    Ok(GraphNoesisPairBindingSelection {
        id: row.get(0)?,
        revision: row.get(1)?,
        action: row.get(2)?,
        binding_id: row.get(3)?,
        binding_version: row.get(4)?,
        pair_run_sha256: row.get(5)?,
        pair_contract_sha256: row.get(6)?,
        previous_selection_id: row.get(7)?,
        rollback_target_selection_id: row.get(8)?,
        created: row.get(9)?,
    })
}

fn pair_run_identity(solver: &NativeModelCandidate, critic: &NativeModelCandidate) -> String {
    sha256(
        format!(
            "cgf.graph-noesis-pair/v1\n{}\n{}\n{}\n{}\n{}\n{}",
            solver.id,
            solver.version,
            solver.artifact_sha256,
            critic.id,
            critic.version,
            critic.artifact_sha256,
        )
        .as_bytes(),
    )
}

fn load_graph_role(bundle: &[u8], mechanism: NoesisMechanism) -> Result<LoadedModularNoesis> {
    let (manifest_bytes, checkpoint_bytes) = decode_artifact_bundle(bundle)?;
    let loaded = LoadedModularNoesis::load_bytes_flex(&manifest_bytes, &checkpoint_bytes)?;
    ensure!(
        loaded.manifest.mechanism == mechanism,
        "Graph pair role artifact has the wrong cognitive role"
    );
    Ok(loaded)
}

fn validate_pair_artifacts(
    binding: &GraphNoesisPairBinding,
    solver_candidate: NativeModelCandidate,
    solver_bundle: Vec<u8>,
    critic_candidate: NativeModelCandidate,
    critic_bundle: Vec<u8>,
    contract_json: &[u8],
) -> Result<GraphNoesisPairArtifacts> {
    ensure!(
        binding.state == "inactive"
            && solver_candidate.id == binding.solver_candidate_id
            && solver_candidate.version == binding.solver_candidate_version
            && solver_candidate.artifact_sha256 == binding.solver_artifact_sha256
            && solver_candidate.state == "inactive"
            && solver_candidate.artifact_bytes == solver_bundle.len() as u64
            && sha256(&solver_bundle) == solver_candidate.artifact_sha256
            && solver_candidate.capability == "path.solve"
            && solver_candidate.role == "solver"
            && critic_candidate.id == binding.critic_candidate_id
            && critic_candidate.version == binding.critic_candidate_version
            && critic_candidate.artifact_sha256 == binding.critic_artifact_sha256
            && critic_candidate.state == "inactive"
            && critic_candidate.artifact_bytes == critic_bundle.len() as u64
            && sha256(&critic_bundle) == critic_candidate.artifact_sha256
            && critic_candidate.capability == "path.critic"
            && critic_candidate.role == "critic",
        "Graph pair binding no longer matches the exact inactive role candidates"
    );
    let solver = load_graph_role(&solver_bundle, NoesisMechanism::Solver)?;
    let critic = load_graph_role(&critic_bundle, NoesisMechanism::Critic)?;
    let contract = ModularNoesisPairContract::from_json_bytes(contract_json)?;
    ensure!(
        pair_run_identity(&solver_candidate, &critic_candidate) == binding.pair_run_sha256
            && contract.pair_training_run_sha256 == binding.pair_run_sha256
            && contract.contract_sha256()? == binding.pair_contract_sha256,
        "Graph pair binding contract or identity digest changed"
    );
    contract.validate(&solver.manifest, &critic.manifest)?;
    Ok(GraphNoesisPairArtifacts {
        binding: binding.clone(),
        solver_candidate,
        critic_candidate,
        solver_bundle,
        critic_bundle,
        contract,
    })
}

impl Store {
    /// Create an inactive pair over two already registered graph role artifacts.
    /// The pair contract binds both exact versions and grants no Engine route.
    pub fn register_graph_noesis_pair_binding(
        &self,
        solver_candidate_id: &str,
        critic_candidate_id: &str,
        artifact_root: &Path,
    ) -> Result<GraphNoesisPairBinding> {
        crate::security::authorize("human-cli", "model.register")?;
        let (solver_candidate, solver_bundle) =
            self.native_candidate_bundle(solver_candidate_id, artifact_root)?;
        let (critic_candidate, critic_bundle) =
            self.native_candidate_bundle(critic_candidate_id, artifact_root)?;
        ensure!(
            solver_candidate.capability == "path.solve"
                && solver_candidate.role == "solver"
                && critic_candidate.capability == "path.critic"
                && critic_candidate.role == "critic",
            "Graph pair registration requires a graph Solver and graph Critic"
        );
        let solver = load_graph_role(&solver_bundle, NoesisMechanism::Solver)?;
        let critic = load_graph_role(&critic_bundle, NoesisMechanism::Critic)?;
        let pair_run_sha256 = pair_run_identity(&solver_candidate, &critic_candidate);
        let contract = ModularNoesisPairContract::graph_path_solver_critic(
            &solver.manifest,
            &critic.manifest,
            &pair_run_sha256,
        )?;
        let pair_contract_json = contract.to_json_bytes()?;
        let pair_contract_sha256 = contract.contract_sha256()?;
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let role_pins_exist: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates s JOIN native_model_candidates c ON c.id=?4 AND c.version=?5 AND c.artifact_sha256=?6 WHERE s.id=?1 AND s.version=?2 AND s.artifact_sha256=?3 AND s.capability='path.solve' AND s.role='solver' AND s.state='inactive' AND c.capability='path.critic' AND c.role='critic' AND c.state='inactive')",
            params![solver_candidate.id,solver_candidate.version,solver_candidate.artifact_sha256,critic_candidate.id,critic_candidate.version,critic_candidate.artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            role_pins_exist,
            "Graph pair role candidates changed before binding"
        );
        let existing = tx
            .query_row(
                "SELECT id,version,solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256,pair_run_sha256,pair_contract_sha256,state,created FROM graph_noesis_pair_bindings WHERE solver_candidate_id=?1 AND solver_candidate_version=?2 AND solver_artifact_sha256=?3 AND critic_candidate_id=?4 AND critic_candidate_version=?5 AND critic_artifact_sha256=?6",
                params![solver_candidate.id,solver_candidate.version,solver_candidate.artifact_sha256,critic_candidate.id,critic_candidate.version,critic_candidate.artifact_sha256],
                binding_from_row,
            )
            .optional()?;
        if let Some(existing) = existing {
            ensure!(
                existing.pair_run_sha256 == pair_run_sha256
                    && existing.pair_contract_sha256 == pair_contract_sha256,
                "Existing graph pair binding differs from the exact candidate contract"
            );
            tx.commit()?;
            return Ok(existing);
        }
        let count: u64 = tx.query_row(
            "SELECT count(*) FROM graph_noesis_pair_bindings",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            count < MAX_GRAPH_PAIR_BINDINGS,
            "Graph pair binding capacity exhausted"
        );
        let version: u32 = tx.query_row(
            "SELECT coalesce(max(version),0)+1 FROM graph_noesis_pair_bindings",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            version <= 1_000_000,
            "Graph pair binding version limit reached"
        );
        let binding = GraphNoesisPairBinding {
            id: Uuid::new_v4().to_string(),
            version,
            solver_candidate_id: solver_candidate.id,
            solver_candidate_version: solver_candidate.version,
            solver_artifact_sha256: solver_candidate.artifact_sha256,
            critic_candidate_id: critic_candidate.id,
            critic_candidate_version: critic_candidate.version,
            critic_artifact_sha256: critic_candidate.artifact_sha256,
            pair_run_sha256,
            pair_contract_sha256,
            state: "inactive".into(),
            created: now(),
        };
        tx.execute(
            "INSERT INTO graph_noesis_pair_bindings(id,version,solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256,pair_run_sha256,pair_contract_sha256,pair_contract_json,state,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,'inactive',?12)",
            params![binding.id,binding.version,binding.solver_candidate_id,binding.solver_candidate_version,binding.solver_artifact_sha256,binding.critic_candidate_id,binding.critic_candidate_version,binding.critic_artifact_sha256,binding.pair_run_sha256,binding.pair_contract_sha256,String::from_utf8(pair_contract_json)?,binding.created],
        )?;
        tx.execute(
            "INSERT INTO graph_noesis_pair_binding_events(binding_id,kind,payload_json,created) VALUES(?1,'registered_inactive',?2,?3)",
            params![binding.id,serde_json::to_string(&json!({"solver_candidate_id":binding.solver_candidate_id,"solver_artifact_sha256":binding.solver_artifact_sha256,"critic_candidate_id":binding.critic_candidate_id,"critic_artifact_sha256":binding.critic_artifact_sha256,"pair_run_sha256":binding.pair_run_sha256,"pair_contract_sha256":binding.pair_contract_sha256,"state":"inactive"}))?,binding.created],
        )?;
        tx.commit()?;
        Ok(binding)
    }

    pub fn graph_noesis_pair_binding(&self, id: &str) -> Result<GraphNoesisPairBinding> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(id)?;
        let db = self.lock()?;
        db.query_row(
            "SELECT id,version,solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256,pair_run_sha256,pair_contract_sha256,state,created FROM graph_noesis_pair_bindings WHERE id=?1",
            [id],
            binding_from_row,
        )
        .optional()?
        .context("Unknown graph Noesis pair binding")
    }

    pub fn graph_noesis_pair_binding_artifacts(
        &self,
        id: &str,
        artifact_root: &Path,
    ) -> Result<GraphNoesisPairArtifacts> {
        let binding = self.graph_noesis_pair_binding(id)?;
        let (solver_candidate, solver_bundle) =
            self.native_candidate_bundle(&binding.solver_candidate_id, artifact_root)?;
        let (critic_candidate, critic_bundle) =
            self.native_candidate_bundle(&binding.critic_candidate_id, artifact_root)?;
        let stored_contract: String = self.lock()?.query_row(
            "SELECT pair_contract_json FROM graph_noesis_pair_bindings WHERE id=?1",
            [id],
            |row| row.get(0),
        )?;
        let solver = load_graph_role(&solver_bundle, NoesisMechanism::Solver)?;
        let critic = load_graph_role(&critic_bundle, NoesisMechanism::Critic)?;
        let contract = ModularNoesisPairContract::from_json_bytes(stored_contract.as_bytes())?;
        ensure!(
            contract.pair_training_run_sha256 == binding.pair_run_sha256
                && contract.contract_sha256()? == binding.pair_contract_sha256,
            "Stored graph pair contract differs from its binding pins"
        );
        contract.validate(&solver.manifest, &critic.manifest)?;
        let artifacts = validate_pair_artifacts(
            &binding,
            solver_candidate,
            solver_bundle,
            critic_candidate,
            critic_bundle,
            stored_contract.as_bytes(),
        )?;
        ensure!(
            artifacts.contract == contract,
            "Stored graph pair contract changed"
        );
        Ok(artifacts)
    }

    pub fn graph_noesis_pair_bindings(&self) -> Result<Vec<GraphNoesisPairBinding>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,version,solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256,pair_run_sha256,pair_contract_sha256,state,created FROM graph_noesis_pair_bindings ORDER BY version DESC LIMIT 256",
        )?;
        let rows = statement.query_map([], binding_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn select_graph_noesis_pair_binding(
        &self,
        binding_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<GraphNoesisPairBindingSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(
            human_approve,
            "Graph Noesis pair selection requires explicit approval"
        );
        let artifacts = self.graph_noesis_pair_binding_artifacts(binding_id, artifact_root)?;
        self.append_graph_pair_selection(&artifacts.binding, expected_revision, "select", None)
    }

    pub fn rollback_graph_noesis_pair_binding_selection(
        &self,
        target_selection_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<GraphNoesisPairBindingSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(
            human_approve,
            "Graph Noesis pair rollback requires explicit approval"
        );
        Uuid::parse_str(target_selection_id)?;
        let target = self.graph_noesis_pair_binding_selection(target_selection_id)?;
        let artifacts =
            self.graph_noesis_pair_binding_artifacts(&target.binding_id, artifact_root)?;
        ensure!(
            artifacts.binding.version == target.binding_version
                && artifacts.binding.pair_run_sha256 == target.pair_run_sha256
                && artifacts.binding.pair_contract_sha256 == target.pair_contract_sha256,
            "Graph pair rollback target no longer matches its pinned binding"
        );
        self.append_graph_pair_selection(
            &artifacts.binding,
            expected_revision,
            "rollback",
            Some(target_selection_id),
        )
    }

    fn append_graph_pair_selection(
        &self,
        binding: &GraphNoesisPairBinding,
        expected_revision: u32,
        action: &str,
        rollback_target_selection_id: Option<&str>,
    ) -> Result<GraphNoesisPairBindingSelection> {
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current = tx
            .query_row(
                "SELECT id,revision FROM graph_noesis_pair_binding_selections ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, u32>(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            current_revision == expected_revision,
            "Graph Noesis pair selection revision changed"
        );
        let still_registered: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM graph_noesis_pair_bindings WHERE id=?1 AND version=?2 AND pair_run_sha256=?3 AND pair_contract_sha256=?4 AND state='inactive')",
            params![binding.id,binding.version,binding.pair_run_sha256,binding.pair_contract_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            still_registered,
            "Graph pair binding changed before selection"
        );
        let revision = current_revision
            .checked_add(1)
            .filter(|value| *value <= 1_000_000)
            .context("Graph Noesis pair selection revision exhausted")?;
        let selection = GraphNoesisPairBindingSelection {
            id: Uuid::new_v4().to_string(),
            revision,
            action: action.to_owned(),
            binding_id: binding.id.clone(),
            binding_version: binding.version,
            pair_run_sha256: binding.pair_run_sha256.clone(),
            pair_contract_sha256: binding.pair_contract_sha256.clone(),
            previous_selection_id,
            rollback_target_selection_id: rollback_target_selection_id.map(str::to_owned),
            created: now(),
        };
        tx.execute(
            "INSERT INTO graph_noesis_pair_binding_selections(id,revision,action,binding_id,binding_version,pair_run_sha256,pair_contract_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![selection.id,selection.revision,selection.action,selection.binding_id,selection.binding_version,selection.pair_run_sha256,selection.pair_contract_sha256,selection.previous_selection_id,selection.rollback_target_selection_id,selection.created],
        )?;
        tx.commit()?;
        Ok(selection)
    }

    pub fn current_graph_noesis_pair_binding_selection(
        &self,
    ) -> Result<Option<GraphNoesisPairBindingSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        Ok(db
            .query_row(
                "SELECT id,revision,action,binding_id,binding_version,pair_run_sha256,pair_contract_sha256,previous_selection_id,rollback_target_selection_id,created FROM graph_noesis_pair_binding_selections ORDER BY revision DESC LIMIT 1",
                [],
                selection_from_row,
            )
            .optional()?)
    }

    pub fn graph_noesis_pair_binding_selection(
        &self,
        selection_id: &str,
    ) -> Result<GraphNoesisPairBindingSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        db.query_row(
            "SELECT id,revision,action,binding_id,binding_version,pair_run_sha256,pair_contract_sha256,previous_selection_id,rollback_target_selection_id,created FROM graph_noesis_pair_binding_selections WHERE id=?1",
            [selection_id],
            selection_from_row,
        )
        .optional()?
        .context("Unknown graph Noesis pair selection")
    }

    pub fn graph_noesis_pair_binding_selection_history(
        &self,
    ) -> Result<Vec<GraphNoesisPairBindingSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,revision,action,binding_id,binding_version,pair_run_sha256,pair_contract_sha256,previous_selection_id,rollback_target_selection_id,created FROM graph_noesis_pair_binding_selections ORDER BY revision LIMIT 1024",
        )?;
        let rows = statement.query_map([], selection_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogfabric_jev_model::{
        checkpoint_bytes, cpu_device,
        modular_noesis::{encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel},
    };

    fn role_candidate(role: NoesisMechanism, id: &str) -> (NativeModelCandidate, Vec<u8>) {
        let schema = match role {
            NoesisMechanism::Solver => cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID,
            NoesisMechanism::Critic => {
                cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID
            }
            _ => panic!("unsupported graph pair fixture role"),
        };
        let candidate_width = if role == NoesisMechanism::Solver {
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH
        } else {
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH
        };
        let device = cpu_device();
        let model = ModularNoesisModel::new(
            role,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            candidate_width,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(id, role, &model, 8, &checkpoint);
        manifest.task_schema_id = Some(schema.into());
        let bytes =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let candidate = NativeModelCandidate {
            id: Uuid::new_v4().to_string(),
            capability: if role == NoesisMechanism::Solver {
                "path.solve".into()
            } else {
                "path.critic".into()
            },
            role: role.canonical_name().into(),
            version: 1,
            job_id: Uuid::new_v4().to_string(),
            spec_sha256: "1".repeat(64),
            trainer_sha256: "2".repeat(64),
            architecture_id: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID
                .into(),
            architecture_revision: "2".into(),
            artifact_sha256: sha256(&bytes),
            artifact_bytes: bytes.len() as u64,
            evaluation_sha256: "3".repeat(64),
            state: "inactive".into(),
            created: 1.0,
        };
        (candidate, bytes)
    }

    #[test]
    fn graph_pair_binding_validation_pins_both_role_bundles_and_contract() {
        let (solver_candidate, solver_bundle) =
            role_candidate(NoesisMechanism::Solver, "graph-solver-test");
        let (critic_candidate, critic_bundle) =
            role_candidate(NoesisMechanism::Critic, "graph-critic-test");
        let run_sha256 = pair_run_identity(&solver_candidate, &critic_candidate);
        let solver = load_graph_role(&solver_bundle, NoesisMechanism::Solver).unwrap();
        let critic = load_graph_role(&critic_bundle, NoesisMechanism::Critic).unwrap();
        let contract = ModularNoesisPairContract::graph_path_solver_critic(
            &solver.manifest,
            &critic.manifest,
            &run_sha256,
        )
        .unwrap();
        let contract_json = contract.to_json_bytes().unwrap();
        let binding = GraphNoesisPairBinding {
            id: Uuid::new_v4().to_string(),
            version: 1,
            solver_candidate_id: solver_candidate.id.clone(),
            solver_candidate_version: solver_candidate.version,
            solver_artifact_sha256: solver_candidate.artifact_sha256.clone(),
            critic_candidate_id: critic_candidate.id.clone(),
            critic_candidate_version: critic_candidate.version,
            critic_artifact_sha256: critic_candidate.artifact_sha256.clone(),
            pair_run_sha256: run_sha256,
            pair_contract_sha256: contract.contract_sha256().unwrap(),
            state: "inactive".into(),
            created: 1.0,
        };
        let loaded = validate_pair_artifacts(
            &binding,
            solver_candidate.clone(),
            solver_bundle.clone(),
            critic_candidate.clone(),
            critic_bundle.clone(),
            &contract_json,
        )
        .unwrap();
        assert_eq!(loaded.contract, contract);
        assert_eq!(loaded.solver_candidate.id, binding.solver_candidate_id);
        assert_eq!(loaded.critic_candidate.id, binding.critic_candidate_id);

        let mut wrong_binding = binding.clone();
        wrong_binding.critic_artifact_sha256 = "f".repeat(64);
        assert!(validate_pair_artifacts(
            &wrong_binding,
            solver_candidate.clone(),
            solver_bundle.clone(),
            critic_candidate.clone(),
            critic_bundle.clone(),
            &contract_json,
        )
        .is_err());
        let mut wrong_contract = contract;
        wrong_contract.task_schema_id = Some("jev.noesis.unknown-graph/v1".into());
        assert!(wrong_contract.to_json_bytes().is_err());
    }

    #[test]
    fn selection_revision_exhaustion_preserves_the_current_selection() {
        let store = Store::in_memory().unwrap();
        let binding = GraphNoesisPairBinding {
            id: Uuid::new_v4().to_string(),
            version: 1,
            solver_candidate_id: Uuid::new_v4().to_string(),
            solver_candidate_version: 1,
            solver_artifact_sha256: "a".repeat(64),
            critic_candidate_id: Uuid::new_v4().to_string(),
            critic_candidate_version: 1,
            critic_artifact_sha256: "b".repeat(64),
            pair_run_sha256: "c".repeat(64),
            pair_contract_sha256: "d".repeat(64),
            state: "inactive".into(),
            created: 1.0,
        };
        let connection = store.lock().unwrap();
        connection
            .pragma_update(None, "foreign_keys", "OFF")
            .unwrap();
        connection
            .execute(
                "INSERT INTO graph_noesis_pair_bindings(id,version,solver_candidate_id,solver_candidate_version,solver_artifact_sha256,critic_candidate_id,critic_candidate_version,critic_artifact_sha256,pair_run_sha256,pair_contract_sha256,pair_contract_json,state,created) VALUES(?1,1,?2,1,?3,?4,1,?5,?6,?7,'{}','inactive',1.0)",
                rusqlite::params![
                    binding.id,
                    binding.solver_candidate_id,
                    binding.solver_artifact_sha256,
                    binding.critic_candidate_id,
                    binding.critic_artifact_sha256,
                    binding.pair_run_sha256,
                    binding.pair_contract_sha256,
                ],
            )
            .unwrap();
        let exhausted_selection_id = Uuid::new_v4().to_string();
        connection
            .execute(
                "INSERT INTO graph_noesis_pair_binding_selections(id,revision,action,binding_id,binding_version,pair_run_sha256,pair_contract_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,1000000,'select',?2,1,?3,?4,NULL,NULL,1.0)",
                rusqlite::params![
                    exhausted_selection_id,
                    binding.id,
                    binding.pair_run_sha256,
                    binding.pair_contract_sha256,
                ],
            )
            .unwrap();
        drop(connection);

        let error = store
            .append_graph_pair_selection(&binding, 1_000_000, "select", None)
            .unwrap_err();
        assert!(error.to_string().contains("selection revision exhausted"));
        assert_eq!(
            store
                .current_graph_noesis_pair_binding_selection()
                .unwrap()
                .unwrap()
                .id,
            exhausted_selection_id
        );
        assert_eq!(
            store
                .graph_noesis_pair_binding_selection_history()
                .unwrap()
                .len(),
            1
        );
    }
}
