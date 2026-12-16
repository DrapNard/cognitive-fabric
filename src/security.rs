use anyhow::{bail, Result};
use std::{fs, io::Read, os::unix::fs::OpenOptionsExt, path::Path};

/// Immutable task-local authority created by the deterministic runtime.
/// It is never deserialized from model, registry, or IPC content.
pub struct TaskPolicy {
    task: String,
    grants: std::collections::BTreeSet<(String, String)>,
    #[cfg(test)]
    legacy_recovery_fixture: bool,
}

impl TaskPolicy {
    pub(crate) fn agent(task: &str) -> Result<Self> {
        // Client tool workflows cannot obtain a reasoning LLM grant. The
        // Language Interface receives its own narrowly scoped grant through
        // the Engine policy, not through an agent prompt workflow.
        Self::scoped(task, &[])
    }

    /// Narrow grant for plain-text interface translation and presentation.
    /// Callers must validate the no-tools/no-continuation request contract
    /// before creating or using this policy.
    pub(crate) fn language_interface(task: &str) -> Result<Self> {
        Self::scoped(task, &[("interface", "llm.generate")])
    }

    /// Narrow authority for a host-created client collective. Client-declared
    /// MCP/web/file tools are never grants; this policy allows bounded shared
    /// retrieval, host-routed pure typed work and the core compiled checkers.
    pub(crate) fn client_collective(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[
                ("praxis", "knowledge.search"),
                ("praxis", "ordering.verify"),
                ("praxis", "sorting.verify"),
                ("praxis", "path.verify"),
                ("praxis", "constraints.verify"),
            ],
        )
    }

    pub(crate) fn reasoning(task: &str) -> Result<Self> {
        Self::reasoning_scoped(task, false)
    }

    pub(crate) fn reasoning_with_finite_search(task: &str) -> Result<Self> {
        Self::reasoning_scoped(task, true)
    }

    /// Narrow task-scoped grant for the explicit experimental native Jev path.
    /// This capability permits local structured model inference only; it does
    /// not grant tools, provider dispatch, verification, or external effects.
    pub(crate) fn experimental_jev(task: &str, role: &str) -> Result<Self> {
        if !matches!(role, "praxis" | "noesis") {
            bail!("Experimental Jev role is not recognized")
        }
        Self::scoped(task, &[(role, "cognitive.infer")])
    }

    /// Task-local grant for the one typed, read-only 4x4 native maze Solver.
    /// It does not authorize graph solving, tools, or arbitrary Jev inputs.
    pub(crate) fn native_maze_solver(task: &str) -> Result<Self> {
        Self::scoped(task, &[("noesis", "maze.solve")])
    }

    /// Task-local grant for the typed native graph-path Solver. The separate
    /// Praxis verifier grant is required before accepting any proposed path.
    #[cfg(test)]
    pub(crate) fn native_graph_path_solver(task: &str) -> Result<Self> {
        Self::scoped(task, &[("noesis", "path.solve")])
    }

    /// Task-local grant for the ordered-waypoint Planner; the Rust route
    /// checker remains a separate capability.
    pub(crate) fn native_waypoint_planner(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[("noesis", "waypoint.plan"), ("praxis", "path.verify")],
        )
    }

    /// Advisory task-local grant for candidate-conditioned waypoint reflection.
    pub(crate) fn native_waypoint_reflector(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[("noesis", "waypoint.reflect"), ("praxis", "path.verify")],
        )
    }

    #[cfg(test)]
    pub(crate) fn native_graph_path_solver_with_explorer(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[("noesis", "path.solve"), ("noesis", "path.explore")],
        )
    }

    #[cfg(test)]
    pub(crate) fn native_graph_path_pair(task: &str) -> Result<Self> {
        Self::scoped(task, &[("noesis", "path.solve"), ("noesis", "path.critic")])
    }

    #[cfg(test)]
    pub(crate) fn native_graph_path_pair_with_explorer(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[
                ("noesis", "path.solve"),
                ("noesis", "path.critic"),
                ("noesis", "path.explore"),
            ],
        )
    }

    /// Task-local grants for one bounded graph Solver and optional advisory
    /// Noesis roles. The compiled path verifier remains a separate authority.
    pub(crate) fn native_graph_path_roles(
        task: &str,
        critic: bool,
        explorer: bool,
        verifier: bool,
    ) -> Result<Self> {
        let mut grants = vec!["path.solve"];
        if critic {
            grants.push("path.critic");
        }
        if explorer {
            grants.push("path.explore");
        }
        if verifier {
            grants.push("path.assess");
        }
        let grants = grants
            .into_iter()
            .map(|capability| ("noesis", capability))
            .collect::<Vec<_>>();
        Self::scoped(task, &grants)
    }

    /// Task-local authority for one registered Solver→Critic pair inference on
    /// the fixed 4x4 maze schema. It does not grant tools or external effects.
    pub(crate) fn native_maze_pair_solver(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[("noesis", "maze.solve.pair"), ("noesis", "cognitive.infer")],
        )
    }

    /// Task-local authority for one bounded Praxis choice among already
    /// selected native maze routes. Route selection does not authorize either
    /// Solver, Critic, verification, or external effects.
    pub(crate) fn praxis_maze_route_selection(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[
                ("praxis", "cognitive.infer"),
                ("praxis", "maze.route.select"),
            ],
        )
    }

    /// Task-local authority for one typed Praxis choice among already loaded
    /// graph-path Noesis routes. It cannot grant path solving or verification.
    pub(crate) fn praxis_graph_route_selection(task: &str) -> Result<Self> {
        Self::scoped(
            task,
            &[
                ("praxis", "cognitive.infer"),
                ("praxis", "graph.route.select"),
            ],
        )
    }

    fn reasoning_scoped(task: &str, finite_search: bool) -> Result<Self> {
        let mut grants = vec![
            ("interface", "llm.generate"),
            ("praxis", "knowledge.search"),
            ("praxis", "math.evaluate"),
            ("praxis", "ordering.verify"),
            ("praxis", "sorting.verify"),
            ("praxis", "path.verify"),
            ("praxis", "constraints.verify"),
            ("praxis", "sql.query"),
        ];
        if finite_search {
            grants.push(("praxis", "constraints.solve"));
        }
        Self::scoped(task, &grants)
    }

    fn scoped(task: &str, grants: &[(&str, &str)]) -> Result<Self> {
        uuid::Uuid::parse_str(task)?;
        let mut approved = std::collections::BTreeSet::new();
        for (actor, capability) in grants {
            // A task grant can narrow the global policy, never expand it.
            authorize(actor, capability)?;
            approved.insert((actor.to_string(), capability.to_string()));
        }
        Ok(Self {
            task: task.into(),
            grants: approved,
            #[cfg(test)]
            legacy_recovery_fixture: false,
        })
    }

    /// Fixture-only authority for constructing historical persisted traces in
    /// recovery tests. This is absent from production builds and must never be
    /// used to execute a deployed Noesis model/provider route.
    #[cfg(test)]
    pub(crate) fn legacy_recovery_fixture(task: &str) -> Result<Self> {
        let mut policy = Self::reasoning_with_finite_search(task)?;
        policy
            .grants
            .insert(("noesis".into(), "llm.generate".into()));
        policy.legacy_recovery_fixture = true;
        Ok(policy)
    }

    pub fn authorize(&self, task: &str, actor: &str, capability: &str) -> Result<()> {
        let actor = canonical_actor(actor);
        if task != self.task || !self.grants.contains(&(actor.into(), capability.into())) {
            bail!("Denied: capability is outside the task/actor scope")
        }
        #[cfg(test)]
        if self.legacy_recovery_fixture && actor == "noesis" && capability == "llm.generate" {
            return Ok(());
        }
        authorize(actor, capability)
    }

    pub(crate) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({"task_id":self.task,"grants":self.grants.iter().map(|(actor,capability)|serde_json::json!({"actor":actor,"capability":capability})).collect::<Vec<_>>()})
    }
}

/// Open the reviewed file itself without following a substituted final symlink.
pub fn read_regular_bytes(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > maximum as u64 {
        bail!("Input must be a bounded regular file")
    }
    let mut bytes = Vec::new();
    file.take(maximum as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > maximum {
        bail!("Input grew beyond its byte limit")
    }
    Ok(bytes)
}

pub fn authorize(principal: &str, capability: &str) -> Result<()> {
    let principal = canonical_actor(principal);
    let allowed = match principal {
        "interface" => matches!(capability, "llm.generate"),
        "noesis" => matches!(
            capability,
            "knowledge.search"
                | "math.evaluate"
                | "cognitive.infer"
                | "maze.solve"
                | "maze.solve.pair"
                | "path.solve"
                | "path.explore"
                | "path.assess"
                | "path.critic"
                | "waypoint.plan"
                | "waypoint.reflect"
        ),
        "praxis" => matches!(
            capability,
            "knowledge.search"
                | "math.evaluate"
                | "ordering.verify"
                | "project.draft_verified_lesson"
                | "sorting.verify"
                | "path.verify"
                | "constraints.verify"
                | "constraints.solve"
                | "sql.query"
                | "cognitive.infer"
                | "maze.route.select"
                | "graph.route.select"
        ),
        "human-cli" => matches!(
            capability,
            "knowledge.ingest"
                | "telemetry.gpu"
                | "inference.diagnose"
                | "inference.worker.configure"
                | "workers.limits.configure"
                | "inference.tokens.configure"
                | "tool.worker.configure"
                | "inference.auth.configure"
                | "model.register"
                | "model.select"
                | "model.lifecycle"
                | "jev.praxis.session.create"
                | "jev.praxis.session.step"
                | "jev.praxis.session.close"
                | "jev.noesis.session.create"
                | "jev.noesis.session.step"
                | "jev.noesis.session.close"
                | "jev.cognitive.session.create"
                | "jev.cognitive.session.inspect"
                | "jev.cognitive.session.step"
                | "jev.cognitive.session.close"
                | "jev.cognitive.session.recover"
                | "storage.retention"
                | "storage.checkpoint"
                | "storage.backup"
                | "storage.restore"
                | "expert.module.evaluate"
                | "task.observe"
                | "skill.inspect"
                | "project.publish"
                | "project.propose"
                | "project.review"
                | "project.read"
                | "task.recover"
                | "task.resume"
                | "worker.recover"
                | "worker.cleanup"
                | "memory.publish"
                | "memory.revoke"
                | "memory.search"
                | "episodic_memory.publish"
                | "episodic_memory.revoke"
                | "episodic_memory.search"
                | "episodic_memory.export_training"
                | "episodic_memory.capture_training_trace"
                | "candidate.create"
                | "candidate.prepare"
                | "candidate.acquire"
                | "candidate.evaluate"
                | "evaluation.security"
                | "evaluation.retry"
                | "evaluation.routing"
                | "resources.configure"
                | "resources.resolve"
                | "model.residency.inspect"
                | "model.residency.change"
                | "candidate.promote"
                | "candidate.rollback"
                | "training.job.manage"
                | "skill.register"
                | "skill.activate"
                | "skill.disable"
        ),
        _ => false,
    };
    if !allowed {
        bail!("Denied: {principal} cannot use {capability}")
    }
    Ok(())
}

fn canonical_actor(actor: &str) -> &str {
    match actor {
        // Historical actor identifiers refer to the same narrowly-scoped
        // cognitive roles and remain accepted while old task records migrate.
        "jev-plus" => "praxis",
        "jev-r" => "noesis",
        value => value,
    }
}

/// Compare an actor/source identity while reading historical Jev-era records.
/// Newly created records should always use the canonical value.
pub(crate) fn actor_is(actual: &str, expected: &str) -> bool {
    canonical_actor(actual) == expected
}

pub fn read_reviewed_document(path: &Path) -> Result<String> {
    authorize("human-cli", "knowledge.ingest")?;
    if !matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("md" | "txt")
    ) {
        bail!("Only .md and .txt documents can be ingested")
    }
    Ok(String::from_utf8(read_regular_bytes(path, 256_000)?)?)
}

pub fn validate_provenance(source: &str, license: &str) -> Result<()> {
    if source.trim().is_empty()
        || license.trim().is_empty()
        || source.trim().eq_ignore_ascii_case("unknown")
        || license.trim().eq_ignore_ascii_case("unknown")
        || source.len() > 1000
        || license.len() > 128
    {
        bail!("Explicit source and license are required");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn task_scope_cannot_be_replayed_or_expand_actor_permissions() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::reasoning(&task).unwrap();
        assert!(policy.authorize(&task, "praxis", "math.evaluate").is_ok());
        assert!(policy.authorize(&other, "praxis", "math.evaluate").is_err());
        assert!(policy
            .authorize(&task, "interface", "math.evaluate")
            .is_err());
        assert!(policy
            .authorize(&task, "noesis", "candidate.promote")
            .is_err());
        assert!(policy.authorize(&task, "rust.s1", "llm.generate").is_err());
        assert!(TaskPolicy::scoped(&task, &[("noesis", "candidate.promote")]).is_err());
        let restricted = TaskPolicy::scoped(&task, &[("praxis", "knowledge.search")]).unwrap();
        assert!(restricted
            .authorize(&task, "praxis", "math.evaluate")
            .is_err());
    }

    #[test]
    fn experimental_jev_grant_is_role_and_task_scoped_without_external_capabilities() {
        for (role, other) in [("praxis", "noesis"), ("noesis", "praxis")] {
            let task = uuid::Uuid::new_v4().to_string();
            let policy = TaskPolicy::experimental_jev(&task, role).unwrap();
            policy.authorize(&task, role, "cognitive.infer").unwrap();
            assert!(policy.authorize(&task, other, "cognitive.infer").is_err());
            for capability in [
                "llm.generate",
                "shell.execute",
                "network.connect",
                "candidate.promote",
                "path.verify",
                "path.solve",
            ] {
                assert!(policy.authorize(&task, role, capability).is_err());
            }
        }
        assert!(
            TaskPolicy::experimental_jev(&uuid::Uuid::new_v4().to_string(), "interface").is_err()
        );
    }

    #[test]
    fn praxis_maze_route_selection_is_task_scoped_and_tool_free() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::praxis_maze_route_selection(&task).unwrap();
        policy
            .authorize(&task, "praxis", "maze.route.select")
            .unwrap();
        policy
            .authorize(&task, "praxis", "cognitive.infer")
            .unwrap();
        assert!(policy
            .authorize(&other, "praxis", "maze.route.select")
            .is_err());
        for capability in [
            "maze.solve",
            "maze.solve.pair",
            "path.verify",
            "llm.generate",
            "shell.execute",
            "network.connect",
            "candidate.promote",
        ] {
            assert!(policy.authorize(&task, "praxis", capability).is_err());
        }
        assert!(policy
            .authorize(&task, "noesis", "maze.route.select")
            .is_err());
    }

    #[test]
    fn praxis_graph_route_selection_is_task_scoped_and_cannot_grant_executors() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::praxis_graph_route_selection(&task).unwrap();
        policy
            .authorize(&task, "praxis", "graph.route.select")
            .unwrap();
        policy
            .authorize(&task, "praxis", "cognitive.infer")
            .unwrap();
        for (actor, capability) in [
            ("praxis", "path.solve"),
            ("praxis", "path.verify"),
            ("praxis", "shell.execute"),
            ("noesis", "graph.route.select"),
        ] {
            assert!(policy.authorize(&task, actor, capability).is_err());
        }
        assert!(policy
            .authorize(&other, "praxis", "graph.route.select")
            .is_err());
    }

    #[test]
    fn native_graph_path_solver_grant_is_task_and_role_scoped() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::native_graph_path_solver(&task).unwrap();
        policy.authorize(&task, "noesis", "path.solve").unwrap();
        assert!(policy.authorize(&other, "noesis", "path.solve").is_err());
        assert!(policy.authorize(&task, "praxis", "path.solve").is_err());
        for capability in [
            "path.verify",
            "maze.solve",
            "cognitive.infer",
            "llm.generate",
            "shell.execute",
            "network.connect",
        ] {
            assert!(policy.authorize(&task, "noesis", capability).is_err());
        }
    }

    #[test]
    fn waypoint_planner_grant_is_task_scoped_and_verification_is_separate() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::native_waypoint_planner(&task).unwrap();
        policy.authorize(&task, "noesis", "waypoint.plan").unwrap();
        policy.authorize(&task, "praxis", "path.verify").unwrap();
        for (actor, capability) in [
            ("praxis", "waypoint.plan"),
            ("noesis", "path.verify"),
            ("noesis", "maze.solve"),
            ("noesis", "shell.execute"),
        ] {
            assert!(policy.authorize(&task, actor, capability).is_err());
        }
        assert!(policy.authorize(&other, "noesis", "waypoint.plan").is_err());
    }

    #[test]
    fn waypoint_reflector_grant_is_task_scoped_and_advisory() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::native_waypoint_reflector(&task).unwrap();
        policy
            .authorize(&task, "noesis", "waypoint.reflect")
            .unwrap();
        assert!(policy
            .authorize(&other, "noesis", "waypoint.reflect")
            .is_err());
        for (actor, capability) in [
            ("praxis", "waypoint.reflect"),
            ("noesis", "waypoint.plan"),
            ("noesis", "path.verify"),
            ("noesis", "shell.execute"),
        ] {
            assert!(policy.authorize(&task, actor, capability).is_err());
        }
        assert!(policy.authorize(&task, "praxis", "path.verify").is_ok());
    }

    #[test]
    fn native_graph_path_pair_grants_only_its_two_noesis_roles() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::native_graph_path_pair(&task).unwrap();
        policy.authorize(&task, "noesis", "path.solve").unwrap();
        policy.authorize(&task, "noesis", "path.critic").unwrap();
        assert!(policy.authorize(&other, "noesis", "path.critic").is_err());
        assert!(policy.authorize(&task, "praxis", "path.critic").is_err());
        assert!(policy.authorize(&task, "noesis", "path.explore").is_err());
    }

    #[test]
    fn native_graph_path_explorer_grants_only_its_selected_execution_roles() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let solver_policy = TaskPolicy::native_graph_path_solver_with_explorer(&task).unwrap();
        solver_policy
            .authorize(&task, "noesis", "path.solve")
            .unwrap();
        solver_policy
            .authorize(&task, "noesis", "path.explore")
            .unwrap();
        assert!(solver_policy
            .authorize(&other, "noesis", "path.explore")
            .is_err());
        assert!(solver_policy
            .authorize(&task, "praxis", "path.explore")
            .is_err());
        assert!(solver_policy
            .authorize(&task, "noesis", "path.critic")
            .is_err());

        let pair_policy = TaskPolicy::native_graph_path_pair_with_explorer(&task).unwrap();
        pair_policy
            .authorize(&task, "noesis", "path.solve")
            .unwrap();
        pair_policy
            .authorize(&task, "noesis", "path.critic")
            .unwrap();
        pair_policy
            .authorize(&task, "noesis", "path.explore")
            .unwrap();
        assert!(pair_policy
            .authorize(&task, "praxis", "path.explore")
            .is_err());
    }

    #[test]
    fn graph_verifier_grant_is_scoped_advisory_and_cannot_replace_the_checker() {
        let task = uuid::Uuid::new_v4().to_string();
        let other = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::native_graph_path_roles(&task, false, false, true).unwrap();
        policy.authorize(&task, "noesis", "path.solve").unwrap();
        policy.authorize(&task, "noesis", "path.assess").unwrap();
        assert!(policy.authorize(&other, "noesis", "path.assess").is_err());
        assert!(policy.authorize(&task, "praxis", "path.assess").is_err());
        assert!(policy.authorize(&task, "noesis", "path.verify").is_err());
        assert!(policy.authorize(&task, "noesis", "shell.execute").is_err());
        assert!(policy.authorize(&task, "praxis", "path.verify").is_err());
    }

    #[test]
    fn historical_cognitive_actor_ids_keep_only_their_current_capabilities() {
        assert!(authorize("jev-r", "math.evaluate").is_ok());
        assert!(authorize("jev-plus", "path.verify").is_ok());
        assert!(authorize("jev-r", "candidate.promote").is_err());
        assert!(authorize("jev-plus", "shell.execute").is_err());
    }

    #[test]
    fn client_collective_grants_only_core_reasoning_retrieval_and_compiled_checks() {
        let task = uuid::Uuid::new_v4().to_string();
        let policy = TaskPolicy::client_collective(&task).unwrap();
        for capability in [
            "ordering.verify",
            "sorting.verify",
            "path.verify",
            "constraints.verify",
        ] {
            policy.authorize(&task, "praxis", capability).unwrap();
        }
        policy
            .authorize(&task, "praxis", "knowledge.search")
            .unwrap();
        assert!(policy.authorize(&task, "noesis", "llm.generate").is_err());
        for (actor, capability) in [
            ("noesis", "knowledge.search"),
            ("praxis", "llm.generate"),
            ("praxis", "expert.workflow.advice"),
            ("praxis", "sql.query"),
            ("praxis", "math.evaluate"),
            ("praxis", "constraints.solve"),
            ("noesis", "shell.execute"),
            ("noesis", "network.connect"),
            ("noesis", "filesystem.read"),
        ] {
            assert!(policy.authorize(&task, actor, capability).is_err());
        }
    }

    #[test]
    fn reviewed_reads_reject_symlinks_directories_and_oversized_inputs() {
        let root = std::env::temp_dir().join(format!("fabric-read-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let file = root.join("reference.md");
        fs::write(&file, b"reviewed").unwrap();
        assert_eq!(read_regular_bytes(&file, 8).unwrap(), b"reviewed");
        assert!(read_regular_bytes(&file, 7).is_err());
        assert!(read_regular_bytes(&root, 100).is_err());
        let link = root.join("substitute.md");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(read_reviewed_document(&link).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn deny_unknown_actor() {
        assert!(authorize("rust.s1", "candidate.promote").is_err());
    }
    #[test]
    fn deny_self_promotion() {
        assert!(authorize("noesis", "candidate.promote").is_err());
        assert!(authorize("noesis", "sql.query").is_err());
        assert!(authorize("interface", "sql.query").is_err());
    }
    #[test]
    fn allow_knowledge_search() {
        assert!(authorize("noesis", "knowledge.search").is_ok());
    }

    #[test]
    fn remote_acquisition_is_operator_only() {
        assert!(authorize("human-cli", "candidate.acquire").is_ok());
        for actor in ["praxis", "noesis", "interface", "rust.s1", "unknown"] {
            assert!(authorize(actor, "candidate.acquire").is_err());
        }
    }

    #[test]
    fn storage_checkpoint_is_human_only() {
        assert!(authorize("human-cli", "storage.checkpoint").is_ok());
        for actor in ["praxis", "noesis", "interface", "rust.s1"] {
            assert!(authorize(actor, "storage.checkpoint").is_err());
        }
    }

    #[test]
    fn input_token_configuration_is_human_only() {
        assert!(authorize("human-cli", "inference.tokens.configure").is_ok());
        for actor in ["praxis", "noesis", "interface", "rust.s1"] {
            assert!(authorize(actor, "inference.tokens.configure").is_err());
        }
    }

    #[test]
    fn worker_limit_configuration_is_human_only() {
        assert!(authorize("human-cli", "workers.limits.configure").is_ok());
        for actor in ["praxis", "noesis", "interface", "rust.s1"] {
            assert!(authorize(actor, "workers.limits.configure").is_err());
        }
    }

    #[test]
    fn project_profiles_are_human_managed_only() {
        assert!(authorize("human-cli", "project.publish").is_ok());
        assert!(authorize("human-cli", "project.propose").is_ok());
        assert!(authorize("human-cli", "project.review").is_ok());
        assert!(authorize("human-cli", "project.read").is_ok());
        for actor in ["noesis", "praxis", "interface", "rust.s1"] {
            assert!(authorize(actor, "project.publish").is_err());
            assert!(authorize(actor, "project.propose").is_err());
            assert!(authorize(actor, "project.review").is_err());
            assert!(authorize(actor, "project.read").is_err());
        }
    }

    #[test]
    fn verified_lesson_draft_capability_is_narrow_and_cannot_review_or_publish() {
        assert!(authorize("praxis", "project.draft_verified_lesson").is_ok());
        assert!(authorize("praxis", "project.propose").is_err());
        assert!(authorize("praxis", "project.review").is_err());
        assert!(authorize("praxis", "project.publish").is_err());
        for actor in ["noesis", "interface", "human-cli", "rust.s1"] {
            assert!(authorize(actor, "project.draft_verified_lesson").is_err());
        }
    }

    #[test]
    fn episodic_memory_is_human_managed_only() {
        for capability in [
            "episodic_memory.publish",
            "episodic_memory.search",
            "episodic_memory.revoke",
            "episodic_memory.export_training",
            "episodic_memory.capture_training_trace",
        ] {
            assert!(authorize("human-cli", capability).is_ok());
            for actor in ["noesis", "praxis", "interface", "rust.s1"] {
                assert!(authorize(actor, capability).is_err());
            }
        }
    }
}

#[cfg(test)]
mod path_policy_tests {
    use super::*;
    #[test]
    fn path_check_is_bound_to_reasoning_actor_and_task() {
        let task = "00000000-0000-4000-8000-000000000001";
        let other = "00000000-0000-4000-8000-000000000002";
        let policy = TaskPolicy::reasoning(task).unwrap();
        policy.authorize(task, "praxis", "path.verify").unwrap();
        assert!(policy.authorize(other, "praxis", "path.verify").is_err());
        assert!(policy.authorize(task, "noesis", "path.verify").is_err());
        assert!(TaskPolicy::agent(task)
            .unwrap()
            .authorize(task, "praxis", "path.verify")
            .is_err());
        assert!(authorize("interface", "path.verify").is_err());
        policy
            .authorize(task, "praxis", "constraints.verify")
            .unwrap();
        assert!(policy
            .authorize(task, "praxis", "constraints.solve")
            .is_err());
        let search_policy = TaskPolicy::reasoning_with_finite_search(task).unwrap();
        search_policy
            .authorize(task, "praxis", "constraints.solve")
            .unwrap();
        assert!(policy
            .authorize(other, "praxis", "constraints.verify")
            .is_err());
        assert!(search_policy
            .authorize(other, "praxis", "constraints.solve")
            .is_err());
        assert!(policy
            .authorize(task, "noesis", "constraints.verify")
            .is_err());
        assert!(search_policy
            .authorize(task, "noesis", "constraints.solve")
            .is_err());
        assert!(TaskPolicy::agent(task)
            .unwrap()
            .authorize(task, "praxis", "constraints.verify")
            .is_err());
        assert!(authorize("interface", "constraints.verify").is_err());
        assert!(authorize("interface", "constraints.solve").is_err());
    }

    #[test]
    fn language_interface_policy_cannot_grant_cognitive_or_tool_authority() {
        let task = "00000000-0000-4000-8000-000000000003";
        let policy = TaskPolicy::language_interface(task).unwrap();
        policy.authorize(task, "interface", "llm.generate").unwrap();
        for (actor, capability) in [
            ("noesis", "llm.generate"),
            ("praxis", "llm.generate"),
            ("interface", "shell.execute"),
            ("interface", "tool.execute"),
        ] {
            assert!(policy.authorize(task, actor, capability).is_err());
        }
    }
}
