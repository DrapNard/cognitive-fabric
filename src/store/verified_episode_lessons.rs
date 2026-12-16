//! Deterministic, review-only lesson drafts derived from compiled verification.

use crate::{project_memory, security, store::Store};
use anyhow::{ensure, Result};
use rusqlite::OptionalExtension;

impl Store {
    /// Derive an idempotent project-memory proposal from a completed task that
    /// passed the compiled ordering verifier. Only declared precedence edges
    /// are copied; objectives and answers remain in their original task store.
    /// The proposal is review-only and is never published by this method.
    pub fn propose_verified_ordering_lesson(
        &self,
        task_id: &str,
        project_ref: &str,
    ) -> Result<Option<project_memory::ProjectMemoryProposal>> {
        security::authorize("praxis", "project.draft_verified_lesson")?;
        let Some(episode) = self.capture_verified_episodic_memory(task_id)? else {
            return Ok(None);
        };
        ensure!(
            episode.origin == "verified_engine",
            "Episode was not engine-verified"
        );

        let task = {
            let db = self.lock()?;
            db.query_row(
                "SELECT query,answer,status FROM tasks WHERE id=?1",
                [task_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?
        };
        let Some((objective, answer, status)) = task else {
            anyhow::bail!("Verified episode task no longer exists")
        };
        if status != "completed"
            || crate::store::sha256(objective.as_bytes()) != episode.objective_sha256
            || crate::store::sha256(answer.as_bytes()) != episode.result_sha256
        {
            return Ok(None);
        }
        let Some(criterion) = crate::verification::Criterion::from_query(&objective)? else {
            return Ok(None);
        };
        let Some(edges) = criterion.ordering_precedence_pairs() else {
            return Ok(None);
        };
        if edges.is_empty() || criterion.check(&answer).is_err() {
            return Ok(None);
        }

        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let profile = Store::project_profile_from(&tx, project_ref)?;
        let proposal_id = deterministic_proposal_id(
            task_id,
            project_ref,
            &profile.checksum,
            &episode.record_sha256,
        );
        let proposal_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM project_memory_proposals WHERE id=?1)",
            [&proposal_id],
            |row| row.get(0),
        )?;
        if proposal_exists {
            let existing = Store::project_memory_proposal_from(&tx, &proposal_id)?;
            ensure!(
                existing.project_profile_sha256 == profile.checksum
                    && existing.record.project_ref == project_ref
                    && existing
                        .episode_sources
                        .iter()
                        .any(|source| source.id == episode.id
                            && source.record_sha256 == episode.record_sha256),
                "Existing verified lesson proposal has mismatched provenance"
            );
            return Ok(Some(existing));
        }

        let selection = crate::projects::Selection::parse(project_ref)?;
        let outstanding: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM project_memory_proposals p WHERE p.project_id=?1 AND p.profile_version=?2 AND (SELECT kind FROM project_memory_proposal_events WHERE proposal_id=p.id ORDER BY id DESC LIMIT 1) IN ('proposed','approved'))",
            rusqlite::params![selection.id(), selection.version()],
            |row| row.get(0),
        )?;
        ensure!(
            !outstanding,
            "Review or publish the existing project-memory proposal before deriving another revision"
        );
        let memory_count: u32 = tx.query_row(
            "SELECT count(*) FROM project_memory_records WHERE project_id=?1 AND profile_version=?2",
            rusqlite::params![selection.id(), selection.version()],
            |row| row.get(0),
        )?;
        let revision = memory_count + 1;
        let evidence_id = episode.id.clone();
        let evidence = project_memory::EvidenceRef {
            id: evidence_id.clone(),
            kind: project_memory::EvidenceKind::EpisodicMemory,
            sha256: episode.record_sha256.clone(),
        };
        let relations = edges
            .into_iter()
            .enumerate()
            .map(|(index, [before, after])| project_memory::Relation {
                id: format!("verified.order.{index}"),
                source: before,
                predicate: "must_precede".into(),
                target: after,
                evidence: vec![evidence_id.clone()],
            })
            .collect();
        let record = project_memory::ProjectMemoryRecord::new_with_id(
            proposal_id,
            project_ref.to_owned(),
            revision,
            Vec::new(),
            relations,
            Vec::new(),
            vec![evidence],
        )?;
        tx.commit()?;
        drop(db);
        Ok(Some(self.propose_verified_project_memory_draft(&record)?))
    }
}

fn deterministic_proposal_id(
    task_id: &str,
    project_ref: &str,
    profile_sha256: &str,
    episode_sha256: &str,
) -> String {
    let digest = crate::store::sha256(
        &serde_json::to_vec(&(
            "verified-ordering-lesson/v1",
            task_id,
            project_ref,
            profile_sha256,
            episode_sha256,
        ))
        .expect("fixed lesson identity fields serialize"),
    );
    let mut bytes = [0u8; 16];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16)
            .expect("SHA-256 is lowercase hexadecimal");
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x80;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    uuid::Uuid::from_bytes(bytes).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_store() -> (Store, String) {
        let store = Store::in_memory().unwrap();
        let profile = store
            .publish_project(crate::projects::ProjectDraft {
                format_version: 1,
                id: "verified-ordering-lessons".into(),
                name: "Ordering lesson test".into(),
                goal: "Exercise verifier-backed lesson drafts".into(),
                preferences: crate::projects::Preferences::default(),
            })
            .unwrap();
        (store, format!("{}@{}", profile.id, profile.version))
    }

    fn verified_ordering_task(
        store: &Store,
        project_ref: &str,
        query: &str,
        answer: &str,
    ) -> String {
        let task = store.create_task(query, "fast").unwrap();
        let profile = store.project_profile(project_ref).unwrap();
        store
            .event(
                &task,
                "project_profile_snapshot",
                "interface",
                serde_json::json!({
                    "format_version":1,
                    "reference":project_ref,
                    "profile_sha256":crate::store::sha256(&serde_json::to_vec(&profile).unwrap()),
                    "profile":profile
                }),
            )
            .unwrap();
        store
            .event(
                &task,
                "verification",
                "verifier-r",
                serde_json::json!({
                    "checker":"compiled_criterion/v1",
                    "criterion":"dependency_order/v1",
                    "answer_sha256":crate::store::sha256(answer.as_bytes()),
                    "verified":true
                }),
            )
            .unwrap();
        store.finish_task(&task, "completed", answer).unwrap();
        task
    }

    #[test]
    fn verified_ordering_derives_one_pending_idempotent_nonactive_lesson() {
        let (store, project_ref) = setup_store();
        let query = r#"order:{"nodes":["build","test"],"before":[["build","test"]]}"#;
        let answer = r#"["build","test"]"#;
        let task = verified_ordering_task(&store, &project_ref, query, answer);

        let proposal = store
            .propose_verified_ordering_lesson(&task, &project_ref)
            .unwrap()
            .unwrap();
        let replay = store
            .propose_verified_ordering_lesson(&task, &project_ref)
            .unwrap()
            .unwrap();
        assert_eq!(proposal.record.id, replay.record.id);
        assert_eq!(
            proposal.status,
            project_memory::ProjectMemoryProposalStatus::PendingReview
        );
        assert_eq!(proposal.record.relations.len(), 1);
        assert_eq!(
            (
                proposal.record.relations[0].source.as_str(),
                proposal.record.relations[0].predicate.as_str(),
                proposal.record.relations[0].target.as_str()
            ),
            ("build", "must_precede", "test")
        );
        assert_eq!(proposal.episode_sources.len(), 1);
        assert_eq!(proposal.episode_sources[0].task_id, task);
        assert!(store.project_memories(&project_ref).unwrap().is_empty());
        assert!(store
            .project_task_context_snapshot(&project_ref)
            .unwrap()
            .memory
            .is_none());
    }

    #[test]
    fn only_a_successful_compiled_ordering_criterion_can_propose_a_lesson() {
        let (store, project_ref) = setup_store();
        let query = r#"order:{"nodes":["a","b"],"before":[["a","b"]]}"#;
        let wrong_answer = r#"["b","a"]"#;
        let task = verified_ordering_task(&store, &project_ref, query, wrong_answer);
        assert!(store
            .propose_verified_ordering_lesson(&task, &project_ref)
            .unwrap()
            .is_none());
        assert!(store.project_memories(&project_ref).unwrap().is_empty());
    }
}
