//! Human-authorized export of tasks with a durable compiled-verifier attestation.

use crate::{security, store::Store};
use anyhow::{ensure, Result};
use rusqlite::OptionalExtension;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedTrainingExperience {
    pub format_version: u32,
    pub task_id: String,
    pub mode: String,
    pub objective: String,
    pub result: String,
    pub checker: String,
    pub criterion: Option<String>,
    pub result_sha256: String,
    pub evidence_sha256: String,
    pub episode_record_sha256: String,
    pub verification_event_sha256: String,
}

impl Store {
    /// Export raw task text only after the trusted Engine/Store path has
    /// revalidated and captured the completed result under a compiled checker.
    /// The caller remains responsible for repository/license annotations and
    /// dataset split policy.
    pub fn export_verified_training_experience(
        &self,
        task_id: &str,
    ) -> Result<Option<VerifiedTrainingExperience>> {
        security::authorize("human-cli", "episodic_memory.export_training")?;
        let Some(episode) = self.capture_verified_episodic_memory(task_id)? else {
            return Ok(None);
        };
        if episode.origin != "verified_engine" || episode.revoked {
            return Ok(None);
        }
        let db = self.lock()?;
        let task = db
            .query_row(
                "SELECT query,answer,status,mode FROM tasks WHERE id=?1",
                [task_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;
        let Some((objective, result, status, mode)) = task else {
            anyhow::bail!("Verified task no longer exists")
        };
        ensure!(
            status == "completed"
                && crate::store::sha256(objective.as_bytes()) == episode.objective_sha256
                && crate::store::sha256(result.as_bytes()) == episode.result_sha256
                && episode.task_status == status
                && episode.task_mode == mode,
            "Verified task source no longer matches its captured episode"
        );

        let mut statement = db.prepare(
            "SELECT payload FROM events WHERE task_id=?1 AND kind='verification' AND source='verifier-r' ORDER BY id",
        )?;
        let payloads = statement
            .query_map([task_id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let result_sha256 = crate::store::sha256(result.as_bytes());
        let mut accepted = None;
        for raw in payloads {
            let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
            let checker = payload["checker"].as_str();
            let criterion = payload["criterion"].as_str();
            let supported = matches!(checker, Some("compiled_criterion/v1" | "maze4x4/v1"));
            if supported
                && payload["verified"] == true
                && payload["answer_sha256"].as_str() == Some(result_sha256.as_str())
            {
                accepted = Some((
                    checker.expect("supported checker is present").to_owned(),
                    criterion.map(str::to_owned),
                    crate::store::sha256(raw.as_bytes()),
                ));
            }
        }
        let Some((checker, criterion, verification_event_sha256)) = accepted else {
            return Ok(None);
        };
        Ok(Some(VerifiedTrainingExperience {
            format_version: 1,
            task_id: task_id.to_owned(),
            mode,
            objective,
            result,
            checker,
            criterion,
            result_sha256,
            evidence_sha256: episode.evidence_sha256,
            episode_record_sha256: episode.record_sha256,
            verification_event_sha256,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_requires_the_durable_compiled_verification_and_preserves_task_hashes() {
        let store = Store::in_memory().unwrap();
        let objective = r#"sort:{"values":[3,1,2]}"#;
        let result = "[1,2,3]";
        let task = store.create_task(objective, "fast").unwrap();
        assert!(store
            .export_verified_training_experience(&task)
            .unwrap()
            .is_none());
        store
            .event(
                &task,
                "verification",
                "verifier-r",
                serde_json::json!({
                    "checker":"compiled_criterion/v1",
                    "criterion":"integer_sort/v1",
                    "answer_sha256":crate::store::sha256(result.as_bytes()),
                    "verified":true
                }),
            )
            .unwrap();
        store.finish_task(&task, "completed", result).unwrap();
        let exported = store
            .export_verified_training_experience(&task)
            .unwrap()
            .unwrap();
        assert_eq!(exported.task_id, task);
        assert_eq!(exported.objective, objective);
        assert_eq!(exported.result, result);
        assert_eq!(exported.checker, "compiled_criterion/v1");
        assert_eq!(exported.criterion.as_deref(), Some("integer_sort/v1"));
        assert_eq!(
            exported.result_sha256,
            crate::store::sha256(result.as_bytes())
        );
        assert_eq!(exported.evidence_sha256.len(), 64);
        assert_eq!(exported.episode_record_sha256.len(), 64);
        assert_eq!(exported.verification_event_sha256.len(), 64);
    }
}
