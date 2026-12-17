//! Human-authorized export of tasks with a durable compiled-verifier attestation.

use crate::{security, store::Store};
use anyhow::{ensure, Result};
use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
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
    #[serde(default)]
    pub agent_traces: Vec<super::agent_training_traces::AgentTrainingTrace>,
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
        let agent_traces = super::agent_training_traces::read_for_export(&db, task_id)?;
        super::agent_training_traces::validate_objective_source(&agent_traces, &objective)?;
        super::agent_training_traces::validate_verified_result_source(&agent_traces, &result)?;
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
            agent_traces,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_trace(
        store: &Store,
        task: &str,
        session: &str,
        generation: u32,
        user_messages: serde_json::Value,
        calls: serde_json::Value,
        completion_content: &str,
    ) {
        let envelope = serde_json::json!({
            "format_version":1,
            "task_id":task,
            "session_id":session,
            "generation":generation,
            "request_messages":user_messages,
            "completion":{"content":completion_content,"tool_calls":calls,"provenance":"native_agent_completion"},
            "client_tool_results_verified":false
        });
        let mut db = store.lock().unwrap();
        let tx = db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .unwrap();
        tx.execute(
            "UPDATE agent_sessions SET generation=?2 WHERE id=?1",
            rusqlite::params![session, generation],
        )
        .unwrap();
        for raw_call in calls.as_array().unwrap() {
            let call: crate::agent::ToolCall = serde_json::from_value(raw_call.clone()).unwrap();
            tx.execute(
                "INSERT INTO agent_session_calls(id,session_id,generation,call_sha256) VALUES(?1,?2,?3,?4)",
                rusqlite::params![call.id,session,generation,super::super::agent_training_traces::call_hash(&call).unwrap()],
            ).unwrap();
        }
        assert!(super::super::agent_training_traces::append_in(
            &tx, task, session, generation, &envelope
        )
        .unwrap());
        tx.commit().unwrap();
    }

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
        assert!(exported.agent_traces.is_empty());
    }

    #[test]
    fn export_carries_only_correlated_opted_in_agent_traces_from_verified_source() {
        let store = Store::in_memory().unwrap();
        let objective = "sort:{\"values\":[2,1]}";
        let task = store.create_task(objective, "fast").unwrap();
        let session = uuid::Uuid::new_v4().to_string();
        let claim = uuid::Uuid::new_v4().to_string();
        let snapshot = "{}";
        store.lock().unwrap().execute(
            "INSERT INTO agent_sessions(id,task_id,state,generation,claim,snapshot,snapshot_sha256,updated) VALUES(?1,?2,'active',0,?3,?4,?5,unixepoch())",
            rusqlite::params![session,task,claim,snapshot,crate::store::sha256(snapshot.as_bytes())],
        ).unwrap();
        store.authorize_agent_training_trace_capture(&task).unwrap();
        append_trace(
            &store,
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":objective,"tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([{"id":"cgf_00000000000040008000000000000002","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"src/lib.rs\"}"}}]),
            "",
        );
        append_trace(
            &store,
            &task,
            &session,
            2,
            serde_json::json!([{"role":"tool","tool_call_id":"cgf_00000000000040008000000000000002","content":"source snapshot","provenance":"client_reported_tool_result"}]),
            serde_json::json!([]),
            "[1,2]",
        );
        let result = "[1,2]";
        store
            .event(
                &task,
                "verification",
                "verifier-r",
                serde_json::json!({
                    "checker":"compiled_criterion/v1","criterion":"integer_sort/v1",
                    "answer_sha256":crate::store::sha256(result.as_bytes()),"verified":true
                }),
            )
            .unwrap();
        store.finish_task(&task, "completed", result).unwrap();
        let exported = store
            .export_verified_training_experience(&task)
            .unwrap()
            .unwrap();
        assert_eq!(exported.agent_traces.len(), 2);
        assert_eq!(
            exported.agent_traces[1].envelope["request_messages"][0]["tool_call_id"],
            "cgf_00000000000040008000000000000002"
        );
        assert_eq!(
            exported.agent_traces[1].envelope["client_tool_results_verified"],
            false
        );
    }

    #[test]
    fn raw_opted_in_traces_are_not_exported_without_compiled_task_verification() {
        let store = Store::in_memory().unwrap();
        let objective = "sort:{\"values\":[2,1]}";
        let task = store.create_task(objective, "fast").unwrap();
        let session = uuid::Uuid::new_v4().to_string();
        let claim = uuid::Uuid::new_v4().to_string();
        let snapshot = "{}";
        store.lock().unwrap().execute(
            "INSERT INTO agent_sessions(id,task_id,state,generation,claim,snapshot,snapshot_sha256,updated) VALUES(?1,?2,'active',0,?3,?4,?5,unixepoch())",
            rusqlite::params![session,task,claim,snapshot,crate::store::sha256(snapshot.as_bytes())],
        ).unwrap();
        store.authorize_agent_training_trace_capture(&task).unwrap();
        append_trace(
            &store,
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":objective,"tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([]),
            "[1,2]",
        );
        store.finish_task(&task, "unverified", "[1,2]").unwrap();
        assert!(store
            .export_verified_training_experience(&task)
            .unwrap()
            .is_none());
        let db = store.lock().unwrap();
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM agent_training_traces WHERE task_id=?1",
                [&task],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
            1
        );
    }
}
