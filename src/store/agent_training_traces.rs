//! Explicitly authorized, bounded retention for native agent tool-loop traces.
//! Ordinary agent sessions keep only hashes and checkpoint metadata.

use anyhow::{bail, ensure, Result};
use rusqlite::{params, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_TRACE_BYTES: usize = 262_144;
const MAX_TRACE_TOTAL_BYTES: i64 = 1_048_576;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTrainingTrace {
    pub generation: u32,
    pub envelope: Value,
    pub envelope_sha256: String,
}

impl crate::store::Store {
    /// Opt in one already-created agent session before its first checkpoint.
    /// This is deliberately unavailable to model and task actors.
    pub fn authorize_agent_training_trace_capture(&self, task_id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "episodic_memory.capture_training_trace")?;
        ensure!(
            uuid::Uuid::parse_str(task_id).is_ok(),
            "Invalid task identity"
        );
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        authorize_in(&tx, task_id, "operator_cli")?;
        tx.commit()?;
        Ok(())
    }

    /// Activate config-scoped consent atomically when the session is created.
    pub(crate) fn authorize_agent_training_trace_capture_from_config(
        tx: &Transaction<'_>,
        task_id: &str,
    ) -> Result<()> {
        authorize_in(tx, task_id, "operator_config")
    }

    /// Revoke opt-in and erase the retained raw trace payloads for a task.
    pub fn revoke_agent_training_trace_capture(&self, task_id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "episodic_memory.capture_training_trace")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "UPDATE agent_training_trace_capture SET active=0,revoked=unixepoch() WHERE task_id=?1 AND active=1",
            [task_id],
        )?;
        if changed != 0 {
            tx.execute(
                "DELETE FROM agent_training_traces WHERE task_id=?1",
                [task_id],
            )?;
            tx.execute(
                "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'training_trace_capture_revoked','human-cli',?2,unixepoch())",
                params![task_id, serde_json::json!({"format_version":1,"raw_trace_payloads_erased":true}).to_string()],
            )?;
        }
        tx.commit()?;
        Ok(())
    }
}

fn authorize_in(tx: &Transaction<'_>, task_id: &str, authorization_source: &str) -> Result<()> {
    let state: Option<(String, i64, String)> = tx
            .query_row(
                "SELECT s.state,s.generation,t.status FROM agent_sessions s JOIN tasks t ON t.id=s.task_id WHERE s.task_id=?1",
                [task_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
    let Some((session_state, generation, task_status)) = state else {
        bail!("Training trace capture requires an existing agent session")
    };
    ensure!(
        session_state == "active" && generation == 0 && task_status == "running",
        "Training trace capture must be authorized before the first session checkpoint"
    );
    let trace_count: i64 = tx.query_row(
        "SELECT count(*) FROM agent_training_traces WHERE task_id=?1",
        [task_id],
        |row| row.get(0),
    )?;
    ensure!(
        trace_count == 0,
        "Training trace capture already has retained data"
    );
    tx.execute(
        "INSERT INTO agent_training_trace_capture(task_id,authorized_by,active,created,revoked) VALUES(?1,'human-cli',1,unixepoch(),NULL) ON CONFLICT(task_id) DO UPDATE SET active=1,created=unixepoch(),revoked=NULL WHERE active=0",
        [task_id],
    )?;
    tx.execute(
        "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'training_trace_capture_authorized','human-cli',?2,unixepoch())",
        params![task_id, serde_json::json!({"format_version":1,"session_generation":generation,"authorization_source":authorization_source,"raw_trace_retention":true}).to_string()],
    )?;
    Ok(())
}

/// Insert from the owning checkpoint transaction. Invalid or sensitive payloads
/// are omitted; trace retention must never make task completion depend on capture.
pub(crate) fn append_in(
    tx: &Transaction<'_>,
    task_id: &str,
    session_id: &str,
    generation: u32,
    envelope: &Value,
) -> Result<bool> {
    let active: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM agent_training_trace_capture WHERE task_id=?1 AND active=1)",
        [task_id],
        |row| row.get(0),
    )?;
    if !active {
        return Ok(false);
    }
    if generation == 0 || generation > 64 || contains_sensitive_material(envelope) {
        return Ok(false);
    }
    let raw = serde_json::to_string(envelope)?;
    if raw.len() > MAX_TRACE_BYTES {
        return Ok(false);
    }
    let current_generation: Option<i64> = tx
        .query_row(
            "SELECT generation FROM agent_sessions WHERE id=?1 AND task_id=?2",
            params![session_id, task_id],
            |row| row.get(0),
        )
        .optional()?;
    if current_generation != Some(i64::from(generation)) {
        return Ok(false);
    }
    let quota: (i64, i64, i64, i64) = tx.query_row(
        "SELECT (SELECT count(*) FROM agent_training_traces WHERE task_id=?1),(SELECT coalesce(sum(length(envelope_json)),0) FROM agent_training_traces WHERE task_id=?1),(SELECT count(*) FROM agent_training_traces),(SELECT coalesce(sum(length(envelope_json)),0) FROM agent_training_traces)",
        [task_id],
        |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)),
    )?;
    if quota.0 >= 64
        || quota.1 + raw.len() as i64 > MAX_TRACE_TOTAL_BYTES
        || quota.2 >= 65_536
        || quota.3 + raw.len() as i64 > 67_108_864
    {
        return Ok(false);
    }
    let generation_exists: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM agent_training_traces WHERE task_id=?1 AND generation=?2)",
        params![task_id, generation],
        |row| row.get(0),
    )?;
    if generation_exists {
        return Ok(false);
    }
    tx.execute(
        "INSERT INTO agent_training_traces(task_id,session_id,generation,envelope_json,envelope_sha256,created) VALUES(?1,?2,?3,?4,?5,unixepoch())",
        params![task_id, session_id, generation, raw, crate::store::sha256(raw.as_bytes())],
    )?;
    Ok(true)
}

pub(crate) fn read_for_export(
    db: &rusqlite::Connection,
    task_id: &str,
) -> Result<Vec<AgentTrainingTrace>> {
    let active: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM agent_training_trace_capture WHERE task_id=?1 AND active=1)",
        [task_id],
        |row| row.get(0),
    )?;
    if !active {
        return Ok(Vec::new());
    }
    let mut statement = db.prepare(
        "SELECT generation,envelope_json,envelope_sha256,session_id FROM agent_training_traces WHERE task_id=?1 ORDER BY generation",
    )?;
    let rows = statement.query_map([task_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
        ))
    })?;
    let mut traces = Vec::new();
    let mut expected_generation = 1_i64;
    let mut repository_context: Option<Option<crate::agent::ClientRepositoryContext>> = None;
    for row in rows {
        let (generation, raw, checksum, session_id) = row?;
        ensure!(
            generation == expected_generation,
            "Agent trace generations are not contiguous"
        );
        ensure!(
            raw.len() <= MAX_TRACE_BYTES,
            "Agent trace exceeds its byte bound"
        );
        ensure!(
            crate::store::sha256(raw.as_bytes()) == checksum,
            "Agent trace checksum mismatch"
        );
        let envelope = crate::strict_json::value(raw.as_bytes(), MAX_TRACE_BYTES)?;
        ensure!(
            !contains_sensitive_material(&envelope),
            "Agent trace contains sensitive material"
        );
        ensure!(
            envelope["format_version"] == 1
                && envelope["task_id"] == task_id
                && envelope["session_id"] == session_id
                && envelope["generation"] == generation
                && envelope["client_tool_results_verified"] == false
                && envelope["completion"]["provenance"] == "native_agent_completion",
            "Agent trace envelope provenance does not match its stored row"
        );
        validate_envelope_shape(&envelope)?;
        let current_repository_context = parse_repository_context(&envelope)?;
        if let Some(previous) = &repository_context {
            ensure!(
                previous == &current_repository_context,
                "Agent trace repository provenance changed during its session"
            );
        } else {
            repository_context = Some(current_repository_context);
        }
        let bound: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM agent_sessions WHERE id=?1 AND task_id=?2)",
            params![session_id, task_id],
            |row| row.get(0),
        )?;
        ensure!(bound, "Agent trace session provenance mismatch");
        validate_call_ledger(&db, &session_id, generation, &envelope)?;
        traces.push(AgentTrainingTrace {
            generation: generation as u32,
            envelope,
            envelope_sha256: checksum,
        });
        expected_generation += 1;
    }
    validate_call_result_correlation(&traces)?;
    Ok(traces)
}

fn validate_call_ledger(
    db: &rusqlite::Connection,
    session_id: &str,
    generation: i64,
    envelope: &Value,
) -> Result<()> {
    let calls = envelope["completion"]["tool_calls"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Agent trace completion calls are missing"))?;
    let mut statement = db.prepare(
        "SELECT id,call_sha256 FROM agent_session_calls WHERE session_id=?1 AND generation=?2 ORDER BY id",
    )?;
    let rows = statement.query_map(params![session_id, generation], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let ledger = rows.collect::<rusqlite::Result<std::collections::BTreeMap<_, _>>>()?;
    ensure!(
        ledger.len() == calls.len(),
        "Retained tool-call set differs from the durable session call ledger"
    );
    for call in calls {
        let call: crate::agent::ToolCall = serde_json::from_value(call.clone())?;
        let id = call.id.as_str();
        let digest = call_hash(&call)?;
        ensure!(
            ledger.get(id) == Some(&digest),
            "Retained tool-call payload does not match the durable session call digest"
        );
    }
    Ok(())
}

pub(crate) fn call_hash(call: &crate::agent::ToolCall) -> Result<String> {
    let mut call = call.clone();
    call.function.arguments = serde_json::to_string(&crate::strict_json::value(
        call.function.arguments.as_bytes(),
        32_000,
    )?)?;
    let message = crate::agent::Message {
        role: "assistant".into(),
        content: None,
        tool_calls: vec![call],
        tool_call_id: None,
    };
    Ok(crate::store::sha256(&serde_json::to_vec(&[message])?))
}

pub(crate) fn validate_objective_source(
    traces: &[AgentTrainingTrace],
    objective: &str,
) -> Result<()> {
    let Some(first) = traces.first() else {
        return Ok(());
    };
    ensure!(
        first.generation == 1,
        "Agent trace source begins after the first generation"
    );
    let messages = first.envelope["request_messages"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Agent trace request messages are missing"))?;
    ensure!(
        messages.iter().any(|message| {
            message["role"] == "user"
                && message["content"].as_str() == Some(objective)
                && message["provenance"] == "client_input"
        }),
        "Verified objective is not present in the retained source trace"
    );
    Ok(())
}

pub(crate) fn validate_verified_result_source(
    traces: &[AgentTrainingTrace],
    result: &str,
) -> Result<()> {
    let Some(last) = traces.last() else {
        return Ok(());
    };
    ensure!(
        last.envelope["completion"]["content"].as_str() == Some(result)
            && last.envelope["completion"]["tool_calls"]
                .as_array()
                .is_some_and(Vec::is_empty),
        "Verified result does not match the final native completion"
    );
    Ok(())
}

fn validate_call_result_correlation(traces: &[AgentTrainingTrace]) -> Result<()> {
    let mut pending = std::collections::BTreeSet::<String>::new();
    for trace in traces {
        let messages = trace.envelope["request_messages"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("Agent trace request messages are missing"))?;
        for message in messages {
            if message["role"] == "tool" {
                let id = message["tool_call_id"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Tool result is missing its correlation ID"))?;
                ensure!(
                    pending.remove(id),
                    "Agent trace contains an uncorrelated or duplicate tool result"
                );
            }
        }
        let calls = trace.envelope["completion"]["tool_calls"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("Agent trace completion calls are missing"))?;
        for call in calls {
            let id = call["id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Agent trace tool call ID is missing"))?;
            ensure!(
                pending.insert(id.to_owned()),
                "Agent trace contains a duplicate tool call"
            );
        }
    }
    // A final generated call is a legitimate episode endpoint, but each result
    // must have matched an earlier captured call exactly.
    Ok(())
}

fn validate_envelope_shape(envelope: &Value) -> Result<()> {
    let legacy_keys = [
        "format_version",
        "task_id",
        "session_id",
        "generation",
        "request_messages",
        "completion",
        "client_tool_results_verified",
    ];
    let current_keys = [
        "format_version",
        "task_id",
        "session_id",
        "generation",
        "request_messages",
        "completion",
        "repository_context",
        "client_tool_results_verified",
    ];
    if envelope.get("repository_context").is_some() {
        exact_keys(envelope, &current_keys)?;
    } else {
        exact_keys(envelope, &legacy_keys)?;
    }
    parse_repository_context(envelope)?;
    let messages = envelope["request_messages"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Agent trace request messages are missing"))?;
    for message in messages {
        exact_keys(message, &["role", "content", "tool_call_id", "provenance"])?;
        ensure!(
            message["content"].is_string(),
            "Agent trace message content is invalid"
        );
        match message["role"].as_str() {
            Some("user") => ensure!(
                message["tool_call_id"].is_null() && message["provenance"] == "client_input",
                "Agent user-message provenance is invalid"
            ),
            Some("tool") => ensure!(
                message["tool_call_id"].is_string()
                    && message["provenance"] == "client_reported_tool_result",
                "Agent tool-result provenance is invalid"
            ),
            _ => bail!("Agent trace includes a non-client message role"),
        }
    }
    let completion = &envelope["completion"];
    exact_keys(completion, &["content", "tool_calls", "provenance"])?;
    ensure!(
        completion["content"].is_null() || completion["content"].is_string(),
        "Agent completion content is invalid"
    );
    let calls = completion["tool_calls"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Agent trace completion calls are missing"))?;
    ensure!(
        calls.len() <= 16,
        "Agent trace completion has too many tool calls"
    );
    let mut seen = std::collections::BTreeSet::new();
    for call in calls {
        exact_keys(call, &["id", "type", "function"])?;
        let id = call["id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Agent trace call ID is missing"))?;
        ensure!(seen.insert(id), "Agent trace contains duplicate call IDs");
        ensure!(
            call["type"] == "function",
            "Unsupported agent trace call type"
        );
        let function = &call["function"];
        exact_keys(function, &["name", "arguments"])?;
        ensure!(
            function["name"]
                .as_str()
                .is_some_and(|name| !name.is_empty() && name.len() <= 64)
                && function["arguments"]
                    .as_str()
                    .is_some_and(|args| args.len() <= 32_000),
            "Agent trace function call exceeds its bounds"
        );
        crate::strict_json::value(function["arguments"].as_str().unwrap().as_bytes(), 32_000)?;
    }
    Ok(())
}

fn parse_repository_context(
    envelope: &Value,
) -> Result<Option<crate::agent::ClientRepositoryContext>> {
    match envelope.get("repository_context") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let context: crate::agent::ClientRepositoryContext =
                serde_json::from_value(value.clone())?;
            context.validate()?;
            Ok(Some(context))
        }
    }
}

fn exact_keys(value: &Value, expected: &[&str]) -> Result<()> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Agent trace object is malformed"))?;
    ensure!(
        object.len() == expected.len() && expected.iter().all(|key| object.contains_key(*key)),
        "Agent trace has missing or unknown fields"
    );
    Ok(())
}

fn contains_sensitive_material(value: &Value) -> bool {
    match value {
        Value::String(text) => {
            let lower = text.to_ascii_lowercase();
            [
                "authorization: bearer",
                "api_key=",
                "api-key=",
                "password=",
                "secret=",
                "token=",
                "github_pat_",
                "ghp_",
                "gho_",
                "ghu_",
                "xoxb-",
                "xoxp-",
                "npm_",
                "-----begin",
            ]
            .iter()
            .any(|needle| lower.contains(needle))
                || (lower.contains("-----begin") && lower.contains("private key-----"))
                || text.contains("AKIA")
                || text.contains("sk-")
                || text.contains("AIza")
        }
        Value::Array(values) => values.iter().any(contains_sensitive_material),
        Value::Object(map) => map.iter().any(|(key, value)| {
            let lower = key.to_ascii_lowercase();
            [
                "password",
                "secret",
                "api_key",
                "api-key",
                "access_token",
                "authorization",
                "token",
            ]
            .iter()
            .any(|needle| lower.contains(needle))
                || contains_sensitive_material(value)
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active_session(store: &crate::store::Store) -> (String, String) {
        let task = store
            .create_task("sort:{\"values\":[2,1]}", "fast")
            .unwrap();
        let session = uuid::Uuid::new_v4().to_string();
        let claim = uuid::Uuid::new_v4().to_string();
        let snapshot = "{}";
        store.lock().unwrap().execute(
            "INSERT INTO agent_sessions(id,task_id,state,generation,claim,snapshot,snapshot_sha256,updated) VALUES(?1,?2,'active',0,?3,?4,?5,unixepoch())",
            params![session, task, claim, snapshot, crate::store::sha256(snapshot.as_bytes())],
        ).unwrap();
        (task, session)
    }

    fn trace(task: &str, session: &str, generation: u32, messages: Value, calls: Value) -> Value {
        serde_json::json!({
            "format_version":1,
            "task_id":task,
            "session_id":session,
            "generation":generation,
            "request_messages":messages,
            "completion":{"content":"ok","tool_calls":calls,"provenance":"native_agent_completion"},
            "client_tool_results_verified":false
        })
    }

    fn append(
        store: &crate::store::Store,
        task: &str,
        session: &str,
        generation: u32,
        value: &Value,
    ) -> Result<bool> {
        let mut db = store.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE agent_sessions SET generation=?2 WHERE id=?1",
            params![session, generation],
        )?;
        for raw_call in value["completion"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let call: crate::agent::ToolCall = serde_json::from_value(raw_call.clone())?;
            tx.execute(
                "INSERT INTO agent_session_calls(id,session_id,generation,call_sha256) VALUES(?1,?2,?3,?4)",
                params![call.id,session,generation,call_hash(&call)?],
            )?;
        }
        let result = append_in(&tx, task, session, generation, value)?;
        tx.commit()?;
        Ok(result)
    }

    #[test]
    fn trace_secret_filter_is_conservative_and_recursive() {
        assert!(contains_sensitive_material(
            &serde_json::json!({"content":"Authorization: Bearer abc"})
        ));
        assert!(contains_sensitive_material(
            &serde_json::json!({"nested":["ghp_secret"]})
        ));
        assert!(contains_sensitive_material(
            &serde_json::json!({"private":"-----BEGIN RSA PRIVATE KEY-----"})
        ));
        assert!(contains_sensitive_material(
            &serde_json::json!({"token":"value"})
        ));
        assert!(!contains_sensitive_material(
            &serde_json::json!({"content":"fn main() { println!(\"hello\") }"})
        ));
    }

    #[test]
    fn schema_40_database_migrates_idempotently_to_current_schema() {
        let path = std::env::temp_dir().join(format!(
            "cogfabric-agent-traces-migration-{}.db",
            uuid::Uuid::new_v4()
        ));
        {
            let store = crate::store::Store::open(&path).unwrap();
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TRIGGER agent_training_traces_task_binding;
                 DROP TRIGGER agent_training_traces_quota;
                 DROP TRIGGER agent_training_traces_no_update;
                 DROP INDEX agent_training_traces_task_generation;
                 DROP TABLE agent_training_traces;
                 DROP TABLE agent_training_trace_capture;
                 PRAGMA user_version=40;",
            )
            .unwrap();
        }
        for _ in 0..2 {
            let store = crate::store::Store::open(&path).unwrap();
            let db = store.lock().unwrap();
            let version: i64 = db
                .pragma_query_value(None, "user_version", |row| row.get(0))
                .unwrap();
            assert_eq!(version, super::super::CURRENT_SCHEMA_VERSION);
            let tables: i64 = db
                .query_row(
                    "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('agent_training_trace_capture','agent_training_traces')",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(tables, 2);
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("db-wal"));
        let _ = std::fs::remove_file(path.with_extension("db-shm"));
    }

    #[test]
    fn capture_is_opt_in_correlated_bounded_and_revocable() {
        let store = crate::store::Store::in_memory().unwrap();
        let (task, session) = active_session(&store);
        let first = trace(
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":"inspect source","tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([{"id":"cgf_00000000000040008000000000000001","type":"function","function":{"name":"read_file","arguments":"{}"}}]),
        );
        let repository_context = serde_json::json!({
            "repository_id":"example/repo",
            "repository_url":"https://example.com/repo",
            "commit":"0123456789abcdef0123456789abcdef01234567",
            "license":"MIT",
            "source_sha256":"a".repeat(64)
        });
        let mut first = first;
        first["repository_context"] = repository_context.clone();
        {
            let mut db = store.lock().unwrap();
            let tx = db
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .unwrap();
            assert!(!append_in(&tx, &task, &session, 1, &first).unwrap());
            tx.commit().unwrap();
        }
        assert!(store.authorize_agent_training_trace_capture(&task).is_ok());
        assert!(append(&store, &task, &session, 1, &first).unwrap());
        let mut second = trace(
            &task,
            &session,
            2,
            serde_json::json!([{"role":"tool","tool_call_id":"cgf_00000000000040008000000000000001","content":"source bytes","provenance":"client_reported_tool_result"}]),
            serde_json::json!([]),
        );
        second["repository_context"] = repository_context.clone();
        assert!(append(&store, &task, &session, 2, &second).unwrap());
        let traces = {
            let db = store.lock().unwrap();
            read_for_export(&db, &task).unwrap()
        };
        assert_eq!(traces.len(), 2);
        assert_eq!(traces[1].envelope["repository_context"], repository_context);
        assert_eq!(
            traces[1].envelope["request_messages"][0]["tool_call_id"],
            "cgf_00000000000040008000000000000001"
        );
        {
            let db = store.lock().unwrap();
            db.execute(
                "UPDATE agent_session_calls SET call_sha256=?2 WHERE id=?1",
                params!["cgf_00000000000040008000000000000001", "0".repeat(64)],
            )
            .unwrap();
            assert!(read_for_export(&db, &task).is_err());
        }

        let bad = trace(
            &task,
            &session,
            3,
            serde_json::json!([{"role":"tool","tool_call_id":"invented","content":"unbound","provenance":"client_reported_tool_result"}]),
            serde_json::json!([]),
        );
        assert!(append(&store, &task, &session, 3, &bad).unwrap());
        assert!(
            store
                .lock()
                .unwrap()
                .query_row(
                    "SELECT count(*) FROM agent_training_traces WHERE task_id=?1",
                    [&task],
                    |row| row.get::<_, i64>(0)
                )
                .unwrap()
                == 3
        );
        assert!(store.lock().unwrap().execute(
            "UPDATE agent_training_traces SET envelope_json='{}' WHERE task_id=?1 AND generation=1",
            [&task],
        ).is_err());
        assert!(store
            .lock()
            .unwrap()
            .query_row("SELECT 1", [], |row| row.get::<_, i64>(0))
            .is_ok());
        assert!(store.revoke_agent_training_trace_capture(&task).is_ok());
        let db = store.lock().unwrap();
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM agent_training_traces WHERE task_id=?1",
                [&task],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
            0
        );
        assert!(read_for_export(&db, &task).unwrap().is_empty());
    }

    #[test]
    fn repository_claim_cannot_drift_between_retained_generations() {
        let store = crate::store::Store::in_memory().unwrap();
        let (task, session) = active_session(&store);
        store.authorize_agent_training_trace_capture(&task).unwrap();
        let mut first = trace(
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":"inspect source","tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([]),
        );
        first["repository_context"] = serde_json::json!({
            "repository_id":"example/repo",
            "repository_url":"https://example.com/repo",
            "commit":"0123456789abcdef0123456789abcdef01234567",
            "license":"MIT",
            "source_sha256":"a".repeat(64)
        });
        assert!(append(&store, &task, &session, 1, &first).unwrap());
        let mut second = trace(
            &task,
            &session,
            2,
            serde_json::json!([]),
            serde_json::json!([]),
        );
        second["repository_context"] = first["repository_context"].clone();
        second["repository_context"]["repository_id"] =
            serde_json::Value::String("other/repo".into());
        assert!(append(&store, &task, &session, 2, &second).unwrap());
        let db = store.lock().unwrap();
        let error = read_for_export(&db, &task).unwrap_err();
        assert!(format!("{error:#}").contains("repository provenance changed during its session"));
    }

    #[test]
    fn capture_denies_late_opt_in_secrets_oversize_and_unverified_correlation_on_export() {
        let store = crate::store::Store::in_memory().unwrap();
        let (task, session) = active_session(&store);
        store.authorize_agent_training_trace_capture(&task).unwrap();
        let secret = trace(
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":"api_key=secret","tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([]),
        );
        assert!(!append(&store, &task, &session, 1, &secret).unwrap());
        let too_large = trace(
            &task,
            &session,
            1,
            serde_json::json!([{"role":"user","content":"x".repeat(MAX_TRACE_BYTES),"tool_call_id":null,"provenance":"client_input"}]),
            serde_json::json!([]),
        );
        assert!(!append(&store, &task, &session, 1, &too_large).unwrap());
        let first = trace(
            &task,
            &session,
            1,
            serde_json::json!([]),
            serde_json::json!([]),
        );
        assert!(append(&store, &task, &session, 1, &first).unwrap());
        let orphaned_result = trace(
            &task,
            &session,
            2,
            serde_json::json!([{"role":"tool","tool_call_id":"missing","content":"result","provenance":"client_reported_tool_result"}]),
            serde_json::json!([]),
        );
        assert!(append(&store, &task, &session, 2, &orphaned_result).unwrap());
        let db = store.lock().unwrap();
        assert!(read_for_export(&db, &task).is_err());
        drop(db);

        let (late_task, late_session) = active_session(&store);
        append(
            &store,
            &late_task,
            &late_session,
            1,
            &trace(
                &late_task,
                &late_session,
                1,
                serde_json::json!([]),
                serde_json::json!([]),
            ),
        )
        .unwrap();
        let db = store.lock().unwrap();
        db.execute(
            "UPDATE agent_sessions SET generation=1 WHERE id=?1",
            [&late_session],
        )
        .unwrap();
        drop(db);
        assert!(store
            .authorize_agent_training_trace_capture(&late_task)
            .is_err());
    }
}
