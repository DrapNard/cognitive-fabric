//! Trusted executive revision decisions, subordinate to runtime resource admission.
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub mod empirical;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Descriptor {
    pub id: String,
    pub version: String,
}
impl Descriptor {
    fn validate(&self) -> Result<()> {
        if self.id.len() > 64
            || !crate::registry::identifier(&self.id)
            || self.version.len() > 64
            || semver::Version::parse(&self.version)?.to_string() != self.version
        {
            bail!("Invalid escalation policy identity/version")
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    IndependentRejection,
    UnverifiedAnswer,
}
#[derive(Clone, Debug, Serialize)]
pub struct Request {
    pub reason: Reason,
    pub mode: String,
    pub cycle: u32,
    pub candidate_sha256: String,
    pub verification_criterion: Option<String>,
    pub configuration_sha256: String,
    pub role_prompts_sha256: String,
    pub runtime_sources_sha256: String,
    pub remaining_calls: usize,
    pub remaining_output_tokens: usize,
    pub remaining_prompt_bytes: usize,
    pub remaining_ms: u64,
    pub remaining_tool_calls: u32,
    pub required_tool_calls: u32,
    pub required_calls: usize,
    pub required_output_tokens: usize,
    pub required_prompt_bytes: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    pub allow: bool,
    pub reason_code: String,
}
/// Short, nonblocking trusted-native callbacks only. They cannot change model
/// permissions, deadlines, evidence or resource ceilings and are not sandboxed.
pub trait EscalationPolicy: Send + Sync {
    fn descriptor(&self) -> Descriptor;
    fn decide(&self, request: &Request) -> Result<Decision>;
}
pub struct BudgetPolicy;
impl EscalationPolicy for BudgetPolicy {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "praxis.budget".into(),
            version: "1.0.0".into(),
        }
    }
    fn decide(&self, _: &Request) -> Result<Decision> {
        Ok(Decision {
            allow: true,
            reason_code: "within_budget".into(),
        })
    }
}
#[derive(Clone)]
pub(crate) struct Handle {
    backend: Arc<dyn EscalationPolicy>,
    descriptor: Descriptor,
    builtin: bool,
}
impl Default for Handle {
    fn default() -> Self {
        Self {
            backend: Arc::new(BudgetPolicy),
            descriptor: BudgetPolicy.descriptor(),
            builtin: true,
        }
    }
}
impl Handle {
    pub(crate) fn new(backend: Arc<dyn EscalationPolicy>) -> Result<Self> {
        let descriptor = backend.descriptor();
        descriptor.validate()?;
        Ok(Self {
            backend,
            descriptor,
            builtin: false,
        })
    }
    pub(crate) fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }
    pub(crate) fn is_builtin(&self) -> bool {
        self.builtin
    }
    pub(crate) fn decide(&self, request: &Request) -> Result<Decision> {
        let decision = self.backend.decide(request)?;
        if decision.reason_code.len() > 64 || !crate::registry::identifier(&decision.reason_code) {
            bail!("Invalid escalation reason code")
        }
        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::{Generation, InferenceBackend},
        config::Config,
        engine::Engine,
        store::Store,
    };
    use std::{
        collections::VecDeque,
        future::Future,
        pin::Pin,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        },
    };
    struct Policy {
        calls: AtomicUsize,
        allow: bool,
        invalid: bool,
        store: Arc<Store>,
    }
    impl EscalationPolicy for Policy {
        fn descriptor(&self) -> Descriptor {
            Descriptor {
                id: "fixture.escalator".into(),
                version: "1.0.0".into(),
            }
        }
        fn decide(&self, r: &Request) -> Result<Decision> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.store.search("fixture", None, 1)?; // Reentry proves no Store mutex is held.
            assert!(
                r.remaining_calls >= r.required_calls
                    && r.remaining_output_tokens >= r.required_output_tokens
                    && r.remaining_prompt_bytes >= r.required_prompt_bytes
            );
            assert_eq!(r.candidate_sha256.len(), 64);
            Ok(Decision {
                allow: self.allow,
                reason_code: if self.invalid {
                    "x".repeat(65)
                } else {
                    "fixture_decision".into()
                },
            })
        }
    }
    struct Script(Mutex<VecDeque<(&'static str, &'static str)>>);
    impl InferenceBackend for Script {
        fn generate<'a>(
            &'a self,
            role: &'a str,
            _: &'a str,
            _: usize,
        ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
            let (expected, text) = self
                .0
                .lock()
                .unwrap()
                .pop_front()
                .expect("Unexpected extra inference");
            assert_eq!(role, expected);
            Box::pin(async move {
                Ok(Generation {
                    text: text.into(),
                    model: "fixture/v1".into(),
                    input_tokens: Some(20),
                    output_tokens: Some(10),
                    elapsed_ms: 1.0,
                    queue_wait_ms: None,
                    provider_metrics: None,
                })
            })
        }
    }
    #[tokio::test]
    async fn custom_escalation_cannot_authorize_cognitive_provider_dispatch() {
        for structured in [false, true] {
            let store = Arc::new(Store::in_memory().unwrap());
            let policy = Arc::new(Policy {
                calls: AtomicUsize::new(0),
                allow: false,
                invalid: false,
                store: store.clone(),
            });
            let script = vec![
                ("planner", "invalid plan"),
                (
                    "solver",
                    if structured {
                        "[3,2,1]"
                    } else {
                        "unverified answer"
                    },
                ),
            ];
            let backend = Arc::new(Script(Mutex::new(script.into())));
            let engine = Engine::with_backend(
                Config {
                    backend: "openai-local".into(),
                    interpret_goals: false,
                    max_tokens: 3000,
                    ..Config::default()
                },
                store.clone(),
                backend.clone(),
            )
            .with_escalation_policy(policy.clone())
            .unwrap();
            let outcome = engine
                .run(
                    if structured {
                        r#"sort:{"values":[3,1,2]}"#
                    } else {
                        "Explain ownership"
                    },
                    "deep",
                )
                .await
                .unwrap();
            crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
            assert_eq!(backend.0.lock().unwrap().len(), 2);
            assert_eq!(policy.calls.load(Ordering::Acquire), 0);
            let events = store.task(&outcome.task_id).unwrap()["events"]
                .as_array()
                .unwrap()
                .clone();
            assert!(!events.iter().any(|e| matches!(
                e["kind"].as_str(),
                Some("escalation_intent" | "escalation_decision")
            )));
            assert!(outcome.evidence.is_empty());
        }
    }
    #[tokio::test]
    async fn provider_denial_precedes_custom_escalation_for_all_budgets() {
        for enough in [false, true] {
            let store = Arc::new(Store::in_memory().unwrap());
            let policy = Arc::new(Policy {
                calls: AtomicUsize::new(0),
                allow: true,
                invalid: true,
                store: store.clone(),
            });
            let backend = Arc::new(Script(Mutex::new(
                vec![("planner", "invalid plan"), ("solver", "answer")].into(),
            )));
            let outcome = Engine::with_backend(
                Config {
                    backend: "openai-local".into(),
                    interpret_goals: false,
                    max_calls: if enough { 6 } else { 2 },
                    max_tokens: 3000,
                    ..Config::default()
                },
                store.clone(),
                backend.clone(),
            )
            .with_escalation_policy(policy.clone())
            .unwrap()
            .run("Explain ownership", "deep")
            .await
            .unwrap();
            crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
            assert_eq!(backend.0.lock().unwrap().len(), 2);
            assert_eq!(policy.calls.load(Ordering::Acquire), 0);
            assert!(store.task(&outcome.task_id).unwrap()["events"]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| !matches!(
                    e["kind"].as_str(),
                    Some("escalation_intent" | "escalation_decision")
                )));
        }
    }
    #[tokio::test]
    async fn escalation_audit_failures_cannot_bypass_provider_denial() {
        for fail in [None, Some("escalation_intent"), Some("escalation_decision")] {
            let store = Arc::new(Store::in_memory().unwrap());
            if let Some(kind) = fail {
                store.lock().unwrap().execute_batch(&format!("CREATE TRIGGER reject_escalation BEFORE INSERT ON events WHEN NEW.kind='{kind}' BEGIN SELECT RAISE(ABORT,'fixture escalation audit failure'); END;")).unwrap();
            }
            let policy = Arc::new(Policy {
                calls: AtomicUsize::new(0),
                allow: true,
                invalid: false,
                store: store.clone(),
            });
            let backend = Arc::new(Script(Mutex::new(
                vec![
                    ("planner", "invalid plan"),
                    ("solver", "answer"),
                    (
                        "critic",
                        r#"{"revise":false,"reason":"No useful revision"}"#,
                    ),
                ]
                .into(),
            )));
            let original = Engine::with_backend(
                Config {
                    backend: "openai-local".into(),
                    interpret_goals: false,
                    max_tokens: 3000,
                    ..Config::default()
                },
                store.clone(),
                backend.clone(),
            );
            let configured = original
                .clone()
                .with_escalation_policy(policy.clone())
                .unwrap();
            assert_eq!(original.escalation_policy_descriptor().id, "praxis.budget");
            assert_eq!(
                configured.escalation_policy_descriptor().id,
                "fixture.escalator"
            );
            let outcome = configured.run("Explain ownership", "deep").await.unwrap();
            crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
            assert_eq!(backend.0.lock().unwrap().len(), 3);
            assert_eq!(policy.calls.load(Ordering::Acquire), 0);
            assert!(store.task(&outcome.task_id).unwrap()["events"]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| !matches!(
                    e["kind"].as_str(),
                    Some("escalation_intent" | "escalation_decision")
                )));
        }
    }
    #[tokio::test]
    async fn custom_escalation_does_not_grant_independent_or_recursive_cognition() {
        for baseline in [false, true] {
            let store = Arc::new(Store::in_memory().unwrap());
            let policy = Arc::new(Policy {
                calls: AtomicUsize::new(0),
                allow: false,
                invalid: true,
                store: store.clone(),
            });
            let script = if baseline {
                vec![
                    ("solver", "answer"),
                    (
                        "solver",
                        r#"{"revise":false,"reason":"No useful revision"}"#,
                    ),
                ]
            } else {
                vec![("planner", "invalid plan"), ("solver", "[1,2,3]")]
            };
            let backend = Arc::new(Script(Mutex::new(script.clone().into())));
            let engine = Engine::with_backend(
                Config {
                    backend: "openai-local".into(),
                    interpret_goals: false,
                    max_tokens: 3000,
                    ..Config::default()
                },
                store.clone(),
                backend.clone(),
            )
            .with_escalation_policy(policy.clone())
            .unwrap();
            let outcome = if baseline {
                engine
                    .run_profile(
                        "Explain ownership",
                        "deep",
                        crate::engine::ExecutionProfile::Recursive,
                    )
                    .await
                    .unwrap()
            } else {
                engine
                    .run(r#"sort:{"values":[3,1,2]}"#, "deep")
                    .await
                    .unwrap()
            };
            crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
            assert_eq!(backend.0.lock().unwrap().len(), script.len());
            assert_eq!(policy.calls.load(Ordering::Acquire), 0);
        }
    }
    #[tokio::test]
    async fn verification_budget_does_not_bypass_cognitive_provider_denial() {
        let store = Arc::new(Store::in_memory().unwrap());
        let policy = Arc::new(Policy {
            calls: AtomicUsize::new(0),
            allow: true,
            invalid: false,
            store: store.clone(),
        });
        let backend = Arc::new(Script(Mutex::new(
            vec![("planner", "invalid plan"), ("solver", "[3,2,1]")].into(),
        )));
        let outcome = Engine::with_backend(
            Config {
                backend: "openai-local".into(),
                interpret_goals: false,
                max_tokens: 3000,
                max_tool_calls: 1,
                ..Config::default()
            },
            store.clone(),
            backend.clone(),
        )
        .with_escalation_policy(policy.clone())
        .unwrap()
        .run_profile(
            r#"sort:{"values":[3,1,2]}"#,
            "deep",
            crate::engine::ExecutionProfile::Collective,
        )
        .await
        .unwrap();
        crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
        assert_eq!(backend.0.lock().unwrap().len(), 2);
        assert_eq!(policy.calls.load(Ordering::Acquire), 0);
        assert!(outcome.evidence.is_empty());
    }
    #[test]
    fn policy_versions_and_reason_codes_are_bounded() {
        for (id, version) in [
            ("bad/id", "1.0.0"),
            ("valid.id", "01.0.0"),
            ("valid.id", "not-semver"),
        ] {
            assert!(Descriptor {
                id: id.into(),
                version: version.into()
            }
            .validate()
            .is_err());
        }
        assert!(Descriptor {
            id: "valid.id".into(),
            version: "1.0.0".into()
        }
        .validate()
        .is_ok());
    }
}
