use cogfabric::{episodic_memory::EpisodicMemoryRecord, project_memory::*, projects, store::Store};
use serde::Deserialize;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Corpus {
    format_version: u16,
    cases: Vec<CorpusCase>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CorpusCase {
    id: String,
    query: String,
    project_refs: Vec<String>,
    #[serde(default)]
    revoke_before: Option<String>,
    expected_claim_ids: Vec<String>,
}

fn profile(store: &Store, id: &str) -> projects::ProjectProfile {
    store
        .publish_project(projects::ProjectDraft {
            format_version: 1,
            id: id.into(),
            name: format!("Retrieval corpus {id}"),
            goal: "Evaluate bounded project memory retrieval".into(),
            preferences: projects::Preferences::default(),
        })
        .unwrap()
}

fn episode(store: &Store, profile: &projects::ProjectProfile, key: &str) -> EpisodicMemoryRecord {
    let objective = format!("private objective for {key}");
    let result = format!("private result for {key}");
    let task = store.create_task(&objective, "fast").unwrap();
    store
        .event(
            &task,
            "project_profile_snapshot",
            "interface",
            json!({
                "format_version":1,
                "reference":format!("{}@{}", profile.id, profile.version),
                "profile_sha256":profile.checksum,
                "permissions_granted":false
            }),
        )
        .unwrap();
    store
        .event(
            &task,
            "retrieval_fixture_evidence",
            "test",
            json!({"fixture_key":key,"private":"evidence payload"}),
        )
        .unwrap();
    store.finish_task(&task, "unverified", &result).unwrap();
    store.publish_episodic_memory(&task, &[]).unwrap()
}

fn fact(id: &str, subject: &str, value: &str, evidence_id: &str) -> Fact {
    Fact {
        id: id.into(),
        subject: subject.into(),
        predicate: "lesson".into(),
        value: json!(value),
        evidence: vec![evidence_id.into()],
    }
}

fn record(
    project_ref: String,
    revision: u32,
    facts: Vec<Fact>,
    episodes: &[EpisodicMemoryRecord],
) -> ProjectMemoryRecord {
    ProjectMemoryRecord::new(
        project_ref,
        revision,
        facts,
        Vec::new(),
        Vec::new(),
        episodes
            .iter()
            .map(|source| EvidenceRef {
                id: source.id.clone(),
                kind: EvidenceKind::EpisodicMemory,
                sha256: source.record_sha256.clone(),
            })
            .collect(),
    )
    .unwrap()
}

fn claim_ids(hits: &[ProjectMemorySearchHit]) -> BTreeSet<String> {
    hits.iter()
        .flat_map(|hit| hit.claims.iter())
        .map(|claim| claim["claim"]["id"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn held_out_lexical_retrieval_corpus_reports_precision_and_recall_at_three() {
    let corpus: Corpus = serde_json::from_value(
        cogfabric::strict_json::value(
            include_bytes!("fixtures/project_memory_retrieval_v1.json"),
            8_000,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(corpus.format_version, 1);
    assert_eq!(corpus.cases.len(), 6);

    let store = Store::in_memory().unwrap();
    let alpha = profile(&store, "maze.retrieval.alpha");
    let alpha_ref = format!("{}@{}", alpha.id, alpha.version);
    let alpha_visit = episode(&store, &alpha, "alpha_visit");
    let alpha_stairs = episode(&store, &alpha, "alpha_stairs");
    let alpha_record = record(
        alpha_ref.clone(),
        1,
        vec![
            fact(
                "maze.visited.v1",
                "maze.navigation",
                "Mark each visited cell before moving.",
                &alpha_visit.id,
            ),
            fact(
                "maze.stairs.v1",
                "maze.route",
                "Use the stairs beside the eastern tower.",
                &alpha_stairs.id,
            ),
        ],
        &[alpha_visit.clone(), alpha_stairs.clone()],
    );
    store.publish_project_memory(&alpha_record).unwrap();

    let beta = profile(&store, "maze.retrieval.beta");
    let beta_ref = format!("{}@{}", beta.id, beta.version);
    let beta_episode = episode(&store, &beta, "beta_tower");
    let beta_record = record(
        beta_ref,
        1,
        vec![fact(
            "maze.watchtower.v1",
            "maze.landmark",
            "Watchtower marks the northern route.",
            &beta_episode.id,
        )],
        &[beta_episode],
    );
    store.publish_project_memory(&beta_record).unwrap();

    let sources = BTreeMap::from([
        ("alpha_visit", alpha_visit.id.clone()),
        ("alpha_stairs", alpha_stairs.id.clone()),
    ]);
    let mut true_positives = 0usize;
    let mut retrieved_count = 0usize;
    let mut relevant_count = 0usize;
    let mut alternate_wording_misses = 0usize;
    for case in &corpus.cases {
        if let Some(source_key) = &case.revoke_before {
            store
                .revoke_episodic_memory(
                    sources.get(source_key.as_str()).unwrap(),
                    "held-out retrieval revocation case",
                )
                .unwrap();
        }
        let hits = store
            .search_project_memories(&case.query, &case.project_refs, 3)
            .unwrap();
        let actual = claim_ids(&hits);
        let expected = case
            .expected_claim_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let correct = actual.intersection(&expected).count();
        true_positives += correct;
        retrieved_count += actual.len();
        relevant_count += expected.len();
        assert!(
            actual.is_subset(&expected),
            "retrieval corpus case {} returned unexpected claims: {actual:?}",
            case.id
        );
        if case.id == "alternate_wording_miss" && actual.is_empty() {
            alternate_wording_misses += 1;
        }
    }
    assert_eq!(alternate_wording_misses, 1);
    assert_eq!(true_positives, 2);
    assert_eq!(retrieved_count, 2);
    assert_eq!(relevant_count, 3);
    let precision_at_three = true_positives as f64 / retrieved_count as f64;
    let recall_at_three = true_positives as f64 / relevant_count as f64;
    println!(
        "project memory lexical corpus v1: cases={}, precision@3={precision_at_three:.3}, recall@3={recall_at_three:.3}, alternate_wording_misses={alternate_wording_misses}",
        corpus.cases.len()
    );

    store
        .event(
            &alpha_stairs.task_id,
            "late_source_mutation",
            "test",
            json!({"private":"changed source evidence"}),
        )
        .unwrap();
    assert!(store
        .search_project_memories("stairs", std::slice::from_ref(&alpha_ref), 3)
        .is_err());
}
