//! Bounded lexical retrieval over explicitly selected, published project memory.
//! Query matching is advisory; it neither verifies claims nor changes task scope.

use crate::{episodic_memory, project_memory::*, store::Store};
use anyhow::{ensure, Result};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const MAX_SEARCH_QUERY_BYTES: usize = 256;
pub const MAX_SEARCH_TERMS: usize = 16;
pub const MAX_SEARCH_PROJECTS: usize = 16;
pub const MAX_SEARCH_RESULTS: u32 = 100;

/// A relevance-ranked claim projection with the hashes and terminal status of
/// its selected evidence. Every claim remains untrusted context.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectMemorySearchHit {
    pub project_ref: String,
    pub project_profile_sha256: String,
    pub record_id: String,
    pub revision: u32,
    /// Integer lexical overlap count, not a probability or confidence score.
    pub matched_terms: Vec<String>,
    pub query_term_count: usize,
    pub claims: Vec<Value>,
    pub evidence: Vec<EvidenceRef>,
    pub episode_sources: Vec<EpisodeSourceSnapshot>,
    pub claims_untrusted: bool,
}

#[derive(Serialize)]
struct ClaimEnvelope<'a, T> {
    kind: &'static str,
    claim: &'a T,
}

struct CandidateClaim {
    value: Value,
    matched_terms: BTreeSet<String>,
    evidence_ids: Vec<String>,
}

pub(crate) fn search(
    db: &Connection,
    query: &str,
    project_refs: &[String],
    limit: u32,
) -> Result<Vec<ProjectMemorySearchHit>> {
    ensure!(
        !query.is_empty() && query.len() <= MAX_SEARCH_QUERY_BYTES,
        "Project memory search query is empty or exceeds its byte bound"
    );
    ensure!(
        !project_refs.is_empty() && project_refs.len() <= MAX_SEARCH_PROJECTS,
        "Project memory search requires a bounded set of explicit project profiles"
    );
    ensure!(
        (1..=MAX_SEARCH_RESULTS).contains(&limit),
        "Project memory search result limit is outside its bound"
    );
    let terms = tokenize(query);
    ensure!(
        !terms.is_empty() && terms.len() <= MAX_SEARCH_TERMS,
        "Project memory query must contain between one and sixteen searchable terms"
    );
    let unique_refs = project_refs.iter().collect::<BTreeSet<_>>();
    ensure!(
        unique_refs.len() == project_refs.len(),
        "Project memory search contains a duplicate project profile"
    );

    let mut hits = Vec::new();
    for project_ref in project_refs {
        crate::projects::Selection::parse(project_ref)?;
        let memories = Store::project_memories_from(db, project_ref)?;
        let Some(stored) = memories.into_iter().last() else {
            continue;
        };
        let record = &stored.record;
        let mut candidates = Vec::new();

        for fact in &record.facts {
            let text = format!("{} {} {}", fact.subject, fact.predicate, fact.value);
            let found = matching_terms(&terms, &tokenize(&text));
            if !found.is_empty() {
                candidates.push(CandidateClaim {
                    value: serde_json::to_value(ClaimEnvelope {
                        kind: "fact",
                        claim: fact,
                    })?,
                    matched_terms: found.into_iter().collect(),
                    evidence_ids: fact.evidence.clone(),
                });
            }
        }
        for relation in &record.relations {
            let text = format!(
                "{} {} {}",
                relation.source, relation.predicate, relation.target
            );
            let found = matching_terms(&terms, &tokenize(&text));
            if !found.is_empty() {
                candidates.push(CandidateClaim {
                    value: serde_json::to_value(ClaimEnvelope {
                        kind: "relation",
                        claim: relation,
                    })?,
                    matched_terms: found.into_iter().collect(),
                    evidence_ids: relation.evidence.clone(),
                });
            }
        }
        for constraint in &record.constraints {
            let operator = serde_json::to_string(&constraint.operator)?;
            let text = format!(
                "{} {} {} {}",
                constraint.subject, constraint.predicate, operator, constraint.value
            );
            let found = matching_terms(&terms, &tokenize(&text));
            if !found.is_empty() {
                candidates.push(CandidateClaim {
                    value: serde_json::to_value(ClaimEnvelope {
                        kind: "constraint",
                        claim: constraint,
                    })?,
                    matched_terms: found.into_iter().collect(),
                    evidence_ids: constraint.evidence.clone(),
                });
            }
        }

        if candidates.is_empty() {
            continue;
        }
        let candidate_evidence_ids = candidates
            .iter()
            .flat_map(|claim| claim.evidence_ids.iter().cloned())
            .collect::<BTreeSet<_>>();
        let mut candidate_record = record.clone();
        candidate_record
            .evidence
            .retain(|evidence| candidate_evidence_ids.contains(&evidence.id));
        let revoked_episode_ids = episodic_memory::project_memory_episode_revocations(
            db,
            &candidate_record,
            &stored.provenance.project_profile_sha256,
        )?;
        let candidates = candidates
            .into_iter()
            .filter(|claim| {
                !claim
                    .evidence_ids
                    .iter()
                    .any(|id| revoked_episode_ids.contains(id))
            })
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            continue;
        }
        let mut matched_terms = BTreeSet::new();
        let mut evidence_ids = BTreeSet::new();
        let mut claims = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            matched_terms.extend(candidate.matched_terms);
            evidence_ids.extend(candidate.evidence_ids);
            claims.push(candidate.value);
        }
        let evidence = record
            .evidence
            .iter()
            .filter(|item| evidence_ids.contains(&item.id))
            .cloned()
            .collect::<Vec<_>>();
        let mut episode_sources = Vec::new();
        for item in &evidence {
            if item.kind == EvidenceKind::EpisodicMemory && !revoked_episode_ids.contains(&item.id)
            {
                episode_sources.push(episodic_memory::project_memory_episode_source(
                    db, &item.id,
                )?);
            }
        }
        matched_terms.retain(|term| terms.contains(term));
        hits.push(ProjectMemorySearchHit {
            project_ref: record.project_ref.clone(),
            project_profile_sha256: stored.provenance.project_profile_sha256,
            record_id: record.id.clone(),
            revision: record.revision,
            matched_terms: matched_terms.into_iter().collect(),
            query_term_count: terms.len(),
            claims,
            evidence,
            episode_sources,
            claims_untrusted: true,
        });
    }

    hits.sort_by(|left, right| {
        right
            .matched_terms
            .len()
            .cmp(&left.matched_terms.len())
            .then_with(|| left.project_ref.cmp(&right.project_ref))
            .then_with(|| right.revision.cmp(&left.revision))
            .then_with(|| left.record_id.cmp(&right.record_id))
    });
    hits.truncate(limit as usize);
    Ok(hits)
}

pub(crate) fn tokenize(text: &str) -> BTreeSet<String> {
    let mut terms = BTreeSet::new();
    let mut current = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() {
            for lower in character.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            if (2..=40).contains(&current.len()) {
                terms.insert(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if (2..=40).contains(&current.len()) {
        terms.insert(current);
    }
    terms
}

pub(crate) fn matching_terms(query: &BTreeSet<String>, text: &BTreeSet<String>) -> Vec<String> {
    query.intersection(text).cloned().collect()
}
