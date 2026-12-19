//! Bounded public GitHub repository discovery for recorded capability gaps.
//!
//! Discovery results are untrusted metadata suggestions only. Curators can
//! complete a separate hash-pinned proposal, then explicitly finalize it into
//! the existing reviewed catalog format. This module never downloads sources or
//! bypasses the catalog's acquisition and training approval boundaries.

use crate::evolution::acquisition;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    future::Future,
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    pin::Pin,
    time::Duration,
};

const GITHUB_SEARCH_ENDPOINT: &str = "https://api.github.com/search/repositories";
const USER_AGENT: &str = "cognitive-fabric-public-source-discovery/1";
const MAX_CAPABILITY_BYTES: usize = 128;
const MAX_LICENSES: usize = 4;
const MAX_RESULTS: usize = 20;
const MAX_RESPONSE_BYTES: usize = 128 * 1024;
const MAX_TOTAL_RESPONSE_BYTES: usize = 512 * 1024;
const MAX_DRAFT_BYTES: usize = 512 * 1024;
const MAX_README_BYTES: usize = 48 * 1024;
const MAX_README_METADATA_BYTES: usize = 96 * 1024;
const MAX_LICENSE_BYTES: usize = 16 * 1024;
const MAX_CONTENT_SNAPSHOTS: usize = 3;
const MAX_SNAPSHOT_ATTEMPTS: usize = 6;
const MAX_TOTAL_SNAPSHOT_BYTES: usize =
    MAX_CONTENT_SNAPSHOTS * (MAX_README_BYTES + MAX_LICENSE_BYTES);
const MAX_RETAINED_PUBLIC_DISCOVERY_DRAFTS: usize = 128;
const MAX_RETAINED_PUBLIC_DISCOVERY_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DESCRIPTION_BYTES: usize = 512;
const DISCOVERY_DEADLINE: Duration = Duration::from_secs(8);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

const KNOWN_SPDX_IDS: &[&str] = &[
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "CC-BY-4.0",
    "ISC",
    "MIT",
];

/// A caller-controlled resource bound and permissive-license allowlist.
///
/// The allowlist only filters metadata returned by GitHub; it is not legal
/// verification and must not be used as acquisition approval.
#[derive(Clone, Debug)]
pub struct DiscoveryPolicy {
    pub allowed_spdx_ids: Vec<String>,
    pub max_results: usize,
}

impl DiscoveryPolicy {
    pub fn validate(&self) -> Result<Vec<&'static str>> {
        ensure!(
            !self.allowed_spdx_ids.is_empty() && self.allowed_spdx_ids.len() <= MAX_LICENSES,
            "Public discovery requires 1..=4 explicit SPDX licenses"
        );
        ensure!(
            (1..=MAX_RESULTS).contains(&self.max_results),
            "Public discovery result limit must be 1..=20"
        );
        let mut unique = BTreeSet::new();
        self.allowed_spdx_ids
            .iter()
            .map(|license| {
                ensure!(
                    unique.insert(license.as_str()),
                    "Public discovery license allowlist contains duplicates"
                );
                KNOWN_SPDX_IDS
                    .iter()
                    .copied()
                    .find(|known| *known == license)
                    .ok_or_else(|| anyhow::anyhow!("Unsupported public-discovery SPDX license"))
            })
            .collect()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublicRepositorySuggestion {
    pub repository: String,
    pub url: String,
    pub license_spdx_id: String,
    pub default_branch: String,
    pub description: Option<String>,
    pub language: Option<String>,
    pub stars: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublicSourceDiscoveryDraft {
    pub format_version: u16,
    pub provider: String,
    pub capability: String,
    pub query_terms: String,
    pub allowed_spdx_ids: Vec<String>,
    pub suggestions: Vec<PublicRepositorySuggestion>,
    /// Optional immutable-commit README/license snapshots fetched for curation.
    /// Their presence does not attest licensing or approve acquisition.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content_snapshots: Vec<PublicRepositoryContentSnapshot>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub content_request_count: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub source_content_bytes: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skipped_snapshot_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_event_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_checksum: Option<String>,
    pub response_bytes: usize,
    pub request_count: usize,
    pub result_sha256: String,
    pub network_used: bool,
    pub untrusted_data: bool,
    pub acquisition_approved: bool,
    pub catalog_created: bool,
    pub candidate_created: bool,
    pub permissions_granted: bool,
}

/// Bounded, exact-byte source previews pinned to a Git commit. All fields are
/// untrusted and remain in the private discovery draft until reviewed.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublicRepositoryContentSnapshot {
    pub repository: String,
    pub commit_sha: String,
    pub license_spdx_id: String,
    pub readme_endpoint: String,
    pub readme_sha256: String,
    pub readme_content: String,
    pub license_endpoint: String,
    pub license_sha256: String,
    pub license_content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readme_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_readme_url: Option<String>,
}

#[derive(Debug)]
struct SnapshotIntegrityError(String);

impl std::fmt::Display for SnapshotIntegrityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SnapshotIntegrityError {}

/// A curator-editable bridge from untrusted repository metadata to the
/// existing reviewed catalog contract. It is intentionally not a catalog:
/// content URLs, hashes, source/license attestations, split assignments, and
/// all authority flags remain unset until a separate reviewed finalization.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PublicCatalogProposal {
    pub proposal_format: String,
    pub format_version: u16,
    pub draft_sha256: String,
    pub draft_result_sha256: String,
    pub capability: String,
    pub review_status: String,
    pub suggestions: Vec<PublicCatalogProposalSuggestion>,
    pub authority: PublicCatalogProposalAuthority,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PublicCatalogProposalSuggestion {
    pub repository: String,
    pub repository_url: String,
    pub default_branch: String,
    pub discovered_license_spdx_id: String,
    pub description: Option<String>,
    pub selected: bool,
    pub catalog_entry: PublicCatalogProposalEntry,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PublicCatalogProposalEntry {
    pub id: Option<String>,
    pub url: Option<String>,
    pub sha256: Option<String>,
    pub source: Option<String>,
    pub license: Option<String>,
    pub capabilities: Vec<String>,
    pub priority: u32,
    pub split: Option<acquisition::SourceSplit>,
    pub repository_family_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PublicCatalogProposalAuthority {
    pub catalog_reviewed: bool,
    pub automatic_acquisition_approved: bool,
    pub automatic_training_approved: bool,
}

/// Test seam for deterministic API responses. Production uses a fixed-host
/// HTTPS implementation; this trait intentionally accepts no caller URL.
pub trait RepositorySearchTransport: Send + Sync {
    fn search<'a>(
        &'a self,
        query: &'a str,
        per_page: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + Send + 'a>>;
}

/// Fetch an untrusted repository snapshot using the same fixed-host,
/// hash-pinned network policy as search. Implementations must not follow
/// redirects or accept caller-controlled hostnames.
pub trait RepositorySnapshotTransport: Send + Sync {
    fn snapshot<'a>(
        &'a self,
        suggestion: &'a PublicRepositorySuggestion,
        deadline: tokio::time::Instant,
    ) -> Pin<Box<dyn Future<Output = Result<PublicRepositoryContentSnapshot>> + Send + 'a>>;
}

struct GitHubSearchTransport {
    client: reqwest::Client,
}

impl GitHubSearchTransport {
    fn new(addresses: &[std::net::SocketAddr], remaining: Duration) -> Result<Self> {
        ensure!(
            !addresses.is_empty() && !remaining.is_zero(),
            "Public discovery has no remaining network budget"
        );
        let timeout = REQUEST_TIMEOUT.min(remaining);
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .no_zstd()
            .connect_timeout(timeout)
            .timeout(timeout)
            .resolve_to_addrs("api.github.com", addresses)
            .user_agent(USER_AGENT)
            .build()
            .context("Build fixed-host public discovery client")?;
        Ok(Self { client })
    }
}

impl RepositorySearchTransport for GitHubSearchTransport {
    fn search<'a>(
        &'a self,
        query: &'a str,
        per_page: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + Send + 'a>> {
        Box::pin(async move {
            let url = reqwest::Url::parse_with_params(
                GITHUB_SEARCH_ENDPOINT,
                &[
                    ("q", query),
                    ("sort", "updated"),
                    ("order", "desc"),
                    ("per_page", &per_page.to_string()),
                ],
            )?;
            ensure!(
                url.host_str() == Some("api.github.com")
                    && url.scheme() == "https"
                    && url.path() == "/search/repositories",
                "Public discovery endpoint changed unexpectedly"
            );
            let mut response = self
                .client
                .get(url)
                .header("Accept", "application/vnd.github+json")
                .header(reqwest::header::ACCEPT_ENCODING, "identity")
                .header("X-GitHub-Api-Version", "2022-11-28")
                .send()
                .await
                .context("Request public repository suggestions")?;
            ensure!(
                response.status().is_success(),
                "Public repository search returned HTTP {}",
                response.status().as_u16()
            );
            if let Some(length) = response.content_length() {
                ensure!(
                    length <= MAX_RESPONSE_BYTES as u64,
                    "Public repository search response exceeds its byte bound"
                );
            }
            let mut bytes = Vec::new();
            while let Some(chunk) = response.chunk().await? {
                ensure!(
                    bytes.len().saturating_add(chunk.len()) <= MAX_RESPONSE_BYTES,
                    "Public repository search response exceeds its byte bound"
                );
                bytes.extend_from_slice(&chunk);
            }
            Ok(bytes)
        })
    }
}

impl RepositorySnapshotTransport for GitHubSearchTransport {
    fn snapshot<'a>(
        &'a self,
        suggestion: &'a PublicRepositorySuggestion,
        deadline: tokio::time::Instant,
    ) -> Pin<Box<dyn Future<Output = Result<PublicRepositoryContentSnapshot>> + Send + 'a>> {
        Box::pin(async move { self.fetch_snapshot(suggestion, deadline).await })
    }
}

impl GitHubSearchTransport {
    async fn fetch_snapshot(
        &self,
        suggestion: &PublicRepositorySuggestion,
        deadline: tokio::time::Instant,
    ) -> Result<PublicRepositoryContentSnapshot> {
        if !(valid_repository_name(&suggestion.repository)
            && valid_branch(&suggestion.default_branch)
            && KNOWN_SPDX_IDS.contains(&suggestion.license_spdx_id.as_str()))
        {
            return Err(SnapshotIntegrityError(
                "Public repository snapshot has invalid discovery metadata".into(),
            )
            .into());
        }
        let commit_url = github_repository_url(
            &suggestion.repository,
            &["commits", suggestion.default_branch.as_str()],
            None,
        )?;
        let commit_bytes = self
            .get_bounded(
                &commit_url,
                "application/vnd.github+json",
                32 * 1024,
                deadline,
            )
            .await?;
        let commit_value =
            crate::strict_json::value(&commit_bytes, 32 * 1024).map_err(|error| {
                SnapshotIntegrityError(format!("GitHub commit response is invalid JSON: {error}"))
            })?;
        let commit_sha = commit_value
            .get("sha")
            .and_then(serde_json::Value::as_str)
            .filter(|value| valid_git_sha(value))
            .ok_or_else(|| {
                SnapshotIntegrityError("GitHub commit response has no valid immutable SHA".into())
            })?
            .to_owned();

        let readme_url =
            github_repository_url(&suggestion.repository, &["readme"], Some(&commit_sha))?;
        let readme_meta_bytes = self
            .get_bounded(
                &readme_url,
                "application/vnd.github+json",
                MAX_README_METADATA_BYTES,
                deadline,
            )
            .await?;
        let readme_meta_value =
            crate::strict_json::value(&readme_meta_bytes, MAX_README_METADATA_BYTES).map_err(
                |error| {
                    SnapshotIntegrityError(format!(
                        "GitHub README metadata response is invalid JSON: {error}"
                    ))
                },
            )?;
        let readme_path = readme_meta_value
            .get("path")
            .and_then(serde_json::Value::as_str)
            .filter(|path| valid_readme_path(path))
            .ok_or_else(|| {
                SnapshotIntegrityError(
                    "GitHub README metadata response has no valid relative path".into(),
                )
            })?
            .to_owned();
        let raw_readme_url =
            build_raw_readme_url(&suggestion.repository, &commit_sha, &readme_path).map_err(
                |error| {
                    SnapshotIntegrityError(format!("GitHub raw README URL is invalid: {error}"))
                },
            )?;

        let readme_bytes = self
            .get_bounded(
                &readme_url,
                "application/vnd.github.raw+json",
                MAX_README_BYTES,
                deadline,
            )
            .await?;
        let license_url =
            github_repository_url(&suggestion.repository, &["license"], Some(&commit_sha))?;
        let license_bytes = self
            .get_bounded(
                &license_url,
                "application/vnd.github.raw+json",
                MAX_LICENSE_BYTES,
                deadline,
            )
            .await?;
        let readme_content = validate_public_text(&readme_bytes, MAX_README_BYTES, "README")?;
        let license_content = validate_public_text(&license_bytes, MAX_LICENSE_BYTES, "license")?;

        Ok(PublicRepositoryContentSnapshot {
            repository: suggestion.repository.clone(),
            commit_sha,
            license_spdx_id: suggestion.license_spdx_id.clone(),
            readme_endpoint: readme_url.to_string(),
            readme_sha256: format!("{:x}", Sha256::digest(&readme_bytes)),
            readme_content,
            license_endpoint: license_url.to_string(),
            license_sha256: format!("{:x}", Sha256::digest(&license_bytes)),
            license_content,
            readme_path: Some(readme_path),
            raw_readme_url: Some(raw_readme_url),
        })
    }

    async fn get_bounded(
        &self,
        url: &reqwest::Url,
        accept: &str,
        maximum: usize,
        deadline: tokio::time::Instant,
    ) -> Result<Vec<u8>> {
        ensure!(
            url.scheme() == "https" && url.host_str() == Some("api.github.com"),
            "Public repository content endpoint escaped the fixed API host"
        );
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        ensure!(
            !remaining.is_zero(),
            "Public content request deadline exhausted"
        );
        let timeout = REQUEST_TIMEOUT.min(remaining);
        let request = self
            .client
            .get(url.clone())
            .header("Accept", accept)
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .header("X-GitHub-Api-Version", "2022-11-28");
        let mut response = tokio::time::timeout(timeout, request.send())
            .await
            .context("Public content request deadline exhausted")?
            .context("Request pinned public repository content")?;
        ensure!(
            response.status().is_success(),
            "Public repository content returned HTTP {}",
            response.status().as_u16()
        );
        if let Some(length) = response.content_length() {
            ensure!(
                length <= maximum as u64,
                "Public repository content exceeds its byte bound"
            );
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = tokio::time::timeout_at(deadline, response.chunk())
            .await
            .context("Public content streaming deadline exhausted")??
        {
            ensure!(
                bytes.len().saturating_add(chunk.len()) <= maximum,
                "Public repository content exceeds its byte bound"
            );
            bytes.extend_from_slice(&chunk);
        }
        ensure!(!bytes.is_empty(), "Public repository content is empty");
        Ok(bytes)
    }
}

/// Search the fixed public GitHub repository endpoint and return an untrusted
/// suggestion draft. Caller input can name a capability and license IDs only;
/// it cannot choose hosts, paths, request headers, or response URLs.
pub async fn discover_public_repositories(
    capability: &str,
    policy: &DiscoveryPolicy,
) -> Result<PublicSourceDiscoveryDraft> {
    let deadline = tokio::time::Instant::now() + DISCOVERY_DEADLINE;
    let addresses =
        crate::evolution::acquisition::resolve_public_addresses("api.github.com", deadline).await?;
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let transport = GitHubSearchTransport::new(&addresses, remaining)?;
    discover_until(capability, policy, &transport, deadline).await
}

/// Discover repository metadata and fetch a small number of untrusted source
/// previews at immutable commits. The snapshots remain draft material: this
/// function does not index content, create an approved catalog, or enqueue
/// training.
pub async fn discover_public_sources_for_curation(
    capability: &str,
    policy: &DiscoveryPolicy,
) -> Result<PublicSourceDiscoveryDraft> {
    let deadline = tokio::time::Instant::now() + DISCOVERY_DEADLINE;
    let addresses =
        crate::evolution::acquisition::resolve_public_addresses("api.github.com", deadline).await?;
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let transport = GitHubSearchTransport::new(&addresses, remaining)?;
    discover_sources_with_transport(capability, policy, &transport, deadline).await
}

/// Discover and snapshot public sources only for an exact currently recorded
/// capability gap. The source and license bytes remain untrusted draft content;
/// a curator must still authorize acquisition and training separately.
pub async fn discover_public_sources_for_gap(
    store: &crate::store::Store,
    task: &str,
    capability: &str,
    policy: &DiscoveryPolicy,
) -> Result<PublicSourceDiscoveryDraft> {
    let gap = crate::gaps::prepare_for_evolution(store, task, capability)?;
    ensure!(
        !gap.available_now,
        "Capability is already available; reuse it before public source discovery"
    );
    let mut draft = discover_public_sources_for_curation(capability, policy).await?;
    attach_current_gap_pins(store, task, capability, gap, &mut draft)?;
    Ok(draft)
}

/// Discover at most one previously unseen current capability gap and retain
/// its hash-pinned, untrusted source draft below a private output root. This
/// is suitable for a bounded Evolution worker tick: repeated ticks skip exact
/// drafts and continue to older eligible gaps without acquiring sources or
/// granting training authority.
pub async fn discover_recent_public_gap_sources_once(
    store: &crate::store::Store,
    output_root: &Path,
    policy: &DiscoveryPolicy,
    scan_limit: usize,
) -> Result<Value> {
    let pins = crate::gaps::recent_capability_gap_pins(store, scan_limit)?;
    prepare_public_discovery_root(output_root)?;
    let Some(_directory_lock) = PublicDiscoveryDirectoryLock::try_acquire(output_root)? else {
        return Ok(json!({
            "scanned": pins.len(),
            "created": false,
            "busy": true,
            "network_used": false,
            "acquisition_approved": false,
            "training_approved": false,
        }));
    };
    let (selected, already_retained, skipped) =
        next_unretained_gap_draft(store, output_root, policy, &pins)?;
    let Some((pin, output)) = selected else {
        return Ok(json!({
            "scanned": pins.len(),
            "already_retained": already_retained,
            "skipped": skipped,
            "created": false,
            "idle": true,
            "network_used": false,
            "acquisition_approved": false,
            "training_approved": false,
        }));
    };

    let deadline = tokio::time::Instant::now() + DISCOVERY_DEADLINE;
    let addresses =
        crate::evolution::acquisition::resolve_public_addresses("api.github.com", deadline).await?;
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let transport = GitHubSearchTransport::new(&addresses, remaining)?;
    let draft = discover_sources_for_gap_with_transport(
        store,
        &pin.task_id,
        &pin.capability,
        policy,
        &transport,
        deadline,
    )
    .await?;
    let draft_sha256 = write_draft_new(&output, &draft)?;
    Ok(json!({
        "scanned": pins.len(),
        "already_retained": already_retained,
        "skipped": skipped,
        "created": true,
        "idle": false,
        "task_id": pin.task_id,
        "capability": pin.capability,
        "gap_event_id": pin.gap_event_id,
        "gap_checksum": pin.gap_checksum,
        "draft_sha256": draft_sha256,
        "output": output,
        "network_used": true,
        "acquisition_approved": false,
        "training_approved": false,
    }))
}

/// Deterministic transport seam for continuous public-gap discovery fixtures.
pub async fn discover_recent_gap_sources_once_with_transport<T>(
    store: &crate::store::Store,
    output_root: &Path,
    policy: &DiscoveryPolicy,
    scan_limit: usize,
    transport: &T,
    deadline: tokio::time::Instant,
) -> Result<Value>
where
    T: RepositorySearchTransport + RepositorySnapshotTransport,
{
    let pins = crate::gaps::recent_capability_gap_pins(store, scan_limit)?;
    prepare_public_discovery_root(output_root)?;
    let Some(_directory_lock) = PublicDiscoveryDirectoryLock::try_acquire(output_root)? else {
        return Ok(json!({
            "scanned": pins.len(),
            "created": false,
            "busy": true,
            "network_used": false,
            "acquisition_approved": false,
            "training_approved": false,
        }));
    };
    let (selected, already_retained, skipped) =
        next_unretained_gap_draft(store, output_root, policy, &pins)?;
    let Some((pin, output)) = selected else {
        return Ok(json!({
            "scanned": pins.len(),
            "already_retained": already_retained,
            "skipped": skipped,
            "created": false,
            "idle": true,
            "network_used": false,
            "acquisition_approved": false,
            "training_approved": false,
        }));
    };
    let draft = discover_sources_for_gap_with_transport(
        store,
        &pin.task_id,
        &pin.capability,
        policy,
        transport,
        deadline,
    )
    .await?;
    let draft_sha256 = write_draft_new(&output, &draft)?;
    Ok(json!({
        "scanned": pins.len(),
        "already_retained": already_retained,
        "skipped": skipped,
        "created": true,
        "idle": false,
        "task_id": pin.task_id,
        "capability": pin.capability,
        "gap_event_id": pin.gap_event_id,
        "gap_checksum": pin.gap_checksum,
        "draft_sha256": draft_sha256,
        "output": output,
        "network_used": true,
        "acquisition_approved": false,
        "training_approved": false,
    }))
}

fn prepare_public_discovery_root(root: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    match fs::symlink_metadata(root) {
        Ok(metadata) => ensure!(
            metadata.is_dir()
                && !metadata.file_type().is_symlink()
                && metadata.uid() == unsafe { libc::geteuid() },
            "Public discovery output root must be a real directory owned by this user"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::DirBuilder::new().mode(0o700).create(root)?;
        }
        Err(error) => return Err(error.into()),
    }
    fs::set_permissions(root, fs::Permissions::from_mode(0o700))?;
    let metadata = fs::symlink_metadata(root)?;
    ensure!(
        metadata.is_dir()
            && !metadata.file_type().is_symlink()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.permissions().mode() & 0o077 == 0,
        "Public discovery output root must be owned and private"
    );
    Ok(())
}

struct PublicDiscoveryDirectoryLock(fs::File);

impl PublicDiscoveryDirectoryLock {
    fn try_acquire(root: &Path) -> Result<Option<Self>> {
        use std::os::{
            fd::AsRawFd,
            unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        };

        let path = root.join(".worker.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file()
                && metadata.uid() == unsafe { libc::geteuid() }
                && metadata.permissions().mode() & 0o077 == 0,
            "Public discovery lock must be a private file owned by this user"
        );
        let result = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if result == 0 {
            return Ok(Some(Self(file)));
        }
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::WouldBlock {
            return Ok(None);
        }
        Err(error.into())
    }
}

impl Drop for PublicDiscoveryDirectoryLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

type NextUnretainedGapDraft = (
    Option<(crate::gaps::CapabilityGapPin, std::path::PathBuf)>,
    usize,
    usize,
);

fn next_unretained_gap_draft(
    store: &crate::store::Store,
    output_root: &Path,
    policy: &DiscoveryPolicy,
    pins: &[crate::gaps::CapabilityGapPin],
) -> Result<NextUnretainedGapDraft> {
    policy.validate()?;
    let mut already_retained = 0usize;
    let mut skipped = 0usize;
    for pin in pins {
        let current = crate::gaps::prepare_for_evolution(store, &pin.task_id, &pin.capability)?;
        if current.available_now
            || current.gap_event_id != pin.gap_event_id
            || current.gap_checksum != pin.gap_checksum
        {
            skipped += 1;
            continue;
        }
        let output = public_discovery_draft_path(output_root, pin, policy)?;
        match fs::symlink_metadata(&output) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_file() && !metadata.file_type().is_symlink(),
                    "Existing public discovery draft must be a regular file"
                );
                let bytes = crate::security::read_regular_bytes(&output, MAX_DRAFT_BYTES)?;
                let draft = verify_draft_bytes(&bytes)
                    .context("Retained public discovery draft failed integrity validation")?;
                ensure!(
                    draft.task_id.as_deref() == Some(pin.task_id.as_str())
                        && draft.capability == pin.capability
                        && draft.gap_event_id == Some(pin.gap_event_id)
                        && draft.gap_checksum.as_deref() == Some(pin.gap_checksum.as_str())
                        && draft.allowed_spdx_ids == policy.allowed_spdx_ids,
                    "Retained public discovery draft does not match its exact gap and policy"
                );
                already_retained += 1;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                ensure_public_discovery_quota(output_root)?;
                return Ok((Some((pin.clone(), output)), already_retained, skipped));
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok((None, already_retained, skipped))
}

fn public_discovery_draft_path(
    output_root: &Path,
    pin: &crate::gaps::CapabilityGapPin,
    policy: &DiscoveryPolicy,
) -> Result<std::path::PathBuf> {
    let identity = serde_json::to_vec(&json!({
        "task_id":pin.task_id,
        "capability":pin.capability,
        "gap_event_id":pin.gap_event_id,
        "gap_checksum":pin.gap_checksum,
        "allowed_spdx_ids":policy.allowed_spdx_ids,
        "max_results":policy.max_results,
    }))?;
    let name = format!(
        "gap-{}.json",
        &format!("{:x}", Sha256::digest(identity))[..32]
    );
    Ok(output_root.join(name))
}

/// Index the next retained, exact-gap README draft that is not already
/// retrievable under the requested skill. The private directory lock makes
/// this an idempotent crash-recovery step for the continuous worker.
pub fn index_pending_public_gap_draft_once(
    store: &crate::store::Store,
    output_root: &Path,
    skill: &str,
    policy: &DiscoveryPolicy,
    scan_limit: usize,
    acquisition_approved: bool,
) -> Result<Value> {
    if !acquisition_approved {
        anyhow::bail!("Public discovery indexing requires explicit acquisition approval")
    }
    policy.validate()?;
    let pins = crate::gaps::recent_capability_gap_pins(store, scan_limit)?;
    prepare_public_discovery_root(output_root)?;
    let Some(_directory_lock) = PublicDiscoveryDirectoryLock::try_acquire(output_root)? else {
        return Ok(json!({
            "indexed":false,
            "busy":true,
            "network_used":false,
            "training_job_created":false,
            "permissions_granted":false,
        }));
    };
    let mut skipped = 0usize;
    for pin in &pins {
        let current = crate::gaps::prepare_for_evolution(store, &pin.task_id, &pin.capability)?;
        if current.available_now
            || current.gap_event_id != pin.gap_event_id
            || current.gap_checksum != pin.gap_checksum
        {
            skipped += 1;
            continue;
        }
        let path = public_discovery_draft_path(output_root, pin, policy)?;
        let bytes = match fs::symlink_metadata(&path) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_file() && !metadata.file_type().is_symlink(),
                    "Retained public discovery draft must be a regular file"
                );
                crate::security::read_regular_bytes(&path, MAX_DRAFT_BYTES)?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                skipped += 1;
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let draft_sha256 = format!("{:x}", Sha256::digest(&bytes));
        let draft = verify_draft_bytes(&bytes)
            .context("Retained public discovery draft failed integrity validation")?;
        ensure!(
            draft.task_id.as_deref() == Some(pin.task_id.as_str())
                && draft.capability == pin.capability
                && draft.gap_event_id == Some(pin.gap_event_id)
                && draft.gap_checksum.as_deref() == Some(pin.gap_checksum.as_str())
                && draft.allowed_spdx_ids == policy.allowed_spdx_ids,
            "Retained public discovery draft does not match the current gap and policy"
        );
        let report = ingest_discovery_readmes_for_retrieval(
            store,
            skill,
            &path,
            &draft_sha256,
            &policy.allowed_spdx_ids,
            acquisition_approved,
        )?;
        if report["already_ingested"] == true {
            skipped += 1;
            continue;
        }
        return Ok(json!({
            "indexed":true,
            "skipped":skipped,
            "task_id":pin.task_id,
            "capability":pin.capability,
            "gap_event_id":pin.gap_event_id,
            "gap_checksum":pin.gap_checksum,
            "draft_sha256":draft_sha256,
            "retrieval":report,
            "network_used":false,
            "training_job_created":false,
            "candidate_created":false,
            "permissions_granted":false,
        }));
    }
    Ok(json!({
        "indexed":false,
        "skipped":skipped,
        "idle":true,
        "network_used":false,
        "training_job_created":false,
        "candidate_created":false,
        "permissions_granted":false,
    }))
}

fn ensure_public_discovery_quota(root: &Path) -> Result<()> {
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_name() == ".worker.lock" {
            continue;
        }
        let metadata = fs::symlink_metadata(entry.path())?;
        ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "Public discovery output root contains a non-file entry"
        );
        count = count.saturating_add(1);
        total_bytes = total_bytes.saturating_add(metadata.len());
        ensure!(
            count <= MAX_RETAINED_PUBLIC_DISCOVERY_DRAFTS
                && total_bytes <= MAX_RETAINED_PUBLIC_DISCOVERY_BYTES,
            "Public discovery draft retention quota is exhausted"
        );
    }
    ensure!(
        count < MAX_RETAINED_PUBLIC_DISCOVERY_DRAFTS
            && total_bytes.saturating_add(MAX_DRAFT_BYTES as u64)
                <= MAX_RETAINED_PUBLIC_DISCOVERY_BYTES,
        "Public discovery draft retention quota is exhausted"
    );
    Ok(())
}

/// Parse, hash-validate and return a canonical serialized discovery draft.
pub fn verify_draft_bytes(bytes: &[u8]) -> Result<PublicSourceDiscoveryDraft> {
    let value = crate::strict_json::value(bytes, MAX_DRAFT_BYTES)?;
    let draft: PublicSourceDiscoveryDraft =
        serde_json::from_value(value).context("Public discovery draft has an invalid schema")?;
    validate_draft(&draft)?;
    let mut canonical = serde_json::to_vec_pretty(&draft)?;
    canonical.push(b'\n');
    ensure!(
        canonical == bytes,
        "Public discovery draft bytes are not canonical"
    );
    Ok(draft)
}

/// Index the README snapshots from one exact public-gap discovery draft for
/// immediate retrieval. GitHub's SPDX field remains an unverified claim;
/// README text is always stored and retrieved as untrusted evidence. This
/// operation never creates an acquisition job, training episode, candidate,
/// or permission.
pub fn ingest_discovery_readmes_for_retrieval(
    store: &crate::store::Store,
    skill: &str,
    draft_path: &Path,
    expected_draft_sha256: &str,
    expected_allowed_spdx_ids: &[String],
    acquisition_approved: bool,
) -> Result<Value> {
    let bytes = crate::security::read_regular_bytes(draft_path, MAX_DRAFT_BYTES)?;
    ingest_discovery_readmes_bytes_for_retrieval(
        store,
        skill,
        &bytes,
        expected_draft_sha256,
        expected_allowed_spdx_ids,
        acquisition_approved,
    )
}

fn ingest_discovery_readmes_bytes_for_retrieval(
    store: &crate::store::Store,
    skill: &str,
    bytes: &[u8],
    expected_draft_sha256: &str,
    expected_allowed_spdx_ids: &[String],
    acquisition_approved: bool,
) -> Result<Value> {
    crate::security::authorize("human-cli", "knowledge.ingest")?;
    ensure!(
        acquisition_approved,
        "Public discovery retrieval ingestion requires explicit acquisition approval"
    );
    ensure!(
        acquisition::valid_sha256(expected_draft_sha256),
        "Public discovery draft SHA-256 pin is invalid"
    );
    ensure!(
        crate::registry::identifier(skill),
        "Public discovery retrieval skill identifier is invalid"
    );
    let actual_sha256 = sha256_bytes(bytes);
    ensure!(
        actual_sha256 == expected_draft_sha256,
        "Public discovery draft exact-byte hash mismatch"
    );
    let draft = verify_draft_bytes(bytes)?;
    ensure!(
        draft.allowed_spdx_ids == expected_allowed_spdx_ids,
        "Public discovery draft does not match the current SPDX allowlist"
    );
    ensure!(
        draft.format_version == 2 && !draft.content_snapshots.is_empty(),
        "Public discovery retrieval ingestion requires immutable README snapshots"
    );
    let task_id = draft
        .task_id
        .as_deref()
        .context("Public discovery draft is not bound to a current task gap")?;
    let gap_event_id = draft
        .gap_event_id
        .context("Public discovery draft is missing its exact gap event pin")?;
    let gap_checksum = draft
        .gap_checksum
        .as_deref()
        .context("Public discovery draft is missing its exact gap checksum pin")?;
    let policy = DiscoveryPolicy {
        allowed_spdx_ids: draft.allowed_spdx_ids.clone(),
        max_results: MAX_RESULTS,
    };
    let allowed_licenses = policy.validate()?;
    ensure!(
        draft
            .content_snapshots
            .iter()
            .all(|snapshot| { allowed_licenses.contains(&snapshot.license_spdx_id.as_str()) }),
        "Public discovery README license claim is outside the pinned SPDX allowlist"
    );

    let mut connection = store.lock()?;
    let transaction =
        connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    validate_current_gap_in_transaction(
        &transaction,
        task_id,
        &draft.capability,
        gap_event_id,
        gap_checksum,
    )?;
    let skills = crate::store::Store::skills_from(&transaction)?;
    ensure!(
        skills
            .iter()
            .any(|entry| entry.id == skill && entry.enabled),
        "Public discovery retrieval requires an existing enabled skill"
    );
    let available = crate::registry::provider(
        &skills,
        &crate::registry::snapshot_from(&transaction)?,
        &draft.capability,
    )
    .is_some();
    ensure!(
        !available,
        "Public discovery gap is already available; do not ingest for a stale gap"
    );

    let sources = draft
        .content_snapshots
        .iter()
        .map(|snapshot| {
            let suggestion = draft
                .suggestions
                .iter()
                .find(|suggestion| suggestion.repository == snapshot.repository)
                .context("README snapshot has no matching public repository suggestion")?;
            validate_snapshot(snapshot, suggestion)?;
            let readme_sha256 = sha256_bytes(snapshot.readme_content.as_bytes());
            let license = format!(
                "{} (unverified GitHub SPDX claim)",
                snapshot.license_spdx_id
            );
            let source = format!(
                "GitHub public discovery; repository={}; commit_sha={}; file=README; readme_endpoint={}; readme_sha256={}; draft_sha256={}; capability={}; github_spdx_claim={}; license_claim_verified=false; content_untrusted=true",
                snapshot.repository,
                snapshot.commit_sha,
                snapshot.readme_endpoint,
                readme_sha256,
                expected_draft_sha256,
                draft.capability,
                snapshot.license_spdx_id,
            );
            crate::security::validate_provenance(&source, &license)?;
            ensure!(
                snapshot.readme_content.len() <= MAX_README_BYTES
                    && source.len() <= 1000
                    && license.len() <= 128,
                "Public discovery README metadata exceeds knowledge-index bounds"
            );
            Ok((snapshot, readme_sha256, source, license))
        })
        .collect::<Result<Vec<_>>>()?;
    let source_records = sources
        .iter()
        .map(|(snapshot, readme_sha256, _, _)| {
            json!({
                "repository": snapshot.repository,
                "commit_sha": snapshot.commit_sha,
                "readme_sha256": readme_sha256,
                "github_spdx_claim": snapshot.license_spdx_id,
                "license_claim_verified": false,
                "content_untrusted": true
            })
        })
        .collect::<Vec<_>>();
    let audit_payload = json!({
        "format_version":1,
        "draft_sha256":expected_draft_sha256,
        "task_id":task_id,
        "capability":draft.capability,
        "gap_event_id":gap_event_id,
        "gap_checksum":gap_checksum,
        "skill_id":skill,
        "readme_sources":source_records,
        "acquisition_approved":true,
        "license_claims_verified":false,
        "content_untrusted":true,
        "training_job_created":false,
        "episode_created":false,
        "candidate_created":false,
        "permissions_granted":false
    });
    let audit_json = serde_json::to_string(&audit_payload)?;
    let already_ingested: bool = transaction.query_row(
        "SELECT EXISTS(SELECT 1 FROM events WHERE task_id=?1 AND kind='public_discovery_references_ingested' AND source='evolution' AND payload=?2)",
        rusqlite::params![task_id, audit_json],
        |row| row.get(0),
    )?;
    let mut added = 0usize;
    let mut duplicates = 0usize;
    if already_ingested {
        duplicates = sources.len();
    } else {
        for (snapshot, _, source, license) in &sources {
            let document = crate::store::Document {
                id: uuid::Uuid::new_v4().to_string(),
                skill_id: skill.to_owned(),
                title: format!("{} README", snapshot.repository),
                body: snapshot.readme_content.clone(),
                source: source.clone(),
                license: license.clone(),
            };
            let (associated, _) = crate::store::Store::add_document_tx(&transaction, &document)?;
            added += usize::from(associated);
            duplicates += usize::from(!associated);
        }
        transaction.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'public_discovery_references_ingested','evolution',?2,unixepoch())",
            rusqlite::params![task_id, audit_json],
        )?;
    }
    transaction.commit()?;
    Ok(json!({
        "format_version":1,
        "task_id":task_id,
        "capability":draft.capability,
        "gap_event_id":gap_event_id,
        "gap_checksum":gap_checksum,
        "skill":skill,
        "draft_sha256":expected_draft_sha256,
        "readme_snapshots":sources.len(),
        "added":added,
        "duplicates":duplicates,
        "already_ingested":already_ingested,
        "immediately_searchable":true,
        "license_claims_verified":false,
        "content_untrusted":true,
        "acquisition_approved":true,
        "training_job_created":false,
        "episode_created":false,
        "candidate_created":false,
        "permissions_granted":false
    }))
}

fn validate_current_gap_in_transaction(
    transaction: &rusqlite::Transaction<'_>,
    task_id: &str,
    capability: &str,
    expected_event_id: i64,
    expected_checksum: &str,
) -> Result<()> {
    uuid::Uuid::parse_str(task_id)?;
    ensure!(
        crate::registry::identifier(capability)
            && expected_event_id > 0
            && acquisition::valid_sha256(expected_checksum),
        "Public discovery exact gap pin is invalid"
    );
    let mut statement = transaction.prepare(
        "SELECT id,substr(payload,1,16001) FROM events WHERE task_id=?1 AND EXISTS(SELECT 1 FROM tasks WHERE id=?1) AND kind='capability_gap' AND source='praxis' ORDER BY id DESC LIMIT 65",
    )?;
    let rows = statement
        .query_map([task_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(statement);
    ensure!(
        rows.len() <= 64,
        "Capability gap history exceeds inspection limit"
    );
    let mut current = None;
    for (event_id, raw) in rows {
        ensure!(
            raw.len() <= 16_000,
            "Capability gap event exceeds inspection limit"
        );
        let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
        let missing = payload["missing"]
            .as_array()
            .context("Invalid capability gap event")?;
        ensure!(
            (1..=16).contains(&missing.len()),
            "Invalid capability gap capability count"
        );
        let mut unique = BTreeSet::new();
        for entry in missing {
            let missing_capability = entry.as_str().context("Invalid capability gap identity")?;
            ensure!(
                crate::registry::identifier(missing_capability)
                    && unique.insert(missing_capability),
                "Invalid or duplicate capability gap identity"
            );
        }
        if current.is_none() && unique.contains(capability) {
            current = Some((event_id, sha256_bytes(raw.as_bytes())));
        }
    }
    let (event_id, checksum) = current.context("No recorded gap for this task and capability")?;
    ensure!(
        event_id == expected_event_id && checksum == expected_checksum,
        "Public discovery draft no longer matches the exact current capability gap"
    );
    Ok(())
}

/// Deterministic gap-bound discovery seam for fixtures and higher-level
/// runtimes that share a bounded public-source transport.
pub async fn discover_sources_for_gap_with_transport<T>(
    store: &crate::store::Store,
    task: &str,
    capability: &str,
    policy: &DiscoveryPolicy,
    transport: &T,
    deadline: tokio::time::Instant,
) -> Result<PublicSourceDiscoveryDraft>
where
    T: RepositorySearchTransport + RepositorySnapshotTransport,
{
    let gap = crate::gaps::prepare_for_evolution(store, task, capability)?;
    ensure!(
        !gap.available_now,
        "Capability is already available; reuse it before public source discovery"
    );
    let mut draft =
        discover_sources_with_transport(capability, policy, transport, deadline).await?;
    attach_current_gap_pins(store, task, capability, gap, &mut draft)?;
    Ok(draft)
}

fn attach_current_gap_pins(
    store: &crate::store::Store,
    task: &str,
    capability: &str,
    gap: crate::gaps::Preparation,
    draft: &mut PublicSourceDiscoveryDraft,
) -> Result<()> {
    let current_gap = crate::gaps::prepare_for_evolution(store, task, capability)?;
    ensure!(
        !current_gap.available_now
            && current_gap.gap_event_id == gap.gap_event_id
            && current_gap.gap_checksum == gap.gap_checksum,
        "Recorded capability gap changed or became available during public source discovery"
    );
    draft.task_id = Some(task.to_owned());
    draft.gap_event_id = Some(gap.gap_event_id);
    draft.gap_checksum = Some(gap.gap_checksum);
    draft.result_sha256 = draft_digest(draft)?;
    validate_draft(draft)?;
    Ok(())
}

/// Deterministic transport seam used by fixtures and by higher-level runtimes
/// that need to share their own request budget.
pub async fn discover_with_transport<T: RepositorySearchTransport>(
    capability: &str,
    policy: &DiscoveryPolicy,
    transport: &T,
) -> Result<PublicSourceDiscoveryDraft> {
    discover_until(
        capability,
        policy,
        transport,
        tokio::time::Instant::now() + DISCOVERY_DEADLINE,
    )
    .await
}

/// Deterministic seam for testing metadata discovery and streamed source
/// snapshots without network access.
pub async fn discover_sources_with_transport<T>(
    capability: &str,
    policy: &DiscoveryPolicy,
    transport: &T,
    deadline: tokio::time::Instant,
) -> Result<PublicSourceDiscoveryDraft>
where
    T: RepositorySearchTransport + RepositorySnapshotTransport,
{
    let mut draft = discover_until(capability, policy, transport, deadline).await?;
    let mut snapshots = Vec::new();
    let mut content_bytes = 0usize;
    let mut skipped_snapshot_count = 0usize;
    for suggestion in draft.suggestions.iter().take(MAX_SNAPSHOT_ATTEMPTS) {
        if snapshots.len() == MAX_CONTENT_SNAPSHOTS || tokio::time::Instant::now() >= deadline {
            break;
        }
        let snapshot =
            match tokio::time::timeout_at(deadline, transport.snapshot(suggestion, deadline)).await
            {
                Ok(Ok(snapshot)) => snapshot,
                Ok(Err(error)) => {
                    if error.downcast_ref::<SnapshotIntegrityError>().is_some() {
                        return Err(error);
                    }
                    skipped_snapshot_count += 1;
                    continue;
                }
                Err(_elapsed) => break,
            };
        validate_snapshot(&snapshot, suggestion)?;
        let next_bytes = content_bytes
            .checked_add(snapshot.readme_content.len())
            .and_then(|total| total.checked_add(snapshot.license_content.len()))
            .context("Public source snapshot byte count overflow")?;
        if next_bytes > MAX_TOTAL_SNAPSHOT_BYTES {
            skipped_snapshot_count += 1;
            continue;
        }
        content_bytes = next_bytes;
        snapshots.push(snapshot);
    }
    ensure!(
        !snapshots.is_empty(),
        "Public discovery produced no repository content snapshots"
    );
    draft.format_version = 2;
    draft.content_request_count = snapshots
        .iter()
        .map(|snapshot| {
            if snapshot.raw_readme_url.is_some() {
                4
            } else {
                3
            }
        })
        .sum::<usize>()
        + skipped_snapshot_count;
    draft.source_content_bytes = content_bytes;
    draft.skipped_snapshot_count = skipped_snapshot_count;
    draft.content_snapshots = snapshots;
    draft.result_sha256 = draft_digest(&draft)?;
    validate_draft(&draft)?;
    Ok(draft)
}

async fn discover_until<T: RepositorySearchTransport>(
    capability: &str,
    policy: &DiscoveryPolicy,
    transport: &T,
    deadline: tokio::time::Instant,
) -> Result<PublicSourceDiscoveryDraft> {
    ensure!(
        crate::registry::identifier(capability) && capability.len() <= MAX_CAPABILITY_BYTES,
        "Public discovery requires a bounded registry capability identifier"
    );
    let licenses = policy.validate()?;
    let terms = capability
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|term| !term.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    ensure!(!terms.is_empty(), "Capability produced no search terms");

    let mut total_bytes = 0usize;
    let mut request_count = 0usize;
    let mut suggestions = Vec::new();
    let mut repositories = BTreeSet::new();
    for license in licenses {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        ensure!(
            !remaining.is_zero(),
            "Public source discovery deadline exhausted"
        );
        let query = format!("{terms} license:{license}");
        let bytes = tokio::time::timeout_at(deadline, transport.search(&query, policy.max_results))
            .await
            .context("Public source discovery deadline exhausted")??;
        request_count += 1;
        ensure!(
            bytes.len() <= MAX_RESPONSE_BYTES
                && total_bytes.saturating_add(bytes.len()) <= MAX_TOTAL_RESPONSE_BYTES,
            "Public discovery responses exceed their aggregate byte bound"
        );
        total_bytes += bytes.len();
        let mut page = parse_search_response(&bytes, license, policy.max_results)?;
        for suggestion in page.drain(..) {
            if repositories.insert(suggestion.repository.to_ascii_lowercase()) {
                suggestions.push(suggestion);
                if suggestions.len() == policy.max_results {
                    break;
                }
            }
        }
        if suggestions.len() == policy.max_results {
            break;
        }
    }
    ensure!(
        tokio::time::Instant::now() < deadline,
        "Public source discovery deadline exhausted"
    );
    ensure!(
        !suggestions.is_empty(),
        "Public repository search returned no usable licensed suggestions"
    );
    let mut draft = PublicSourceDiscoveryDraft {
        format_version: 1,
        provider: "github.public.repository_search".into(),
        capability: capability.to_owned(),
        query_terms: terms,
        allowed_spdx_ids: policy.allowed_spdx_ids.clone(),
        suggestions,
        content_snapshots: Vec::new(),
        content_request_count: 0,
        source_content_bytes: 0,
        skipped_snapshot_count: 0,
        task_id: None,
        gap_event_id: None,
        gap_checksum: None,
        response_bytes: total_bytes,
        request_count,
        result_sha256: String::new(),
        network_used: true,
        untrusted_data: true,
        acquisition_approved: false,
        catalog_created: false,
        candidate_created: false,
        permissions_granted: false,
    };
    draft.result_sha256 = draft_digest(&draft)?;
    Ok(draft)
}

/// Persist a discovery result as a new private JSON draft. The write refuses
/// pre-existing paths and validates the draft digest and untrusted-state flags;
/// it cannot create a reviewed catalog or acquisition authority.
pub fn write_draft_new(path: &Path, draft: &PublicSourceDiscoveryDraft) -> Result<String> {
    validate_draft(draft)?;
    let mut bytes = serde_json::to_vec_pretty(draft)?;
    bytes.push(b'\n');
    ensure!(
        bytes.len() <= MAX_DRAFT_BYTES,
        "Public discovery draft exceeds its output bound"
    );
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .context("Create a new private public-discovery draft")?;
    let result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        fs::File::open(parent.unwrap_or_else(|| Path::new(".")))?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

/// Turn a hash-pinned, validated discovery draft into a private curator
/// worksheet. When a suggestion has a snapshot with a validated raw README URL,
/// factual non-authoritative hints (`id`, `url`, `sha256`, `source`, and
/// `repository_family_id`) are pre-populated; `selected`, `license`, `split`,
/// and all authority flags remain unset until explicit curator review.
pub fn create_catalog_proposal(
    draft_path: &Path,
    expected_draft_sha256: &str,
    output_path: &Path,
) -> Result<Value> {
    ensure!(
        acquisition::valid_sha256(expected_draft_sha256),
        "Discovery draft hash must be lowercase SHA-256"
    );
    let bytes = crate::security::read_regular_bytes(draft_path, MAX_DRAFT_BYTES)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected_draft_sha256,
        "Discovery draft exact-byte hash mismatch"
    );
    let value = crate::strict_json::value(&bytes, MAX_DRAFT_BYTES)?;
    let draft: PublicSourceDiscoveryDraft = serde_json::from_value(value)
        .context("Public discovery draft must use the strict versioned schema")?;
    validate_draft(&draft)?;

    let mut used_ids = BTreeSet::new();
    let suggestions = draft
        .suggestions
        .iter()
        .map(|suggestion| {
            let snapshot = draft
                .content_snapshots
                .iter()
                .find(|snapshot| snapshot.repository == suggestion.repository)
                .filter(|snapshot| snapshot.raw_readme_url.is_some());
            let catalog_entry = if let Some(snapshot) = snapshot {
                let raw_url = snapshot
                    .raw_readme_url
                    .as_ref()
                    .expect("filtered for raw_readme_url");
                PublicCatalogProposalEntry {
                    id: Some(unique_catalog_entry_id(
                        &suggestion.repository,
                        &mut used_ids,
                    )),
                    url: Some(raw_url.clone()),
                    sha256: Some(snapshot.readme_sha256.clone()),
                    source: Some(bounded_factual_source(snapshot)),
                    license: None,
                    capabilities: vec![draft.capability.clone()],
                    priority: 100,
                    split: None,
                    repository_family_id: Some(github_repository_family_id(
                        &suggestion.repository,
                    )?),
                }
            } else {
                PublicCatalogProposalEntry {
                    id: None,
                    url: None,
                    sha256: None,
                    source: None,
                    license: None,
                    capabilities: vec![draft.capability.clone()],
                    priority: 100,
                    split: None,
                    repository_family_id: None,
                }
            };
            Ok(PublicCatalogProposalSuggestion {
                repository: suggestion.repository.clone(),
                repository_url: suggestion.url.clone(),
                default_branch: suggestion.default_branch.clone(),
                discovered_license_spdx_id: suggestion.license_spdx_id.clone(),
                description: suggestion.description.clone(),
                selected: false,
                catalog_entry,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let proposal = PublicCatalogProposal {
        proposal_format: "cogfabric.public-source-catalog-proposal".into(),
        format_version: 1,
        draft_sha256: expected_draft_sha256.to_owned(),
        draft_result_sha256: draft.result_sha256.clone(),
        capability: draft.capability.clone(),
        review_status: "pending".into(),
        suggestions,
        authority: PublicCatalogProposalAuthority {
            catalog_reviewed: false,
            automatic_acquisition_approved: false,
            automatic_training_approved: false,
        },
    };
    validate_catalog_proposal(&proposal)?;
    let mut proposal_bytes = serde_json::to_vec_pretty(&proposal)?;
    proposal_bytes.push(b'\n');
    ensure!(
        proposal_bytes.len() <= MAX_RESPONSE_BYTES,
        "Public catalog proposal exceeds its byte bound"
    );
    write_private_new(output_path, &proposal_bytes)?;
    Ok(json!({
        "proposal_sha256": format!("{:x}", Sha256::digest(&proposal_bytes)),
        "draft_sha256": expected_draft_sha256,
        "suggestions": proposal.suggestions.len(),
        "catalog_created": false,
        "acquisition_approved": false,
        "training_approved": false,
        "output": output_path
    }))
}

/// Finalize a curator-edited proposal into the existing V2 catalog schema.
/// The caller must pass explicit approval and reviewer identity; the proposal
/// itself is forbidden from carrying any authority flags.
// Approval, identity, draft and proposal hashes are separate trust-boundary
// inputs and remain explicit so callers cannot accidentally bundle authority.
#[allow(clippy::too_many_arguments)]
pub fn finalize_catalog_proposal(
    draft_path: &Path,
    expected_draft_sha256: &str,
    proposal_path: &Path,
    expected_proposal_sha256: &str,
    reviewer: &str,
    approve_acquisition: bool,
    approve_training: bool,
    output_path: &Path,
) -> Result<Value> {
    ensure!(
        approve_acquisition,
        "Finalizing a catalog requires explicit acquisition approval"
    );
    ensure!(
        !reviewer.trim().is_empty() && reviewer.len() <= 100,
        "Reviewer identity must contain 1..=100 bytes"
    );
    ensure!(
        acquisition::valid_sha256(expected_proposal_sha256),
        "Proposal hash must be lowercase SHA-256"
    );
    ensure!(
        acquisition::valid_sha256(expected_draft_sha256),
        "Discovery draft hash must be lowercase SHA-256"
    );
    let draft_bytes = crate::security::read_regular_bytes(draft_path, MAX_DRAFT_BYTES)?;
    ensure!(
        format!("{:x}", Sha256::digest(&draft_bytes)) == expected_draft_sha256,
        "Discovery draft exact-byte hash mismatch"
    );
    let draft: PublicSourceDiscoveryDraft =
        serde_json::from_value(crate::strict_json::value(&draft_bytes, MAX_DRAFT_BYTES)?)
            .context("Public discovery draft must use the strict versioned schema")?;
    validate_draft(&draft)?;
    let proposal_bytes = crate::security::read_regular_bytes(proposal_path, MAX_RESPONSE_BYTES)?;
    ensure!(
        format!("{:x}", Sha256::digest(&proposal_bytes)) == expected_proposal_sha256,
        "Proposal exact-byte hash mismatch"
    );
    let proposal: PublicCatalogProposal = serde_json::from_value(crate::strict_json::value(
        &proposal_bytes,
        MAX_RESPONSE_BYTES,
    )?)
    .context("Public catalog proposal must use its strict versioned schema")?;
    validate_catalog_proposal(&proposal)?;
    validate_proposal_binding(&proposal, &draft, expected_draft_sha256)?;

    let mut sources = Vec::new();
    let mut ids = BTreeSet::new();
    let mut urls = BTreeSet::new();
    let mut content_hashes = BTreeSet::new();
    let mut splits = BTreeSet::new();
    let mut families = std::collections::BTreeMap::new();
    for suggestion in proposal.suggestions.iter().filter(|row| row.selected) {
        let entry = &suggestion.catalog_entry;
        let id = required_entry_text(&entry.id, "id")?;
        let url = required_entry_text(&entry.url, "url")?;
        let content_sha256 = required_entry_text(&entry.sha256, "sha256")?;
        let source = required_entry_text(&entry.source, "source")?;
        let license = required_entry_text(&entry.license, "license")?;
        let family = required_entry_text(&entry.repository_family_id, "repository_family_id")?;
        ensure!(
            crate::registry::identifier(id) && id.len() <= 64 && ids.insert(id.to_owned()),
            "Selected catalog entries require unique valid IDs"
        );
        ensure!(
            acquisition::valid_sha256(content_sha256)
                && content_hashes.insert(content_sha256.to_owned()),
            "Selected catalog entries require unique lowercase content hashes"
        );
        crate::security::validate_provenance(source, license)?;
        let parsed_url = acquisition::parse_source_url(url)?;
        ensure!(
            urls.insert(parsed_url.as_str().to_owned()),
            "Selected catalog entries require unique content URLs"
        );
        ensure!(
            entry.priority <= 1000
                && !entry.capabilities.is_empty()
                && entry.capabilities.len() <= 16
                && entry.capabilities.contains(&proposal.capability)
                && entry
                    .capabilities
                    .iter()
                    .all(|capability| { crate::registry::identifier(capability) })
                && entry.capabilities.iter().collect::<BTreeSet<_>>().len()
                    == entry.capabilities.len(),
            "Selected catalog entry has invalid priority or capabilities"
        );
        ensure!(
            crate::registry::identifier(family) && family.len() <= 128,
            "Selected catalog entry requires a curator-supplied repository family"
        );
        let split = entry
            .split
            .context("Selected catalog entries require an explicit split")?;
        splits.insert(split);
        if let Some(previous) = families.insert(family.to_owned(), split) {
            ensure!(
                previous == split,
                "A repository family cannot cross catalog splits"
            );
        }
        sources.push(json!({
            "id": id,
            "url": parsed_url.as_str(),
            "sha256": content_sha256,
            "source": source,
            "license": license,
            "capabilities": entry.capabilities,
            "priority": entry.priority,
            "split": split,
            "repository_family_id": family
        }));
    }
    ensure!(
        sources.len() >= 3 && splits.len() == 3,
        "Catalog requires at least three selected sources covering reference, validation and test"
    );
    sources.sort_by(|left, right| {
        left["priority"]
            .as_u64()
            .cmp(&right["priority"].as_u64())
            .then_with(|| left["id"].as_str().cmp(&right["id"].as_str()))
    });
    let catalog = json!({
        "format_version": 2,
        "reviewer": reviewer,
        "catalog_reviewed": true,
        "automatic_acquisition_approved": true,
        "automatic_training_approved": approve_training,
        "discovery_binding": match (&draft.task_id, draft.gap_event_id, &draft.gap_checksum) {
            (Some(task_id), Some(gap_event_id), Some(gap_checksum)) => Some(json!({
                "task_id": task_id,
                "capability": draft.capability,
                "gap_event_id": gap_event_id,
                "gap_checksum": gap_checksum,
                "draft_sha256": expected_draft_sha256,
                "draft_result_sha256": draft.result_sha256
            })),
            _ => None,
        },
        "sources": sources
    });
    let mut catalog_bytes = serde_json::to_vec_pretty(&catalog)?;
    catalog_bytes.push(b'\n');
    ensure!(
        catalog_bytes.len() <= 65_536,
        "Final reviewed catalog exceeds its byte bound"
    );
    write_private_new(output_path, &catalog_bytes)?;
    Ok(json!({
        "catalog_sha256": format!("{:x}", Sha256::digest(&catalog_bytes)),
        "proposal_sha256": expected_proposal_sha256,
        "draft_sha256": proposal.draft_sha256,
        "sources": sources.len(),
        "catalog_reviewed": true,
        "acquisition_approved": true,
        "training_approved": approve_training,
        "output": output_path
    }))
}

/// Queue one acquisition from a reviewed catalog that was finalized from an
/// exact, gap-bound discovery draft. The caller must pass the separate
/// acquisition approval decision; this function never approves training.
/// Sources are still fetched only by the existing bounded acquisition worker.
// Draft/catalog digests, output/skill destinations and the acquisition
// approval are intentionally independent checked inputs.
#[allow(clippy::too_many_arguments)]
pub fn queue_reviewed_gap_acquisition(
    store: &crate::store::Store,
    draft_path: &Path,
    expected_draft_sha256: &str,
    catalog_path: &Path,
    expected_catalog_sha256: &str,
    output_bundle: &Path,
    skill: &str,
    approve_acquisition: bool,
) -> Result<crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJob> {
    ensure!(
        approve_acquisition,
        "Queueing discovery sources requires explicit acquisition approval"
    );
    ensure!(
        acquisition::valid_sha256(expected_draft_sha256)
            && acquisition::valid_sha256(expected_catalog_sha256),
        "Discovery and catalog pins must be lowercase SHA-256"
    );
    let draft_bytes = crate::security::read_regular_bytes(draft_path, MAX_DRAFT_BYTES)?;
    ensure!(
        sha256_bytes(&draft_bytes) == expected_draft_sha256,
        "Discovery draft exact-byte hash mismatch"
    );
    let draft: PublicSourceDiscoveryDraft =
        serde_json::from_value(crate::strict_json::value(&draft_bytes, MAX_DRAFT_BYTES)?)
            .context("Public discovery draft must use the strict versioned schema")?;
    validate_draft(&draft)?;
    let task_id = draft
        .task_id
        .as_deref()
        .context("Discovery draft is not bound to a task")?;
    let gap_event_id = draft
        .gap_event_id
        .context("Discovery draft is not bound to a gap event")?;
    let gap_checksum = draft
        .gap_checksum
        .as_deref()
        .context("Discovery draft is not bound to a gap checksum")?;

    let catalog_bytes = crate::security::read_regular_bytes(catalog_path, 65_536)?;
    ensure!(
        sha256_bytes(&catalog_bytes) == expected_catalog_sha256,
        "Reviewed catalog exact-byte hash mismatch"
    );
    let capabilities = crate::evolution::catalog::automatic_catalog_capabilities(
        catalog_path,
        expected_catalog_sha256,
    )?;
    ensure!(
        capabilities.contains(&draft.capability),
        "Reviewed catalog does not authorize acquisition for the discovered capability"
    );
    let catalog_value = crate::strict_json::value(&catalog_bytes, 65_536)?;
    let binding = &catalog_value["discovery_binding"];
    ensure!(
        binding["task_id"] == task_id
            && binding["capability"] == draft.capability
            && binding["gap_event_id"] == gap_event_id
            && binding["gap_checksum"] == gap_checksum
            && binding["draft_sha256"] == expected_draft_sha256
            && binding["draft_result_sha256"] == draft.result_sha256,
        "Reviewed catalog does not bind to this exact discovery draft and gap"
    );
    let current_gap = crate::gaps::prepare_for_evolution(store, task_id, &draft.capability)?;
    ensure!(
        !current_gap.available_now
            && current_gap.gap_event_id == gap_event_id
            && current_gap.gap_checksum == gap_checksum,
        "Discovery draft no longer matches the current capability gap"
    );
    let catalog_path = catalog_path
        .canonicalize()
        .context("Resolve reviewed catalog path")?;

    store.create_evolution_acquisition_job(
        crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJobSpec {
            task_id: task_id.to_owned(),
            capability: draft.capability,
            gap_event_id,
            gap_checksum: gap_checksum.to_owned(),
            catalog_path: catalog_path.to_string_lossy().into_owned(),
            catalog_sha256: expected_catalog_sha256.to_owned(),
            output_bundle: output_bundle.to_string_lossy().into_owned(),
            skill: skill.to_owned(),
        },
    )
}

fn validate_catalog_proposal(proposal: &PublicCatalogProposal) -> Result<()> {
    ensure!(
        proposal.proposal_format == "cogfabric.public-source-catalog-proposal"
            && proposal.format_version == 1
            && acquisition::valid_sha256(&proposal.draft_sha256)
            && acquisition::valid_sha256(&proposal.draft_result_sha256)
            && crate::registry::identifier(&proposal.capability)
            && proposal.review_status == "pending"
            && !proposal.suggestions.is_empty()
            && proposal.suggestions.len() <= MAX_RESULTS
            && !proposal.authority.catalog_reviewed
            && !proposal.authority.automatic_acquisition_approved
            && !proposal.authority.automatic_training_approved,
        "Catalog proposal is invalid or attempts to carry authority"
    );
    let mut repositories = BTreeSet::new();
    for suggestion in &proposal.suggestions {
        ensure!(
            valid_repository_name(&suggestion.repository)
                && suggestion.repository_url
                    == format!("https://github.com/{}", suggestion.repository)
                && valid_branch(&suggestion.default_branch)
                && KNOWN_SPDX_IDS.contains(&suggestion.discovered_license_spdx_id.as_str())
                && suggestion
                    .description
                    .as_ref()
                    .is_none_or(|description| description.len() <= MAX_DESCRIPTION_BYTES)
                && repositories.insert(suggestion.repository.to_ascii_lowercase())
                && suggestion
                    .catalog_entry
                    .capabilities
                    .contains(&proposal.capability),
            "Catalog proposal contains invalid or duplicate discovery metadata"
        );
    }
    Ok(())
}

fn validate_proposal_binding(
    proposal: &PublicCatalogProposal,
    draft: &PublicSourceDiscoveryDraft,
    expected_draft_sha256: &str,
) -> Result<()> {
    ensure!(
        proposal.draft_sha256 == expected_draft_sha256
            && proposal.draft_result_sha256 == draft.result_sha256
            && proposal.capability == draft.capability
            && proposal.suggestions.len() == draft.suggestions.len(),
        "Proposal does not bind to the supplied discovery draft"
    );
    for (proposed, discovered) in proposal.suggestions.iter().zip(&draft.suggestions) {
        ensure!(
            proposed.repository == discovered.repository
                && proposed.repository_url == discovered.url
                && proposed.default_branch == discovered.default_branch
                && proposed.discovered_license_spdx_id == discovered.license_spdx_id
                && proposed.description == discovered.description,
            "Proposal discovery metadata differs from its hash-pinned draft"
        );
    }
    Ok(())
}

fn required_entry_text<'a>(value: &'a Option<String>, name: &str) -> Result<&'a str> {
    let text = value
        .as_deref()
        .context("Selected catalog entry is missing a required field")?;
    ensure!(!text.trim().is_empty(), "Selected catalog {name} is empty");
    Ok(text)
}

fn write_private_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .context("Create a new private catalog file")?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::File::open(
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new(".")),
        )?
        .sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn validate_draft(draft: &PublicSourceDiscoveryDraft) -> Result<()> {
    let policy = DiscoveryPolicy {
        allowed_spdx_ids: draft.allowed_spdx_ids.clone(),
        max_results: MAX_RESULTS,
    };
    let licenses = policy.validate()?;
    let terms = draft
        .capability
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|term| !term.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let mut repositories = BTreeSet::new();
    let mut snapshot_repositories = BTreeSet::new();
    let snapshot_content_bytes =
        draft
            .content_snapshots
            .iter()
            .try_fold(0usize, |total, snapshot| {
                total
                    .checked_add(snapshot.readme_content.len())
                    .and_then(|total| total.checked_add(snapshot.license_content.len()))
                    .context("Public source snapshot byte count overflow")
            })?;
    let snapshots_valid = draft.content_snapshots.iter().all(|snapshot| {
        draft.suggestions.iter().any(|suggestion| {
            validate_snapshot(snapshot, suggestion).is_ok()
                && snapshot_repositories.insert(snapshot.repository.to_ascii_lowercase())
        })
    });
    let gap_pins_valid = match (&draft.task_id, draft.gap_event_id, &draft.gap_checksum) {
        (None, None, None) => true,
        (Some(task), Some(event_id), Some(checksum)) => {
            uuid::Uuid::parse_str(task).is_ok()
                && event_id > 0
                && acquisition::valid_sha256(checksum)
        }
        _ => false,
    };
    ensure!(
        matches!(draft.format_version, 1 | 2)
            && draft.provider == "github.public.repository_search"
            && crate::registry::identifier(&draft.capability)
            && draft.capability.len() <= MAX_CAPABILITY_BYTES
            && !terms.is_empty()
            && draft.query_terms == terms
            && draft.network_used
            && draft.untrusted_data
            && !draft.acquisition_approved
            && !draft.catalog_created
            && !draft.candidate_created
            && !draft.permissions_granted
            && gap_pins_valid
            && draft.request_count > 0
            && draft.request_count <= licenses.len()
            && draft.content_snapshots.len() <= MAX_CONTENT_SNAPSHOTS
            && snapshot_content_bytes == draft.source_content_bytes
            && snapshot_content_bytes <= MAX_TOTAL_SNAPSHOT_BYTES
            && draft.response_bytes <= MAX_TOTAL_RESPONSE_BYTES
            && !draft.suggestions.is_empty()
            && draft.suggestions.len() <= MAX_RESULTS
            && draft.suggestions.iter().all(|suggestion| {
                valid_repository_name(&suggestion.repository)
                    && suggestion.url == format!("https://github.com/{}", suggestion.repository)
                    && licenses.contains(&suggestion.license_spdx_id.as_str())
                    && valid_branch(&suggestion.default_branch)
                    && suggestion
                        .description
                        .as_ref()
                        .is_none_or(|value| value.len() <= MAX_DESCRIPTION_BYTES)
                    && suggestion
                        .language
                        .as_ref()
                        .is_none_or(|value| value.len() <= 64)
                    && suggestion.stars <= 10_000_000
                    && repositories.insert(suggestion.repository.to_ascii_lowercase())
            })
            && match draft.format_version {
                1 => {
                    draft.content_snapshots.is_empty()
                        && draft.content_request_count == 0
                        && draft.source_content_bytes == 0
                        && draft.skipped_snapshot_count == 0
                }
                2 => {
                    !draft.content_snapshots.is_empty()
                        && draft.content_snapshots.len() + draft.skipped_snapshot_count
                            <= draft.suggestions.len().min(MAX_SNAPSHOT_ATTEMPTS)
                        && draft.content_request_count >= draft.content_snapshots.len() * 3
                        && draft.content_request_count
                            <= (draft.content_snapshots.len() + draft.skipped_snapshot_count) * 4
                        && snapshots_valid
                }
                _ => false,
            }
            && draft.result_sha256 == draft_digest(draft)?,
        "Public discovery draft is invalid, altered, or carries forbidden authority flags"
    );
    Ok(())
}

fn validate_snapshot(
    snapshot: &PublicRepositoryContentSnapshot,
    suggestion: &PublicRepositorySuggestion,
) -> Result<()> {
    let expected_readme = github_repository_url(
        &suggestion.repository,
        &["readme"],
        Some(&snapshot.commit_sha),
    )?;
    let expected_license = github_repository_url(
        &suggestion.repository,
        &["license"],
        Some(&snapshot.commit_sha),
    )?;
    if let Some(readme_path) = &snapshot.readme_path {
        ensure!(
            valid_readme_path(readme_path),
            "Public repository README path is invalid"
        );
    }
    if let Some(raw_readme_url) = &snapshot.raw_readme_url {
        let parsed = acquisition::parse_source_url(raw_readme_url)?;
        let expected_prefix = format!(
            "https://raw.githubusercontent.com/{}/{}/",
            snapshot.repository, snapshot.commit_sha
        );
        let tail_segments = parsed
            .path_segments()
            .map(|parts| parts.skip(3).collect::<Vec<_>>())
            .unwrap_or_default();
        ensure!(
            parsed.as_str() == raw_readme_url
                && raw_readme_url.starts_with(&expected_prefix)
                && raw_readme_url.len() > expected_prefix.len()
                && !tail_segments.is_empty()
                && tail_segments.iter().all(|segment| {
                    !segment.is_empty()
                        && !matches!(*segment, "." | "..")
                        && !segment.eq_ignore_ascii_case("%2e")
                        && !segment.eq_ignore_ascii_case("%2e%2e")
                }),
            "Public repository raw README URL is invalid"
        );
        if let Some(readme_path) = &snapshot.readme_path {
            ensure!(
                raw_readme_url
                    == &build_raw_readme_url(
                        &snapshot.repository,
                        &snapshot.commit_sha,
                        readme_path
                    )?,
                "Public repository raw README URL does not match its relative README path"
            );
        }
    }
    ensure!(
        valid_git_sha(&snapshot.commit_sha)
            && snapshot.repository == suggestion.repository
            && snapshot.license_spdx_id == suggestion.license_spdx_id
            && snapshot.readme_endpoint == expected_readme.as_str()
            && snapshot.license_endpoint == expected_license.as_str()
            && snapshot.readme_content.len() <= MAX_README_BYTES
            && snapshot.license_content.len() <= MAX_LICENSE_BYTES
            && !snapshot.readme_content.trim().is_empty()
            && !snapshot.license_content.trim().is_empty()
            && !snapshot.readme_content.contains('\0')
            && !snapshot.license_content.contains('\0')
            && snapshot.readme_sha256 == sha256_bytes(snapshot.readme_content.as_bytes())
            && snapshot.license_sha256 == sha256_bytes(snapshot.license_content.as_bytes()),
        "Public repository content snapshot is invalid or its hashes do not match"
    );
    Ok(())
}

fn valid_readme_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 256
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains('?')
        && !path.contains('#')
        && !path.chars().any(|character| character.is_control())
        && path
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

fn build_raw_readme_url(repository: &str, commit_sha: &str, readme_path: &str) -> Result<String> {
    ensure!(
        valid_repository_name(repository)
            && valid_git_sha(commit_sha)
            && valid_readme_path(readme_path),
        "Invalid GitHub README path or repository reference"
    );
    let mut url = reqwest::Url::parse("https://raw.githubusercontent.com/")?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("Raw GitHub URL cannot accept path segments"))?;
        segments.pop_if_empty();
        for segment in repository.split('/') {
            segments.push(segment);
        }
        segments.push(commit_sha);
        for segment in readme_path.split('/') {
            segments.push(segment);
        }
    }
    let raw_url = url.to_string();
    let parsed = acquisition::parse_source_url(&raw_url)?;
    let expected_prefix = format!("https://raw.githubusercontent.com/{repository}/{commit_sha}/");
    ensure!(
        parsed.as_str() == raw_url && raw_url.starts_with(&expected_prefix),
        "Constructed raw GitHub README URL failed validation"
    );
    Ok(raw_url)
}

fn unique_catalog_entry_id(repository: &str, used: &mut BTreeSet<String>) -> String {
    let (owner, repo) = repository.split_once('/').unwrap_or((repository, "repo"));
    let sanitize = |part: &str| -> String {
        part.bytes()
            .map(|byte| {
                let lower = byte.to_ascii_lowercase();
                if lower.is_ascii_lowercase()
                    || lower.is_ascii_digit()
                    || matches!(lower, b'.' | b'-' | b'_')
                {
                    lower as char
                } else {
                    '-'
                }
            })
            .collect()
    };
    let base = format!("github.{}.{}.readme", sanitize(owner), sanitize(repo));
    let initial = if base.len() <= 64 {
        base
    } else {
        let hash = &sha256_bytes(repository.as_bytes())[..8];
        let prefix_len = 64 - 1 - hash.len();
        format!("{}.{}", &base[..prefix_len], hash)
    };
    if used.insert(initial.clone()) {
        return initial;
    }
    for suffix in 2usize.. {
        let tag = format!("-{suffix}");
        let head_limit = 64usize.saturating_sub(tag.len());
        let candidate = format!("{}{}", &initial[..initial.len().min(head_limit)], tag);
        if used.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix range always yields a unique identifier")
}

fn bounded_factual_source(snapshot: &PublicRepositoryContentSnapshot) -> String {
    let short_sha = &snapshot.commit_sha[..snapshot.commit_sha.len().min(12)];
    let raw = match snapshot.readme_path.as_deref() {
        Some(path) => format!("GitHub {}@{} {}", snapshot.repository, short_sha, path),
        None => format!("GitHub {}@{} README", snapshot.repository, short_sha),
    };
    truncate_utf8(&raw, 100)
}

fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut end = max_bytes;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

fn github_repository_family_id(repository: &str) -> Result<String> {
    let (owner, repo) = repository
        .split_once('/')
        .filter(|_| valid_repository_name(repository))
        .context("Invalid GitHub repository name for family identity")?;
    let normalized = format!(
        "github.com/{}/{}",
        owner.to_ascii_lowercase(),
        repo.trim_end_matches(".git").to_ascii_lowercase()
    );
    Ok(format!(
        "repo-family.{}",
        &sha256_bytes(normalized.as_bytes())[..24]
    ))
}

fn github_repository_url(
    repository: &str,
    tail: &[&str],
    reference: Option<&str>,
) -> Result<reqwest::Url> {
    ensure!(
        valid_repository_name(repository)
            && tail.iter().all(|segment| valid_branch(segment))
            && reference.is_none_or(valid_git_sha),
        "Invalid fixed-host GitHub repository path"
    );
    let mut url = reqwest::Url::parse("https://api.github.com/")?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("GitHub API URL cannot accept path segments"))?;
        segments.pop_if_empty();
        segments.push("repos");
        for segment in repository.split('/') {
            segments.push(segment);
        }
        for segment in tail {
            segments.push(segment);
        }
    }
    if let Some(reference) = reference {
        url.query_pairs_mut().append_pair("ref", reference);
    }
    Ok(url)
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn valid_git_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn validate_public_text(bytes: &[u8], maximum: usize, kind: &str) -> Result<String> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= maximum && !bytes.contains(&0),
        "Public {kind} content is empty, binary, or exceeds its byte bound"
    );
    let value = std::str::from_utf8(bytes)
        .with_context(|| format!("Public {kind} content is not UTF-8"))?;
    ensure!(
        !value.trim().is_empty()
            && value
                .chars()
                .all(|character| !character.is_control() || matches!(character, '\n' | '\r' | '\t')),
        "Public {kind} content contains no usable text or includes unsupported control characters"
    );
    Ok(value.to_owned())
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn draft_digest(draft: &PublicSourceDiscoveryDraft) -> Result<String> {
    let mut copy = draft.clone();
    copy.result_sha256.clear();
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&copy)?)))
}

fn parse_search_response(
    bytes: &[u8],
    expected_license: &str,
    max_results: usize,
) -> Result<Vec<PublicRepositorySuggestion>> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_RESPONSE_BYTES,
        "Public repository search response is empty or oversized"
    );
    let value = crate::strict_json::value(bytes, MAX_RESPONSE_BYTES)?;
    let items = value
        .get("items")
        .and_then(serde_json::Value::as_array)
        .context("Public repository search response has no items list")?;
    ensure!(
        items.len() <= 100,
        "Public repository search response contains too many rows"
    );
    let mut suggestions = Vec::new();
    for item in items {
        if suggestions.len() >= max_results {
            break;
        }
        let Some(repository) = item.get("full_name").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if !valid_repository_name(repository) {
            continue;
        }
        let Some(license) = item
            .get("license")
            .and_then(|value| value.get("spdx_id"))
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        if license != expected_license {
            continue;
        }
        let Some(default_branch) = item
            .get("default_branch")
            .and_then(serde_json::Value::as_str)
            .filter(|branch| valid_branch(branch))
        else {
            continue;
        };
        let stars = item
            .get("stargazers_count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_default()
            .min(10_000_000);
        let description = item
            .get("description")
            .and_then(serde_json::Value::as_str)
            .map(sanitize_description)
            .filter(|value| !value.is_empty());
        let language = item
            .get("language")
            .and_then(serde_json::Value::as_str)
            .map(|value| {
                sanitize_description(value)
                    .chars()
                    .take(64)
                    .collect::<String>()
            })
            .filter(|value| !value.is_empty());
        suggestions.push(PublicRepositorySuggestion {
            repository: repository.to_owned(),
            url: format!("https://github.com/{repository}"),
            license_spdx_id: license.to_owned(),
            default_branch: default_branch.to_owned(),
            description,
            language,
            stars,
        });
    }
    Ok(suggestions)
}

fn valid_repository_name(value: &str) -> bool {
    let mut segments = value.split('/');
    let Some(owner) = segments.next() else {
        return false;
    };
    let Some(name) = segments.next() else {
        return false;
    };
    segments.next().is_none()
        && [owner, name].iter().all(|segment| {
            !segment.is_empty()
                && segment.len() <= 100
                && !matches!(*segment, "." | "..")
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        })
}

fn valid_branch(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && !value.starts_with('/')
        && !value.ends_with('/')
        && !value.contains("..")
        && !value.contains("//")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
}

fn sanitize_description(value: &str) -> String {
    value
        .chars()
        .filter(|character| !character.is_control())
        .take(MAX_DESCRIPTION_BYTES)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::VecDeque, sync::Mutex};

    struct FixtureTransport {
        responses: Mutex<VecDeque<Vec<u8>>>,
        queries: Mutex<Vec<String>>,
        snapshots: Mutex<VecDeque<PublicRepositoryContentSnapshot>>,
    }

    impl FixtureTransport {
        fn new(responses: impl IntoIterator<Item = Vec<u8>>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().collect()),
                queries: Mutex::new(Vec::new()),
                snapshots: Mutex::new(VecDeque::new()),
            }
        }

        fn with_snapshots(
            responses: impl IntoIterator<Item = Vec<u8>>,
            snapshots: impl IntoIterator<Item = PublicRepositoryContentSnapshot>,
        ) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().collect()),
                queries: Mutex::new(Vec::new()),
                snapshots: Mutex::new(snapshots.into_iter().collect()),
            }
        }
    }

    impl RepositorySearchTransport for FixtureTransport {
        fn search<'a>(
            &'a self,
            query: &'a str,
            per_page: usize,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + Send + 'a>> {
            Box::pin(async move {
                ensure!(per_page <= MAX_RESULTS, "test received excessive limit");
                self.queries.lock().unwrap().push(query.to_owned());
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .context("fixture response exhausted")
            })
        }
    }

    impl RepositorySnapshotTransport for FixtureTransport {
        fn snapshot<'a>(
            &'a self,
            _suggestion: &'a PublicRepositorySuggestion,
            deadline: tokio::time::Instant,
        ) -> Pin<Box<dyn Future<Output = Result<PublicRepositoryContentSnapshot>> + Send + 'a>>
        {
            Box::pin(async move {
                ensure!(
                    tokio::time::Instant::now() < deadline,
                    "test snapshot deadline exhausted"
                );
                self.snapshots
                    .lock()
                    .unwrap()
                    .pop_front()
                    .context("fixture snapshot exhausted")
            })
        }
    }

    fn fixture_snapshot(
        repository: &str,
        license_spdx_id: &str,
        contents: &str,
    ) -> PublicRepositoryContentSnapshot {
        fixture_snapshot_with_readme(repository, license_spdx_id, None, contents)
    }

    fn fixture_snapshot_with_readme(
        repository: &str,
        license_spdx_id: &str,
        readme_path: Option<&str>,
        contents: &str,
    ) -> PublicRepositoryContentSnapshot {
        let suggestion = PublicRepositorySuggestion {
            repository: repository.into(),
            url: format!("https://github.com/{repository}"),
            license_spdx_id: license_spdx_id.into(),
            default_branch: "main".into(),
            description: None,
            language: Some("Rust".into()),
            stars: 1,
        };
        let commit_sha = "a".repeat(40);
        let readme_endpoint = github_repository_url(repository, &["readme"], Some(&commit_sha))
            .unwrap()
            .to_string();
        let license_endpoint = github_repository_url(repository, &["license"], Some(&commit_sha))
            .unwrap()
            .to_string();
        let license_content = format!("{license_spdx_id} license text fixture");
        let raw_readme_url =
            readme_path.map(|path| build_raw_readme_url(repository, &commit_sha, path).unwrap());
        let snapshot = PublicRepositoryContentSnapshot {
            repository: repository.into(),
            commit_sha,
            license_spdx_id: license_spdx_id.into(),
            readme_endpoint,
            readme_sha256: sha256_bytes(contents.as_bytes()),
            readme_content: contents.into(),
            license_endpoint,
            license_sha256: sha256_bytes(license_content.as_bytes()),
            license_content,
            readme_path: readme_path.map(str::to_owned),
            raw_readme_url,
        };
        validate_snapshot(&snapshot, &suggestion).unwrap();
        snapshot
    }

    struct ResultFixtureTransport {
        responses: Mutex<VecDeque<Vec<u8>>>,
        outcomes: Mutex<VecDeque<Result<PublicRepositoryContentSnapshot>>>,
    }

    impl RepositorySearchTransport for ResultFixtureTransport {
        fn search<'a>(
            &'a self,
            _query: &'a str,
            per_page: usize,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + Send + 'a>> {
            Box::pin(async move {
                ensure!(per_page <= MAX_RESULTS, "test received excessive limit");
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .context("fixture response exhausted")
            })
        }
    }

    impl RepositorySnapshotTransport for ResultFixtureTransport {
        fn snapshot<'a>(
            &'a self,
            _suggestion: &'a PublicRepositorySuggestion,
            deadline: tokio::time::Instant,
        ) -> Pin<Box<dyn Future<Output = Result<PublicRepositoryContentSnapshot>> + Send + 'a>>
        {
            Box::pin(async move {
                ensure!(
                    tokio::time::Instant::now() < deadline,
                    "test snapshot deadline exhausted"
                );
                self.outcomes
                    .lock()
                    .unwrap()
                    .pop_front()
                    .context("fixture snapshot outcome exhausted")?
            })
        }
    }

    #[tokio::test]
    async fn discovery_returns_only_bounded_exact_license_suggestions() {
        let fixture = FixtureTransport::new([
            br#"{"items":[
                {"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main","description":"A parser\nproject","language":"Rust","stargazers_count":12,"html_url":"https://attacker.invalid/"},
                {"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main","description":"duplicate","language":"Rust","stargazers_count":12},
                {"full_name":"evil/redirect","license":{"spdx_id":"GPL-3.0"},"default_branch":"main","stargazers_count":2},
                {"full_name":"evil/../path","license":{"spdx_id":"MIT"},"default_branch":"main","stargazers_count":2}
            ]}"#.to_vec(),
            br#"{"items":[
                {"full_name":"org/docs","license":{"spdx_id":"Apache-2.0"},"default_branch":"docs-v1","description":"Documentation","language":"Markdown","stargazers_count":90000001},
                {"full_name":"org/unlicensed","license":{"spdx_id":"NOASSERTION"},"default_branch":"main","stargazers_count":1}
            ]}"#.to_vec(),
        ]);
        let policy = DiscoveryPolicy {
            allowed_spdx_ids: vec!["MIT".into(), "Apache-2.0".into()],
            max_results: 3,
        };
        let draft = discover_with_transport("rust.compiler", &policy, &fixture)
            .await
            .unwrap();
        assert_eq!(draft.suggestions.len(), 2);
        assert_eq!(draft.suggestions[0].url, "https://github.com/org/parser");
        assert_eq!(draft.suggestions[0].license_spdx_id, "MIT");
        assert_eq!(
            draft.suggestions[0].description.as_deref(),
            Some("A parserproject")
        );
        assert_eq!(draft.suggestions[1].repository, "org/docs");
        assert_eq!(draft.suggestions[1].stars, 10_000_000);
        assert!(draft.network_used && draft.untrusted_data);
        assert!(!draft.acquisition_approved && !draft.catalog_created);
        assert!(!draft.candidate_created && !draft.permissions_granted);
        assert_eq!(draft.result_sha256, draft_digest(&draft).unwrap());
        let queries = fixture.queries.lock().unwrap();
        assert_eq!(
            queries.as_slice(),
            [
                "rust compiler license:MIT",
                "rust compiler license:Apache-2.0"
            ]
        );
    }

    #[tokio::test]
    async fn discovery_rejects_untrusted_inputs_and_bounds_requests() {
        let fixture = FixtureTransport::new([]);
        let invalid_capability = discover_with_transport(
            "https://attacker.invalid",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            &fixture,
        )
        .await;
        assert!(invalid_capability.is_err());
        let unknown_license = DiscoveryPolicy {
            allowed_spdx_ids: vec!["NOASSERTION".into()],
            max_results: 1,
        };
        assert!(unknown_license.validate().is_err());
        let excessive_licenses = DiscoveryPolicy {
            allowed_spdx_ids: vec!["MIT".into(); MAX_LICENSES + 1],
            max_results: 1,
        };
        assert!(excessive_licenses.validate().is_err());
        let excessive_limit = DiscoveryPolicy {
            allowed_spdx_ids: vec!["MIT".into()],
            max_results: MAX_RESULTS + 1,
        };
        assert!(excessive_limit.validate().is_err());
        assert!(parse_search_response(&vec![b'a'; MAX_RESPONSE_BYTES + 1], "MIT", 1).is_err());
    }

    #[tokio::test]
    async fn malformed_response_is_refused_before_a_draft_can_be_published() {
        let fixture = FixtureTransport::new([br#"{"items":[{"full_name":"bad path"}]}"#.to_vec()]);
        let result = discover_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 2,
            },
            &fixture,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn source_discovery_snapshots_bounded_content_at_immutable_commits() {
        let response = br#"{"items":[
            {"full_name":"org/parser-a","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/parser-b","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/parser-c","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let fixture = FixtureTransport::with_snapshots(
            [response],
            [
                fixture_snapshot("org/parser-a", "MIT", "# parser A\n"),
                fixture_snapshot("org/parser-b", "MIT", "# parser B\n"),
                fixture_snapshot("org/parser-c", "MIT", "# parser C\n"),
            ],
        );
        let deadline = tokio::time::Instant::now() + DISCOVERY_DEADLINE;
        let draft = discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 3,
            },
            &fixture,
            deadline,
        )
        .await
        .unwrap();

        assert_eq!(draft.format_version, 2);
        assert_eq!(draft.content_snapshots.len(), 3);
        assert_eq!(draft.content_request_count, 9);
        assert_eq!(draft.skipped_snapshot_count, 0);
        assert_eq!(
            draft.source_content_bytes,
            draft
                .content_snapshots
                .iter()
                .map(|snapshot| snapshot.readme_content.len() + snapshot.license_content.len())
                .sum::<usize>()
        );
        assert!(draft.response_bytes <= MAX_TOTAL_RESPONSE_BYTES);
        for snapshot in &draft.content_snapshots {
            assert!(snapshot.readme_endpoint.contains(&snapshot.commit_sha));
            assert!(snapshot.license_endpoint.contains(&snapshot.commit_sha));
            assert_eq!(
                snapshot.readme_sha256,
                sha256_bytes(snapshot.readme_content.as_bytes())
            );
            assert_eq!(
                snapshot.license_sha256,
                sha256_bytes(snapshot.license_content.as_bytes())
            );
        }
        assert!(draft.network_used && draft.untrusted_data);
        assert!(!draft.acquisition_approved && !draft.catalog_created);
        assert!(!draft.candidate_created && !draft.permissions_granted);
        assert_eq!(draft.result_sha256, draft_digest(&draft).unwrap());
        validate_draft(&draft).unwrap();

        let directory = std::env::temp_dir().join(format!(
            "cgf-web-content-discovery-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&directory).unwrap();
        let output = directory.join("draft.json");
        let exact_sha = write_draft_new(&output, &draft).unwrap();
        let stored_bytes = fs::read(&output).unwrap();
        assert_eq!(exact_sha, sha256_bytes(&stored_bytes));
        let stored: PublicSourceDiscoveryDraft = serde_json::from_slice(&stored_bytes).unwrap();
        assert_eq!(stored, draft);
        validate_draft(&stored).unwrap();
        fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn source_discovery_rejects_snapshot_hash_mismatch() {
        let response = br#"{"items":[{"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main"}]}"#.to_vec();
        let mut snapshot = fixture_snapshot("org/parser", "MIT", "# parser\n");
        snapshot.readme_sha256 = "0".repeat(64);
        let fixture = FixtureTransport::with_snapshots([response], [snapshot]);
        let result = discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn gap_bound_source_discovery_pins_the_current_gap_without_approval() {
        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        let task = store
            .create_task("Find a missing compiler reference", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        let response = br#"{"items":[{"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main"}]}"#.to_vec();
        let fixture = FixtureTransport::with_snapshots(
            [response],
            [fixture_snapshot("org/parser", "MIT", "# parser\n")],
        );
        let draft = discover_sources_for_gap_with_transport(
            &store,
            &task,
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();

        assert_eq!(draft.task_id.as_deref(), Some(task.as_str()));
        assert!(draft.gap_event_id.is_some_and(|id| id > 0));
        assert!(draft
            .gap_checksum
            .as_deref()
            .is_some_and(acquisition::valid_sha256));
        assert!(!draft.acquisition_approved && !draft.catalog_created);
        assert!(!draft.candidate_created && !draft.permissions_granted);
        validate_draft(&draft).unwrap();
    }

    #[tokio::test]
    async fn automatic_recent_gap_discovery_retains_one_exact_private_draft_idempotently() {
        use std::os::unix::fs::PermissionsExt;

        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        let task = store
            .create_task("Find a missing compiler reference", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        let response = br#"{"items":[{"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main"}]}"#.to_vec();
        let fixture = FixtureTransport::with_snapshots(
            [response],
            [fixture_snapshot("org/parser", "MIT", "# parser\n")],
        );
        let root = std::env::temp_dir().join(format!(
            "cgf-web-auto-gap-discovery-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let policy = DiscoveryPolicy {
            allowed_spdx_ids: vec!["MIT".into()],
            max_results: 2,
        };
        let first = discover_recent_gap_sources_once_with_transport(
            &store,
            &root,
            &policy,
            8,
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();
        assert_eq!(first["created"], true);
        assert_eq!(first["network_used"], true);
        assert_eq!(first["acquisition_approved"], false);
        assert_eq!(first["training_approved"], false);
        let output = Path::new(first["output"].as_str().unwrap());
        let saved_bytes = fs::read(output).unwrap();
        assert_eq!(first["draft_sha256"], sha256_bytes(&saved_bytes));
        let saved = verify_draft_bytes(&saved_bytes).unwrap();
        assert_eq!(saved.task_id.as_deref(), Some(task.as_str()));
        assert_eq!(saved.capability, "rust.compiler");
        assert!(!saved.acquisition_approved && !saved.catalog_created);
        assert!(!saved.candidate_created && !saved.permissions_granted);
        assert_eq!(
            fs::metadata(&root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(output).unwrap().permissions().mode() & 0o777,
            0o600
        );

        store
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO skills(id,description,tags_json,active_version) VALUES('rust.docs','Rust documentation','[]',0)",
                [],
            )
            .unwrap();
        assert!(
            index_pending_public_gap_draft_once(&store, &root, "rust.docs", &policy, 8, false)
                .is_err()
        );
        let indexing =
            index_pending_public_gap_draft_once(&store, &root, "rust.docs", &policy, 8, true)
                .unwrap();
        assert_eq!(indexing["indexed"], true);
        assert_eq!(indexing["retrieval"]["immediately_searchable"], true);
        assert_eq!(indexing["retrieval"]["license_claims_verified"], false);
        assert_eq!(indexing["retrieval"]["training_job_created"], false);
        assert_eq!(indexing["permissions_granted"], false);
        let retrieved = store.search("parser README", Some("rust.docs"), 3).unwrap();
        assert_eq!(retrieved.len(), 1);
        assert!(retrieved[0].body.contains("# parser"));
        assert!(retrieved[0].source.contains("content_untrusted=true"));

        let recovered =
            index_pending_public_gap_draft_once(&store, &root, "rust.docs", &policy, 8, true)
                .unwrap();
        assert_eq!(recovered["indexed"], false);
        assert_eq!(recovered["idle"], true);

        let second = discover_recent_gap_sources_once_with_transport(
            &store,
            &root,
            &policy,
            8,
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();
        assert_eq!(second["created"], false);
        assert_eq!(second["idle"], true);
        assert_eq!(second["already_retained"], 1);
        assert_eq!(second["network_used"], false);
        assert_eq!(fixture.queries.lock().unwrap().len(), 1);
        fs::write(output, b"{}").unwrap();
        assert!(discover_recent_gap_sources_once_with_transport(
            &store,
            &root,
            &policy,
            8,
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .is_err());
        assert_eq!(fixture.queries.lock().unwrap().len(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn concurrent_public_gap_discovery_skips_without_starting_network_work() {
        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        let task = store
            .create_task("Find a missing compiler reference", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        let root = std::env::temp_dir().join(format!(
            "cgf-web-auto-gap-lock-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        prepare_public_discovery_root(&root).unwrap();
        let lock = PublicDiscoveryDirectoryLock::try_acquire(&root)
            .unwrap()
            .unwrap();
        let fixture = FixtureTransport::new([]);
        let result = discover_recent_gap_sources_once_with_transport(
            &store,
            &root,
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            8,
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();
        assert_eq!(result["busy"], true);
        assert_eq!(result["network_used"], false);
        assert!(fixture.queries.lock().unwrap().is_empty());
        drop(lock);
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn gap_bound_source_discovery_refuses_when_capability_is_available() {
        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        let task = store
            .create_task("Capability is already installed", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        store
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO skills(id,description,tags_json,active_version) VALUES('rust.compiler','Rust compiler','[]',0)",
                [],
            )
            .unwrap();
        let fixture = FixtureTransport::new([]);
        let result = discover_sources_for_gap_with_transport(
            &store,
            &task,
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await;
        assert!(result.is_err());
        assert!(fixture.queries.lock().unwrap().is_empty());
    }

    #[test]
    fn repository_content_urls_encode_branch_paths_and_pin_commit_refs() {
        let branch_url =
            github_repository_url("org/repo", &["commits", "feature/topic"], None).unwrap();
        assert_eq!(branch_url.host_str(), Some("api.github.com"));
        assert!(branch_url.path().contains("feature%2Ftopic"));
        let commit_url =
            github_repository_url("org/repo", &["readme"], Some(&"b".repeat(40))).unwrap();
        assert_eq!(commit_url.query_pairs().next().unwrap().1, "b".repeat(40));
    }

    #[tokio::test]
    async fn draft_output_is_hash_pinned_private_and_never_overwrites_or_grants_authority() {
        let fixture = FixtureTransport::new([br#"{"items":[{"full_name":"org/parser","license":{"spdx_id":"MIT"},"default_branch":"main"}]}"#.to_vec()]);
        let draft = discover_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 1,
            },
            &fixture,
        )
        .await
        .unwrap();
        let directory = std::env::temp_dir().join(format!(
            "cgf-web-discovery-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&directory).unwrap();
        let output = directory.join("draft.json");

        let mut altered = draft.clone();
        altered.catalog_created = true;
        assert!(write_draft_new(&output, &altered).is_err());
        assert!(!output.exists());

        write_draft_new(&output, &draft).unwrap();
        let bytes = fs::read(&output).unwrap();
        let saved: PublicSourceDiscoveryDraft = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(saved, draft);
        assert_eq!(saved.result_sha256, draft_digest(&saved).unwrap());
        assert!(saved.untrusted_data);
        assert!(!saved.acquisition_approved && !saved.catalog_created);
        assert!(!saved.candidate_created && !saved.permissions_granted);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&output).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert!(write_draft_new(&output, &draft).is_err());
        fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn proposal_bridge_requires_reviewed_hash_pinned_catalog_fields() {
        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        store
            .ensure_skill("docs", "Reviewed source retrieval", &["rust".into()])
            .unwrap();
        let task = store
            .create_task("Acquire compiler references", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        let gap = crate::gaps::prepare_for_evolution(&store, &task, "rust.compiler").unwrap();
        let response = br#"{"items":[
            {"full_name":"org/parser-a","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/parser-b","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/parser-c","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let fixture = FixtureTransport::new([response]);
        let mut draft = discover_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 3,
            },
            &fixture,
        )
        .await
        .unwrap();
        draft.task_id = Some(task.clone());
        draft.gap_event_id = Some(gap.gap_event_id);
        draft.gap_checksum = Some(gap.gap_checksum.clone());
        draft.result_sha256 = draft_digest(&draft).unwrap();
        let directory = std::env::temp_dir().join(format!(
            "cgf-public-catalog-proposal-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&directory).unwrap();
        let draft_path = directory.join("discovery.json");
        let proposal_path = directory.join("proposal.json");
        let catalog_path = directory.join("catalog.json");
        write_draft_new(&draft_path, &draft).unwrap();
        let draft_bytes = fs::read(&draft_path).unwrap();
        let draft_sha256 = format!("{:x}", Sha256::digest(&draft_bytes));

        let proposal_report =
            create_catalog_proposal(&draft_path, &draft_sha256, &proposal_path).unwrap();
        assert_eq!(proposal_report["catalog_created"], false);
        let proposal_bytes = fs::read(&proposal_path).unwrap();
        let mut proposal: PublicCatalogProposal = serde_json::from_slice(&proposal_bytes).unwrap();
        assert!(proposal
            .suggestions
            .iter()
            .all(|suggestion| !suggestion.selected
                && suggestion.catalog_entry.url.is_none()
                && suggestion.catalog_entry.sha256.is_none()
                && suggestion.catalog_entry.split.is_none()));
        assert!(!proposal.authority.catalog_reviewed);
        assert!(!proposal.authority.automatic_acquisition_approved);
        assert!(!proposal.authority.automatic_training_approved);
        assert!(crate::evolution::catalog::automatic_catalog_capabilities(
            &proposal_path,
            &format!("{:x}", Sha256::digest(&proposal_bytes))
        )
        .is_err());

        let proposal_sha256 = format!("{:x}", Sha256::digest(&proposal_bytes));
        assert!(finalize_catalog_proposal(
            &draft_path,
            &draft_sha256,
            &proposal_path,
            &proposal_sha256,
            "curator",
            false,
            false,
            &catalog_path
        )
        .is_err());
        let mut detached_proposal = proposal.clone();
        detached_proposal.suggestions[0].repository = "other/unrelated".into();
        let detached_path = directory.join("detached-proposal.json");
        let mut detached_bytes = serde_json::to_vec_pretty(&detached_proposal).unwrap();
        detached_bytes.push(b'\n');
        fs::write(&detached_path, &detached_bytes).unwrap();
        let detached_sha256 = format!("{:x}", Sha256::digest(&detached_bytes));
        let detached_catalog = directory.join("detached-catalog.json");
        assert!(finalize_catalog_proposal(
            &draft_path,
            &draft_sha256,
            &detached_path,
            &detached_sha256,
            "curator",
            true,
            false,
            &detached_catalog
        )
        .is_err());
        assert!(!detached_catalog.exists());
        for (index, suggestion) in proposal.suggestions.iter_mut().enumerate() {
            suggestion.selected = true;
            suggestion.catalog_entry.id = Some(format!("public.source{index}"));
            suggestion.catalog_entry.url = Some(format!("https://docs.example.org/{index}.md"));
            suggestion.catalog_entry.sha256 = Some(format!("{:064x}", index + 1));
            suggestion.catalog_entry.source = Some(format!("{}/README.md", suggestion.repository));
            suggestion.catalog_entry.license = Some("MIT".into());
            suggestion.catalog_entry.split = Some(match index {
                0 => acquisition::SourceSplit::Reference,
                1 => acquisition::SourceSplit::Validation,
                _ => acquisition::SourceSplit::Test,
            });
            suggestion.catalog_entry.repository_family_id = Some(format!("repo.family{index}"));
        }
        let edited_proposal_path = directory.join("edited-proposal.json");
        let mut edited_proposal_bytes = serde_json::to_vec_pretty(&proposal).unwrap();
        edited_proposal_bytes.push(b'\n');
        fs::write(&edited_proposal_path, &edited_proposal_bytes).unwrap();
        let edited_proposal_sha256 = format!("{:x}", Sha256::digest(&edited_proposal_bytes));
        let finalized = finalize_catalog_proposal(
            &draft_path,
            &draft_sha256,
            &edited_proposal_path,
            &edited_proposal_sha256,
            "curator",
            true,
            false,
            &catalog_path,
        )
        .unwrap();
        assert_eq!(finalized["training_approved"], false);
        let catalog_bytes = fs::read(&catalog_path).unwrap();
        let capabilities = crate::evolution::catalog::automatic_catalog_capabilities(
            &catalog_path,
            &format!("{:x}", Sha256::digest(&catalog_bytes)),
        )
        .unwrap();
        assert_eq!(capabilities, BTreeSet::from(["rust.compiler".to_owned()]));
        let catalog: Value = serde_json::from_slice(&catalog_bytes).unwrap();
        assert_eq!(catalog["format_version"], 2);
        assert_eq!(catalog["catalog_reviewed"], true);
        assert_eq!(catalog["automatic_acquisition_approved"], true);
        assert_eq!(catalog["automatic_training_approved"], false);
        assert_eq!(catalog["discovery_binding"]["task_id"], task);
        assert_eq!(
            catalog["discovery_binding"]["gap_event_id"],
            gap.gap_event_id
        );
        assert_eq!(catalog["discovery_binding"]["draft_sha256"], draft_sha256);

        let bundle_path = directory.join("retrieval-bundle");
        assert!(queue_reviewed_gap_acquisition(
            &store,
            &draft_path,
            &draft_sha256,
            &catalog_path,
            &format!("{:x}", Sha256::digest(&catalog_bytes)),
            &bundle_path,
            "docs",
            false,
        )
        .is_err());
        assert!(queue_reviewed_gap_acquisition(
            &store,
            &draft_path,
            &"f".repeat(64),
            &catalog_path,
            &format!("{:x}", Sha256::digest(&catalog_bytes)),
            &bundle_path,
            "docs",
            true,
        )
        .is_err());

        let mut detached_catalog = catalog.clone();
        detached_catalog["discovery_binding"]["draft_sha256"] = json!("b".repeat(64));
        let detached_catalog_path = directory.join("detached-catalog.json");
        let mut detached_catalog_bytes = serde_json::to_vec_pretty(&detached_catalog).unwrap();
        detached_catalog_bytes.push(b'\n');
        fs::write(&detached_catalog_path, &detached_catalog_bytes).unwrap();
        assert!(queue_reviewed_gap_acquisition(
            &store,
            &draft_path,
            &draft_sha256,
            &detached_catalog_path,
            &format!("{:x}", Sha256::digest(&detached_catalog_bytes)),
            &bundle_path,
            "docs",
            true,
        )
        .is_err());

        let queued = queue_reviewed_gap_acquisition(
            &store,
            &draft_path,
            &draft_sha256,
            &catalog_path,
            &format!("{:x}", Sha256::digest(&catalog_bytes)),
            &bundle_path,
            "docs",
            true,
        )
        .unwrap();
        assert_eq!(queued.state, "queued");
        assert_eq!(queued.task_id, task);
        assert_eq!(queued.gap_event_id, gap.gap_event_id);
        assert_eq!(queued.gap_checksum, gap.gap_checksum);
        assert_eq!(
            queued.catalog_sha256,
            format!("{:x}", Sha256::digest(&catalog_bytes))
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn source_discovery_collects_three_snapshots_with_readme_path_and_raw_url() {
        let response = br#"{"items":[
            {"full_name":"OrgOne/Repo-A","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org-two/repo-b","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org-three/repo-c","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let fixture = FixtureTransport::with_snapshots(
            [response],
            [
                fixture_snapshot_with_readme("OrgOne/Repo-A", "MIT", Some("README.md"), "# A\n"),
                fixture_snapshot_with_readme(
                    "org-two/repo-b",
                    "MIT",
                    Some("docs/My Readme.md"),
                    "# B\n",
                ),
                fixture_snapshot_with_readme(
                    "org-three/repo-c",
                    "MIT",
                    Some("guide/README.rst"),
                    "# C\n",
                ),
            ],
        );
        let draft = discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 3,
            },
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();

        assert_eq!(draft.content_snapshots.len(), 3);
        assert_eq!(draft.content_request_count, 12);
        assert_eq!(
            draft.content_snapshots[0].raw_readme_url.as_deref(),
            Some(
                format!(
                    "https://raw.githubusercontent.com/OrgOne/Repo-A/{}/README.md",
                    "a".repeat(40)
                )
                .as_str()
            )
        );
        assert_eq!(
            draft.content_snapshots[1].raw_readme_url.as_deref(),
            Some(
                format!(
                    "https://raw.githubusercontent.com/org-two/repo-b/{}/docs/My%20Readme.md",
                    "a".repeat(40)
                )
                .as_str()
            )
        );
        validate_draft(&draft).unwrap();

        // Bad readme_path and bad raw_readme_url must fail validation.
        assert!(build_raw_readme_url("org/repo", &"a".repeat(40), "../secret.md").is_err());
        assert!(build_raw_readme_url("org/repo", &"a".repeat(40), "/README.md").is_err());
        assert!(build_raw_readme_url("org/repo", &"a".repeat(40), "README.md?raw=1").is_err());

        let mut bad_url_draft = draft.clone();
        bad_url_draft.content_snapshots[0].raw_readme_url = Some(format!(
            "https://raw.githubusercontent.com/OrgOne/Repo-A/{}/README.md?token=evil",
            "a".repeat(40)
        ));
        bad_url_draft.result_sha256 = draft_digest(&bad_url_draft).unwrap();
        assert!(validate_draft(&bad_url_draft).is_err());

        let mut wrong_repo_draft = draft.clone();
        wrong_repo_draft.content_snapshots[0].raw_readme_url = Some(format!(
            "https://raw.githubusercontent.com/other/repo/{}/README.md",
            "a".repeat(40)
        ));
        wrong_repo_draft.result_sha256 = draft_digest(&wrong_repo_draft).unwrap();
        assert!(validate_draft(&wrong_repo_draft).is_err());
    }

    #[tokio::test]
    async fn source_discovery_skips_failing_repo_and_fails_closed_on_integrity_or_all_failures() {
        let four_items = br#"{"items":[
            {"full_name":"org/repo-1","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/repo-2-missing","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/repo-3","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/repo-4","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let skip_transport = ResultFixtureTransport {
            responses: Mutex::new(VecDeque::from([four_items])),
            outcomes: Mutex::new(VecDeque::from([
                Ok(fixture_snapshot_with_readme(
                    "org/repo-1",
                    "MIT",
                    Some("README.md"),
                    "# repo 1\n",
                )),
                Err(anyhow::anyhow!(
                    "Public repository content returned HTTP 404"
                )),
                Ok(fixture_snapshot_with_readme(
                    "org/repo-3",
                    "MIT",
                    Some("README.md"),
                    "# repo 3\n",
                )),
                Ok(fixture_snapshot_with_readme(
                    "org/repo-4",
                    "MIT",
                    Some("README.md"),
                    "# repo 4\n",
                )),
            ])),
        };
        let draft = discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 4,
            },
            &skip_transport,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();
        assert_eq!(draft.skipped_snapshot_count, 1);
        assert_eq!(draft.content_snapshots.len(), 3);
        assert_eq!(
            draft
                .content_snapshots
                .iter()
                .map(|snapshot| snapshot.repository.as_str())
                .collect::<Vec<_>>(),
            ["org/repo-1", "org/repo-3", "org/repo-4"]
        );
        validate_draft(&draft).unwrap();

        // When every attempted repo fails, discovery must fail closed.
        let two_items = br#"{"items":[
            {"full_name":"org/missing-1","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/missing-2","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let all_fail = ResultFixtureTransport {
            responses: Mutex::new(VecDeque::from([two_items.clone()])),
            outcomes: Mutex::new(VecDeque::from([
                Err(anyhow::anyhow!("HTTP 404")),
                Err(anyhow::anyhow!("oversized")),
            ])),
        };
        assert!(discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 2,
            },
            &all_fail,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .is_err());

        // Integrity errors from transport must fail closed immediately even after one success.
        let integrity_fail = ResultFixtureTransport {
            responses: Mutex::new(VecDeque::from([two_items])),
            outcomes: Mutex::new(VecDeque::from([
                Ok(fixture_snapshot_with_readme(
                    "org/missing-1",
                    "MIT",
                    Some("README.md"),
                    "# valid first\n",
                )),
                Err(SnapshotIntegrityError(
                    "GitHub commit response has no valid immutable SHA".into(),
                )
                .into()),
            ])),
        };
        assert!(discover_sources_with_transport(
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 2,
            },
            &integrity_fail,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn create_catalog_proposal_prepopulates_factual_hints_without_authority_or_license_and_finalizes(
    ) {
        let store = crate::store::Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        let task = store
            .create_task("Acquire compiler references", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.compiler"]}),
            )
            .unwrap();
        let response = br#"{"items":[
            {"full_name":"MixedOrg/Parser.A","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"mixedorg.parser/b","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"mixedorg/parser.b","license":{"spdx_id":"MIT"},"default_branch":"main"},
            {"full_name":"org/no-snapshot","license":{"spdx_id":"MIT"},"default_branch":"main"}
        ]}"#
        .to_vec();
        let fixture = FixtureTransport::with_snapshots(
            [response],
            [
                fixture_snapshot_with_readme(
                    "MixedOrg/Parser.A",
                    "MIT",
                    Some("README.md"),
                    "# Parser A documentation\n",
                ),
                fixture_snapshot_with_readme(
                    "mixedorg.parser/b",
                    "MIT",
                    Some("docs/README.md"),
                    "# Parser B-1 documentation\n",
                ),
                fixture_snapshot_with_readme(
                    "mixedorg/parser.b",
                    "MIT",
                    Some("README.md"),
                    "# Parser B-2 documentation\n",
                ),
            ],
        );
        let draft = discover_sources_for_gap_with_transport(
            &store,
            &task,
            "rust.compiler",
            &DiscoveryPolicy {
                allowed_spdx_ids: vec!["MIT".into()],
                max_results: 4,
            },
            &fixture,
            tokio::time::Instant::now() + DISCOVERY_DEADLINE,
        )
        .await
        .unwrap();

        let directory = std::env::temp_dir().join(format!(
            "cgf-proposal-prepopulate-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&directory).unwrap();
        let draft_path = directory.join("draft.json");
        let proposal_path = directory.join("proposal.json");
        let catalog_path = directory.join("catalog.json");
        let draft_sha256 = write_draft_new(&draft_path, &draft).unwrap();

        create_catalog_proposal(&draft_path, &draft_sha256, &proposal_path).unwrap();
        let proposal_bytes = fs::read(&proposal_path).unwrap();
        let mut proposal: PublicCatalogProposal = serde_json::from_slice(&proposal_bytes).unwrap();
        assert!(!proposal.authority.catalog_reviewed);
        assert!(!proposal.authority.automatic_acquisition_approved);
        assert!(!proposal.authority.automatic_training_approved);

        // First three suggestions have snapshots -> pre-populated factual hints,
        // but selected=false, license=None, split=None.
        let mut seen_ids = BTreeSet::new();
        for (index, suggestion) in proposal.suggestions[..3].iter().enumerate() {
            assert!(!suggestion.selected);
            assert!(suggestion.catalog_entry.license.is_none());
            assert!(suggestion.catalog_entry.split.is_none());
            let id = suggestion.catalog_entry.id.as_deref().unwrap();
            assert!(
                crate::registry::identifier(id) && id.len() <= 64 && seen_ids.insert(id.to_owned())
            );
            assert_eq!(
                suggestion.catalog_entry.url.as_deref(),
                draft.content_snapshots[index].raw_readme_url.as_deref()
            );
            assert_eq!(
                suggestion.catalog_entry.sha256.as_deref(),
                Some(draft.content_snapshots[index].readme_sha256.as_str())
            );
            let source = suggestion.catalog_entry.source.as_deref().unwrap();
            assert!(source.len() <= 100 && source.starts_with("GitHub "));
        }
        let expected_family_0 = format!(
            "repo-family.{}",
            &sha256_bytes(b"github.com/mixedorg/parser.a")[..24]
        );
        assert_eq!(
            proposal.suggestions[0]
                .catalog_entry
                .repository_family_id
                .as_deref(),
            Some(expected_family_0.as_str())
        );

        // Fourth suggestion has no snapshot -> all catalog_entry fields stay None.
        let unsnapshotted = &proposal.suggestions[3];
        assert!(!unsnapshotted.selected);
        assert!(unsnapshotted.catalog_entry.id.is_none());
        assert!(unsnapshotted.catalog_entry.url.is_none());
        assert!(unsnapshotted.catalog_entry.sha256.is_none());
        assert!(unsnapshotted.catalog_entry.source.is_none());
        assert!(unsnapshotted.catalog_entry.license.is_none());
        assert!(unsnapshotted.catalog_entry.split.is_none());
        assert!(unsnapshotted.catalog_entry.repository_family_id.is_none());

        // Finalizing before curator fills license/split/selected must fail.
        let raw_proposal_sha = sha256_bytes(&proposal_bytes);
        assert!(finalize_catalog_proposal(
            &draft_path,
            &draft_sha256,
            &proposal_path,
            &raw_proposal_sha,
            "curator",
            true,
            false,
            &catalog_path
        )
        .is_err());

        // Curator only sets selected, license, and split on the 3 snapshot-backed entries.
        let splits = [
            acquisition::SourceSplit::Reference,
            acquisition::SourceSplit::Validation,
            acquisition::SourceSplit::Test,
        ];
        for (suggestion, split) in proposal.suggestions[..3].iter_mut().zip(splits) {
            suggestion.selected = true;
            suggestion.catalog_entry.license = Some("MIT".into());
            suggestion.catalog_entry.split = Some(split);
        }
        let edited_path = directory.join("edited-proposal.json");
        let mut edited_bytes = serde_json::to_vec_pretty(&proposal).unwrap();
        edited_bytes.push(b'\n');
        fs::write(&edited_path, &edited_bytes).unwrap();
        let edited_sha = sha256_bytes(&edited_bytes);

        let report = finalize_catalog_proposal(
            &draft_path,
            &draft_sha256,
            &edited_path,
            &edited_sha,
            "curator",
            true,
            false,
            &catalog_path,
        )
        .unwrap();
        assert_eq!(report["sources"], 3);
        let catalog_bytes = fs::read(&catalog_path).unwrap();
        let capabilities = crate::evolution::catalog::automatic_catalog_capabilities(
            &catalog_path,
            &sha256_bytes(&catalog_bytes),
        )
        .unwrap();
        assert_eq!(capabilities, BTreeSet::from(["rust.compiler".to_owned()]));
        fs::remove_dir_all(directory).unwrap();
    }
}
