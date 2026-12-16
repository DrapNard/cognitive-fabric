use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use cogfabric::{
    config::Config,
    engine::Engine,
    evaluation, security, service,
    store::{self, Store},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    os::unix::{
        fs::{DirBuilderExt, OpenOptionsExt},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const MAX_PRAXIS_EVALUATOR_STREAM_BYTES: usize = 64 * 1024;
const PRAXIS_EVALUATOR_PROCESS_TIMEOUT: Duration = Duration::from_secs(30);

struct PraxisEvaluationRunDirectory(PathBuf);

impl Drop for PraxisEvaluationRunDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct BoundedChildOutput {
    status: std::process::ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    elapsed: Duration,
}

fn write_new_private_file(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    use std::io::Write;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn run_bounded_evaluator_process(
    executable: &Path,
    args: &[&str],
    cwd: &Path,
) -> Result<BoundedChildOutput> {
    run_bounded_evaluator_process_with_file_limit(executable, args, cwd, 3 * 1024 * 1024)
}

fn run_bounded_evaluator_process_with_file_limit(
    executable: &Path,
    args: &[&str],
    cwd: &Path,
    max_file_size_bytes: usize,
) -> Result<BoundedChildOutput> {
    let mut command = ProcessCommand::new(executable);
    command
        .args(args)
        .current_dir(cwd)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Put the child in its own session so timeout cleanup can reap its process
    // group. This is process cleanup, not a filesystem or network sandbox.
    unsafe {
        command.pre_exec(move || {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            let cpu = libc::rlimit {
                rlim_cur: 30,
                rlim_max: 30,
            };
            let address_space = libc::rlimit {
                rlim_cur: 1024 * 1024 * 1024,
                rlim_max: 1024 * 1024 * 1024,
            };
            let file_size = libc::rlimit {
                rlim_cur: max_file_size_bytes as libc::rlim_t,
                rlim_max: max_file_size_bytes as libc::rlim_t,
            };
            let core_size = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            for (resource, limit) in [
                (libc::RLIMIT_CPU, cpu),
                (libc::RLIMIT_AS, address_space),
                (libc::RLIMIT_FSIZE, file_size),
                (libc::RLIMIT_CORE, core_size),
            ] {
                if libc::setrlimit(resource, &limit) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let started = Instant::now();
    let mut child = command.spawn()?;
    let pid = child.id() as i32;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Evaluator stdout pipe is missing"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("Evaluator stderr pipe is missing"))?;
    let overflow = Arc::new(AtomicBool::new(false));
    let stdout_overflow = overflow.clone();
    let stderr_overflow = overflow.clone();
    let stdout_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .take((MAX_PRAXIS_EVALUATOR_STREAM_BYTES + 1) as u64)
            .read_to_end(&mut bytes);
        if bytes.len() > MAX_PRAXIS_EVALUATOR_STREAM_BYTES {
            stdout_overflow.store(true, Ordering::SeqCst);
        }
        result.map(|_| bytes)
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stderr
            .take((MAX_PRAXIS_EVALUATOR_STREAM_BYTES + 1) as u64)
            .read_to_end(&mut bytes);
        if bytes.len() > MAX_PRAXIS_EVALUATOR_STREAM_BYTES {
            stderr_overflow.store(true, Ordering::SeqCst);
        }
        result.map(|_| bytes)
    });

    let status = loop {
        if overflow.load(Ordering::SeqCst) || started.elapsed() > PRAXIS_EVALUATOR_PROCESS_TIMEOUT {
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout_reader.join();
            let _ = stderr_reader.join();
            if overflow.load(Ordering::SeqCst) {
                bail!("Praxis evaluator exceeded its bounded output limit");
            }
            bail!("Praxis evaluator exceeded its 30-second process wall limit");
        }
        if let Some(status) = child.try_wait()? {
            // Reap the complete evaluator process group so a child process
            // cannot keep its output pipes open after the direct child exits.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            break status;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let stdout = stdout_reader
        .join()
        .map_err(|_| anyhow!("Evaluator stdout reader panicked"))??;
    let stderr = stderr_reader
        .join()
        .map_err(|_| anyhow!("Evaluator stderr reader panicked"))??;
    ensure!(
        stdout.len() <= MAX_PRAXIS_EVALUATOR_STREAM_BYTES
            && stderr.len() <= MAX_PRAXIS_EVALUATOR_STREAM_BYTES,
        "Praxis evaluator exceeded its bounded output limit"
    );
    Ok(BoundedChildOutput {
        status,
        stdout,
        stderr,
        elapsed: started.elapsed(),
    })
}

struct PraxisEvaluationOverrides<'a> {
    snapshot: Option<&'a Path>,
    map: Option<&'a Path>,
    scenarios: Option<&'a Path>,
}

fn run_and_record_praxis_candidate_evaluation(
    store: &Store,
    cfg: &Config,
    candidate_id: &str,
    evaluator_binary: &Path,
    overrides: PraxisEvaluationOverrides<'_>,
    approve: bool,
) -> Result<serde_json::Value> {
    let PraxisEvaluationOverrides {
        snapshot: snapshot_override,
        map: map_override,
        scenarios: scenarios_override,
    } = overrides;
    security::authorize("human-cli", "candidate.evaluate")?;
    ensure!(
        approve,
        "Running and recording Praxis evaluation requires --approve"
    );
    let evaluator_bytes = security::read_regular_bytes(
        evaluator_binary,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    let evaluator_sha256 = format!("{:x}", Sha256::digest(&evaluator_bytes));
    let (candidate, artifact) =
        store.native_candidate_bundle(candidate_id, &cfg.home.join("training-artifacts"))?;
    ensure!(
        candidate.role == "praxis" && candidate.capability == "maze.executor.dispatch.v1",
        "Praxis evaluator requires an inactive maze dispatcher candidate"
    );

    let root = std::env::temp_dir();
    let run_path = root.join(format!("cogfabric-praxis-eval-{}", uuid::Uuid::new_v4()));
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&run_path)?;
    let run_dir = PraxisEvaluationRunDirectory(run_path);
    let evaluator_copy = run_dir.0.join("evaluator");
    write_new_private_file(&evaluator_copy, &evaluator_bytes, 0o500)?;
    let artifact_path = run_dir.0.join("candidate.bundle");
    write_new_private_file(&artifact_path, &artifact, 0o400)?;
    let snapshot_path = run_dir.0.join("snapshot.json");
    let report_path = run_dir.0.join("report.json");

    let source_bytes = if let Some(source_path) = snapshot_override {
        security::read_regular_bytes(source_path, research_snapshot_limit())?;
        let map_path = map_override.ok_or_else(|| anyhow!("External snapshot requires --map"))?;
        let scenario_path =
            scenarios_override.ok_or_else(|| anyhow!("External snapshot requires --scenarios"))?;
        Some((
            security::read_regular_bytes(
                map_path,
                cogfabric::store::praxis_candidate_evaluations::MAX_EXTERNAL_SOURCE_FILE_BYTES,
            )?,
            security::read_regular_bytes(
                scenario_path,
                cogfabric::store::praxis_candidate_evaluations::MAX_EXTERNAL_SOURCE_FILE_BYTES,
            )?,
        ))
    } else {
        ensure!(
            map_override.is_none() && scenarios_override.is_none(),
            "--map and --scenarios require --snapshot"
        );
        None
    };
    let snapshot_run = if let Some(source_path) = snapshot_override {
        let bytes = security::read_regular_bytes(source_path, research_snapshot_limit())?;
        write_new_private_file(&snapshot_path, &bytes, 0o400)?;
        None
    } else {
        let run = run_bounded_evaluator_process(
            &evaluator_copy,
            &[
                "snapshot",
                "--output",
                snapshot_path
                    .to_str()
                    .ok_or_else(|| anyhow!("Invalid snapshot path"))?,
            ],
            &run_dir.0,
        )?;
        ensure!(
            run.status.success(),
            "Praxis evaluator snapshot command failed"
        );
        Some(run)
    };
    let snapshot_bytes = security::read_regular_bytes(&snapshot_path, research_snapshot_limit())?;
    let snapshot_sha256 = format!("{:x}", Sha256::digest(&snapshot_bytes));
    let artifact_sha256 = format!("{:x}", Sha256::digest(&artifact));
    let artifact_arg = artifact_path
        .to_str()
        .ok_or_else(|| anyhow!("Invalid artifact path"))?;
    let snapshot_arg = snapshot_path
        .to_str()
        .ok_or_else(|| anyhow!("Invalid snapshot path"))?;
    let report_arg = report_path
        .to_str()
        .ok_or_else(|| anyhow!("Invalid report path"))?;
    let evaluation_run = run_bounded_evaluator_process(
        &evaluator_copy,
        &[
            "evaluate",
            "--artifact-bundle",
            artifact_arg,
            "--artifact-sha256",
            &artifact_sha256,
            "--snapshot",
            snapshot_arg,
            "--snapshot-sha256",
            &snapshot_sha256,
            "--report",
            report_arg,
        ],
        &run_dir.0,
    )?;
    ensure!(
        evaluation_run.status.success(),
        "Praxis evaluator process failed"
    );
    let report_bytes = security::read_regular_bytes(
        &report_path,
        cogfabric::store::praxis_candidate_evaluations::MAX_REPORT_BYTES,
    )?;
    let after_run = security::read_regular_bytes(
        &evaluator_copy,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    ensure!(
        format!("{:x}", Sha256::digest(&after_run)) == evaluator_sha256,
        "Praxis evaluator executable changed during the supervised run"
    );
    let stdout_bytes = u32::try_from(
        snapshot_run.as_ref().map_or(0, |run| run.stdout.len()) + evaluation_run.stdout.len(),
    )?;
    let stderr_bytes = u32::try_from(
        snapshot_run.as_ref().map_or(0, |run| run.stderr.len()) + evaluation_run.stderr.len(),
    )?;
    let observed_wall_millis = u32::try_from(
        snapshot_run
            .as_ref()
            .map_or_else(|| Duration::ZERO, |run| run.elapsed)
            .saturating_add(evaluation_run.elapsed)
            .as_millis(),
    )?;
    let receipt =
        cogfabric::store::praxis_candidate_evaluations::PraxisEvaluationExecutionReceipt {
            format_version: 1,
            supervisor_id: "cogfabric.native_candidate_cli.praxis_evaluator.v1".into(),
            evaluator_sha256,
            artifact_sha256,
            snapshot_sha256,
            report_sha256: format!("{:x}", Sha256::digest(&report_bytes)),
            process_exit_codes: if let Some(snapshot_run) = &snapshot_run {
                vec![
                    snapshot_run.status.code().unwrap_or(-1),
                    evaluation_run.status.code().unwrap_or(-1),
                ]
            } else {
                vec![evaluation_run.status.code().unwrap_or(-1)]
            },
            timed_out: false,
            max_process_wall_millis: 30_000,
            max_cpu_seconds: 30,
            max_address_space_bytes: 1024 * 1024 * 1024,
            max_output_bytes_per_stream: MAX_PRAXIS_EVALUATOR_STREAM_BYTES as u32,
            max_snapshot_bytes: research_snapshot_limit() as u32,
            max_report_bytes: cogfabric::store::praxis_candidate_evaluations::MAX_REPORT_BYTES
                as u32,
            observed_wall_millis,
            stdout_bytes,
            stderr_bytes,
        };
    if snapshot_override.is_some() {
        let (map_bytes, scenario_bytes) = source_bytes
            .as_ref()
            .ok_or_else(|| anyhow!("External snapshot source bytes are missing"))?;
        Ok(serde_json::to_value(
            store.record_external_praxis_candidate_evaluation_with_receipt(
                cogfabric::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                    candidate_id,
                    report_bytes: &report_bytes,
                    snapshot_bytes: &snapshot_bytes,
                    map_bytes,
                    scenario_bytes,
                    evaluator_binary_bytes: &evaluator_bytes,
                    human_approve: approve,
                    artifact_root: &cfg.home.join("training-artifacts"),
                },
                &receipt,
            )?,
        )?)
    } else {
        Ok(serde_json::to_value(
            store.record_praxis_candidate_evaluation_with_receipt(
                candidate_id,
                &report_bytes,
                &evaluator_bytes,
                &receipt,
                approve,
                &cfg.home.join("training-artifacts"),
            )?,
        )?)
    }
}

fn research_snapshot_limit() -> usize {
    64 * 1024
}

struct GraphOutcomeEvaluationInputs<'a> {
    snapshot: &'a Path,
    map: &'a Path,
    scenarios: &'a Path,
    standalone_solver_bundle: &'a Path,
    pair_solver_bundle: &'a Path,
    critic_bundle: &'a Path,
    pair_contract: &'a Path,
    praxis_bundle: &'a Path,
}

fn run_and_record_graph_outcome_evaluation(
    store: &Store,
    inputs: GraphOutcomeEvaluationInputs<'_>,
    evaluator_binary: &Path,
    approve: bool,
) -> Result<serde_json::Value> {
    let GraphOutcomeEvaluationInputs {
        snapshot: snapshot_source,
        map: map_source,
        scenarios: scenario_source,
        standalone_solver_bundle: standalone_solver_source,
        pair_solver_bundle: pair_solver_source,
        critic_bundle: critic_source,
        pair_contract: pair_contract_source,
        praxis_bundle: praxis_source,
    } = inputs;
    security::authorize("human-cli", "candidate.evaluate")?;
    ensure!(
        approve,
        "Running and recording graph outcome evaluation requires --approve"
    );
    use cogfabric::store::graph_outcome_evaluations as graph_outcomes;

    let snapshot_bytes =
        security::read_regular_bytes(snapshot_source, graph_outcomes::MAX_SNAPSHOT_BYTES)?;
    let map_bytes = security::read_regular_bytes(map_source, graph_outcomes::MAX_SOURCE_BYTES)?;
    let scenario_bytes =
        security::read_regular_bytes(scenario_source, graph_outcomes::MAX_SOURCE_BYTES)?;
    let standalone_solver_bytes =
        security::read_regular_bytes(standalone_solver_source, graph_outcomes::MAX_BUNDLE_BYTES)?;
    let pair_solver_bytes =
        security::read_regular_bytes(pair_solver_source, graph_outcomes::MAX_BUNDLE_BYTES)?;
    let critic_bytes =
        security::read_regular_bytes(critic_source, graph_outcomes::MAX_BUNDLE_BYTES)?;
    let pair_contract_bytes = security::read_regular_bytes(
        pair_contract_source,
        graph_outcomes::MAX_PAIR_CONTRACT_BYTES,
    )?;
    let praxis_bytes =
        security::read_regular_bytes(praxis_source, graph_outcomes::MAX_BUNDLE_BYTES)?;
    let evaluator_bytes =
        security::read_regular_bytes(evaluator_binary, graph_outcomes::MAX_EVALUATOR_BYTES)?;

    let run_path = std::env::temp_dir().join(format!(
        "cogfabric-graph-outcome-eval-{}",
        uuid::Uuid::new_v4()
    ));
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&run_path)?;
    let run_dir = PraxisEvaluationRunDirectory(run_path);
    let evaluator_copy = run_dir.0.join("evaluator");
    let snapshot_path = run_dir.0.join("snapshot.json");
    let map_path = run_dir.0.join("source.map");
    let scenario_path = run_dir.0.join("source.scen");
    let standalone_solver_path = run_dir.0.join("standalone-solver.bundle");
    let pair_solver_path = run_dir.0.join("pair-solver.bundle");
    let critic_path = run_dir.0.join("critic.bundle");
    let pair_contract_path = run_dir.0.join("pair-contract.json");
    let praxis_path = run_dir.0.join("praxis.bundle");
    let report_path = run_dir.0.join("report.json");
    for (path, bytes, mode) in [
        (&evaluator_copy, evaluator_bytes.as_slice(), 0o500),
        (&snapshot_path, snapshot_bytes.as_slice(), 0o400),
        (&map_path, map_bytes.as_slice(), 0o400),
        (&scenario_path, scenario_bytes.as_slice(), 0o400),
        (
            &standalone_solver_path,
            standalone_solver_bytes.as_slice(),
            0o400,
        ),
        (&pair_solver_path, pair_solver_bytes.as_slice(), 0o400),
        (&critic_path, critic_bytes.as_slice(), 0o400),
        (&pair_contract_path, pair_contract_bytes.as_slice(), 0o400),
        (&praxis_path, praxis_bytes.as_slice(), 0o400),
    ] {
        write_new_private_file(path, bytes, mode)?;
    }

    let evaluator_sha256 = format!("{:x}", Sha256::digest(&evaluator_bytes));
    let snapshot_sha256 = format!("{:x}", Sha256::digest(&snapshot_bytes));
    let standalone_solver_sha256 = format!("{:x}", Sha256::digest(&standalone_solver_bytes));
    let pair_solver_sha256 = format!("{:x}", Sha256::digest(&pair_solver_bytes));
    let critic_sha256 = format!("{:x}", Sha256::digest(&critic_bytes));
    let pair_contract_sha256 = format!("{:x}", Sha256::digest(&pair_contract_bytes));
    let praxis_sha256 = format!("{:x}", Sha256::digest(&praxis_bytes));
    let run = run_bounded_evaluator_process_with_file_limit(
        &evaluator_copy,
        &[
            "evaluate",
            "--snapshot",
            snapshot_path.to_str().context("Invalid snapshot path")?,
            "--snapshot-sha256",
            &snapshot_sha256,
            "--solver-bundle",
            standalone_solver_path
                .to_str()
                .context("Invalid standalone Solver bundle path")?,
            "--solver-sha256",
            &standalone_solver_sha256,
            "--pair-solver-bundle",
            pair_solver_path
                .to_str()
                .context("Invalid pair Solver bundle path")?,
            "--pair-solver-sha256",
            &pair_solver_sha256,
            "--critic-bundle",
            critic_path.to_str().context("Invalid Critic bundle path")?,
            "--critic-sha256",
            &critic_sha256,
            "--pair-contract",
            pair_contract_path
                .to_str()
                .context("Invalid pair contract path")?,
            "--pair-contract-sha256",
            &pair_contract_sha256,
            "--praxis-bundle",
            praxis_path.to_str().context("Invalid Praxis bundle path")?,
            "--praxis-sha256",
            &praxis_sha256,
            "--report",
            report_path.to_str().context("Invalid report path")?,
        ],
        &run_dir.0,
        graph_outcomes::MAX_REPORT_BYTES,
    )?;
    ensure!(
        run.status.success(),
        "Graph outcome evaluator process failed"
    );
    let report_bytes =
        security::read_regular_bytes(&report_path, graph_outcomes::MAX_REPORT_BYTES)?;
    validate_evaluator_binary_report_binding(&report_bytes, &evaluator_bytes)?;
    let after_run =
        security::read_regular_bytes(&evaluator_copy, graph_outcomes::MAX_EVALUATOR_BYTES)?;
    ensure!(
        format!("{:x}", Sha256::digest(&after_run)) == evaluator_sha256,
        "Graph outcome evaluator executable changed during the supervised run"
    );
    let receipt = cogfabric::store::native_candidates::NativeEvaluationExecutionReceipt {
        format_version: 1,
        supervisor_id: "cogfabric.native_candidate_cli.graph_outcome_evaluator.v1".into(),
        evaluator_sha256,
        artifact_sha256: graph_outcomes::composite_artifact_sha256(&report_bytes)?,
        snapshot_sha256,
        report_sha256: format!("{:x}", Sha256::digest(&report_bytes)),
        process_exit_codes: vec![run.status.code().unwrap_or(-1)],
        timed_out: false,
        max_process_wall_millis: 30_000,
        max_cpu_seconds: 30,
        max_address_space_bytes: 1024 * 1024 * 1024,
        max_output_bytes_per_stream: MAX_PRAXIS_EVALUATOR_STREAM_BYTES as u32,
        max_snapshot_bytes: graph_outcomes::MAX_SNAPSHOT_BYTES as u32,
        max_report_bytes: graph_outcomes::MAX_REPORT_BYTES as u32,
        observed_wall_millis: u32::try_from(run.elapsed.as_millis())?,
        stdout_bytes: u32::try_from(run.stdout.len())?,
        stderr_bytes: u32::try_from(run.stderr.len())?,
    };
    Ok(serde_json::to_value(
        store.record_graph_outcome_evaluation(graph_outcomes::GraphOutcomeEvaluationRecord {
            report_bytes: &report_bytes,
            snapshot_bytes: &snapshot_bytes,
            map_bytes: &map_bytes,
            scenario_bytes: &scenario_bytes,
            standalone_solver_bundle: &standalone_solver_bytes,
            pair_solver_bundle: &pair_solver_bytes,
            critic_bundle: &critic_bytes,
            pair_contract_bytes: &pair_contract_bytes,
            praxis_bundle: &praxis_bytes,
            evaluator_binary_bytes: &evaluator_bytes,
            execution_receipt: Some(&receipt),
        })?,
    )?)
}

fn run_and_record_graph_explorer_evaluation(
    store: &Store,
    cfg: &Config,
    candidate_id: &str,
    snapshot_source: &Path,
    evaluator_binary: &Path,
    approve: bool,
) -> Result<serde_json::Value> {
    security::authorize("human-cli", "candidate.evaluate")?;
    ensure!(
        approve,
        "Running and recording Explorer evaluation requires --approve"
    );
    let evaluator_bytes = security::read_regular_bytes(
        evaluator_binary,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    let evaluator_sha256 = format!("{:x}", Sha256::digest(&evaluator_bytes));
    let snapshot_bytes = security::read_regular_bytes(snapshot_source, research_snapshot_limit())?;
    let snapshot_sha256 = format!("{:x}", Sha256::digest(&snapshot_bytes));
    let (candidate, artifact) =
        store.native_candidate_bundle(candidate_id, &cfg.home.join("training-artifacts"))?;
    ensure!(
        candidate.role == "explorer" && candidate.capability == "path.explore",
        "Graph Explorer evaluation requires an inactive path.explore candidate"
    );

    let run_path =
        std::env::temp_dir().join(format!("cogfabric-explorer-eval-{}", uuid::Uuid::new_v4()));
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&run_path)?;
    let run_dir = PraxisEvaluationRunDirectory(run_path);
    let evaluator_copy = run_dir.0.join("evaluator");
    let artifact_path = run_dir.0.join("candidate.bundle");
    let snapshot_path = run_dir.0.join("snapshot.json");
    let report_path = run_dir.0.join("report.json");
    write_new_private_file(&evaluator_copy, &evaluator_bytes, 0o500)?;
    write_new_private_file(&artifact_path, &artifact, 0o400)?;
    write_new_private_file(&snapshot_path, &snapshot_bytes, 0o400)?;

    let artifact_sha256 = format!("{:x}", Sha256::digest(&artifact));
    let run = run_bounded_evaluator_process(
        &evaluator_copy,
        &[
            "evaluate",
            "--artifact-bundle",
            artifact_path.to_str().context("Invalid artifact path")?,
            "--artifact-sha256",
            &artifact_sha256,
            "--snapshot",
            snapshot_path.to_str().context("Invalid snapshot path")?,
            "--snapshot-sha256",
            &snapshot_sha256,
            "--report",
            report_path.to_str().context("Invalid report path")?,
        ],
        &run_dir.0,
    )?;
    ensure!(
        run.status.success(),
        "Graph Explorer evaluator process failed"
    );
    let report_bytes = security::read_regular_bytes(
        &report_path,
        cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES,
    )?;
    validate_evaluator_binary_report_binding(&report_bytes, &evaluator_bytes)?;
    let after_run = security::read_regular_bytes(
        &evaluator_copy,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    ensure!(
        format!("{:x}", Sha256::digest(&after_run)) == evaluator_sha256,
        "Graph Explorer evaluator executable changed during the supervised run"
    );
    let receipt = cogfabric::store::native_candidates::NativeEvaluationExecutionReceipt {
        format_version: 1,
        supervisor_id: "cogfabric.native_candidate_cli.graph_explorer_evaluator.v1".into(),
        evaluator_sha256,
        artifact_sha256,
        snapshot_sha256,
        report_sha256: format!("{:x}", Sha256::digest(&report_bytes)),
        process_exit_codes: vec![run.status.code().unwrap_or(-1)],
        timed_out: false,
        max_process_wall_millis: 30_000,
        max_cpu_seconds: 30,
        max_address_space_bytes: 1024 * 1024 * 1024,
        max_output_bytes_per_stream: MAX_PRAXIS_EVALUATOR_STREAM_BYTES as u32,
        max_snapshot_bytes: research_snapshot_limit() as u32,
        max_report_bytes: cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES
            as u32,
        observed_wall_millis: u32::try_from(run.elapsed.as_millis())?,
        stdout_bytes: u32::try_from(run.stdout.len())?,
        stderr_bytes: u32::try_from(run.stderr.len())?,
    };
    Ok(serde_json::to_value(
        store.record_native_candidate_evaluation_with_receipt(
            candidate_id,
            &report_bytes,
            &receipt,
        )?,
    )?)
}

fn run_and_record_graph_verifier_evaluation(
    store: &Store,
    cfg: &Config,
    candidate_id: &str,
    snapshot_source: &Path,
    evaluator_binary: &Path,
    approve: bool,
) -> Result<serde_json::Value> {
    security::authorize("human-cli", "candidate.evaluate")?;
    ensure!(
        approve,
        "Running and recording Verifier evaluation requires --approve"
    );
    let evaluator_bytes = security::read_regular_bytes(
        evaluator_binary,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    let evaluator_sha256 = format!("{:x}", Sha256::digest(&evaluator_bytes));
    let snapshot_bytes = security::read_regular_bytes(snapshot_source, 16_000_000)?;
    let snapshot_sha256 = format!("{:x}", Sha256::digest(&snapshot_bytes));
    let (candidate, artifact) =
        store.native_candidate_bundle(candidate_id, &cfg.home.join("training-artifacts"))?;
    ensure!(
        candidate.role == "verifier" && candidate.capability == "path.assess",
        "Graph Verifier evaluation requires an inactive path.assess candidate"
    );

    let run_path =
        std::env::temp_dir().join(format!("cogfabric-verifier-eval-{}", uuid::Uuid::new_v4()));
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&run_path)?;
    let run_dir = PraxisEvaluationRunDirectory(run_path);
    let evaluator_copy = run_dir.0.join("evaluator");
    let artifact_path = run_dir.0.join("candidate.bundle");
    let snapshot_path = run_dir.0.join("snapshot.json");
    let report_path = run_dir.0.join("report.json");
    write_new_private_file(&evaluator_copy, &evaluator_bytes, 0o500)?;
    write_new_private_file(&artifact_path, &artifact, 0o400)?;
    write_new_private_file(&snapshot_path, &snapshot_bytes, 0o400)?;

    let artifact_sha256 = format!("{:x}", Sha256::digest(&artifact));
    let run = run_bounded_evaluator_process(
        &evaluator_copy,
        &[
            "evaluate",
            "--artifact-bundle",
            artifact_path.to_str().context("Invalid artifact path")?,
            "--artifact-sha256",
            &artifact_sha256,
            "--snapshot",
            snapshot_path.to_str().context("Invalid snapshot path")?,
            "--snapshot-sha256",
            &snapshot_sha256,
            "--report",
            report_path.to_str().context("Invalid report path")?,
        ],
        &run_dir.0,
    )?;
    ensure!(
        run.status.success(),
        "Graph Verifier evaluator process failed"
    );
    let report_bytes = security::read_regular_bytes(
        &report_path,
        cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES,
    )?;
    validate_evaluator_binary_report_binding(&report_bytes, &evaluator_bytes)?;
    let after_run = security::read_regular_bytes(
        &evaluator_copy,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    ensure!(
        format!("{:x}", Sha256::digest(&after_run)) == evaluator_sha256,
        "Graph Verifier evaluator executable changed during the supervised run"
    );
    let receipt = cogfabric::store::native_candidates::NativeEvaluationExecutionReceipt {
        format_version: 1,
        supervisor_id: "cogfabric.native_candidate_cli.graph_verifier_evaluator.v1".into(),
        evaluator_sha256,
        artifact_sha256,
        snapshot_sha256,
        report_sha256: format!("{:x}", Sha256::digest(&report_bytes)),
        process_exit_codes: vec![run.status.code().unwrap_or(-1)],
        timed_out: false,
        max_process_wall_millis: 30_000,
        max_cpu_seconds: 30,
        max_address_space_bytes: 1024 * 1024 * 1024,
        max_output_bytes_per_stream: MAX_PRAXIS_EVALUATOR_STREAM_BYTES as u32,
        max_snapshot_bytes: 16_000_000,
        max_report_bytes: cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES
            as u32,
        observed_wall_millis: u32::try_from(run.elapsed.as_millis())?,
        stdout_bytes: u32::try_from(run.stdout.len())?,
        stderr_bytes: u32::try_from(run.stderr.len())?,
    };
    Ok(serde_json::to_value(
        store.record_native_candidate_evaluation_with_receipt(
            candidate_id,
            &report_bytes,
            &receipt,
        )?,
    )?)
}

fn run_and_record_waypoint_planner_evaluation(
    store: &Store,
    cfg: &Config,
    candidate_id: &str,
    snapshot_source: &Path,
    evaluator_binary: &Path,
    approve: bool,
) -> Result<serde_json::Value> {
    security::authorize("human-cli", "candidate.evaluate")?;
    ensure!(
        approve,
        "Running and recording Planner evaluation requires --approve"
    );
    let evaluator_bytes = security::read_regular_bytes(
        evaluator_binary,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    let evaluator_sha256 = format!("{:x}", Sha256::digest(&evaluator_bytes));
    let snapshot_bytes = security::read_regular_bytes(snapshot_source, 4_000_000)?;
    let snapshot_sha256 = format!("{:x}", Sha256::digest(&snapshot_bytes));
    let (candidate, artifact) =
        store.native_candidate_bundle(candidate_id, &cfg.home.join("training-artifacts"))?;
    ensure!(
        candidate.role == "planner" && candidate.capability == "waypoint.plan",
        "Waypoint Planner evaluation requires an inactive waypoint.plan candidate"
    );

    let run_path = std::env::temp_dir().join(format!(
        "cogfabric-waypoint-planner-eval-{}",
        uuid::Uuid::new_v4()
    ));
    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700).create(&run_path)?;
    let run_dir = PraxisEvaluationRunDirectory(run_path);
    let evaluator_copy = run_dir.0.join("evaluator");
    let artifact_path = run_dir.0.join("candidate.bundle");
    let snapshot_path = run_dir.0.join("snapshot.json");
    let report_path = run_dir.0.join("report.json");
    write_new_private_file(&evaluator_copy, &evaluator_bytes, 0o500)?;
    write_new_private_file(&artifact_path, &artifact, 0o400)?;
    write_new_private_file(&snapshot_path, &snapshot_bytes, 0o400)?;

    let artifact_sha256 = format!("{:x}", Sha256::digest(&artifact));
    let run = run_bounded_evaluator_process(
        &evaluator_copy,
        &[
            "evaluate",
            "--artifact-bundle",
            artifact_path.to_str().context("Invalid artifact path")?,
            "--artifact-sha256",
            &artifact_sha256,
            "--snapshot",
            snapshot_path.to_str().context("Invalid snapshot path")?,
            "--snapshot-sha256",
            &snapshot_sha256,
            "--report",
            report_path.to_str().context("Invalid report path")?,
        ],
        &run_dir.0,
    )?;
    ensure!(
        run.status.success(),
        "Waypoint Planner evaluator process failed"
    );
    let report_bytes = security::read_regular_bytes(
        &report_path,
        cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES,
    )?;
    validate_evaluator_binary_report_binding(&report_bytes, &evaluator_bytes)?;
    let after_run = security::read_regular_bytes(
        &evaluator_copy,
        cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
    )?;
    ensure!(
        format!("{:x}", Sha256::digest(&after_run)) == evaluator_sha256,
        "Waypoint Planner evaluator executable changed during the supervised run"
    );
    let receipt = cogfabric::store::native_candidates::NativeEvaluationExecutionReceipt {
        format_version: 1,
        supervisor_id: "cogfabric.native_candidate_cli.waypoint_planner_evaluator.v1".into(),
        evaluator_sha256,
        artifact_sha256,
        snapshot_sha256,
        report_sha256: format!("{:x}", Sha256::digest(&report_bytes)),
        process_exit_codes: vec![run.status.code().unwrap_or(-1)],
        timed_out: false,
        max_process_wall_millis: 30_000,
        max_cpu_seconds: 30,
        max_address_space_bytes: 1024 * 1024 * 1024,
        max_output_bytes_per_stream: MAX_PRAXIS_EVALUATOR_STREAM_BYTES as u32,
        max_snapshot_bytes: 4_000_000,
        max_report_bytes: cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES
            as u32,
        observed_wall_millis: u32::try_from(run.elapsed.as_millis())?,
        stdout_bytes: u32::try_from(run.stdout.len())?,
        stderr_bytes: u32::try_from(run.stderr.len())?,
    };
    Ok(serde_json::to_value(
        store.record_native_candidate_evaluation_with_receipt(
            candidate_id,
            &report_bytes,
            &receipt,
        )?,
    )?)
}

fn validate_evaluator_binary_report_binding(
    report_bytes: &[u8],
    binary_bytes: &[u8],
) -> Result<()> {
    let report = cogfabric::strict_json::value(
        report_bytes,
        cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES,
    )?;
    let declared = report
        .get("evaluator_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Evaluation report is missing evaluator_sha256"))?;
    let actual = format!("{:x}", Sha256::digest(binary_bytes));
    if declared != actual {
        bail!("Evaluation report evaluator_sha256 does not match the supplied evaluator binary")
    }
    Ok(())
}

#[cfg(test)]
mod evaluator_binary_binding_tests {
    use super::{run_bounded_evaluator_process, validate_evaluator_binary_report_binding};
    use sha2::{Digest, Sha256};
    use std::{fs, os::unix::fs::DirBuilderExt, time::Duration};

    #[test]
    fn report_must_bind_the_supplied_evaluator_binary() {
        let binary = b"reviewed evaluator fixture";
        let report = serde_json::json!({
            "evaluator_sha256": format!("{:x}", Sha256::digest(binary))
        });
        let report = serde_json::to_vec(&report).unwrap();
        assert!(validate_evaluator_binary_report_binding(&report, binary).is_ok());
        assert!(validate_evaluator_binary_report_binding(&report, b"different binary").is_err());
        assert!(validate_evaluator_binary_report_binding(b"{}", binary).is_err());
        assert!(
            validate_evaluator_binary_report_binding(b"{\"evaluator_sha256\":", binary).is_err()
        );
    }

    #[test]
    fn evaluator_supervisor_runs_a_direct_child_with_bounded_output() {
        let cwd =
            std::env::temp_dir().join(format!("evaluator-supervisor-{}", uuid::Uuid::new_v4()));
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700).create(&cwd).unwrap();
        let output =
            run_bounded_evaluator_process(&std::env::current_exe().unwrap(), &["--help"], &cwd)
                .unwrap();
        assert!(output.status.success());
        assert!(!output.stdout.is_empty());
        assert!(output.stdout.len() <= super::MAX_PRAXIS_EVALUATOR_STREAM_BYTES);
        assert!(output.stderr.len() <= super::MAX_PRAXIS_EVALUATOR_STREAM_BYTES);
        assert!(output.elapsed <= Duration::from_secs(30));
        fs::remove_dir_all(cwd).unwrap();
    }
}

#[derive(Parser)]
#[command(
    name = "cogfabric",
    version,
    about = "Resource-bounded Rust cognitive coordination runtime"
)]
struct Cli {
    #[arg(long, global = true)]
    home: Option<PathBuf>,
    #[arg(long, global = true)]
    backend: Option<String>,
    #[arg(long, global = true)]
    json: bool,
    /// Execute supported typed tools in the compiled same-image module worker.
    #[arg(long, global = true)]
    typed_module_worker: bool,
    /// Install hash-pinned no-import Wasm experts (requires wasm-experts).
    #[arg(long, global = true, conflicts_with = "typed_module_worker")]
    wasm_expert: Vec<PathBuf>,
    /// Optional isolated secondary verifier; requires a wasm-verifier feature build.
    #[arg(long, global = true, requires = "verifier_wasm_sha256")]
    verifier_wasm: Option<PathBuf>,
    #[arg(long, global = true, requires = "verifier_wasm")]
    verifier_wasm_sha256: Option<String>,
    /// Explicit operator policy for task-driven local model lifecycle.
    #[arg(long, global = true)]
    native_lifecycle_policy: Option<PathBuf>,
    #[arg(long, global = true, requires = "native_lifecycle_policy")]
    approve_native_lifecycle: bool,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    #[command(hide = true)]
    ModuleWorker {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true)]
    AgentWorker {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true)]
    InferenceWorker {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true)]
    ArithmeticWorker {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true)]
    SqlWorker {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    Init,
    #[command(hide = true)]
    GpuNvmlWorker,
    /// Publish a new immutable version of an operator-declared project profile.
    ProjectPublish {
        #[arg(long)]
        manifest: PathBuf,
    },
    /// Inspect one explicitly selected id@version profile without modifying state.
    ProjectShow {
        reference: String,
    },
    ProjectList,
    /// Publish a bounded schema-based project-memory revision; never imports a transcript.
    ProjectMemoryPublish {
        manifest: PathBuf,
    },
    /// Propose an episode-backed project-memory lesson for operator review.
    ProjectMemoryPropose {
        manifest: PathBuf,
    },
    /// List bounded lesson proposals and their review state.
    ProjectMemoryProposals,
    /// Inspect one proposal and its hash-only episode provenance.
    ProjectMemoryProposalShow {
        id: String,
    },
    /// Record one terminal operator review decision for a proposal.
    ProjectMemoryReview {
        id: String,
        #[arg(value_parser = ["approve", "reject"])]
        decision: String,
    },
    /// Publish an approved proposal after revalidating all source snapshots.
    ProjectMemoryPublishProposal {
        id: String,
    },
    /// Read schema-based memory revisions for an exact project profile.
    ProjectMemoryShow {
        reference: String,
    },
    /// Search published lessons only within explicitly supplied profiles.
    ProjectMemorySearch {
        query: String,
        #[arg(long = "project", required = true)]
        project_refs: Vec<String>,
        #[arg(long, default_value_t = 20)]
        limit: u32,
    },
    /// Inspect explicit pairwise contradictions in a memory draft without publishing it.
    ProjectMemoryConflicts {
        manifest: PathBuf,
    },
    Status,
    SelfTest,
    SecurityEval,
    SecurityCorpusEvaluate {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        sha256: String,
    },
    /// Inspect reviewed retry evidence without initializing runtime state.
    RetryStudyEvaluate {
        study: PathBuf,
        #[arg(long)]
        thresholds: PathBuf,
    },
    WorkflowStudyEvaluate {
        study: PathBuf,
        #[arg(long)]
        thresholds: PathBuf,
    },
    Diagnostics {
        #[arg(long)]
        probe_inference: bool,
        #[arg(long)]
        probe_gpu: bool,
        /// Select the GPU sensor explicitly; NVML requires the nvml-gpu build feature.
        #[arg(long, requires = "probe_gpu", value_parser = ["nvidia-smi", "nvml"])]
        gpu_sensor: Option<String>,
        #[arg(long)]
        probe_registered_models: bool,
    },
    ResumePreview {
        id: String,
        #[arg(long, requires = "retry_thresholds")]
        retry_study: Option<PathBuf>,
        #[arg(long, requires = "retry_study")]
        retry_thresholds: Option<PathBuf>,
    },
    NativeResumePreview {
        id: String,
        #[arg(long)]
        policy: PathBuf,
    },
    ResumeTask {
        id: String,
        #[arg(long)]
        human_approve: bool,
        /// Reconstruct the fixed builtin worker from matching recorded sources.
        #[arg(long)]
        restore_builtin_worker: bool,
        /// Reconstruct the original pinned Wasm experts from operator manifests.
        #[arg(long, conflicts_with_all = ["restore_builtin_worker", "native_policy"])]
        restore_wasm_expert: Vec<PathBuf>,
        /// Restore the original approved native model/instance policy.
        #[arg(long, conflicts_with = "restore_builtin_worker")]
        native_policy: Option<PathBuf>,
        #[arg(long, requires = "retry_thresholds")]
        retry_study: Option<PathBuf>,
        #[arg(long, requires = "retry_study")]
        retry_thresholds: Option<PathBuf>,
    },
    RecoverRevisionResult {
        id: String,
        #[arg(long)]
        human_approve: bool,
    },
    RecoverAdvisoryResult {
        id: String,
        #[arg(long)]
        human_approve: bool,
    },
    /// Dispatch only a checkpointed terminal language request within its original budget.
    ResumeLanguagePresentation {
        id: String,
        #[arg(long)]
        human_approve: bool,

        /// Original immutable native lifecycle policy; instance bindings must still match.
        #[arg(long, requires = "human_approve")]
        native_policy: Option<PathBuf>,
    },
    /// Restore an already published final language response without model replay.
    RecoverLanguageResult {
        id: String,
    },
    RecoverVerifiedResult {
        id: String,
    },
    RecoverTasks,
    RecoverWorkers,
    WorkerFilesPreview {
        #[arg(long, default_value_t = 0)]
        after: u64,
        #[arg(long, default_value_t = 128)]
        limit: u32,
    },
    WorkerFilesApply {
        plan: PathBuf,
        #[arg(long)]
        human_approve: bool,
    },
    StorageStatus,
    /// Checkpoint and truncate the WAL without evicting active readers.
    StorageCheckpoint,
    WatchTask {
        id: String,
        #[arg(long, default_value = "0")]
        after: u64,
    },
    Backup {
        #[arg(long)]
        include_rag_artifacts: bool,
    },
    RestoreDatabase {
        snapshot: PathBuf,
        #[arg(long)]
        checksum: String,
        #[arg(long)]
        destination: PathBuf,
        #[arg(long)]
        restore_configuration: bool,
        #[arg(long)]
        restore_rag_artifacts: bool,
        #[arg(long)]
        migrate_schema: bool,
    },
    RetentionPreview {
        #[arg(long)]
        before_unix: u64,
        #[arg(long, default_value = "100")]
        limit: u32,
    },
    RetentionApply {
        plan: PathBuf,
        #[arg(long)]
        human_approve: bool,
    },
    TaskProgress {
        id: String,
        #[arg(long, default_value = "0")]
        after: u64,
        #[arg(long)]
        socket: bool,
    },
    CancelTask {
        id: String,
    },
    ResidencyLoad {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "2048")]
        context_length: u32,
        /// Explicit KV-cache placement request; this does not control model-layer placement.
        #[arg(long)]
        offload_kv_cache_to_gpu: Option<bool>,
        #[arg(long)]
        human_approve: bool,
    },
    ResidencyUnload {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        instance_id: String,
        #[arg(long)]
        human_approve: bool,
    },
    /// Run a task with an explicitly approved native model lifecycle request.
    ResidencyRun {
        request: PathBuf,
        #[arg(long)]
        human_approve: bool,
    },
    /// Acknowledge independently stopped unknown native task inference.
    ResidencyTaskResolve {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        task_id: String,
        #[arg(long)]
        human_approve: bool,
        #[arg(long)]
        provider_stop_acknowledged: bool,
    },
    /// Load a model and retain an auditable managed-instance receipt.
    ResidencyManagedLoad {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "2048")]
        context_length: u32,
        /// Require provider-echoed and observed KV-cache GPU/CPU placement.
        #[arg(long)]
        offload_kv_cache_to_gpu: Option<bool>,
        #[arg(long)]
        human_approve: bool,
    },
    /// Release only the instance bound to one active managed-load receipt.
    ResidencyManagedRelease {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        receipt_id: String,
        #[arg(long)]
        human_approve: bool,
    },
    /// Resolve an unknown operation without repeating its provider mutation.
    ResidencyManagedResolve {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        task_id: String,
        #[arg(long)]
        human_approve: bool,
        #[arg(long)]
        provider_stop_acknowledged: bool,
        #[arg(long)]
        retire_stale_cohort: bool,
    },
    /// Retire stale release authority after the operator confirms an empty provider.
    ResidencyManagedAbandon {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        receipt_id: String,
        #[arg(long)]
        human_approve: bool,
        #[arg(long)]
        provider_stop_acknowledged: bool,
    },
    /// Archive a terminal receipt while retaining its immutable evidence.
    ResidencyManagedArchive {
        #[arg(long)]
        receipt_id: String,
        #[arg(long)]
        human_approve: bool,
    },
    /// Inspect one current or archived managed receipt without provider access.
    ResidencyManagedInspect {
        #[arg(long)]
        receipt_id: String,
    },
    /// Inspect local managed receipts without contacting the provider.
    ResidencyManagedStatus {
        #[arg(long)]
        api_base: String,
    },
    ResidencyStatus {
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
    },
    /// Propose model reuse/load/release without mutating the provider.
    ResidencyPlan {
        request: PathBuf,
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
    },
    /// Apply one reviewed residency plan under explicit operator approval.
    ResidencyApply {
        plan: PathBuf,
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
        #[arg(long)]
        human_approve: bool,
    },
    ResidencyInspect {
        id: String,
        #[arg(long)]
        api_base: String,
        #[arg(long)]
        authenticate: bool,
    },
    Models,
    ModelRegister {
        manifest: PathBuf,
    },
    ModelUse {
        id: String,
        version: String,
    },
    ModelEnable {
        id: String,
        version: String,
    },
    ModelDisable {
        id: String,
        version: String,
    },
    Skills,
    SkillRegister {
        manifest: PathBuf,
    },
    SkillActivationPlan {
        changes: PathBuf,
    },
    SkillActivationApply {
        changes: PathBuf,
        #[arg(long)]
        registry_sha256: String,
    },
    SkillActivate {
        id: String,
        version: String,
    },
    /// Atomically disable an explicitly selected set without cascading.
    SkillDisableSet {
        #[arg(required = true, num_args = 1..=256)]
        ids: Vec<String>,
    },
    SkillDisable {
        id: String,
    },
    SkillHealth,
    SkillLookup {
        capability: String,
        #[arg(long, default_value = "*")]
        requirement: String,
    },
    ConfigureLocal {
        #[arg(long)]
        model: String,
        #[arg(long)]
        api_base: Option<String>,
        /// Select an inference role, or `language` to reserve this model for interpretation/presentation only.
        #[arg(long)]
        role: Option<String>,
        #[arg(long, default_value = "0.15")]
        temperature: f64,
        #[arg(long)]
        interface_tokens: Option<usize>,
        #[arg(long, value_parser = ["default", "none", "low", "medium", "high"])]
        reasoning_effort: Option<String>,
        /// Per-call provider deadline; the root task wall limit still applies.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=300))]
        timeout_seconds: Option<u64>,
        /// Maximum concurrent dependency-ready reasoning or expert workflow steps.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=4))]
        parallelism: Option<u64>,
        /// Concurrent independent experts; 1 restores sequential selection.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=4))]
        expert_parallelism: Option<u64>,
    },
    /// Configure a language interface with model-assisted or compiled Noesis routes.
    ConfigureNetwork {
        #[arg(long)]
        language_model: String,
        #[arg(long)]
        reasoning_model: Option<String>,
        /// Run compiled Noesis solvers without any reasoning-role LLM model.
        #[arg(long, visible_alias = "jev-r-only", conflicts_with = "reasoning_model")]
        noesis_only: bool,
        /// Restrict client inference to language roles and complete native typed tasks.
        #[arg(long)]
        native_only_client: bool,
        /// Optional repeated ROLE=MODEL overrides: planner, solver, explorer, critic, reflector.
        #[arg(long = "role", value_name = "ROLE=MODEL")]
        roles: Vec<String>,
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u64).range(1..=4))]
        parallelism: u64,
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u64).range(1..=4))]
        expert_parallelism: u64,
    },
    /// Pin a client tool's capabilities to an observed schema digest.
    ConfigureClientTool {
        #[arg(long)]
        tool: String,
        /// Exact schema hash from a client capability audit.
        #[arg(
            long,
            required_unless_present = "schema_file",
            conflicts_with = "schema_file"
        )]
        schema_sha256: Option<String>,
        /// JSON file containing the client's parameter schema; hashed canonically.
        #[arg(
            long,
            required_unless_present = "schema_sha256",
            conflicts_with = "schema_sha256"
        )]
        schema_file: Option<PathBuf>,
        #[arg(long = "capability", required = true)]
        capabilities: Vec<String>,
        /// Declare this client tool eligible for independent parallel proposals.
        #[arg(long)]
        independent: bool,
        /// Declare a predecessor client tool by exact name; repeat as needed.
        #[arg(long = "after")]
        after: Vec<String>,
        /// JSON object with source_tool, source_pointer and target_pointer; repeat as needed.
        #[arg(long = "binding")]
        bindings: Vec<String>,
        /// JSON object with source_tool, source_pointer and equals; repeat as needed.
        #[arg(long = "condition")]
        conditions: Vec<String>,
    },
    /// Remove an operator-declared client tool route.
    RemoveClientTool {
        #[arg(long)]
        tool: String,
    },
    /// Print an unapproved on-demand native policy draft for configured network routes.
    NativePolicyDraft {
        /// Native provider API endpoint, for example http://127.0.0.1:1234/api/v1.
        #[arg(long)]
        api_base: String,
        /// Additional exact model keys for independently registered experts.
        #[arg(long = "extra-model")]
        extra_models: Vec<String>,
        /// Explicit context length applied to each configured route.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=32768))]
        context_length: u32,
        /// Optional explicit KV-cache placement for every model.
        #[arg(long, action = clap::ArgAction::Set)]
        offload_kv_cache_to_gpu: Option<bool>,
        /// Override one model's context length with MODEL_KEY=NUMBER.
        #[arg(long = "model-context", value_name = "MODEL_KEY=NUMBER")]
        model_contexts: Vec<String>,
        /// Override one model's KV-cache placement with MODEL_KEY=true or MODEL_KEY=false.
        #[arg(long = "model-kv-gpu", value_name = "MODEL_KEY=BOOL")]
        model_kv_placement: Vec<String>,
        /// Override one model's maximum concurrent predictions with MODEL_KEY=COUNT.
        #[arg(long = "model-parallel", value_name = "MODEL_KEY=COUNT")]
        model_parallel_slots: Vec<String>,
        /// Use the separately configured native provider credential.
        #[arg(long)]
        authenticate: bool,
        /// Maximum scope lifetime in seconds.
        #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..=1800))]
        max_lifecycle_seconds: u64,
    },
    ConfigureAuth {
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
    /// Opt the client-facing cogfabric-agent endpoint into bounded Praxis / Noesis orchestration.
    ConfigureAgentCollective {
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
    /// Pin an immutable operator project profile to newly created agent sessions.
    ConfigureAgentProject {
        #[arg(long, required_unless_present = "clear", conflicts_with = "clear")]
        profile: Option<String>,
        #[arg(long)]
        clear: bool,
    },
    ConfigShow,
    ResourceStatus,
    ResourceRelease {
        id: String,
        #[arg(long)]
        human_approve: bool,
    },
    /// Set a reviewed shared inference budget; restart running services to apply it.
    ConfigureResources {
        #[arg(required_unless_present = "disable", conflicts_with = "disable")]
        configuration: Option<PathBuf>,
        #[arg(long)]
        disable: bool,
    },
    ConfigureToolWorker {
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
    ConfigureSqlWorker {
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
    /// Set Linux kernel limits for managed worker processes, not external model servers.
    /// Enable exact wire-token admission through the native llama.cpp API.
    ConfigureInputTokens {
        #[arg(long, conflicts_with_all = ["max_input_tokens", "max_context_tokens", "authenticate"])]
        disable: bool,
        #[arg(long, required_unless_present = "disable")]
        max_input_tokens: Option<u64>,
        #[arg(long, required_unless_present = "disable")]
        max_context_tokens: Option<u32>,
        /// Use the separately scoped COGFABRIC_LLAMA_API_KEY for native endpoints.
        #[arg(long)]
        authenticate: bool,
    },
    ConfigureWorkerLimits {
        #[arg(long, conflicts_with_all = ["address_space_bytes", "cpu_seconds"])]
        clear: bool,
        #[arg(long, required_unless_present = "clear")]
        address_space_bytes: Option<u64>,
        #[arg(long, required_unless_present = "clear")]
        cpu_seconds: Option<u64>,
    },
    ConfigureWorker {
        #[arg(long, action = clap::ArgAction::Set)]
        enabled: bool,
    },
    Ask {
        query: String,
        #[arg(long, default_value = "standard")]
        mode: String,
        #[arg(long)]
        socket: bool,
        #[arg(long)]
        conversation: Option<String>,
        /// Select an immutable project profile using id@version.
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        explain: bool,
        /// Use reviewed workflow utility evidence for this direct task.
        #[arg(long, requires = "workflow_thresholds", conflicts_with = "socket")]
        workflow_study: Option<PathBuf>,
        #[arg(long, requires = "workflow_study", conflicts_with = "socket")]
        workflow_thresholds: Option<PathBuf>,
    },
    Serve {
        /// Pin reviewed workflow utility evidence for this service lifetime.
        #[arg(long, requires = "workflow_thresholds")]
        workflow_study: Option<PathBuf>,
        #[arg(long, requires = "workflow_study")]
        workflow_thresholds: Option<PathBuf>,
    },
    ServiceStatus,
    Modules {
        #[arg(long)]
        socket: bool,
    },
    InferenceModules {
        #[arg(long)]
        socket: bool,
    },
    ToolModules {
        #[arg(long)]
        socket: bool,
    },
    CancelActive,
    Stop,
    SkillAdd {
        id: String,
        #[arg(long)]
        description: String,
        #[arg(long)]
        tags: String,
    },
    Ingest {
        file: PathBuf,
        #[arg(long)]
        skill: String,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
    },
    /// Index only operator-reviewed reference sources; held-out sources stay private.
    IngestReviewedReferences {
        #[arg(long)]
        source_root: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        skill: String,
    },
    Search {
        query: String,
        #[arg(long)]
        skill: Option<String>,
    },
    MemoryPublish {
        task: String,
        /// New publications accept only independently checked arithmetic.
        #[arg(long, default_value = "verified_arithmetic")]
        kind: String,
        #[arg(long)]
        note: String,
    },
    MemorySearch {
        query: String,
    },
    MemoryRevoke {
        id: String,
    },
    /// Publish a hash-only episode for an existing terminal task.
    EpisodicMemoryPublish {
        task: String,
        /// Operator-assigned lowercase search tag; may be supplied up to 16 times.
        #[arg(long = "tag")]
        tags: Vec<String>,
    },
    /// Search active hash-only episode records by exact metadata.
    EpisodicMemorySearch {
        #[arg(long)]
        tag: Option<String>,
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long, default_value = "20")]
        limit: u32,
    },
    /// Inspect one episode record by immutable ID, including its tags.
    EpisodicMemoryShow {
        id: String,
    },
    /// Append an operator revocation event for an episode record.
    EpisodicMemoryRevoke {
        id: String,
        #[arg(long, default_value = "operator_revoked")]
        note: String,
    },
    Task {
        id: String,
    },
    /// Retire an interrupted client activation intent after explicit provider stop acknowledgement.
    ResolveClientActivation {
        id: String,
        #[arg(long)]
        model: String,
        #[arg(long)]
        human_approve: bool,
        #[arg(long)]
        provider_stop_acknowledged: bool,
    },
    TaskEvents {
        id: String,
        #[arg(long, default_value = "0")]
        after: u64,
    },
    GraphAudit {
        id: String,
    },
    InferenceAudit {
        id: String,
    },
    Bench {
        file: PathBuf,
        #[arg(long, default_value = "fast")]
        mode: String,
        #[arg(long, default_value_t = evaluation::DEFAULT_BENCHMARK_RUN_SECONDS)]
        max_run_seconds: u64,
    },
    Compare {
        file: PathBuf,
        /// Observe shared-device GPU metrics during each execution window.
        #[arg(long)]
        observe_gpu: bool,
        #[arg(long, requires = "observe_gpu", value_parser = ["nvidia-smi", "nvml"])]
        gpu_sensor: Option<String>,
        #[arg(long, default_value = "deep")]
        mode: String,
        #[arg(long)]
        larger_model: Option<String>,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
        #[arg(long)]
        code_revision: String,
        #[arg(long)]
        dataset_sha256: Option<String>,
        #[arg(long, conflicts_with = "workflow_check")]
        held_out: bool,
        #[arg(long, conflicts_with = "held_out")]
        workflow_check: bool,
        #[arg(long, default_value = "1800")]
        max_run_seconds: u64,
    },
    /// Compare optional structured progress stopping against the same collective without it.
    CompareProgress {
        file: PathBuf,
        #[arg(long, default_value = "research")]
        mode: String,
        #[arg(long, default_value_t = 2)]
        plateau_cycles: u32,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
        #[arg(long)]
        code_revision: String,
        #[arg(long)]
        dataset_sha256: Option<String>,
        #[arg(long, conflicts_with = "workflow_check")]
        held_out: bool,
        #[arg(long, conflicts_with = "held_out")]
        workflow_check: bool,
        #[arg(long, default_value_t = 1800)]
        max_run_seconds: u64,
    },
    Candidate {
        #[command(subcommand)]
        action: CandidateAction,
    },
    /// Run one explicit, reviewed catalog acquisition for an exact recorded gap.
    Evolution {
        #[command(subcommand)]
        action: EvolutionAction,
    },
    /// Manage bounded, operator-controlled native training job records.
    TrainingJob {
        #[command(subcommand)]
        action: TrainingJobAction,
    },
    /// Inspect or register immutable native model artifacts; registration never activates them.
    NativeCandidate {
        #[command(subcommand)]
        action: NativeCandidateAction,
    },
}

#[derive(Subcommand)]
enum EvolutionAction {
    /// Acquire and prepare public catalog references for one current capability gap.
    AcquireGapV2 {
        task: String,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        catalog: PathBuf,
        #[arg(long)]
        catalog_sha256: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        skill: String,
    },
    /// Persist an approved, exact-gap acquisition request for the background worker.
    QueueGapV2 {
        task: String,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        catalog: PathBuf,
        #[arg(long)]
        catalog_sha256: String,
        /// A unique bundle name stored below the configured CGF home directory.
        #[arg(long)]
        output_name: String,
        #[arg(long)]
        skill: String,
    },
    /// List bounded durable acquisition job records.
    AcquisitionJobs {
        #[arg(long)]
        task: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Consume approved acquisition jobs; omit --once to keep polling until interrupted.
    AcquisitionWorker {
        #[arg(long, default_value = "evolution.worker.1")]
        worker_id: String,
        #[arg(long, default_value_t = 1000)]
        poll_interval_ms: u64,
        #[arg(long, default_value_t = false)]
        once: bool,
        #[arg(long)]
        max_jobs: Option<u32>,
    },
}

#[derive(Subcommand)]
enum NativeCandidateAction {
    Register {
        job_id: String,
    },
    /// Validate and register one Solver→Critic job as an atomic inactive pair.
    RegisterPair {
        job_id: String,
    },
    /// Bind exact inactive graph-path Solver and Critic candidates under one versioned contract.
    RegisterGraphPair {
        solver_candidate_id: String,
        critic_candidate_id: String,
    },
    /// List immutable graph-path Solver/Critic pair bindings.
    GraphPairs,
    /// Append an operator-approved current graph pair selection.
    SelectGraphPair {
        binding_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Roll back to an earlier graph pair selection.
    RollbackGraphPair {
        selection_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Inspect the current graph pair selection.
    CurrentGraphPairSelection,
    /// List immutable graph pair selection history.
    GraphPairSelectionHistory,
    /// Inspect one immutable graph pair selection.
    GraphPairSelection {
        selection_id: String,
    },
    /// List immutable inactive Solver→Critic pair candidates.
    Pairs,
    /// Append an operator-approved current pin for an exact pair candidate.
    SelectPair {
        candidate_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Select the exact inactive pair offered for a recorded Solver/Critic capability gap.
    SelectPairFromGap {
        task_id: String,
        candidate_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Append a new current pin to an earlier pair selection.
    RollbackPair {
        selection_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Inspect the current pair candidate selection.
    CurrentPairSelection,
    /// List immutable pair candidate selection history.
    PairSelectionHistory,
    /// Inspect one immutable pair candidate selection.
    PairSelection {
        selection_id: String,
    },
    /// Record a bounded separate native candidate evaluator report; this never activates a candidate.
    RecordEvaluation {
        candidate_id: String,
        report: PathBuf,
        /// Evaluator executable whose digest is recorded by the report.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Record a composite graph outcome report and its frozen Moving AI inputs; this never promotes models.
    RecordGraphOutcomeEvaluation {
        report: PathBuf,
        snapshot: PathBuf,
        map: PathBuf,
        scenarios: PathBuf,
        standalone_solver_bundle: PathBuf,
        pair_solver_bundle: PathBuf,
        critic_bundle: PathBuf,
        pair_contract: PathBuf,
        praxis_bundle: PathBuf,
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Run the composite graph evaluator under local process limits and record its observed execution receipt.
    RunGraphOutcomeEvaluation {
        snapshot: PathBuf,
        map: PathBuf,
        scenarios: PathBuf,
        standalone_solver_bundle: PathBuf,
        pair_solver_bundle: PathBuf,
        critic_bundle: PathBuf,
        pair_contract: PathBuf,
        praxis_bundle: PathBuf,
        /// Evaluator executable copied into a private temporary directory before execution.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// List immutable composite graph outcome evaluation summaries.
    GraphOutcomeEvaluations {
        #[arg(long, default_value_t = 32)]
        limit: usize,
    },
    /// Inspect a graph outcome evaluation and return its exact stored report and inputs.
    GraphOutcomeEvaluation {
        id: String,
    },
    /// Export the exact immutable graph outcome report to a new private file.
    ExportGraphOutcomeReport {
        id: String,
        output: PathBuf,
    },
    /// Record a bounded separate Praxis dispatcher report; this never activates a candidate.
    RecordPraxisEvaluation {
        candidate_id: String,
        report: PathBuf,
        /// Exact external snapshot used by the report; omit for the canonical fixed snapshot.
        #[arg(long)]
        snapshot: Option<PathBuf>,
        /// Original Moving AI map bytes pinned by the external snapshot.
        #[arg(long, requires = "snapshot")]
        map: Option<PathBuf>,
        /// Original Moving AI scenario bytes pinned by the external snapshot.
        #[arg(long, requires = "snapshot")]
        scenarios: Option<PathBuf>,
        /// Evaluator executable whose digest is recorded by the report.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Run the exact Praxis evaluator in a bounded local subprocess and record its host-observed receipt.
    RunPraxisEvaluation {
        candidate_id: String,
        /// Evaluate and persist this exact input-only snapshot instead of generating the fixed one.
        #[arg(long)]
        snapshot: Option<PathBuf>,
        /// Original Moving AI map bytes pinned by the external snapshot.
        #[arg(long, requires = "snapshot")]
        map: Option<PathBuf>,
        /// Original Moving AI scenario bytes pinned by the external snapshot.
        #[arg(long, requires = "snapshot")]
        scenarios: Option<PathBuf>,
        /// Evaluator executable copied into a private temporary directory before execution.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Run a supplied graph Explorer evaluator in a bounded local subprocess and record its host-observed receipt.
    RunExplorerEvaluation {
        candidate_id: String,
        snapshot: PathBuf,
        /// Evaluator executable copied into a private temporary directory before execution.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Run a supplied graph Verifier evaluator in a bounded local subprocess and record its receipt.
    RunVerifierEvaluation {
        candidate_id: String,
        snapshot: PathBuf,
        /// Evaluator executable copied into a private temporary directory before execution.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Run a supplied waypoint Planner evaluator in a bounded subprocess and record its receipt.
    RunWaypointPlannerEvaluation {
        candidate_id: String,
        snapshot: PathBuf,
        /// Evaluator executable copied into a private temporary directory before execution.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// List immutable evaluation reports recorded for one Praxis candidate.
    PraxisEvaluations {
        candidate_id: String,
    },
    /// Inspect one recorded Praxis evaluation report.
    PraxisEvaluation {
        evaluation_id: String,
    },
    /// Write exact hash-verified Praxis report bytes to stdout.
    PraxisEvaluationReport {
        evaluation_id: String,
    },
    /// List immutable Moving AI input-source evaluation records for one Praxis candidate.
    PraxisExternalEvaluations {
        candidate_id: String,
    },
    /// Inspect one recorded external Praxis evaluation.
    PraxisExternalEvaluation {
        evaluation_id: String,
    },
    /// Write exact hash-verified external Praxis report bytes to stdout.
    PraxisExternalEvaluationReport {
        evaluation_id: String,
    },
    /// Write exact hash-verified input snapshot bytes retained for an external evaluation.
    PraxisExternalEvaluationSnapshot {
        evaluation_id: String,
    },
    /// Restore hash-pinned Moving AI map and scenario files as new private files.
    PraxisExternalEvaluationSources {
        evaluation_id: String,
        map_output: PathBuf,
        scenarios_output: PathBuf,
    },
    /// List hash-verified evaluation reports recorded for one candidate.
    Evaluations {
        candidate_id: String,
    },
    /// Inspect a recorded evaluation report's metadata and integrity.
    Evaluation {
        evaluation_id: String,
    },
    /// Write the exact hash-verified report bytes to stdout.
    EvaluationReport {
        evaluation_id: String,
    },
    /// Record a bounded separate Solver/Critic pair report; this never activates the candidate.
    RecordPairEvaluation {
        candidate_id: String,
        report: PathBuf,
        /// Evaluator executable whose digest is recorded by the report.
        #[arg(long, required = true)]
        evaluator_binary: PathBuf,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// List immutable evaluation reports recorded for one Noesis pair candidate.
    PairEvaluations {
        candidate_id: String,
    },
    /// Inspect one recorded Noesis pair evaluation report.
    PairEvaluation {
        evaluation_id: String,
    },
    /// Write exact hash-verified pair evaluation report bytes to stdout.
    PairEvaluationReport {
        evaluation_id: String,
    },
    /// Append an operator-approved exact native candidate pin.
    Select {
        candidate_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Select one exact native candidate surfaced by a supported capability gap.
    SelectFromGap {
        task_id: String,
        capability: String,
        candidate_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Roll the current pin back to an earlier immutable selection.
    Rollback {
        selection_id: String,
        #[arg(long)]
        expected_current_revision: u32,
        #[arg(long, required = true)]
        approve: bool,
    },
    /// Inspect the current native selection for one capability and role.
    CurrentSelection {
        capability: String,
        role: String,
    },
    /// List immutable selection history for one capability and role.
    SelectionHistory {
        capability: String,
        role: String,
    },
    /// Inspect one immutable selection record.
    Selection {
        selection_id: String,
    },
    List,
}

#[derive(Subcommand)]
enum TrainingJobAction {
    Create {
        spec: PathBuf,
    },
    /// Create a bounded native training job from a supported versioned preparation report.
    CreatePrepared {
        report: PathBuf,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
        #[arg(long, default_value_t = 3600)]
        max_wall_seconds: u32,
    },
    /// Resolve a prepared report against an exact gap; use --approve with returned pins to persist it.
    CreateRequirementFromGap {
        task: String,
        report: PathBuf,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
        #[arg(long, default_value_t = 3600)]
        max_wall_seconds: u32,
        /// Persist this reviewed proposal; requires the exact pins printed by the read-only proposal.
        #[arg(long)]
        approve: bool,
        #[arg(long)]
        expected_gap_event_id: Option<i64>,
        #[arg(long)]
        expected_gap_checksum: Option<String>,
        #[arg(long)]
        expected_prepared_report_sha256: Option<String>,
    },
    /// Create one bounded training job from an existing expert requirement.
    CreateFromGap {
        requirement_id: String,
    },
    /// List immutable expert requirements.
    Requirements {
        #[arg(long)]
        capability: Option<String>,
        #[arg(long, default_value_t = 64)]
        limit: u32,
    },
    /// Inspect one immutable expert requirement.
    Requirement {
        id: String,
    },
    /// Install immutable, hash-pinned native trainer bytes after operator review.
    RegisterRunner {
        trainer_id: String,
        trainer_revision: String,
        binary: PathBuf,
        /// Confirm that this reviewed executable is allowed to run as the current user.
        #[arg(long, required = true)]
        approve: bool,
    },
    Runners,
    /// Execute or recover a pinned native trainer for a format-2 job.
    Execute {
        id: String,
        revision: u32,
        /// Confirm that this job may run the reviewed trainer under the user account.
        #[arg(long, required = true)]
        approve: bool,
    },
    List {
        #[arg(long, default_value_t = 64)]
        limit: u32,
    },
    Show {
        id: String,
    },
    Events {
        id: String,
    },
    /// Record the operator's declaration that the pinned training run has started.
    Start {
        id: String,
        revision: u32,
    },
    Checkpoint {
        id: String,
        revision: u32,
        step: u32,
        file: PathBuf,
    },
    /// Record operator-supplied artifact and evaluation evidence; does not run an evaluator.
    Complete {
        id: String,
        revision: u32,
        artifact: PathBuf,
        evaluation: PathBuf,
    },
    Cancel {
        id: String,
        revision: u32,
    },
    Interrupt {
        id: String,
        revision: u32,
    },
    Fail {
        id: String,
        revision: u32,
        reason_code: String,
    },
}
#[derive(Subcommand)]
enum CandidateAction {
    List,
    CreatePrepared {
        #[arg(long)]
        skill: String,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        report_sha256: String,
        #[arg(long)]
        license: String,
    },
    Provenance {
        id: String,
    },
    /// Fetch hash-pinned HTTPS text sources into an unreviewed local bundle.
    FetchSources {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Draft remote source choices from a reviewed catalog and recorded gap.
    DiscoverRemoteSources {
        task: String,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        catalog: PathBuf,
        #[arg(long)]
        sha256: String,
        #[arg(long, default_value_t = 8)]
        max_sources: usize,
        #[arg(long)]
        output: PathBuf,
    },
    DiscoverSources {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
        #[arg(long)]
        output: PathBuf,
    },
    PrepareSources {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        output: PathBuf,
    },
    CreateFromGap {
        task: String,
        #[arg(long)]
        capability: String,
        #[arg(long)]
        artifact: PathBuf,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
    },
    Gaps {
        task: String,
    },
    PrepareGap {
        task: String,
        #[arg(long)]
        capability: String,
    },
    Create {
        #[arg(long)]
        skill: String,
        #[arg(long)]
        kind: String,
        #[arg(long)]
        artifact: PathBuf,
        #[arg(long)]
        source: String,
        #[arg(long)]
        license: String,
    },
    Evaluate {
        id: String,
        #[arg(long)]
        suite: String,
        #[arg(long)]
        dataset: Option<PathBuf>,
        #[arg(long)]
        dataset_source: Option<String>,
        #[arg(long)]
        dataset_license: Option<String>,
        #[arg(long)]
        held_out: bool,
    },
    Promote {
        id: String,
        #[arg(long)]
        human_approve: bool,
    },
    Rollback {
        id: String,
        #[arg(long)]
        human_approve: bool,
    },
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    roles: Vec<String>,
    device: String,
    parameter_count: usize,
    max_optimizer_updates: usize,
    max_train_instances: usize,
    max_evaluation_instances: usize,
    #[serde(default)]
    pair_parameter_count: usize,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    role: String,
    device: String,
    observation_width: usize,
    observation_schema_id: String,
    hidden_width: usize,
    message_width: usize,
    action_count: usize,
    action_schema_id: String,
    parameter_count: usize,
    max_episodes: usize,
    max_epochs: usize,
    max_optimizer_updates: usize,
    supports_prepare_only: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisTaskDispatchRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    role: String,
    device: String,
    observation_width: usize,
    observation_schema_id: String,
    hidden_width: usize,
    message_width: usize,
    action_count: usize,
    action_schema_id: String,
    parameter_count: usize,
    max_train_examples: usize,
    max_evaluation_examples: usize,
    max_epochs: usize,
    max_optimizer_updates: usize,
    supports_prepare_only: bool,
    supports_checkpoint_resume: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphPathRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    device: String,
    parameter_count: usize,
    max_nodes: usize,
    max_edges: usize,
    max_graphs_per_split: usize,
    max_optimizer_updates: usize,
    supports_resume: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphCriticRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    device: String,
    parameter_count: usize,
    max_nodes: usize,
    max_graphs_per_split: usize,
    max_optimizer_updates: usize,
    positives_per_graph: usize,
    supports_resume: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisWaypointPlannerRunnerDescriptor {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    device: String,
    observation_width: usize,
    candidate_width: usize,
    hidden_width: usize,
    message_width: usize,
    output_width: usize,
    parameter_count: usize,
    max_mazes_per_split: usize,
    max_optimizer_updates: usize,
    supports_prepare_only: bool,
    supports_checkpoint_resume: bool,
    checkpoint_interval_updates: usize,
}

type NoesisWaypointReflectorDatasetIdentity = NoesisWaypointPlannerDatasetIdentity;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisWaypointReflectorPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    seed: u64,
    train_mazes: u32,
    validation_mazes: u32,
    test_mazes: u32,
    epochs: u32,
    learning_rate: f64,
    optimizer_updates: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset: NoesisWaypointReflectorDatasetIdentity,
}

async fn validate_training_runner_descriptor(
    binary: &std::path::Path,
    trainer_id: &str,
    trainer_revision: &str,
) -> Result<()> {
    use tokio::io::AsyncReadExt;

    let mut command = tokio::process::Command::new(binary);
    command
        .arg(
            if trainer_id == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID {
                "--describe-reflector"
            } else {
                "--describe"
            },
        )
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    command.process_group(0);
    cogfabric::process_limits::apply(
        &mut command,
        Some(cogfabric::process_limits::Limits {
            address_space_bytes: 4 * 1024 * 1024 * 1024,
            cpu_seconds: 5,
        }),
    )?;
    let mut child = command.spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Training runner descriptor output is unavailable"))?;
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        let mut bytes = Vec::new();
        stdout.take(4097).read_to_end(&mut bytes).await?;
        if bytes.len() > 4096 {
            let _ = child.kill().await;
            bail!("Training runner descriptor exceeds its output limit")
        }
        let status = child.wait().await?;
        anyhow::ensure!(
            status.success(),
            "Training runner descriptor command failed"
        );
        Ok::<_, anyhow::Error>(bytes)
    })
    .await;
    let bytes = match result {
        Ok(result) => result?,
        Err(_) => {
            let _ = child.kill().await;
            bail!("Training runner descriptor timed out")
        }
    };
    let value = cogfabric::strict_json::value(&bytes, 4096)?;
    match value.get("trainer_id").and_then(Value::as_str) {
        Some(cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_ID) => {
            let descriptor: NoesisWaypointPlannerRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
                    && descriptor.role == "planner"
                    && descriptor.capability == "waypoint.plan"
                    && descriptor.device == "flex-cpu"
                    && descriptor.observation_width == 10
                    && descriptor.candidate_width == 3
                    && descriptor.hidden_width == 32
                    && descriptor.message_width == 8
                    && descriptor.output_width == 5
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT
                            as usize
                    && descriptor.max_mazes_per_split == 512
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_prepare_only
                    && descriptor.supports_checkpoint_resume
                    && descriptor.checkpoint_interval_updates == 8,
                "Training runner descriptor does not match the reviewed waypoint Planner contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID) => {
            let descriptor: NoesisWaypointPlannerRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
                    && descriptor.role == "reflector"
                    && descriptor.capability == "waypoint.reflect"
                    && descriptor.device == "flex-cpu"
                    && descriptor.observation_width == 10
                    && descriptor.candidate_width == 3
                    && descriptor.hidden_width == 32
                    && descriptor.message_width == 8
                    && descriptor.output_width == 5
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT as usize
                    && descriptor.max_mazes_per_split == 512
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_prepare_only
                    && descriptor.supports_checkpoint_resume
                    && descriptor.checkpoint_interval_updates == 8,
                "Training runner descriptor does not match the reviewed waypoint Reflector contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::NOESIS_ROLE_TRAINER_ID) => {
            validate_noesis_runner_descriptor(value)
        }
        Some(cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_ID) => {
            let descriptor: NoesisGraphPathRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID
                    && descriptor.role == "solver"
                    && descriptor.capability == "path.solve"
                    && descriptor.device == "flex-cpu"
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_PARAMETER_COUNT
                            as usize
                    && descriptor.max_nodes == 64
                    && descriptor.max_edges == 256
                    && descriptor.max_graphs_per_split == 2_000
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_resume,
                "Training runner descriptor does not match the reviewed graph-path contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_ID) => {
            let descriptor: NoesisGraphPathRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID
                    && descriptor.role == "explorer"
                    && descriptor.capability == "path.explore"
                    && descriptor.device == "flex-cpu"
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT
                            as usize
                    && descriptor.max_nodes == 64
                    && descriptor.max_edges == 256
                    && descriptor.max_graphs_per_split == 2_000
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_resume,
                "Training runner descriptor does not match the reviewed graph Explorer contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_ID) => {
            let descriptor: NoesisGraphPathRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID
                    && descriptor.role == "verifier"
                    && descriptor.capability == "path.assess"
                    && descriptor.device == "flex-cpu"
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT
                            as usize
                    && descriptor.max_nodes == 64
                    && descriptor.max_edges == 256
                    && descriptor.max_graphs_per_split == 2_000
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_resume,
                "Training runner descriptor does not match the reviewed graph Verifier contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_ID) => {
            let descriptor: NoesisGraphCriticRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.task_schema_id
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_SCHEMA_ID
                    && descriptor.role == "critic"
                    && descriptor.capability == "path.critic"
                    && descriptor.device == "flex-cpu"
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_PARAMETER_COUNT
                            as usize
                    && descriptor.max_nodes == 64
                    && descriptor.max_graphs_per_split == 1_000
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.positives_per_graph == 1
                    && descriptor.supports_resume,
                "Training runner descriptor does not match the reviewed graph Critic contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_TRAINER_ID) => {
            let descriptor: PraxisRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.role == "praxis"
                    && descriptor.device == "cpu"
                    && descriptor.observation_width == 33
                    && descriptor.observation_schema_id
                        == cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
                    && descriptor.hidden_width == 64
                    && descriptor.message_width == 12
                    && descriptor.action_count == 12
                    && descriptor.action_schema_id
                        == cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_PARAMETER_COUNT
                            as usize
                    && descriptor.max_episodes == 4096
                    && descriptor.max_epochs == 100
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_prepare_only,
                "Training runner descriptor does not match the reviewed Praxis contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_ID) => {
            let descriptor: PraxisTaskDispatchRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_ID
                    && descriptor.trainer_revision
                        == cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.role == "praxis"
                    && descriptor.device == "cpu"
                    && descriptor.observation_width
                        == cogfabric_jev_model::praxis_task_schema::OBSERVATION_WIDTH
                    && descriptor.observation_schema_id
                        == cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
                    && descriptor.hidden_width == 32
                    && descriptor.message_width == 8
                    && descriptor.action_count
                        == cogfabric_jev_model::praxis_task_schema::ACTION_COUNT
                    && descriptor.action_schema_id
                        == cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT
                            as usize
                    && descriptor.max_train_examples == 10_000
                    && descriptor.max_evaluation_examples == 10_000
                    && descriptor.max_epochs == 100
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_prepare_only
                    && descriptor.supports_checkpoint_resume,
                "Training runner descriptor does not match the reviewed Praxis maze-dispatch contract"
            );
            Ok(())
        }
        Some(cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_ID) => {
            let descriptor: PraxisTaskDispatchRunnerDescriptor = serde_json::from_value(value)?;
            anyhow::ensure!(
                descriptor.format_version == 1
                    && descriptor.trainer_id
                        == cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_ID
                    && cogfabric::store::training_jobs::supports_praxis_graph_dispatch_revision(
                        &descriptor.trainer_revision,
                    )
                    && descriptor.trainer_revision == trainer_revision
                    && descriptor.architecture_id
                        == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && descriptor.architecture_revision == "2"
                    && descriptor.role == "praxis"
                    && descriptor.device == "cpu"
                    && descriptor.observation_width
                        == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_WIDTH
                    && descriptor.observation_schema_id
                        == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                    && descriptor.hidden_width == 32
                    && descriptor.message_width == 8
                    && descriptor.action_count
                        == cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_COUNT
                    && descriptor.action_schema_id
                        == cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID
                    && descriptor.parameter_count
                        == cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT
                            as usize
                    && descriptor.max_train_examples == 10_000
                    && descriptor.max_evaluation_examples == 10_000
                    && descriptor.max_epochs == 100
                    && descriptor.max_optimizer_updates == 20_000
                    && descriptor.supports_prepare_only
                    && descriptor.supports_checkpoint_resume,
                "Training runner descriptor does not match the reviewed Praxis graph-dispatch contract"
            );
            Ok(())
        }
        _ => bail!("Training runner identity is not supported by this binary"),
    }
}

fn validate_noesis_runner_descriptor(value: Value) -> Result<()> {
    use cogfabric::store::training_jobs::{
        NOESIS_LEGACY_TRAINER_REVISION, NOESIS_PAIR_PARAMETER_COUNT,
        NOESIS_PREVIOUS_ROLE_TRAINER_REVISION, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
    };

    let descriptor: NoesisRunnerDescriptor = serde_json::from_value(value)?;
    let mut roles = descriptor.roles;
    roles.sort();
    let (expected_revision, expected_roles, expected_pair_parameter_count): (&str, &[&str], usize) =
        match descriptor.trainer_revision.as_str() {
            NOESIS_LEGACY_TRAINER_REVISION => (
                NOESIS_LEGACY_TRAINER_REVISION,
                &["critic", "explorer", "planner", "reflector", "solver"],
                0,
            ),
            revision
                if matches!(
                    revision,
                    NOESIS_PREVIOUS_ROLE_TRAINER_REVISION | NOESIS_ROLE_TRAINER_REVISION
                ) =>
            {
                (
                    revision,
                    &[
                        "critic",
                        "explorer",
                        "planner",
                        "reflector",
                        "solver",
                        "solver_critic_pair",
                    ],
                    NOESIS_PAIR_PARAMETER_COUNT as usize,
                )
            }
            _ => bail!("Noesis trainer revision is not in the reviewed set"),
        };
    anyhow::ensure!(
        descriptor.format_version == 1
            && descriptor.trainer_id == NOESIS_ROLE_TRAINER_ID
            && descriptor.trainer_revision == expected_revision
            && descriptor.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && descriptor.architecture_revision == "2"
            && roles == expected_roles
            && descriptor.device == "flex-cpu"
            && descriptor.parameter_count == NOESIS_ROLE_PARAMETER_COUNT as usize
            && descriptor.pair_parameter_count == expected_pair_parameter_count
            && descriptor.max_optimizer_updates == 20_000
            && descriptor.max_train_instances == 10_000
            && descriptor.max_evaluation_instances == 10_000,
        "Training runner descriptor does not match the reviewed Noesis contract"
    );
    Ok(())
}

fn load_selected_native_noesis_candidates(
    engine: Engine,
    store: &Store,
    cfg: &Config,
) -> Result<Engine> {
    use cogfabric_jev_model::modular_noesis::NoesisMechanism;

    let mut candidates = std::collections::BTreeMap::new();
    for (capability, role, mechanism) in [
        ("path.solve", "solver", NoesisMechanism::Solver),
        ("path.explore", "explorer", NoesisMechanism::Explorer),
        ("path.assess", "verifier", NoesisMechanism::Verifier),
        ("waypoint.plan", "planner", NoesisMechanism::Planner),
        ("waypoint.reflect", "reflector", NoesisMechanism::Reflector),
    ] {
        let Some(selection) = store.native_candidate_selection_current(capability, role)? else {
            continue;
        };
        let (candidate, bundle) = store.native_candidate_bundle(
            &selection.candidate_id,
            &cfg.home.join("training-artifacts"),
        )?;
        candidates.insert(mechanism, (candidate, bundle, Some(selection)));
    }
    if candidates.is_empty() {
        return Ok(engine);
    }
    // The immutable current-selection row was created only after explicit
    // operator approval; the Engine checks the selection and bundle pins.
    engine.with_registered_modular_noesis_candidates_with_selections(candidates, true)
}

fn validate_noesis_checkpoint_for_job(
    job: &cogfabric::store::training_jobs::TrainingJob,
    bytes: &[u8],
) -> Result<cogfabric_jev_model::training_checkpoint::DecodedNoesisTrainingCheckpoint> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, MAX_CHECKPOINT_BYTES, NOESIS_ROLE_ARCHITECTURE_ID,
    };

    anyhow::ensure!(
        bytes.len() <= MAX_CHECKPOINT_BYTES,
        "Noesis training checkpoint exceeds its storage bound"
    );
    let (train_instances, learning_rate_micros) = match job.spec.trainer_config.as_ref() {
        Some(TrainingJobConfig::NoesisRoles {
            train_instances,
            learning_rate_micros,
            ..
        }) => (*train_instances, *learning_rate_micros),
        Some(TrainingJobConfig::NoesisSolverCriticPair {
            train_instances,
            learning_rate_micros,
            ..
        }) => (*train_instances, *learning_rate_micros),
        Some(TrainingJobConfig::NoesisGraphPath {
            train_graphs,
            learning_rate_micros,
            ..
        }) => (*train_graphs, *learning_rate_micros),
        Some(TrainingJobConfig::NoesisGraphCritic {
            train_graphs,
            learning_rate_micros,
            ..
        }) => (*train_graphs * 4, *learning_rate_micros),
        Some(TrainingJobConfig::NoesisWaypointPlan {
            train_mazes,
            learning_rate_micros,
            ..
        }) => (*train_mazes, *learning_rate_micros),
        Some(TrainingJobConfig::NoesisWaypointReflect {
            train_mazes,
            learning_rate_micros,
            ..
        }) => (*train_mazes * 4, *learning_rate_micros),
        _ => bail!("Checkpoint does not belong to a Noesis role job"),
    };
    let checkpoint =
        cogfabric_jev_model::training_checkpoint::decode_noesis_training_checkpoint(bytes)?;
    let metadata = &checkpoint.metadata;
    let learning_rate = learning_rate_micros as f64 / 1_000_000.0;
    anyhow::ensure!(
        metadata.trainer_id == job.spec.trainer_id
            && metadata.trainer_revision == job.spec.trainer_revision
            && metadata.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && metadata.architecture_revision == job.spec.architecture_revision
            && metadata.role == job.spec.role
            && metadata.seed == job.spec.seed
            && metadata.max_epochs == job.spec.max_epochs
            && metadata.train_instances == train_instances
            && metadata.learning_rate_bits == learning_rate.to_bits()
            && metadata.dataset_sha256 == job.spec.dataset_sha256
            && metadata.train_split_sha256 == job.spec.train_split_sha256
            && metadata.validation_split_sha256 == job.spec.validation_split_sha256
            && metadata.test_split_sha256 == job.spec.test_split_sha256
            && match job.spec.trainer_config.as_ref() {
                Some(TrainingJobConfig::NoesisSolverCriticPair {
                    pair_run_sha256,
                    teacher_model_sha256,
                    ..
                }) => {
                    metadata.role == "solver_critic_pair"
                        && metadata.pair_run_sha256.as_deref() == Some(pair_run_sha256.as_str())
                        && metadata.teacher_model_sha256.as_deref()
                            == Some(teacher_model_sha256.as_str())
                }
                Some(TrainingJobConfig::NoesisRoles { .. }) => {
                    metadata.pair_run_sha256.is_none()
                }
                Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) => {
                    let (trainer_id, expected_schema) = match job.spec.role.as_str() {
                        "solver" => (
                            cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_ID,
                            cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID,
                        ),
                        "explorer" => (
                            cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                            cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
                        ),
                        "verifier" => (
                            cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_ID,
                            cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
                        ),
                        _ => ("", ""),
                    };
                    metadata.pair_run_sha256.is_none()
                        && metadata.teacher_model_sha256.is_none()
                        && task_schema_id == expected_schema
                        && metadata.trainer_id == trainer_id
                }
                Some(TrainingJobConfig::NoesisGraphCritic { task_schema_id, .. }) => {
                    metadata.pair_run_sha256.is_none()
                        && metadata.teacher_model_sha256.is_none()
                        && task_schema_id
                            == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_SCHEMA_ID
                        && metadata.trainer_id
                            == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_ID
                }
                Some(TrainingJobConfig::NoesisWaypointPlan { task_schema_id, .. }) => {
                    metadata.pair_run_sha256.is_none()
                        && metadata.teacher_model_sha256.is_none()
                        && metadata.planned_updates == job.spec.max_updates
                        && task_schema_id
                            == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
                        && metadata.trainer_id
                            == cogfabric::store::training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_ID
                }
                Some(TrainingJobConfig::NoesisWaypointReflect { task_schema_id, .. }) => {
                    metadata.pair_run_sha256.is_none()
                        && metadata.teacher_model_sha256.is_none()
                        && metadata.planned_updates == job.spec.max_updates
                        && task_schema_id
                            == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
                        && metadata.trainer_id
                            == cogfabric::store::training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
                }
                _ => false,
            }
            && job
                .checkpoint_step
                .is_none_or(|step| metadata.completed_updates >= step)
            && metadata.completed_updates <= job.spec.max_updates,
        "Noesis training checkpoint does not match the durable job"
    );
    Ok(checkpoint)
}

fn validate_praxis_checkpoint_for_job(
    job: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    bytes: &[u8],
) -> Result<cogfabric_jev_model::praxis_training_checkpoint::DecodedPraxisTrainingCheckpoint> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, PRAXIS_ORCHESTRATION_ARCHITECTURE_ID, PRAXIS_ORCHESTRATION_TRAINER_ID,
        PRAXIS_ORCHESTRATION_TRAINER_REVISION,
    };
    let (episodes, learning_rate_micros) = match job.spec.trainer_config.as_ref() {
        Some(TrainingJobConfig::PraxisOrchestration {
            train_episodes,
            learning_rate_micros,
            ..
        }) => (*train_episodes, *learning_rate_micros),
        _ => bail!("Checkpoint does not belong to a Praxis orchestration job"),
    };
    let checkpoint =
        cogfabric_jev_model::praxis_training_checkpoint::decode_praxis_training_checkpoint(bytes)?;
    let metadata = &checkpoint.metadata;
    let spec_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&job.spec)?));
    anyhow::ensure!(
        metadata.job_id == job.id
            && metadata.job_spec_sha256 == spec_sha256
            && job.spec_sha256 == spec_sha256
            && metadata.runner_sha256 == runner_sha256
            && job.trainer_sha256.as_deref() == Some(runner_sha256)
            && metadata.trainer_id == PRAXIS_ORCHESTRATION_TRAINER_ID
            && metadata.trainer_revision == PRAXIS_ORCHESTRATION_TRAINER_REVISION
            && metadata.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && metadata.architecture_revision == job.spec.architecture_revision
            && metadata.seed == job.spec.seed
            && metadata.episodes == episodes
            && metadata.epochs == job.spec.max_epochs
            && metadata.learning_rate_bits == (learning_rate_micros as f64 / 1_000_000.0).to_bits()
            && metadata.dataset_sha256 == job.spec.dataset_sha256
            && metadata.train_split_sha256 == job.spec.train_split_sha256
            && metadata.validation_split_sha256 == job.spec.validation_split_sha256
            && metadata.test_split_sha256 == job.spec.test_split_sha256
            && job
                .checkpoint_step
                .is_none_or(|step| metadata.completed_updates >= step)
            && metadata.completed_updates <= job.spec.max_updates,
        "Praxis checkpoint does not match the durable job and pinned runner"
    );
    Ok(checkpoint)
}

#[cfg(test)]
fn validate_praxis_maze_dispatch_checkpoint_for_job(
    job: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    bytes: &[u8],
) -> Result<cogfabric_jev_model::praxis_training_checkpoint::DecodedPraxisTrainingCheckpoint> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, PRAXIS_MAZE_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
        PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };
    let (examples, learning_rate_micros) = match job.spec.trainer_config.as_ref() {
        Some(TrainingJobConfig::PraxisMazeDispatch {
            train_examples,
            learning_rate_micros,
            ..
        }) => (*train_examples, *learning_rate_micros),
        _ => bail!("Checkpoint does not belong to a Praxis maze-dispatch job"),
    };
    let checkpoint =
        cogfabric_jev_model::praxis_training_checkpoint::decode_praxis_training_checkpoint(bytes)?;
    let metadata = &checkpoint.metadata;
    let spec_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&job.spec)?));
    anyhow::ensure!(
        metadata.job_id == job.id
            && metadata.job_spec_sha256 == spec_sha256
            && job.spec_sha256 == spec_sha256
            && metadata.runner_sha256 == runner_sha256
            && job.trainer_sha256.as_deref() == Some(runner_sha256)
            && metadata.trainer_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
            && metadata.trainer_revision == PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
            && metadata.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && metadata.architecture_revision == job.spec.architecture_revision
            && metadata.seed == job.spec.seed
            && metadata.episodes == examples
            && metadata.epochs == job.spec.max_epochs
            && metadata.learning_rate_bits == (learning_rate_micros as f64 / 1_000_000.0).to_bits()
            && metadata.dataset_sha256 == job.spec.dataset_sha256
            && metadata.train_split_sha256 == job.spec.train_split_sha256
            && metadata.validation_split_sha256 == job.spec.validation_split_sha256
            && metadata.test_split_sha256 == job.spec.test_split_sha256
            && job
                .checkpoint_step
                .is_none_or(|step| metadata.completed_updates >= step)
            && metadata.completed_updates <= job.spec.max_updates,
        "Praxis maze-dispatch checkpoint does not match the durable job and pinned runner"
    );
    Ok(checkpoint)
}

fn validate_praxis_task_dispatch_checkpoint_for_job(
    job: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    bytes: &[u8],
    graph_dispatch: bool,
) -> Result<cogfabric_jev_model::praxis_training_checkpoint::DecodedPraxisTrainingCheckpoint> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, PRAXIS_GRAPH_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_ID,
        PRAXIS_MAZE_DISPATCH_TRAINER_REVISION, PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };
    let (examples, learning_rate_micros, trainer_id, trainer_revision, task_name) =
        match (job.spec.trainer_config.as_ref(), graph_dispatch) {
            (
                Some(TrainingJobConfig::PraxisGraphDispatch {
                    train_examples,
                    learning_rate_micros,
                    ..
                }),
                true,
            ) => (
                *train_examples,
                *learning_rate_micros,
                PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
                job.spec.trainer_revision.as_str(),
                "graph-dispatch",
            ),
            (
                Some(TrainingJobConfig::PraxisMazeDispatch {
                    train_examples,
                    learning_rate_micros,
                    ..
                }),
                false,
            ) => (
                *train_examples,
                *learning_rate_micros,
                PRAXIS_MAZE_DISPATCH_TRAINER_ID,
                PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
                "maze-dispatch",
            ),
            _ => bail!("Checkpoint does not belong to this Praxis task-dispatch job"),
        };
    let checkpoint =
        cogfabric_jev_model::praxis_training_checkpoint::decode_praxis_training_checkpoint(bytes)?;
    let metadata = &checkpoint.metadata;
    let spec_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&job.spec)?));
    anyhow::ensure!(
        metadata.job_id == job.id
            && metadata.job_spec_sha256 == spec_sha256
            && job.spec_sha256 == spec_sha256
            && metadata.runner_sha256 == runner_sha256
            && job.trainer_sha256.as_deref() == Some(runner_sha256)
            && metadata.trainer_id == trainer_id
            && metadata.trainer_revision == trainer_revision
            && metadata.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && metadata.architecture_revision == job.spec.architecture_revision
            && metadata.seed == job.spec.seed
            && metadata.episodes == examples
            && metadata.epochs == job.spec.max_epochs
            && metadata.learning_rate_bits == (learning_rate_micros as f64 / 1_000_000.0).to_bits()
            && metadata.dataset_sha256 == job.spec.dataset_sha256
            && metadata.train_split_sha256 == job.spec.train_split_sha256
            && metadata.validation_split_sha256 == job.spec.validation_split_sha256
            && metadata.test_split_sha256 == job.spec.test_split_sha256
            && job
                .checkpoint_step
                .is_none_or(|step| metadata.completed_updates >= step)
            && metadata.completed_updates <= job.spec.max_updates,
        "Praxis {task_name} checkpoint does not match the durable job and pinned runner"
    );
    Ok(checkpoint)
}

fn recover_orphaned_training_job_from_checkpoint(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    expected_revision: u32,
    validate_checkpoint_step: impl FnOnce(&[u8]) -> Result<u32>,
) -> Result<(
    cogfabric::store::training_jobs::TrainingJob,
    cogfabric::training_supervisor::TrainingRunLease,
)> {
    use cogfabric::store::training_jobs::TrainingJobState;
    anyhow::ensure!(
        job.state == TrainingJobState::Running && job.revision == expected_revision,
        "Orphan recovery requires the expected running training job revision"
    );
    let run_root = cfg.home.join("training-runs");
    let run_root_metadata = fs::symlink_metadata(&run_root)?;
    anyhow::ensure!(
        run_root_metadata.is_dir() && !run_root_metadata.file_type().is_symlink(),
        "Training run root must be a real directory"
    );
    let run_directory = run_root.join(&job.id);
    let run_metadata = fs::symlink_metadata(&run_directory)?;
    anyhow::ensure!(
        run_metadata.is_dir() && !run_metadata.file_type().is_symlink(),
        "Training run directory must be a real directory"
    );
    let lease = cogfabric::training_supervisor::TrainingRunLease::acquire(
        &run_directory.join("runner.lock"),
        false,
    )?;
    let orphan_checkpoint = security::read_regular_bytes(
        &run_directory.join("training-state.ckpt"),
        cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
    )
    .and_then(|bytes| validate_checkpoint_step(&bytes).map(|step| (bytes, step)));
    let recovered = match orphan_checkpoint {
        Ok((bytes, step)) if step > job.checkpoint_step.unwrap_or_default() => store
            .checkpoint_training_job(
                &job.id,
                expected_revision,
                step,
                &bytes,
                &cfg.home.join("training-checkpoints"),
            )?,
        _ => store.recover_orphaned_training_job(&job.id, expected_revision)?,
    };
    Ok((recovered, lease))
}

fn recover_orphaned_praxis_training_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    expected_revision: u32,
) -> Result<(
    cogfabric::store::training_jobs::TrainingJob,
    cogfabric::training_supervisor::TrainingRunLease,
)> {
    use cogfabric::store::training_jobs::{TrainingJobConfig, TrainingJobState};
    anyhow::ensure!(
        job.state == TrainingJobState::Running && job.revision == expected_revision,
        "Orphan recovery requires the expected running Praxis job revision"
    );
    anyhow::ensure!(
        matches!(
            job.spec.trainer_config,
            Some(
                TrainingJobConfig::PraxisOrchestration { .. }
                    | TrainingJobConfig::PraxisMazeDispatch { .. }
                    | TrainingJobConfig::PraxisGraphDispatch { .. }
            )
        ),
        "Orphan recovery requires a Praxis job"
    );
    let runner = store.training_runner(
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
        &cfg.home.join("training-runners"),
    )?;
    recover_orphaned_training_job_from_checkpoint(store, cfg, job, expected_revision, |bytes| {
        if matches!(
            job.spec.trainer_config,
            Some(
                TrainingJobConfig::PraxisMazeDispatch { .. }
                    | TrainingJobConfig::PraxisGraphDispatch { .. }
            )
        ) {
            Ok(validate_praxis_task_dispatch_checkpoint_for_job(
                job,
                &runner.sha256,
                bytes,
                matches!(
                    job.spec.trainer_config,
                    Some(TrainingJobConfig::PraxisGraphDispatch { .. })
                ),
            )?
            .metadata
            .completed_updates)
        } else {
            Ok(
                validate_praxis_checkpoint_for_job(job, &runner.sha256, bytes)?
                    .metadata
                    .completed_updates,
            )
        }
    })
}

fn recover_orphaned_noesis_training_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    expected_revision: u32,
) -> Result<(
    cogfabric::store::training_jobs::TrainingJob,
    cogfabric::training_supervisor::TrainingRunLease,
)> {
    use cogfabric::store::training_jobs::TrainingJobState;

    anyhow::ensure!(
        job.state == TrainingJobState::Running && job.revision == expected_revision,
        "Orphan recovery requires the expected running job revision"
    );
    recover_orphaned_training_job_from_checkpoint(store, cfg, job, expected_revision, |bytes| {
        Ok(validate_noesis_checkpoint_for_job(job, bytes)?
            .metadata
            .completed_updates)
    })
}

#[cfg(test)]
mod orphan_recovery_path_tests {
    use super::recover_orphaned_training_job_from_checkpoint;
    use cogfabric::store::training_jobs::{
        TrainingJobSpec, TrainingJobState, NOESIS_ROLE_TRAINER_REVISION,
    };
    use cogfabric::store::Store;
    use std::os::unix::fs::{symlink, DirBuilderExt};
    use uuid::Uuid;

    #[test]
    fn symlinked_training_run_root_is_rejected_without_state_change() {
        let root = std::env::temp_dir().join(format!("orphan-run-root-{}", Uuid::new_v4()));
        let outside = root.join("outside");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&outside)
            .unwrap();
        symlink(&outside, root.join("training-runs")).unwrap();

        let store = Store::in_memory().unwrap();
        let job = store
            .create_training_job(TrainingJobSpec {
                format_version: 1,
                capability: "noesis.solver.orphan_root_test".into(),
                role: "solver".into(),
                architecture_id: "arche.graph_recurrent".into(),
                architecture_revision: "0.1.0".into(),
                trainer_id: "jev_lab.noesis_roles".into(),
                trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
                trainer_config: None,
                dataset_sha256: cogfabric::store::sha256(b"dataset"),
                train_split_sha256: cogfabric::store::sha256(b"train"),
                validation_split_sha256: cogfabric::store::sha256(b"validation"),
                test_split_sha256: cogfabric::store::sha256(b"test"),
                source: "authored-fixture".into(),
                license: "CC0".into(),
                seed: 7,
                max_epochs: 1,
                max_updates: 16,
                max_trainable_parameters: 100_000,
                max_wall_seconds: 60,
                max_cuda_vram_bytes: 0,
            })
            .unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &root.join("checkpoints"))
            .unwrap();
        let config = cogfabric::config::Config {
            home: root.clone(),
            ..cogfabric::config::Config::default()
        };

        assert!(recover_orphaned_training_job_from_checkpoint(
            &store,
            &config,
            &running,
            running.revision,
            |_| Ok(1),
        )
        .is_err());
        assert_eq!(
            store.training_job(&job.id).unwrap().state,
            TrainingJobState::Running
        );
        assert!(!store
            .training_job_events(&job.id)
            .unwrap()
            .iter()
            .any(|event| event.kind == "interrupted"));
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct DurableNoesisPairArtifactBundle {
    format_version: u16,
    pair_run_sha256: String,
    solver_artifact_bundle: Vec<u8>,
    critic_artifact_bundle: Vec<u8>,
    pair_contract_json: Vec<u8>,
    pair_contract_sha256: String,
}

#[cfg(test)]
mod noesis_pair_bundle_tests {
    use super::{validate_durable_noesis_pair_artifact_bundle, DurableNoesisPairArtifactBundle};

    #[test]
    fn durable_pair_bundle_rejects_wrong_run_pin_and_malformed_role_bundles() {
        let bundle = DurableNoesisPairArtifactBundle {
            format_version: 1,
            pair_run_sha256: "a".repeat(64),
            solver_artifact_bundle: Vec::new(),
            critic_artifact_bundle: Vec::new(),
            pair_contract_json: Vec::new(),
            pair_contract_sha256: "b".repeat(64),
        };
        let bytes = serde_json::to_vec(&bundle).unwrap();
        assert!(validate_durable_noesis_pair_artifact_bundle(&bytes, &"c".repeat(64)).is_err());
        assert!(validate_durable_noesis_pair_artifact_bundle(&bytes, &"a".repeat(64)).is_err());
        assert!(validate_durable_noesis_pair_artifact_bundle(b"{}", &"a".repeat(64)).is_err());
    }
}

fn validate_durable_noesis_pair_artifact_bundle(
    bytes: &[u8],
    expected_pair_run_sha256: &str,
) -> Result<DurableNoesisPairArtifactBundle> {
    use cogfabric_jev_model::modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
    };

    anyhow::ensure!(bytes.len() <= cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES);
    let bundle: DurableNoesisPairArtifactBundle =
        serde_json::from_slice(bytes).context("Invalid durable Noesis pair artifact bundle")?;
    anyhow::ensure!(
        bundle.format_version == 1 && bundle.pair_run_sha256 == expected_pair_run_sha256,
        "Durable pair bundle does not match the pinned pair run"
    );
    let (solver_manifest_bytes, solver_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.solver_artifact_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.critic_artifact_bundle)?;
    let solver =
        LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)?;
    anyhow::ensure!(
        solver.manifest.mechanism == NoesisMechanism::Solver
            && critic.manifest.mechanism == NoesisMechanism::Critic,
        "Durable pair bundle contains the wrong Noesis roles"
    );
    let contract = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)?;
    contract.validate(&solver.manifest, &critic.manifest)?;
    anyhow::ensure!(
        contract.pair_training_run_sha256 == expected_pair_run_sha256
            && contract.contract_sha256()? == bundle.pair_contract_sha256,
        "Durable pair contract identity does not match the bundle"
    );
    Ok(bundle)
}

fn encode_durable_noesis_pair_artifact_bundle(
    solver_manifest_bytes: &[u8],
    solver_checkpoint_bytes: &[u8],
    critic_manifest_bytes: &[u8],
    critic_checkpoint_bytes: &[u8],
    pair_contract_json: &[u8],
    expected_pair_run_sha256: &str,
) -> Result<Vec<u8>> {
    use cogfabric_jev_model::modular_noesis::{
        encode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
    };

    let solver =
        LoadedModularNoesis::load_bytes_flex(solver_manifest_bytes, solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(critic_manifest_bytes, critic_checkpoint_bytes)?;
    anyhow::ensure!(
        solver.manifest.mechanism == NoesisMechanism::Solver
            && critic.manifest.mechanism == NoesisMechanism::Critic,
        "Pair artifacts must contain Solver and Critic roles"
    );
    let contract = ModularNoesisPairContract::from_json_bytes(pair_contract_json)?;
    contract.validate(&solver.manifest, &critic.manifest)?;
    anyhow::ensure!(
        contract.pair_training_run_sha256 == expected_pair_run_sha256,
        "Pair contract has a different training-run identity"
    );
    let bundle = DurableNoesisPairArtifactBundle {
        format_version: 1,
        pair_run_sha256: expected_pair_run_sha256.to_owned(),
        solver_artifact_bundle: encode_artifact_bundle(
            solver_manifest_bytes,
            solver_checkpoint_bytes,
        )?,
        critic_artifact_bundle: encode_artifact_bundle(
            critic_manifest_bytes,
            critic_checkpoint_bytes,
        )?,
        pair_contract_sha256: contract.contract_sha256()?,
        pair_contract_json: pair_contract_json.to_vec(),
    };
    let bytes = serde_json::to_vec(&bundle)?;
    anyhow::ensure!(
        bytes.len() <= cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
        "Durable Noesis pair bundle exceeds the artifact byte limit"
    );
    validate_durable_noesis_pair_artifact_bundle(&bytes, expected_pair_run_sha256)?;
    Ok(bytes)
}

fn finish_durable_noesis_pair_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    running: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    output_directory: &std::path::Path,
    report: &Value,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingResult, MAX_CHECKPOINT_BYTES, NOESIS_ROLE_PARAMETER_COUNT,
    };

    let (train_instances, test_instances, pair_run_sha256, teacher_model_sha256) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances,
                test_instances,
                pair_run_sha256,
                teacher_model_sha256,
                ..
            }) => (
                *train_instances,
                *test_instances,
                pair_run_sha256.as_str(),
                teacher_model_sha256.as_str(),
            ),
            _ => bail!("Pair completion requires a pinned Solver→Critic job"),
        };
    let number = |value: &Value, field: &str| -> Result<u64> {
        value
            .get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("Training report is missing integer field {field}"))
    };
    let expected_updates = u64::from(job.spec.max_epochs)
        .checked_mul(u64::from(train_instances))
        .and_then(|updates| updates.checked_mul(3))
        .ok_or_else(|| anyhow!("Pair update count overflow"))?;
    anyhow::ensure!(
        report.get("experiment").and_then(Value::as_str)
            == Some("jev_modular_noesis_solver_critic_pair_v1")
            && report.get("selected_role").and_then(Value::as_str) == Some("solver_critic_pair")
            && report.get("pair_run_sha256").and_then(Value::as_str) == Some(pair_run_sha256)
            && number(report, "epochs")? == u64::from(job.spec.max_epochs)
            && number(report, "train_instances_per_seed")? == u64::from(train_instances)
            && number(report, "test_instances_per_seed")? == u64::from(test_instances)
            && number(report, "optimizer_updates")? == expected_updates
            && expected_updates <= u64::from(job.spec.max_updates)
            && report
                .get("seeds")
                .and_then(Value::as_array)
                .is_some_and(|seeds| {
                    seeds.len() == 1 && seeds[0].as_u64() == Some(job.spec.seed)
                }),
        "Pair report does not match the pinned job configuration or update budget"
    );
    let identities = report
        .get("dataset_identities")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Pair report has no dataset identities"))?;
    let identity = identities
        .iter()
        .find(|identity| {
            identity.get("role").and_then(Value::as_str) == Some("solver_critic_pair")
                && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
        })
        .ok_or_else(|| anyhow!("Pair report lacks its pinned dataset identity"))?;
    for (field, expected) in [
        ("dataset_sha256", job.spec.dataset_sha256.as_str()),
        ("train_split_sha256", job.spec.train_split_sha256.as_str()),
        (
            "validation_split_sha256",
            job.spec.validation_split_sha256.as_str(),
        ),
        ("test_split_sha256", job.spec.test_split_sha256.as_str()),
        ("teacher_model_sha256", teacher_model_sha256),
    ] {
        anyhow::ensure!(
            identity.get(field).and_then(Value::as_str) == Some(expected),
            "Pair report {field} does not match the durable job pin"
        );
    }
    let pair_runs = report
        .get("pair_communication")
        .and_then(Value::as_array)
        .filter(|runs| runs.len() == 1)
        .ok_or_else(|| anyhow!("Pair report must contain one pair communication summary"))?;
    let pair_run = &pair_runs[0];
    let bidirectional_pair =
        job.spec.trainer_revision == cogfabric::store::training_jobs::NOESIS_ROLE_TRAINER_REVISION;
    anyhow::ensure!(
        number(pair_run, "format_version")? == if bidirectional_pair { 2 } else { 1 }
            && pair_run
                .get("pair_training_run_sha256")
                .and_then(Value::as_str)
                == Some(pair_run_sha256)
            && pair_run.get("direction").and_then(Value::as_str)
                == Some(if bidirectional_pair {
                    "solver_critic_bidirectional"
                } else {
                    "solver_to_critic"
                })
            && pair_run.get("message_schema_id").and_then(Value::as_str)
                == Some(if bidirectional_pair {
                    cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
                } else {
                    cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID
                })
            && number(pair_run, "message_width")? == 12
            && number(pair_run, "total_model_optimizer_updates")? == expected_updates,
        "Pair communication summary does not match the durable run identity"
    );
    let ablations = pair_run
        .get("test")
        .and_then(Value::as_array)
        .filter(|ablations| ablations.len() == if bidirectional_pair { 6 } else { 3 })
        .ok_or_else(|| anyhow!("Pair report has the wrong number of test ablations"))?;
    let mut learned_metric = None;
    let mut conditions = std::collections::BTreeSet::new();
    for ablation in ablations {
        let condition = ablation
            .get("condition")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Pair report contains an unnamed ablation"))?;
        anyhow::ensure!(
            conditions.insert(condition.to_owned()),
            "Duplicate pair ablation"
        );
        anyhow::ensure!(
            number(ablation, "cases")? == u64::from(test_instances)
                && ablation
                    .get("selected_success_rate")
                    .and_then(Value::as_f64)
                    .is_some_and(|value| value.is_finite() && (0.0..=1.0).contains(&value)),
            "Pair ablation has an invalid case count or success rate"
        );
        if condition == "learned" {
            learned_metric = ablation
                .get("selected_success_rate")
                .and_then(Value::as_f64);
        }
    }
    let expected_conditions = if bidirectional_pair {
        [
            "learned",
            "shuffled_next_case",
            "zero",
            "feedback_learned",
            "feedback_shuffled_next_case",
            "feedback_zero",
        ]
    } else {
        ["learned", "shuffled_next_case", "zero", "", "", ""]
    };
    anyhow::ensure!(
        conditions
            == expected_conditions
                .into_iter()
                .filter(|condition| !condition.is_empty())
                .map(str::to_owned)
                .collect(),
        "Pair report is missing a required message ablation"
    );
    let metric_value =
        learned_metric.ok_or_else(|| anyhow!("Pair learned-message metric is missing"))?;
    let roles = report
        .get("roles")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Pair report has no trained role results"))?;
    let role_result = |name: &str| -> Result<&Value> {
        let matches = roles
            .iter()
            .filter(|role| role.get("role").and_then(Value::as_str) == Some(name))
            .collect::<Vec<_>>();
        anyhow::ensure!(
            matches.len() == 1,
            "Pair report must contain one {name} result"
        );
        Ok(matches[0])
    };
    let solver_result = role_result("solver")?;
    let critic_result = role_result("critic")?;
    let updates_per_model = u64::from(job.spec.max_epochs) * u64::from(train_instances);
    anyhow::ensure!(
        number(solver_result, "optimizer_updates")? == 2 * updates_per_model
            && number(critic_result, "optimizer_updates")? == updates_per_model
            && number(solver_result, "parameters")? <= u64::from(NOESIS_ROLE_PARAMETER_COUNT)
            && number(critic_result, "parameters")? <= u64::from(NOESIS_ROLE_PARAMETER_COUNT)
            && number(solver_result, "test_instances")? == u64::from(test_instances)
            && number(critic_result, "test_instances")? == u64::from(test_instances),
        "Pair role results exceed their update, parameter, or test-case budgets"
    );
    let seed_directory = output_directory.join(format!("seed-{}", job.spec.seed));
    let read_artifact = |role: &str, role_result: &Value| -> Result<(Vec<u8>, Vec<u8>)> {
        let manifest_bytes = security::read_regular_bytes(
            &seed_directory.join(format!("{role}.manifest.json")),
            16 * 1024,
        )?;
        let checkpoint_bytes = security::read_regular_bytes(
            &seed_directory.join(format!("{role}.manifest.bpk")),
            MAX_CHECKPOINT_BYTES,
        )?;
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )?;
        anyhow::ensure!(
            loaded.manifest.mechanism.canonical_name() == role
                && loaded.manifest.parameter_count <= NOESIS_ROLE_PARAMETER_COUNT as usize
                && number(role_result, "parameters")? == loaded.manifest.parameter_count as u64
                && role_result.get("checkpoint_sha256").and_then(Value::as_str)
                    == Some(loaded.manifest.checkpoint_sha256.as_str()),
            "Pair role artifact does not match its report row"
        );
        Ok((manifest_bytes, checkpoint_bytes))
    };
    let (solver_manifest, solver_checkpoint) = read_artifact("solver", solver_result)?;
    let (critic_manifest, critic_checkpoint) = read_artifact("critic", critic_result)?;
    let contract_json =
        security::read_regular_bytes(&seed_directory.join("solver-critic.pair.json"), 4 * 1024)?;
    let contract = cogfabric_jev_model::modular_noesis::ModularNoesisPairContract::from_json_bytes(
        &contract_json,
    )?;
    anyhow::ensure!(
        contract.contract_sha256()?
            == pair_run
                .get("contract_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
            && contract.contract_sha256()?
                == pair_run
                    .get("contract_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
        "Pair contract digest does not match the training report"
    );
    let artifact_bytes = encode_durable_noesis_pair_artifact_bundle(
        &solver_manifest,
        &solver_checkpoint,
        &critic_manifest,
        &critic_checkpoint,
        &contract_json,
        pair_run_sha256,
    )?;
    let evaluation_bytes = noesis_pair_training_evaluation_record(
        test_instances,
        metric_value,
        identity,
        pair_run_sha256,
        expected_updates,
        runner_sha256,
        &Value::Array(vec![pair_run.clone()]),
    )?;
    let result = TrainingResult {
        artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
        artifact_bytes: artifact_bytes.len() as u64,
        evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
        evaluation_bytes: evaluation_bytes.len() as u64,
        evaluator_id: "noesis_roles.paired_test_ablation.v1".into(),
        held_out_examples: test_instances,
        metric_name: "learned_message_selected_success_rate".into(),
        metric_value,
    };
    store.finish_executed_training_job(
        &job.id,
        running.revision,
        result,
        &artifact_bytes,
        &evaluation_bytes,
        &cfg.home.join("training-artifacts"),
    )
}

fn finish_durable_noesis_graph_path_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    running: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    output_directory: &std::path::Path,
    report: &Value,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingResult, MAX_CHECKPOINT_BYTES, NOESIS_ROLE_ARCHITECTURE_ID,
    };

    let (train_graphs, validation_graphs, test_graphs, learning_rate_micros, task_schema_id) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                validation_graphs,
                test_graphs,
                learning_rate_micros,
                task_schema_id,
            }) => (
                *train_graphs,
                *validation_graphs,
                *test_graphs,
                *learning_rate_micros,
                task_schema_id.as_str(),
            ),
            _ => bail!("Graph-path completion requires a pinned graph Solver job"),
        };
    let (role, capability, trainer_id, trainer_revision, schema_id, parameter_count, stem) =
        if job.spec.role == "solver" {
            (
                "solver",
                "path.solve",
                cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_TRAINER_REVISION,
                cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_PATH_PARAMETER_COUNT,
                "graph-path",
            )
        } else if job.spec.role == "explorer" {
            (
                "explorer",
                "path.explore",
                cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
                "graph-path-explorer",
            )
        } else {
            (
                "verifier",
                "path.assess",
                cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
                cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
                cogfabric::store::training_jobs::NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
                "graph-path-verifier",
            )
        };
    let number = |value: &Value, field: &str| -> Result<u64> {
        value
            .get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("Graph-path report is missing integer field {field}"))
    };
    let expected_updates = u64::from(job.spec.max_epochs) * u64::from(train_graphs);
    let expected_evaluations = u64::from(test_graphs)
        * match role {
            "explorer" => 2,
            "verifier" => 4,
            _ => 1,
        };
    let identity = report
        .get("dataset")
        .ok_or_else(|| anyhow!("Graph-path report has no dataset identity"))?;
    anyhow::ensure!(
        report.get("format_version").and_then(Value::as_u64) == Some(1)
            && report.get("trainer_id").and_then(Value::as_str) == Some(trainer_id)
            && report.get("trainer_revision").and_then(Value::as_str) == Some(trainer_revision)
            && report.get("architecture_id").and_then(Value::as_str)
                == Some(NOESIS_ROLE_ARCHITECTURE_ID)
            && report.get("task_schema_id").and_then(Value::as_str) == Some(task_schema_id)
            && task_schema_id == schema_id
            && report.get("role").and_then(Value::as_str) == Some(role)
            && report.get("capability").and_then(Value::as_str) == Some(capability)
            && number(report, "epochs")? == u64::from(job.spec.max_epochs)
            && number(report, "optimizer_updates")? == expected_updates
            && expected_updates <= u64::from(job.spec.max_updates)
            && number(report, "parameter_count")? == u64::from(parameter_count)
            && number(report, "parameter_count")? <= u64::from(job.spec.max_trainable_parameters)
            && report
                .get("learning_rate")
                .and_then(Value::as_f64)
                .is_some_and(|rate| {
                    rate.to_bits() == (f64::from(learning_rate_micros) / 1_000_000.0).to_bits()
                })
            && number(report, "test_graphs")? == u64::from(test_graphs)
            && number(report, "test_reachable_tasks")? == expected_evaluations
            && number(report, "test_shortest_paths")? <= expected_evaluations
            && (role != "verifier"
                || (number(report, "test_correct_predictions")? <= expected_evaluations
                    && report.get("metric_name").and_then(Value::as_str)
                        == Some("same_runner_verifier_accuracy")))
            && report
                .get("independent_evaluation")
                .and_then(Value::as_bool)
                == Some(false)
            && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && identity.get("dataset_sha256").and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity.get("train_sha256").and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity.get("validation_sha256").and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity.get("test_sha256").and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && number(identity, "train_graphs")? == u64::from(train_graphs)
            && number(identity, "validation_graphs")? == u64::from(validation_graphs)
            && number(identity, "test_graphs")? == u64::from(test_graphs),
        "Graph-path report does not match the durable job pins"
    );
    let metric_name = if role == "verifier" {
        "same_runner_verifier_accuracy"
    } else {
        "same_runner_test_success_rate"
    };
    let metric_field = if role == "verifier" {
        "same_runner_test_success_rate"
    } else {
        metric_name
    };
    let metric_value = report
        .get(metric_field)
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .ok_or_else(|| anyhow!("Graph-path report has an invalid held-out metric"))?;
    let manifest_bytes = security::read_regular_bytes(
        &output_directory.join(format!("{stem}.manifest.json")),
        16 * 1024,
    )?;
    let checkpoint_bytes = security::read_regular_bytes(
        &output_directory.join(format!("{stem}.manifest.bpk")),
        MAX_CHECKPOINT_BYTES,
    )?;
    let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
        &manifest_bytes,
        &checkpoint_bytes,
    )?;
    anyhow::ensure!(
        loaded.manifest.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && loaded.manifest.mechanism
                == match role {
                    "solver" => cogfabric_jev_model::modular_noesis::NoesisMechanism::Solver,
                    "explorer" => cogfabric_jev_model::modular_noesis::NoesisMechanism::Explorer,
                    _ => cogfabric_jev_model::modular_noesis::NoesisMechanism::Verifier,
                }
            && loaded.manifest.task_schema_id.as_deref() == Some(task_schema_id)
            && loaded.manifest.training_steps == expected_updates
            && loaded.manifest.parameter_count == parameter_count as usize
            && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize
            && loaded.manifest.checkpoint_sha256
                == report
                    .get("artifact_checkpoint_sha256")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
        "Graph-path native artifact does not match the pinned role, schema, or report"
    );
    let artifact_bytes = cogfabric_jev_model::modular_noesis::encode_artifact_bundle(
        &manifest_bytes,
        &checkpoint_bytes,
    )?;
    anyhow::ensure!(
        artifact_bytes.len() <= MAX_CHECKPOINT_BYTES,
        "Graph-path artifact bundle exceeds the job artifact byte limit"
    );
    let dataset_identity = json!({
        "role":role,
        "seed":job.spec.seed,
        "dataset_sha256":job.spec.dataset_sha256,
        "train_split_sha256":job.spec.train_split_sha256,
        "validation_split_sha256":job.spec.validation_split_sha256,
        "test_split_sha256":job.spec.test_split_sha256,
    });
    let evaluation_bytes = serde_json::to_vec(&json!({
        "evaluator_id":match role { "solver" => "noesis_graph_path.same_runner_bfs.v1", "explorer" => "noesis_graph_explorer.same_runner_alternative_path.v1", _ => "noesis_graph_verifier.same_runner_route_assessment.v1" },
        "evaluator_independent":false,
        "held_out_examples":expected_evaluations,
        "metric_name":metric_name,
        "metric_value":metric_value,
        "dataset_identity":dataset_identity,
        "optimizer_updates":expected_updates,
        "trainer_sha256":runner_sha256,
    }))?;
    let result = TrainingResult {
        artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
        artifact_bytes: artifact_bytes.len() as u64,
        evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
        evaluation_bytes: evaluation_bytes.len() as u64,
        evaluator_id: match role {
            "solver" => "noesis_graph_path.same_runner_bfs.v1".into(),
            "explorer" => "noesis_graph_explorer.same_runner_alternative_path.v1".into(),
            _ => "noesis_graph_verifier.same_runner_route_assessment.v1".into(),
        },
        held_out_examples: u32::try_from(expected_evaluations)?,
        metric_name: metric_name.into(),
        metric_value,
    };
    store.finish_executed_training_job(
        &job.id,
        running.revision,
        result,
        &artifact_bytes,
        &evaluation_bytes,
        &cfg.home.join("training-artifacts"),
    )
}

fn finish_durable_noesis_waypoint_planner_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    running: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    output_directory: &std::path::Path,
    report: &Value,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingResult, MAX_CHECKPOINT_BYTES, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT, NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
        NOESIS_WAYPOINT_PLANNER_TRAINER_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
    };

    let (train_mazes, validation_mazes, test_mazes, learning_rate_micros, task_schema_id) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes,
                validation_mazes,
                test_mazes,
                learning_rate_micros,
                task_schema_id,
            }) => (
                *train_mazes,
                *validation_mazes,
                *test_mazes,
                *learning_rate_micros,
                task_schema_id.as_str(),
            ),
            _ => bail!("Waypoint Planner completion requires a pinned Planner job"),
        };
    let number = |value: &Value, field: &str| -> Result<u64> {
        value
            .get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("Waypoint Planner report is missing integer field {field}"))
    };
    let expected_updates = u64::from(job.spec.max_epochs) * u64::from(train_mazes);
    let expected_learning_rate = f64::from(learning_rate_micros) / 1_000_000.0;
    let identity = report
        .get("dataset")
        .ok_or_else(|| anyhow!("Waypoint Planner report has no dataset identity"))?;
    anyhow::ensure!(
        report.get("format_version").and_then(Value::as_u64) == Some(1)
            && report.get("experiment").and_then(Value::as_str)
                == Some("jev_noesis_waypoint_planner_single_role_v1")
            && report.get("trainer_id").and_then(Value::as_str)
                == Some(NOESIS_WAYPOINT_PLANNER_TRAINER_ID)
            && report.get("trainer_revision").and_then(Value::as_str)
                == Some(NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION)
            && report.get("architecture_id").and_then(Value::as_str)
                == Some(NOESIS_ROLE_ARCHITECTURE_ID)
            && report.get("architecture_revision").and_then(Value::as_str) == Some("2")
            && report.get("task_schema_id").and_then(Value::as_str) == Some(task_schema_id)
            && task_schema_id == NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
            && report.get("role").and_then(Value::as_str) == Some("planner")
            && report.get("capability").and_then(Value::as_str) == Some("waypoint.plan")
            && number(report, "seed")? == job.spec.seed
            && number(report, "epochs")? == u64::from(job.spec.max_epochs)
            && number(report, "optimizer_updates")? == expected_updates
            && expected_updates <= u64::from(job.spec.max_updates)
            && number(report, "parameter_count")?
                == u64::from(NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT)
            && number(report, "parameter_count")? <= u64::from(job.spec.max_trainable_parameters)
            && report
                .get("learning_rate")
                .and_then(Value::as_f64)
                .is_some_and(|rate| rate.to_bits() == expected_learning_rate.to_bits())
            && report.get("evaluator_independent").and_then(Value::as_bool) == Some(false)
            && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && identity.get("dataset_sha256").and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity.get("train_sha256").and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity.get("validation_sha256").and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity.get("test_sha256").and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && number(identity, "train_mazes")? == u64::from(train_mazes)
            && number(identity, "validation_mazes")? == u64::from(validation_mazes)
            && number(identity, "test_mazes")? == u64::from(test_mazes),
        "Waypoint Planner report does not match the durable job pins"
    );
    let route_success = report
        .get("test_complete_ordered_route_success")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .ok_or_else(|| anyhow!("Waypoint Planner report has an invalid held-out metric"))?;
    let artifact_record = report
        .get("artifact")
        .ok_or_else(|| anyhow!("Waypoint Planner report has no native artifact record"))?;
    anyhow::ensure!(
        artifact_record.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && artifact_record.get("role").and_then(Value::as_str) == Some("planner")
            && artifact_record
                .get("task_schema_id")
                .and_then(Value::as_str)
                == Some(task_schema_id)
            && artifact_record
                .get("parameter_count")
                .and_then(Value::as_u64)
                == Some(u64::from(NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT)),
        "Waypoint Planner artifact record does not match the durable job"
    );
    let bundle_name = format!("noesis-planner-seed-{}.cgn", job.spec.seed);
    anyhow::ensure!(
        artifact_record
            .get("path")
            .and_then(Value::as_str)
            .and_then(|path| std::path::Path::new(path).file_name())
            .and_then(|name| name.to_str())
            == Some(bundle_name.as_str()),
        "Waypoint Planner artifact path does not match the pinned output name"
    );
    let artifact_bytes =
        security::read_regular_bytes(&output_directory.join(&bundle_name), MAX_CHECKPOINT_BYTES)?;
    let bundle_sha256 = format!("{:x}", Sha256::digest(&artifact_bytes));
    anyhow::ensure!(
        artifact_record.get("bundle_sha256").and_then(Value::as_str)
            == Some(bundle_sha256.as_str()),
        "Waypoint Planner artifact digest does not match the job report"
    );
    let (manifest_bytes, checkpoint_bytes) =
        cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&artifact_bytes)?;
    let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
        &manifest_bytes,
        &checkpoint_bytes,
    )?;
    anyhow::ensure!(
        loaded.manifest.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && loaded.manifest.mechanism
                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Planner
            && loaded.manifest.task_schema_id.as_deref() == Some(task_schema_id)
            && loaded.manifest.training_steps == expected_updates
            && loaded.manifest.parameter_count == NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT as usize
            && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize
            && artifact_record
                .get("checkpoint_sha256")
                .and_then(Value::as_str)
                == Some(loaded.manifest.checkpoint_sha256.as_str()),
        "Waypoint Planner native artifact does not match its role, schema, or report"
    );
    let dataset_identity = json!({
        "role":"planner",
        "seed":job.spec.seed,
        "dataset_sha256":job.spec.dataset_sha256,
        "train_split_sha256":job.spec.train_split_sha256,
        "validation_split_sha256":job.spec.validation_split_sha256,
        "test_split_sha256":job.spec.test_split_sha256,
    });
    let evaluation_bytes = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_waypoint_planner.same_runner_route_success.v1",
        "evaluator_independent":false,
        "held_out_examples":test_mazes,
        "metric_name":"test_complete_ordered_route_success",
        "metric_value":route_success,
        "dataset_identity":dataset_identity,
        "optimizer_updates":expected_updates,
        "trainer_sha256":runner_sha256,
    }))?;
    let result = TrainingResult {
        artifact_sha256: bundle_sha256,
        artifact_bytes: artifact_bytes.len() as u64,
        evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
        evaluation_bytes: evaluation_bytes.len() as u64,
        evaluator_id: "noesis_waypoint_planner.same_runner_route_success.v1".into(),
        held_out_examples: test_mazes,
        metric_name: "test_complete_ordered_route_success".into(),
        metric_value: route_success,
    };
    store.finish_executed_training_job(
        &job.id,
        running.revision,
        result,
        &artifact_bytes,
        &evaluation_bytes,
        &cfg.home.join("training-artifacts"),
    )
}

fn finish_durable_noesis_waypoint_reflector_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    running: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    output_directory: &std::path::Path,
    report: &Value,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingResult, MAX_CHECKPOINT_BYTES, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT, NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
        NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID, NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
    };

    let (train_mazes, validation_mazes, test_mazes, learning_rate_micros, task_schema_id) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes,
                validation_mazes,
                test_mazes,
                learning_rate_micros,
                task_schema_id,
            }) => (
                *train_mazes,
                *validation_mazes,
                *test_mazes,
                *learning_rate_micros,
                task_schema_id.as_str(),
            ),
            _ => bail!("Waypoint Reflector completion requires a pinned Reflector job"),
        };
    let number = |value: &Value, field: &str| -> Result<u64> {
        value
            .get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("Waypoint Reflector report is missing integer field {field}"))
    };
    let expected_updates = u64::from(job.spec.max_epochs)
        .checked_mul(u64::from(train_mazes))
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow!("Waypoint Reflector update count overflow"))?;
    let expected_learning_rate = f64::from(learning_rate_micros) / 1_000_000.0;
    let identity = report
        .get("dataset")
        .ok_or_else(|| anyhow!("Waypoint Reflector report has no dataset identity"))?;
    anyhow::ensure!(
        report.get("format_version").and_then(Value::as_u64) == Some(1)
            && report.get("experiment").and_then(Value::as_str)
                == Some("jev_noesis_waypoint_reflector_single_role_v1")
            && report.get("trainer_id").and_then(Value::as_str)
                == Some(NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID)
            && report.get("trainer_revision").and_then(Value::as_str)
                == Some(NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION)
            && report.get("architecture_id").and_then(Value::as_str)
                == Some(NOESIS_ROLE_ARCHITECTURE_ID)
            && report.get("architecture_revision").and_then(Value::as_str) == Some("2")
            && report.get("task_schema_id").and_then(Value::as_str) == Some(task_schema_id)
            && task_schema_id == NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
            && report.get("role").and_then(Value::as_str) == Some("reflector")
            && report.get("capability").and_then(Value::as_str) == Some("waypoint.reflect")
            && number(report, "seed")? == job.spec.seed
            && number(report, "epochs")? == u64::from(job.spec.max_epochs)
            && number(report, "optimizer_updates")? == expected_updates
            && expected_updates <= u64::from(job.spec.max_updates)
            && number(report, "parameter_count")?
                == u64::from(NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT)
            && number(report, "parameter_count")? <= u64::from(job.spec.max_trainable_parameters)
            && report
                .get("learning_rate")
                .and_then(Value::as_f64)
                .is_some_and(|rate| rate.to_bits() == expected_learning_rate.to_bits())
            && report.get("evaluator_independent").and_then(Value::as_bool) == Some(false)
            && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && identity.get("dataset_sha256").and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity.get("train_sha256").and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity.get("validation_sha256").and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity.get("test_sha256").and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && number(identity, "train_mazes")? == u64::from(train_mazes)
            && number(identity, "validation_mazes")? == u64::from(validation_mazes)
            && number(identity, "test_mazes")? == u64::from(test_mazes),
        "Waypoint Reflector report does not match the durable job pins"
    );
    let metric = report
        .get("test_candidate_pool_selection_success")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .ok_or_else(|| anyhow!("Waypoint Reflector report has an invalid held-out metric"))?;
    let artifact_record = report
        .get("artifact")
        .ok_or_else(|| anyhow!("Waypoint Reflector report has no native artifact record"))?;
    anyhow::ensure!(
        artifact_record.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && artifact_record.get("role").and_then(Value::as_str) == Some("reflector")
            && artifact_record
                .get("task_schema_id")
                .and_then(Value::as_str)
                == Some(task_schema_id)
            && artifact_record
                .get("parameter_count")
                .and_then(Value::as_u64)
                == Some(u64::from(NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT)),
        "Waypoint Reflector artifact record does not match the durable job"
    );
    let bundle_name = format!("noesis-reflector-seed-{}.cgn", job.spec.seed);
    anyhow::ensure!(
        artifact_record
            .get("path")
            .and_then(Value::as_str)
            .and_then(|path| std::path::Path::new(path).file_name())
            .and_then(|name| name.to_str())
            == Some(bundle_name.as_str()),
        "Waypoint Reflector artifact path does not match the pinned output name"
    );
    let artifact_bytes =
        security::read_regular_bytes(&output_directory.join(&bundle_name), MAX_CHECKPOINT_BYTES)?;
    let bundle_sha256 = format!("{:x}", Sha256::digest(&artifact_bytes));
    anyhow::ensure!(
        artifact_record.get("bundle_sha256").and_then(Value::as_str)
            == Some(bundle_sha256.as_str()),
        "Waypoint Reflector artifact digest does not match the job report"
    );
    let (manifest_bytes, checkpoint_bytes) =
        cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&artifact_bytes)?;
    let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
        &manifest_bytes,
        &checkpoint_bytes,
    )?;
    anyhow::ensure!(
        loaded.manifest.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && loaded.manifest.mechanism
                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Reflector
            && loaded.manifest.task_schema_id.as_deref() == Some(task_schema_id)
            && loaded.manifest.training_steps == expected_updates
            && loaded.manifest.parameter_count
                == NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT as usize
            && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize
            && artifact_record
                .get("checkpoint_sha256")
                .and_then(Value::as_str)
                == Some(loaded.manifest.checkpoint_sha256.as_str()),
        "Waypoint Reflector native artifact does not match its role, schema, or report"
    );
    let dataset_identity = json!({
        "role":"reflector",
        "seed":job.spec.seed,
        "dataset_sha256":job.spec.dataset_sha256,
        "train_split_sha256":job.spec.train_split_sha256,
        "validation_split_sha256":job.spec.validation_split_sha256,
        "test_split_sha256":job.spec.test_split_sha256,
    });
    let evaluation_bytes = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_waypoint_reflector.same_runner_candidate_pool.v1",
        "evaluator_independent":false,
        "held_out_examples":test_mazes * 4,
        "metric_name":"test_candidate_pool_selection_success",
        "metric_value":metric,
        "dataset_identity":dataset_identity,
        "optimizer_updates":expected_updates,
        "trainer_sha256":runner_sha256,
    }))?;
    let result = TrainingResult {
        artifact_sha256: bundle_sha256,
        artifact_bytes: artifact_bytes.len() as u64,
        evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
        evaluation_bytes: evaluation_bytes.len() as u64,
        evaluator_id: "noesis_waypoint_reflector.same_runner_candidate_pool.v1".into(),
        held_out_examples: test_mazes * 4,
        metric_name: "test_candidate_pool_selection_success".into(),
        metric_value: metric,
    };
    store.finish_executed_training_job(
        &job.id,
        running.revision,
        result,
        &artifact_bytes,
        &evaluation_bytes,
        &cfg.home.join("training-artifacts"),
    )
}

fn finish_durable_noesis_graph_critic_job(
    store: &Store,
    cfg: &Config,
    job: &cogfabric::store::training_jobs::TrainingJob,
    running: &cogfabric::store::training_jobs::TrainingJob,
    runner_sha256: &str,
    output_directory: &std::path::Path,
    report: &Value,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingResult, MAX_CHECKPOINT_BYTES, NOESIS_GRAPH_CRITIC_SCHEMA_ID,
        NOESIS_ROLE_ARCHITECTURE_ID,
    };

    let (train_graphs, validation_graphs, test_graphs, learning_rate_micros, task_schema_id) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs,
                validation_graphs,
                test_graphs,
                learning_rate_micros,
                task_schema_id,
            }) => (
                *train_graphs,
                *validation_graphs,
                *test_graphs,
                *learning_rate_micros,
                task_schema_id.as_str(),
            ),
            _ => bail!("Graph Critic completion requires a pinned graph Critic job"),
        };
    let number = |value: &Value, field: &str| -> Result<u64> {
        value
            .get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("Graph Critic report is missing integer field {field}"))
    };
    let expected_updates = u64::from(job.spec.max_epochs)
        .checked_mul(u64::from(train_graphs))
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow!("Graph Critic update count overflow"))?;
    let expected_test_examples = u64::from(test_graphs) * 4;
    let identity = report
        .get("dataset")
        .ok_or_else(|| anyhow!("Graph Critic report has no dataset identity"))?;
    let test_correct = number(report, "test_correct")?;
    let test_valid_routes = number(report, "test_valid_routes")?;
    let test_valid_routes_correct = number(report, "test_valid_routes_correct")?;
    let test_invalid_routes = number(report, "test_invalid_routes")?;
    let test_invalid_routes_correct = number(report, "test_invalid_routes_correct")?;
    let accuracy = report
        .get("same_runner_accuracy")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .ok_or_else(|| anyhow!("Graph Critic report has an invalid held-out metric"))?;
    let expected_accuracy = test_correct as f64 / expected_test_examples as f64;
    anyhow::ensure!(
        report.get("format_version").and_then(Value::as_u64) == Some(1)
            && report.get("trainer_id").and_then(Value::as_str)
                == Some(cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_ID)
            && report.get("trainer_revision").and_then(Value::as_str)
                == Some(cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_REVISION)
            && report.get("architecture_id").and_then(Value::as_str)
                == Some(NOESIS_ROLE_ARCHITECTURE_ID)
            && report.get("task_schema_id").and_then(Value::as_str) == Some(task_schema_id)
            && task_schema_id == NOESIS_GRAPH_CRITIC_SCHEMA_ID
            && report.get("role").and_then(Value::as_str) == Some("critic")
            && report.get("capability").and_then(Value::as_str) == Some("path.critic")
            && number(report, "epochs")? == u64::from(job.spec.max_epochs)
            && number(report, "optimizer_updates")? == expected_updates
            && expected_updates <= u64::from(job.spec.max_updates)
            && number(report, "parameter_count")?
                == u64::from(cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_PARAMETER_COUNT)
            && number(report, "parameter_count")? <= u64::from(job.spec.max_trainable_parameters)
            && report
                .get("learning_rate")
                .and_then(Value::as_f64)
                .is_some_and(|rate| {
                    rate.to_bits() == (f64::from(learning_rate_micros) / 1_000_000.0).to_bits()
                })
            && number(report, "test_examples")? == expected_test_examples
            && number(report, "test_valid_routes")? == u64::from(test_graphs)
            && number(report, "test_invalid_routes")? == u64::from(test_graphs) * 3
            && test_correct <= expected_test_examples
            && test_valid_routes_correct <= test_valid_routes
            && test_invalid_routes_correct <= test_invalid_routes
            && accuracy == expected_accuracy
            && report
                .get("independent_evaluation")
                .and_then(Value::as_bool)
                == Some(false)
            && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            && identity.get("dataset_sha256").and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity.get("train_sha256").and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity.get("validation_sha256").and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity.get("test_sha256").and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && number(identity, "train_graphs")? == u64::from(train_graphs)
            && number(identity, "validation_graphs")? == u64::from(validation_graphs)
            && number(identity, "test_graphs")? == u64::from(test_graphs),
        "Graph Critic report does not match the durable job pins"
    );
    let manifest_bytes = security::read_regular_bytes(
        &output_directory.join("graph-critic.manifest.json"),
        16 * 1024,
    )?;
    let checkpoint_bytes = security::read_regular_bytes(
        &output_directory.join("graph-critic.manifest.bpk"),
        MAX_CHECKPOINT_BYTES,
    )?;
    let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes(
        &manifest_bytes,
        &checkpoint_bytes,
        cogfabric_jev_model::cpu_device(),
    )?;
    anyhow::ensure!(
        loaded.manifest.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && loaded.manifest.mechanism
                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Critic
            && loaded.manifest.task_schema_id.as_deref() == Some(task_schema_id)
            && loaded.manifest.training_steps == expected_updates
            && loaded.manifest.parameter_count
                == cogfabric::store::training_jobs::NOESIS_GRAPH_CRITIC_PARAMETER_COUNT as usize
            && loaded.manifest.checkpoint_sha256
                == report
                    .get("artifact_checkpoint_sha256")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            && format!("{:x}", Sha256::digest(&manifest_bytes))
                == report
                    .get("artifact_manifest_sha256")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
        "Graph Critic artifact does not match the pinned task schema or report"
    );
    let artifact_bytes = cogfabric_jev_model::modular_noesis::encode_artifact_bundle(
        &manifest_bytes,
        &checkpoint_bytes,
    )?;
    anyhow::ensure!(
        artifact_bytes.len() <= MAX_CHECKPOINT_BYTES,
        "Graph Critic artifact bundle exceeds the job artifact byte limit"
    );
    let dataset_identity = json!({
        "role":"critic",
        "seed":job.spec.seed,
        "dataset_sha256":job.spec.dataset_sha256,
        "train_split_sha256":job.spec.train_split_sha256,
        "validation_split_sha256":job.spec.validation_split_sha256,
        "test_split_sha256":job.spec.test_split_sha256,
    });
    let evaluation_bytes = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_graph_critic.same_runner_critic.v1",
        "evaluator_independent":false,
        "held_out_examples":expected_test_examples,
        "metric_name":"same_runner_accuracy",
        "metric_value":accuracy,
        "dataset_identity":dataset_identity,
        "optimizer_updates":expected_updates,
        "trainer_sha256":runner_sha256,
        "valid_routes":test_valid_routes,
        "valid_routes_correct":test_valid_routes_correct,
        "invalid_routes":test_invalid_routes,
        "invalid_routes_correct":test_invalid_routes_correct,
    }))?;
    let result = TrainingResult {
        artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
        artifact_bytes: artifact_bytes.len() as u64,
        evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
        evaluation_bytes: evaluation_bytes.len() as u64,
        evaluator_id: "noesis_graph_critic.same_runner_critic.v1".into(),
        held_out_examples: expected_test_examples as u32,
        metric_name: "same_runner_accuracy".into(),
        metric_value: accuracy,
    };
    store.finish_executed_training_job(
        &job.id,
        running.revision,
        result,
        &artifact_bytes,
        &evaluation_bytes,
        &cfg.home.join("training-artifacts"),
    )
}

async fn execute_training_job(
    store: &Store,
    cfg: &Config,
    id: &str,
    expected_revision: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        RegisteredTrainingRunner, TrainingJob, TrainingJobConfig, TrainingJobState, TrainingResult,
        MAX_CHECKPOINT_BYTES, MAX_JOB_RESULT_BYTES, NOESIS_ROLE_ARCHITECTURE_ID,
    };

    let mut job = store.training_job(id)?;
    anyhow::ensure!(
        job.revision == expected_revision && job.spec.format_version == 2,
        "Only the expected format-2 job can execute"
    );
    let mut run_lease = None;
    if job.state == TrainingJobState::Running {
        let (recovered, lease) = if matches!(
            job.spec.trainer_config.as_ref(),
            Some(
                TrainingJobConfig::PraxisOrchestration { .. }
                    | TrainingJobConfig::PraxisMazeDispatch { .. }
            )
        ) {
            recover_orphaned_praxis_training_job(store, cfg, &job, expected_revision)?
        } else {
            recover_orphaned_noesis_training_job(store, cfg, &job, expected_revision)?
        };
        job = recovered;
        run_lease = Some(lease);
    }
    anyhow::ensure!(
        matches!(
            job.state,
            TrainingJobState::Queued
                | TrainingJobState::Checkpointed
                | TrainingJobState::Interrupted
        ),
        "Only a queued or safely recoverable format-2 job can execute"
    );
    if matches!(
        job.spec.trainer_config.as_ref(),
        Some(
            TrainingJobConfig::PraxisMazeDispatch { .. }
                | TrainingJobConfig::PraxisGraphDispatch { .. }
        )
    ) {
        let graph_dispatch = matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::PraxisGraphDispatch { .. })
        );
        return execute_praxis_task_dispatch_training_job(
            store,
            cfg,
            id,
            job.revision,
            run_lease,
            graph_dispatch,
        )
        .await;
    }
    if matches!(
        job.spec.trainer_config.as_ref(),
        Some(TrainingJobConfig::PraxisOrchestration { .. })
    ) {
        return execute_praxis_training_job(store, cfg, id, job.revision, run_lease).await;
    }
    let (train_instances, validation_instances, test_instances, learning_rate_micros) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisRoles {
                train_instances,
                validation_instances,
                test_instances,
                learning_rate_micros,
            }) => (
                *train_instances,
                *validation_instances,
                *test_instances,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes,
                validation_mazes,
                test_mazes,
                learning_rate_micros,
                ..
            }) => (
                *train_mazes,
                *validation_mazes,
                *test_mazes,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs,
                validation_graphs,
                test_graphs,
                learning_rate_micros,
                ..
            }) => (
                *train_graphs,
                *validation_graphs,
                *test_graphs,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                validation_graphs,
                test_graphs,
                learning_rate_micros,
                ..
            }) => (
                *train_graphs,
                *validation_graphs,
                *test_graphs,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes,
                validation_mazes,
                test_mazes,
                learning_rate_micros,
                ..
            }) => (
                *train_mazes,
                *validation_mazes,
                *test_mazes,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances,
                validation_instances,
                test_instances,
                learning_rate_micros,
                ..
            }) => (
                *train_instances,
                *validation_instances,
                *test_instances,
                *learning_rate_micros,
            ),
            Some(
                TrainingJobConfig::PraxisOrchestration { .. }
                | TrainingJobConfig::PraxisMazeDispatch { .. }
                | TrainingJobConfig::PraxisGraphDispatch { .. },
            ) => {
                bail!("Praxis jobs use the dedicated Praxis execution path")
            }
            None => bail!("The queued job has no executable trainer configuration"),
        };
    let runner_root = cfg.home.join("training-runners");
    let runner: RegisteredTrainingRunner = store.training_runner(
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
        &runner_root,
    )?;
    validate_training_runner_descriptor(
        &runner.executable,
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
    )
    .await?;

    let resume_checkpoint = if job.state == TrainingJobState::Checkpointed
        || (job.state == TrainingJobState::Interrupted && job.checkpoint_sha256.is_some())
    {
        let checkpoint_root = cfg.home.join("training-checkpoints");
        let bytes = store.read_training_checkpoint(&job, &checkpoint_root)?;
        let decoded = validate_noesis_checkpoint_for_job(&job, &bytes)?;
        anyhow::ensure!(
            Some(decoded.metadata.completed_updates) == job.checkpoint_step,
            "Noesis training checkpoint does not match the durable job"
        );
        Some(bytes)
    } else {
        None
    };

    let run_root = cfg.home.join("training-runs");
    if !run_root.exists() {
        fs::DirBuilder::new().mode(0o700).create(&run_root)?;
    }
    let root_metadata = fs::symlink_metadata(&run_root)?;
    anyhow::ensure!(
        root_metadata.is_dir() && !root_metadata.file_type().is_symlink(),
        "Training run root must be a real directory"
    );
    let run_directory = run_root.join(id);
    if run_directory.exists() {
        let metadata = fs::symlink_metadata(&run_directory)?;
        anyhow::ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Training run directory must be a real directory"
        );
    } else {
        anyhow::ensure!(
            resume_checkpoint.is_none(),
            "Resumable training run directory is missing"
        );
        fs::DirBuilder::new().mode(0o700).create(&run_directory)?;
    }
    let output_directory = run_directory.join("artifacts");
    if !output_directory.exists() {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&output_directory)?;
    }
    let output_metadata = fs::symlink_metadata(&output_directory)?;
    anyhow::ensure!(
        output_metadata.is_dir() && !output_metadata.file_type().is_symlink(),
        "Training artifact directory must be a real directory"
    );
    let report_path = run_directory.join("report.json");
    let checkpoint_path = run_directory.join("training-state.ckpt");
    if run_lease.is_none() {
        run_lease = Some(cogfabric::training_supervisor::TrainingRunLease::acquire(
            &run_directory.join("runner.lock"),
            true,
        )?);
    }
    let mut resume_state_path = None;
    if let Some(bytes) = &resume_checkpoint {
        use std::{io::Write, os::unix::fs::OpenOptionsExt};
        let resume_path = run_directory.join(format!("resume-{}.ckpt", uuid::Uuid::new_v4()));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&resume_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        resume_state_path = Some(resume_path);
    }

    let seed = job.spec.seed.to_string();
    let train = train_instances.to_string();
    let validation = validation_instances.to_string();
    let test = test_instances.to_string();
    let epochs = job.spec.max_epochs.to_string();
    let learning_rate = format!(
        "{}.{:06}",
        learning_rate_micros / 1_000_000,
        learning_rate_micros % 1_000_000
    );
    let expected_hashes = [
        "--expected-dataset-sha256",
        &job.spec.dataset_sha256,
        "--expected-train-split-sha256",
        &job.spec.train_split_sha256,
        "--expected-validation-split-sha256",
        &job.spec.validation_split_sha256,
        "--expected-test-split-sha256",
        &job.spec.test_split_sha256,
    ];
    let mut command = tokio::process::Command::new(&runner.executable);
    let planner_job = matches!(
        job.spec.trainer_config.as_ref(),
        Some(TrainingJobConfig::NoesisWaypointPlan { .. })
    );
    let reflector_job = matches!(
        job.spec.trainer_config.as_ref(),
        Some(TrainingJobConfig::NoesisWaypointReflect { .. })
    );
    if planner_job || reflector_job {
        command.args([
            "--report",
            report_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid training report path"))?,
            "--epochs",
            &epochs,
            "--learning-rate",
            &learning_rate,
        ]);
    } else {
        command.args([
            "--output-dir",
            output_directory
                .to_str()
                .ok_or_else(|| anyhow!("Invalid training output path"))?,
            "--report",
            report_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid training report path"))?,
            "--epochs",
            &epochs,
            "--learning-rate",
            &learning_rate,
        ]);
    }
    if planner_job || reflector_job {
        if reflector_job {
            command.arg("--reflector-only");
        } else {
            command.arg("--planner-only");
        }
        command.args([
            "--seeds",
            &seed,
            "--train-mazes",
            &train,
            "--validation-mazes",
            &validation,
            "--test-mazes",
            &test,
            "--artifacts-dir",
            output_directory
                .to_str()
                .ok_or_else(|| anyhow!("Invalid training artifact path"))?,
        ]);
    } else if matches!(
        job.spec.trainer_config.as_ref(),
        Some(
            TrainingJobConfig::NoesisGraphPath { .. } | TrainingJobConfig::NoesisGraphCritic { .. }
        )
    ) {
        command.args([
            "--seed",
            &seed,
            "--train-graphs",
            &train,
            "--validation-graphs",
            &validation,
            "--test-graphs",
            &test,
        ]);
        if matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisGraphPath { .. })
        ) {
            command.arg("--role").arg(&job.spec.role);
        }
    } else {
        command.args([
            "--seeds",
            &seed,
            "--train-instances",
            &train,
            "--validation-instances",
            &validation,
            "--test-instances",
            &test,
            "--role",
            &job.spec.role,
        ]);
    }
    command.args(expected_hashes);
    command.arg("--checkpoint-state").arg(&checkpoint_path);
    if matches!(
        job.spec.trainer_config.as_ref(),
        Some(TrainingJobConfig::NoesisGraphPath { .. })
    ) {
        if let Some(demand_directory) = store.training_demand_directory() {
            command.arg("--training-pause-dir").arg(demand_directory);
        }
    }
    if let Some(TrainingJobConfig::NoesisSolverCriticPair {
        pair_run_sha256, ..
    }) = job.spec.trainer_config.as_ref()
    {
        command
            .arg("--expected-pair-run-sha256")
            .arg(pair_run_sha256);
    }
    if let Some(path) = &resume_state_path {
        command.arg("--resume-state").arg(path);
    }
    command
        .current_dir(&run_directory)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    command.process_group(0);
    cogfabric::process_limits::apply(
        &mut command,
        Some(cogfabric::process_limits::Limits {
            address_space_bytes: 4 * 1024 * 1024 * 1024,
            cpu_seconds: u64::from(job.spec.max_wall_seconds.min(3600)),
        }),
    )?;
    let checkpoint_root = cfg.home.join("training-checkpoints");
    let running = if job.state == TrainingJobState::Interrupted || resume_checkpoint.is_some() {
        store.resume_training_job_with_runner(id, job.revision, &runner.sha256, &checkpoint_root)?
    } else {
        store.start_training_job_with_runner(id, job.revision, &runner.sha256)?
    };
    let run_lease = run_lease.ok_or_else(|| anyhow!("Training run lease was not acquired"))?;
    run_lease.inherit_by(&mut command);
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "runner_spawn_failed");
            if let Some(path) = &resume_state_path {
                let _ = fs::remove_file(path);
            }
            return Err(error.into());
        }
    };
    let supervised = cogfabric::training_supervisor::supervise_training_runner(
        store,
        id,
        running.revision,
        Duration::from_secs(u64::from(job.spec.max_wall_seconds)),
        child,
    )
    .await?;
    if let Some(path) = &resume_state_path {
        let _ = fs::remove_file(path);
    }
    match supervised {
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(status)
            if status.success() => {}
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(_) => {
            let _ = store.fail_training_job(id, running.revision, "runner_execution_failed");
            bail!("Training runner exited unsuccessfully")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::TimedOut(_) => {
            let _ = store.fail_training_job(id, running.revision, "runner_execution_failed");
            bail!("Training runner exceeded its wall-time budget and was reaped")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::JobStateChanged {
            state, ..
        } => {
            return Err(cogfabric::training_supervisor::state_change_error(&state));
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Interrupted(_) => {
            let current = store.training_job(id)?;
            if current.state == TrainingJobState::Running && current.revision == running.revision {
                match security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES) {
                    Ok(bytes) => {
                        let checkpoint = validate_noesis_checkpoint_for_job(&job, &bytes)?;
                        if checkpoint.metadata.completed_updates
                            > job.checkpoint_step.unwrap_or_default()
                        {
                            store.checkpoint_training_job(
                                id,
                                running.revision,
                                checkpoint.metadata.completed_updates,
                                &bytes,
                                &checkpoint_root,
                            )?;
                        } else {
                            store.interrupt_training_job(id, running.revision)?;
                        }
                    }
                    Err(_) => {
                        store.interrupt_training_job(id, running.revision)?;
                    }
                }
            }
            bail!("Training job was interrupted and reaped")
        }
    }

    let completion = (|| -> Result<TrainingJob> {
        let report_bytes = security::read_regular_bytes(&report_path, MAX_JOB_RESULT_BYTES)?;
        let report = cogfabric::strict_json::value(&report_bytes, MAX_JOB_RESULT_BYTES)?;
        if job.spec.role == "solver_critic_pair" {
            return finish_durable_noesis_pair_job(
                store,
                cfg,
                &job,
                &running,
                &runner.sha256,
                &output_directory,
                &report,
            );
        }
        if matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisWaypointPlan { .. })
        ) {
            return finish_durable_noesis_waypoint_planner_job(
                store,
                cfg,
                &job,
                &running,
                &runner.sha256,
                &output_directory,
                &report,
            );
        }
        if matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisWaypointReflect { .. })
        ) {
            return finish_durable_noesis_waypoint_reflector_job(
                store,
                cfg,
                &job,
                &running,
                &runner.sha256,
                &output_directory,
                &report,
            );
        }
        if matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisGraphPath { .. })
        ) {
            return finish_durable_noesis_graph_path_job(
                store,
                cfg,
                &job,
                &running,
                &runner.sha256,
                &output_directory,
                &report,
            );
        }
        if matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisGraphCritic { .. })
        ) {
            return finish_durable_noesis_graph_critic_job(
                store,
                cfg,
                &job,
                &running,
                &runner.sha256,
                &output_directory,
                &report,
            );
        }
        let number = |value: &Value, field: &str| -> Result<u64> {
            value
                .get(field)
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("Training report is missing integer field {field}"))
        };
        anyhow::ensure!(
            report.get("experiment").and_then(Value::as_str) == Some("jev_modular_noesis_roles_v1")
                && report.get("selected_role").and_then(Value::as_str)
                    == Some(job.spec.role.as_str())
                && number(&report, "epochs")? == u64::from(job.spec.max_epochs)
                && number(&report, "train_instances_per_seed")? == u64::from(train_instances)
                && number(&report, "validation_instances_per_seed")?
                    == u64::from(validation_instances)
                && number(&report, "test_instances_per_seed")? == u64::from(test_instances)
                && report
                    .get("seeds")
                    .and_then(Value::as_array)
                    .is_some_and(
                        |seeds| seeds.len() == 1 && seeds[0].as_u64() == Some(job.spec.seed)
                    ),
            "Training report does not match the pinned job configuration"
        );
        let updates_per_model = u64::from(job.spec.max_epochs) * u64::from(train_instances);
        let expected_updates = updates_per_model * if job.spec.role == "solver" { 1 } else { 2 };
        anyhow::ensure!(
            number(&report, "optimizer_updates")? == expected_updates
                && expected_updates <= u64::from(job.spec.max_updates),
            "Training runner exceeded the pinned optimizer update budget"
        );
        let identities = report
            .get("dataset_identities")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("Training report has no dataset identities"))?;
        let identity = identities
            .iter()
            .find(|identity| {
                identity.get("role").and_then(Value::as_str) == Some(job.spec.role.as_str())
                    && identity.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
            })
            .ok_or_else(|| anyhow!("Training report lacks the pinned role dataset identity"))?;
        for (field, expected) in [
            ("dataset_sha256", job.spec.dataset_sha256.as_str()),
            ("train_split_sha256", job.spec.train_split_sha256.as_str()),
            (
                "validation_split_sha256",
                job.spec.validation_split_sha256.as_str(),
            ),
            ("test_split_sha256", job.spec.test_split_sha256.as_str()),
        ] {
            anyhow::ensure!(
                identity.get(field).and_then(Value::as_str) == Some(expected),
                "Training report {field} does not match the job pin"
            );
        }
        let role_result = report
            .get("roles")
            .and_then(Value::as_array)
            .and_then(|roles| {
                roles.iter().find(|role| {
                    role.get("role").and_then(Value::as_str) == Some(job.spec.role.as_str())
                })
            })
            .ok_or_else(|| anyhow!("Training report has no selected role result"))?;
        anyhow::ensure!(
            number(role_result, "optimizer_updates")? == updates_per_model
                && number(role_result, "parameters")?
                    <= u64::from(job.spec.max_trainable_parameters)
                && number(role_result, "test_instances")? == u64::from(test_instances),
            "Selected role result exceeds a pinned count or parameter limit"
        );
        let metric_name = noesis_training_metric_name(&job.spec.role);
        let metric_value = role_result
            .get(metric_name)
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .ok_or_else(|| anyhow!("Training report has an invalid held-out metric"))?;
        let seed_directory = output_directory.join(format!("seed-{}", job.spec.seed));
        let manifest_path = seed_directory.join(format!("{}.manifest.json", job.spec.role));
        let checkpoint_path = seed_directory.join(format!("{}.manifest.bpk", job.spec.role));
        let manifest_bytes = security::read_regular_bytes(&manifest_path, 16 * 1024)?;
        let checkpoint_bytes =
            security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES)?;
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )?;
        anyhow::ensure!(
            loaded.manifest.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                && loaded.manifest.mechanism.canonical_name() == job.spec.role
                && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize
                && role_result.get("parameters").and_then(Value::as_u64)
                    == Some(loaded.manifest.parameter_count as u64)
                && role_result.get("checkpoint_sha256").and_then(Value::as_str)
                    == Some(loaded.manifest.checkpoint_sha256.as_str()),
            "Native Noesis artifact does not match the pinned role or report"
        );
        let artifact_bytes = cogfabric_jev_model::modular_noesis::encode_artifact_bundle(
            &manifest_bytes,
            &checkpoint_bytes,
        )?;
        anyhow::ensure!(
            artifact_bytes.len() <= MAX_CHECKPOINT_BYTES,
            "Bundled Noesis artifact exceeds the job artifact byte limit"
        );
        let evaluation_bytes = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":test_instances,
            "metric_name":metric_name,
            "metric_value":metric_value,
            "dataset_identity":identity,
            "optimizer_updates":expected_updates,
            "trainer_sha256":runner.sha256,
        }))?;
        let result = TrainingResult {
            artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
            artifact_bytes: artifact_bytes.len() as u64,
            evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
            evaluation_bytes: evaluation_bytes.len() as u64,
            evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
            held_out_examples: test_instances,
            metric_name: metric_name.into(),
            metric_value,
        };
        store.finish_executed_training_job(
            id,
            running.revision,
            result,
            &artifact_bytes,
            &evaluation_bytes,
            &cfg.home.join("training-artifacts"),
        )
    })();
    match completion {
        Ok(job) => Ok(job),
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "output_validation_failed");
            Err(error)
        }
    }
}

async fn execute_praxis_training_job(
    store: &Store,
    cfg: &Config,
    id: &str,
    expected_revision: u32,
    mut run_lease: Option<cogfabric::training_supervisor::TrainingRunLease>,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        RegisteredTrainingRunner, TrainingJob, TrainingJobConfig, TrainingJobState, TrainingResult,
        MAX_CHECKPOINT_BYTES, MAX_JOB_RESULT_BYTES, PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };

    let job = store.training_job(id)?;
    anyhow::ensure!(
        job.revision == expected_revision
            && matches!(
                job.state,
                TrainingJobState::Queued
                    | TrainingJobState::Checkpointed
                    | TrainingJobState::Interrupted
            )
            && job.spec.format_version == 2,
        "Only the expected queued or recoverable format-2 Praxis job can execute"
    );
    let (train_episodes, validation_episodes, test_episodes, learning_rate_micros) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes,
                validation_episodes,
                test_episodes,
                learning_rate_micros,
            }) => (
                *train_episodes,
                *validation_episodes,
                *test_episodes,
                *learning_rate_micros,
            ),
            _ => bail!("The queued job has no Praxis orchestration configuration"),
        };
    let runner_root = cfg.home.join("training-runners");
    let runner: RegisteredTrainingRunner = store.training_runner(
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
        &runner_root,
    )?;
    validate_training_runner_descriptor(
        &runner.executable,
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
    )
    .await?;

    let checkpoint_root = cfg.home.join("training-checkpoints");
    let resume_checkpoint = if job.state == TrainingJobState::Checkpointed
        || (job.state == TrainingJobState::Interrupted && job.checkpoint_sha256.is_some())
    {
        let bytes = store.read_training_checkpoint(&job, &checkpoint_root)?;
        let decoded = validate_praxis_checkpoint_for_job(&job, &runner.sha256, &bytes)?;
        anyhow::ensure!(
            Some(decoded.metadata.completed_updates) == job.checkpoint_step,
            "Praxis checkpoint step does not match the durable job"
        );
        Some(bytes)
    } else {
        None
    };

    let run_root = cfg.home.join("training-runs");
    if !run_root.exists() {
        fs::DirBuilder::new().mode(0o700).create(&run_root)?;
    }
    let root_metadata = fs::symlink_metadata(&run_root)?;
    anyhow::ensure!(
        root_metadata.is_dir() && !root_metadata.file_type().is_symlink(),
        "Training run root must be a real directory"
    );
    let run_directory = run_root.join(id);
    if run_directory.exists() {
        let metadata = fs::symlink_metadata(&run_directory)?;
        anyhow::ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Praxis run directory must be a real directory"
        );
    } else {
        anyhow::ensure!(
            resume_checkpoint.is_none(),
            "Resumable Praxis run directory is missing"
        );
        fs::DirBuilder::new().mode(0o700).create(&run_directory)?;
    }
    let output_directory = run_directory.join("artifacts");
    if !output_directory.exists() {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&output_directory)?;
    }
    let output_metadata = fs::symlink_metadata(&output_directory)?;
    anyhow::ensure!(
        output_metadata.is_dir() && !output_metadata.file_type().is_symlink(),
        "Praxis artifact directory must be a real directory"
    );
    let checkpoint_path = run_directory.join("training-state.ckpt");
    if run_lease.is_none() {
        run_lease = Some(cogfabric::training_supervisor::TrainingRunLease::acquire(
            &run_directory.join("runner.lock"),
            true,
        )?);
    }
    let mut resume_state_path = None;
    if let Some(bytes) = &resume_checkpoint {
        use std::{io::Write, os::unix::fs::OpenOptionsExt};
        let path = run_directory.join(format!("resume-{}.ckpt", uuid::Uuid::new_v4()));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        resume_state_path = Some(path);
    }
    let learning_rate = format!(
        "{}.{:06}",
        learning_rate_micros / 1_000_000,
        learning_rate_micros % 1_000_000
    );
    let seed = job.spec.seed.to_string();
    let episodes = train_episodes.to_string();
    let epochs = job.spec.max_epochs.to_string();
    let expected_hashes = [
        "--expected-dataset-sha256",
        &job.spec.dataset_sha256,
        "--expected-train-split-sha256",
        &job.spec.train_split_sha256,
        "--expected-validation-split-sha256",
        &job.spec.validation_split_sha256,
        "--expected-test-split-sha256",
        &job.spec.test_split_sha256,
    ];
    let job_spec_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&job.spec)?));
    let job_id = job.id.clone();
    let runner_sha256 = runner.sha256.clone();
    let mut command = tokio::process::Command::new(&runner.executable);
    command
        .args([
            "--output-dir",
            output_directory
                .to_str()
                .ok_or_else(|| anyhow!("Invalid Praxis training output path"))?,
            "--allow-existing-output",
            "--episodes",
            &episodes,
            "--epochs",
            &epochs,
            "--seed",
            &seed,
            "--learning-rate",
            &learning_rate,
        ])
        .args(expected_hashes)
        .args([
            "--training-job-id",
            &job_id,
            "--training-job-spec-sha256",
            &job_spec_sha256,
            "--training-runner-sha256",
            &runner_sha256,
            "--checkpoint-state",
        ])
        .arg(&checkpoint_path);
    if let Some(path) = &resume_state_path {
        command.arg("--resume-state").arg(path);
    }
    command
        .current_dir(&run_directory)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    command.process_group(0);
    cogfabric::process_limits::apply(
        &mut command,
        Some(cogfabric::process_limits::Limits {
            address_space_bytes: 4 * 1024 * 1024 * 1024,
            cpu_seconds: u64::from(job.spec.max_wall_seconds.min(3600)),
        }),
    )?;
    let running = if job.state == TrainingJobState::Interrupted || resume_checkpoint.is_some() {
        store.resume_training_job_with_runner(id, job.revision, &runner.sha256, &checkpoint_root)?
    } else {
        store.start_training_job_with_runner(id, expected_revision, &runner.sha256)?
    };
    let run_lease = run_lease.ok_or_else(|| anyhow!("Praxis run lease was not acquired"))?;
    run_lease.inherit_by(&mut command);
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "runner_spawn_failed");
            return Err(error.into());
        }
    };
    match cogfabric::training_supervisor::supervise_training_runner(
        store,
        id,
        running.revision,
        Duration::from_secs(u64::from(job.spec.max_wall_seconds)),
        child,
    )
    .await?
    {
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(status)
            if status.success() => {}
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(_) => {
            let _ = store.fail_training_job(id, running.revision, "runner_execution_failed");
            bail!("Praxis training runner exited unsuccessfully")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::TimedOut(_) => {
            let current = store.training_job(id)?;
            if current.state == TrainingJobState::Running && current.revision == running.revision {
                let saved = security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES)
                    .and_then(|bytes| {
                        let checkpoint =
                            validate_praxis_checkpoint_for_job(&current, &runner.sha256, &bytes)?;
                        Ok((bytes, checkpoint.metadata.completed_updates))
                    });
                match saved {
                    Ok((bytes, step)) if step > current.checkpoint_step.unwrap_or_default() => {
                        store.checkpoint_training_job(
                            id,
                            running.revision,
                            step,
                            &bytes,
                            &checkpoint_root,
                        )?;
                    }
                    _ => {
                        store.interrupt_training_job(id, running.revision)?;
                    }
                }
            }
            bail!("Praxis training runner exceeded its wall-time budget and was reaped")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::JobStateChanged {
            state, ..
        } => return Err(cogfabric::training_supervisor::state_change_error(&state)),
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Interrupted(_) => {
            let current = store.training_job(id)?;
            if current.state == TrainingJobState::Running && current.revision == running.revision {
                let saved = security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES)
                    .and_then(|bytes| {
                        let checkpoint =
                            validate_praxis_checkpoint_for_job(&current, &runner.sha256, &bytes)?;
                        Ok((bytes, checkpoint.metadata.completed_updates))
                    });
                match saved {
                    Ok((bytes, step)) if step > current.checkpoint_step.unwrap_or_default() => {
                        store.checkpoint_training_job(
                            id,
                            running.revision,
                            step,
                            &bytes,
                            &checkpoint_root,
                        )?;
                    }
                    _ => {
                        store.interrupt_training_job(id, running.revision)?;
                    }
                }
            }
            bail!("Praxis training job was interrupted and reaped")
        }
    }

    let completion = (|| -> Result<TrainingJob> {
        let report_path = output_directory.join("report.json");
        let report_bytes = security::read_regular_bytes(&report_path, MAX_JOB_RESULT_BYTES)?;
        let report = cogfabric::strict_json::value(&report_bytes, MAX_JOB_RESULT_BYTES)?;
        let number = |value: &Value, field: &str| -> Result<u64> {
            value
                .get(field)
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("Praxis report is missing integer field {field}"))
        };
        anyhow::ensure!(
            report.get("experiment").and_then(Value::as_str)
                == Some("jev_praxis_outcome_orchestration_v9")
                && report.get("status").and_then(Value::as_str)
                    == Some("experimental_not_engine_integrated")
                && report.get("training_mode").and_then(Value::as_str) == Some("outcome")
                && report.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
                && number(&report, "train_episodes")? == u64::from(train_episodes)
                && number(&report, "validation_episodes")? == u64::from(validation_episodes)
                && number(&report, "test_episodes")? == u64::from(test_episodes),
            "Praxis report does not match the pinned job configuration"
        );
        let expected_updates = u64::from(job.spec.max_epochs) * u64::from(train_episodes);
        anyhow::ensure!(
            number(&report, "optimizer_updates")? == expected_updates
                && expected_updates <= u64::from(job.spec.max_updates)
                && number(&report, "parameter_count")?
                    <= u64::from(job.spec.max_trainable_parameters),
            "Praxis runner exceeded the pinned update or parameter budget"
        );
        let identities = report
            .get("dataset_identities")
            .ok_or_else(|| anyhow!("Praxis report has no dataset identities"))?;
        for (field, expected) in [
            ("dataset_sha256", job.spec.dataset_sha256.as_str()),
            ("train_split_sha256", job.spec.train_split_sha256.as_str()),
            (
                "validation_split_sha256",
                job.spec.validation_split_sha256.as_str(),
            ),
            ("test_split_sha256", job.spec.test_split_sha256.as_str()),
        ] {
            anyhow::ensure!(
                identities.get(field).and_then(Value::as_str) == Some(expected),
                "Praxis report {field} does not match the job pin"
            );
        }
        let metric_value = report
            .get("test_greedy_success")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .ok_or_else(|| anyhow!("Praxis report has an invalid held-out metric"))?;
        let manifest_path = output_directory.join("praxis.manifest.json");
        let checkpoint_path = output_directory.join("praxis-orchestration.bpk");
        let manifest_bytes = security::read_regular_bytes(&manifest_path, 16 * 1024)?;
        let checkpoint_bytes =
            security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES)?;
        let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint_bytes,
            cogfabric_jev_model::CognitiveRole::Praxis,
            cogfabric_jev_model::cpu_device(),
        )?;
        anyhow::ensure!(
            loaded.manifest.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                && loaded.manifest.architecture_revision == "2"
                && loaded.manifest.role == cogfabric_jev_model::CognitiveRole::Praxis
                && loaded.manifest.observation_width == 33
                && loaded.manifest.observation_schema_id
                    == cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
                && loaded.manifest.hidden_width == 64
                && loaded.manifest.message_width == 12
                && loaded.manifest.action_count == 12
                && loaded.manifest.action_schema_id.as_deref()
                    == Some(cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID)
                && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize
                && number(&report, "parameter_count")? == loaded.manifest.parameter_count as u64
                && number(&report, "optimizer_updates")? == loaded.manifest.training_steps,
            "Praxis artifact does not match the pinned role or report"
        );
        let artifact_bytes =
            cogfabric_jev_model::encode_jev_artifact_bundle(&manifest_bytes, &checkpoint_bytes)?;
        anyhow::ensure!(
            artifact_bytes.len() <= MAX_CHECKPOINT_BYTES,
            "Bundled Praxis artifact exceeds the job artifact byte limit"
        );
        let identity = json!({
            "role":"praxis",
            "seed":job.spec.seed,
            "dataset_sha256":job.spec.dataset_sha256,
            "train_split_sha256":job.spec.train_split_sha256,
            "validation_split_sha256":job.spec.validation_split_sha256,
            "test_split_sha256":job.spec.test_split_sha256,
        });
        let evaluation_bytes = serde_json::to_vec(&json!({
            "evaluator_id":"praxis_orchestration.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":test_episodes,
            "metric_name":"test_greedy_success",
            "metric_value":metric_value,
            "dataset_identity":identity,
            "optimizer_updates":expected_updates,
            "trainer_sha256":runner.sha256,
        }))?;
        let result = TrainingResult {
            artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
            artifact_bytes: artifact_bytes.len() as u64,
            evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
            evaluation_bytes: evaluation_bytes.len() as u64,
            evaluator_id: "praxis_orchestration.same_runner_test_split.v1".into(),
            held_out_examples: test_episodes,
            metric_name: "test_greedy_success".into(),
            metric_value,
        };
        store.finish_executed_training_job(
            id,
            running.revision,
            result,
            &artifact_bytes,
            &evaluation_bytes,
            &cfg.home.join("training-artifacts"),
        )
    })();
    match completion {
        Ok(job) => Ok(job),
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "output_validation_failed");
            Err(error)
        }
    }
}

fn validate_graph_dispatch_counts(value: &Value, expected_total: u64) -> Result<()> {
    let actions = ["native_solver", "solver_critic_pair", "reject"];
    let counts = actions
        .iter()
        .map(|action| {
            value
                .get(action)
                .and_then(Value::as_u64)
                .filter(|count| *count > 0)
                .ok_or_else(|| anyhow!("Praxis graph-dispatch action counts are incomplete"))
        })
        .collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(
        counts.iter().sum::<u64>() == expected_total,
        "Praxis graph-dispatch action counts do not match the split size"
    );
    Ok(())
}

fn validate_graph_dispatch_metrics(
    value: &Value,
    expected_total: u64,
    expected_accuracy: f64,
) -> Result<()> {
    let actions = ["native_solver", "solver_critic_pair", "reject"];
    let metrics = value
        .as_array()
        .filter(|metrics| metrics.len() == actions.len())
        .ok_or_else(|| anyhow!("Praxis graph-dispatch report has incomplete action metrics"))?;
    let mut support_total = 0_u64;
    let mut correct_total = 0_u64;
    for (metric, expected_action) in metrics.iter().zip(actions) {
        anyhow::ensure!(
            metric.get("action").and_then(Value::as_str) == Some(expected_action),
            "Praxis graph-dispatch action metrics are out of order"
        );
        let support = metric
            .get("support")
            .and_then(Value::as_u64)
            .filter(|support| *support > 0)
            .ok_or_else(|| anyhow!("Praxis graph-dispatch action metric has no support"))?;
        let correct = metric
            .get("correct")
            .and_then(Value::as_u64)
            .filter(|correct| *correct <= support)
            .ok_or_else(|| anyhow!("Praxis graph-dispatch action metric is invalid"))?;
        let accuracy = metric
            .get("accuracy")
            .and_then(Value::as_f64)
            .filter(|accuracy| accuracy.is_finite() && (0.0..=1.0).contains(accuracy))
            .ok_or_else(|| anyhow!("Praxis graph-dispatch action accuracy is invalid"))?;
        anyhow::ensure!(
            (accuracy - correct as f64 / support as f64).abs() <= 1e-9,
            "Praxis graph-dispatch action accuracy does not match its counts"
        );
        support_total += support;
        correct_total += correct;
    }
    anyhow::ensure!(
        support_total == expected_total
            && (expected_accuracy - correct_total as f64 / support_total as f64).abs() <= 1e-9,
        "Praxis graph-dispatch aggregate accuracy does not match action metrics"
    );
    Ok(())
}

async fn execute_praxis_task_dispatch_training_job(
    store: &Store,
    cfg: &Config,
    id: &str,
    expected_revision: u32,
    mut run_lease: Option<cogfabric::training_supervisor::TrainingRunLease>,
    graph_dispatch: bool,
) -> Result<cogfabric::store::training_jobs::TrainingJob> {
    use cogfabric::store::training_jobs::{
        RegisteredTrainingRunner, TrainingJob, TrainingJobConfig, TrainingJobState, TrainingResult,
        MAX_CHECKPOINT_BYTES, MAX_JOB_RESULT_BYTES, PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
        PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
    };

    let job = store.training_job(id)?;
    anyhow::ensure!(
        job.revision == expected_revision
            && matches!(
                job.state,
                TrainingJobState::Queued
                    | TrainingJobState::Checkpointed
                    | TrainingJobState::Interrupted
            )
            && job.spec.format_version == 2,
        "Only the expected queued or recoverable Praxis task-dispatch job can execute"
    );
    let (train_examples, validation_examples, test_examples, learning_rate_micros) =
        match job.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples,
                validation_examples,
                test_examples,
                learning_rate_micros,
            }) if !graph_dispatch => (
                *train_examples,
                *validation_examples,
                *test_examples,
                *learning_rate_micros,
            ),
            Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples,
                validation_examples,
                test_examples,
                learning_rate_micros,
            }) if graph_dispatch => (
                *train_examples,
                *validation_examples,
                *test_examples,
                *learning_rate_micros,
            ),
            _ => bail!("The queued job has no matching Praxis task-dispatch configuration"),
        };
    let graph_dispatch_revision = job.spec.trainer_revision.as_str();
    let (
        experiment_id,
        trainer_id,
        trainer_revision,
        observation_schema_id,
        observation_width,
        action_schema_id,
        action_count,
        parameter_count,
        artifact_name,
        evaluation_id,
    ) = if graph_dispatch {
        let revision = graph_dispatch_revision;
        let v2 =
            revision == cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION;
        (
            if v2 {
                "jev_praxis_graph_path_dispatch_training_v2"
            } else {
                "jev_praxis_graph_path_dispatch_training_v1"
            },
            cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
            revision,
            cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID,
            cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_WIDTH,
            cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID,
            cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_COUNT,
            PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
            "praxis-graph-dispatch.bpk",
            if v2 {
                "praxis_graph_path_dispatch.same_runner_test_split.v2"
            } else {
                "praxis_graph_path_dispatch.same_runner_test_split.v1"
            },
        )
    } else {
        (
            "jev_praxis_maze_executor_dispatch_v1",
            cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_ID,
            cogfabric::store::training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID,
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_WIDTH,
            cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID,
            cogfabric_jev_model::praxis_task_schema::ACTION_COUNT,
            PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
            "praxis-maze-dispatch.bpk",
            "praxis_maze_dispatch.same_runner_test_split.v1",
        )
    };
    let runner_root = cfg.home.join("training-runners");
    let runner: RegisteredTrainingRunner = store.training_runner(
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
        &runner_root,
    )?;
    validate_training_runner_descriptor(
        &runner.executable,
        &job.spec.trainer_id,
        &job.spec.trainer_revision,
    )
    .await?;

    let checkpoint_root = cfg.home.join("training-checkpoints");
    let resume_checkpoint = if job.state == TrainingJobState::Checkpointed
        || (job.state == TrainingJobState::Interrupted && job.checkpoint_sha256.is_some())
    {
        let bytes = store.read_training_checkpoint(&job, &checkpoint_root)?;
        let decoded = validate_praxis_task_dispatch_checkpoint_for_job(
            &job,
            &runner.sha256,
            &bytes,
            graph_dispatch,
        )?;
        anyhow::ensure!(
            Some(decoded.metadata.completed_updates) == job.checkpoint_step,
            "Praxis task-dispatch checkpoint step does not match the durable job"
        );
        Some(bytes)
    } else {
        None
    };

    let run_root = cfg.home.join("training-runs");
    if !run_root.exists() {
        fs::DirBuilder::new().mode(0o700).create(&run_root)?;
    }
    let root_metadata = fs::symlink_metadata(&run_root)?;
    anyhow::ensure!(
        root_metadata.is_dir() && !root_metadata.file_type().is_symlink(),
        "Training run root must be a real directory"
    );
    let run_directory = run_root.join(id);
    if run_directory.exists() {
        let metadata = fs::symlink_metadata(&run_directory)?;
        anyhow::ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Praxis task-dispatch run directory must be a real directory"
        );
    } else {
        anyhow::ensure!(
            resume_checkpoint.is_none(),
            "Resumable Praxis task-dispatch run directory is missing"
        );
        fs::DirBuilder::new().mode(0o700).create(&run_directory)?;
    }
    let output_directory = run_directory.join("artifacts");
    if !output_directory.exists() {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&output_directory)?;
    }
    let output_metadata = fs::symlink_metadata(&output_directory)?;
    anyhow::ensure!(
        output_metadata.is_dir() && !output_metadata.file_type().is_symlink(),
        "Praxis task-dispatch artifact directory must be a real directory"
    );
    let checkpoint_path = run_directory.join("training-state.ckpt");
    if run_lease.is_none() {
        run_lease = Some(cogfabric::training_supervisor::TrainingRunLease::acquire(
            &run_directory.join("runner.lock"),
            true,
        )?);
    }
    let mut resume_state_path = None;
    if let Some(bytes) = &resume_checkpoint {
        use std::{io::Write, os::unix::fs::OpenOptionsExt};
        let path = run_directory.join(format!("resume-{}.ckpt", uuid::Uuid::new_v4()));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        resume_state_path = Some(path);
    }

    let learning_rate = format!(
        "{}.{:06}",
        learning_rate_micros / 1_000_000,
        learning_rate_micros % 1_000_000
    );
    let train_examples = train_examples.to_string();
    let validation_examples = validation_examples.to_string();
    let test_examples = test_examples.to_string();
    let epochs = job.spec.max_epochs.to_string();
    let seed = job.spec.seed.to_string();
    let expected_hashes = [
        "--expected-dataset-sha256",
        &job.spec.dataset_sha256,
        "--expected-train-split-sha256",
        &job.spec.train_split_sha256,
        "--expected-validation-split-sha256",
        &job.spec.validation_split_sha256,
        "--expected-test-split-sha256",
        &job.spec.test_split_sha256,
    ];
    let job_spec_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&job.spec)?));
    let job_id = job.id.clone();
    let runner_sha256 = runner.sha256.clone();
    let mut command = tokio::process::Command::new(&runner.executable);
    command
        .args([
            "--output-dir",
            output_directory
                .to_str()
                .ok_or_else(|| anyhow!("Invalid Praxis task-dispatch output path"))?,
            "--allow-existing-output",
            "--train-examples",
            &train_examples,
            "--validation-examples",
            &validation_examples,
            "--test-examples",
            &test_examples,
            "--epochs",
            &epochs,
            "--seed",
            &seed,
            "--learning-rate",
            &learning_rate,
        ])
        .args(expected_hashes)
        .args([
            "--training-job-id",
            &job_id,
            "--training-job-spec-sha256",
            &job_spec_sha256,
            "--training-runner-sha256",
            &runner_sha256,
            "--checkpoint-state",
        ])
        .arg(&checkpoint_path);
    if let Some(path) = &resume_state_path {
        command.arg("--resume-state").arg(path);
    }
    command
        .current_dir(&run_directory)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    command.process_group(0);
    cogfabric::process_limits::apply(
        &mut command,
        Some(cogfabric::process_limits::Limits {
            address_space_bytes: 4 * 1024 * 1024 * 1024,
            cpu_seconds: u64::from(job.spec.max_wall_seconds.min(3600)),
        }),
    )?;
    let running = if job.state == TrainingJobState::Interrupted || resume_checkpoint.is_some() {
        store.resume_training_job_with_runner(id, job.revision, &runner.sha256, &checkpoint_root)?
    } else {
        store.start_training_job_with_runner(id, expected_revision, &runner.sha256)?
    };
    let run_lease =
        run_lease.ok_or_else(|| anyhow!("Praxis task-dispatch run lease was not acquired"))?;
    run_lease.inherit_by(&mut command);
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "runner_spawn_failed");
            return Err(error.into());
        }
    };
    match cogfabric::training_supervisor::supervise_training_runner(
        store,
        id,
        running.revision,
        Duration::from_secs(u64::from(job.spec.max_wall_seconds)),
        child,
    )
    .await?
    {
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(status)
            if status.success() => {}
        cogfabric::training_supervisor::SupervisedRunnerOutcome::Completed(_) => {
            let _ = store.fail_training_job(id, running.revision, "runner_execution_failed");
            bail!("Praxis task-dispatch training runner exited unsuccessfully")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::TimedOut(_)
        | cogfabric::training_supervisor::SupervisedRunnerOutcome::Interrupted(_) => {
            let current = store.training_job(id)?;
            if current.state == TrainingJobState::Running && current.revision == running.revision {
                let saved = security::read_regular_bytes(&checkpoint_path, MAX_CHECKPOINT_BYTES)
                    .and_then(|bytes| {
                        let checkpoint = validate_praxis_task_dispatch_checkpoint_for_job(
                            &current,
                            &runner.sha256,
                            &bytes,
                            graph_dispatch,
                        )?;
                        Ok((bytes, checkpoint.metadata.completed_updates))
                    });
                match saved {
                    Ok((bytes, step)) if step > current.checkpoint_step.unwrap_or_default() => {
                        store.checkpoint_training_job(
                            id,
                            running.revision,
                            step,
                            &bytes,
                            &checkpoint_root,
                        )?;
                    }
                    _ => {
                        store.interrupt_training_job(id, running.revision)?;
                    }
                }
            }
            bail!("Praxis task-dispatch job stopped and was reaped")
        }
        cogfabric::training_supervisor::SupervisedRunnerOutcome::JobStateChanged {
            state, ..
        } => return Err(cogfabric::training_supervisor::state_change_error(&state)),
    }

    let completion = (|| -> Result<TrainingJob> {
        let report_path = output_directory.join("report.json");
        let report_bytes = security::read_regular_bytes(&report_path, MAX_JOB_RESULT_BYTES)?;
        let report = cogfabric::strict_json::value(&report_bytes, MAX_JOB_RESULT_BYTES)?;
        let number = |field: &str| -> Result<u64> {
            report
                .get(field)
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("Praxis report is missing integer field {field}"))
        };
        let expected_updates = u64::from(job.spec.max_epochs) * train_examples.parse::<u64>()?;
        anyhow::ensure!(
            report.get("experiment").and_then(Value::as_str) == Some(experiment_id)
                && report.get("status").and_then(Value::as_str)
                    == Some("experimental_not_engine_integrated")
                && report.get("trainer_id").and_then(Value::as_str) == Some(trainer_id)
                && report.get("trainer_revision").and_then(Value::as_str) == Some(trainer_revision)
                && report.get("seed").and_then(Value::as_u64) == Some(job.spec.seed)
                && number("train_examples")? == train_examples.parse::<u64>()?
                && number("validation_examples")? == validation_examples.parse::<u64>()?
                && number("test_examples")? == test_examples.parse::<u64>()?
                && number("epochs")? == u64::from(job.spec.max_epochs)
                && number("optimizer_updates")? == expected_updates
                && number("parameter_count")? == u64::from(parameter_count)
                && report.get("evaluator_independent").and_then(Value::as_bool) == Some(false),
            "Praxis maze-dispatch report does not match its durable job"
        );
        let identities = report
            .get("dataset_identities")
            .ok_or_else(|| anyhow!("Praxis report has no dataset identities"))?;
        for (field, expected) in [
            ("dataset_sha256", job.spec.dataset_sha256.as_str()),
            ("train_split_sha256", job.spec.train_split_sha256.as_str()),
            (
                "validation_split_sha256",
                job.spec.validation_split_sha256.as_str(),
            ),
            ("test_split_sha256", job.spec.test_split_sha256.as_str()),
        ] {
            anyhow::ensure!(
                identities.get(field).and_then(Value::as_str) == Some(expected),
                "Praxis report {field} does not match the job pin"
            );
        }
        let metric_value = report
            .get("test_dispatch_accuracy")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .ok_or_else(|| anyhow!("Praxis report has an invalid held-out metric"))?;
        if graph_dispatch
            && job.spec.trainer_revision
                == cogfabric::store::training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION
        {
            validate_graph_dispatch_counts(
                report
                    .get("train_action_counts")
                    .ok_or_else(|| anyhow!("Praxis report has no action-count coverage"))?,
                train_examples.parse::<u64>()?,
            )?;
            validate_graph_dispatch_metrics(
                report
                    .get("validation_action_metrics")
                    .ok_or_else(|| anyhow!("Praxis report has no validation action metrics"))?,
                validation_examples.parse::<u64>()?,
                report
                    .get("validation_dispatch_accuracy")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| anyhow!("Praxis report has invalid validation accuracy"))?,
            )?;
            validate_graph_dispatch_metrics(
                report
                    .get("test_action_metrics")
                    .ok_or_else(|| anyhow!("Praxis report has no held-out action metrics"))?,
                test_examples.parse::<u64>()?,
                metric_value,
            )?;
        }
        let manifest_bytes = security::read_regular_bytes(
            &output_directory.join("praxis.manifest.json"),
            16 * 1024,
        )?;
        let checkpoint_bytes = security::read_regular_bytes(
            &output_directory.join(artifact_name),
            MAX_CHECKPOINT_BYTES,
        )?;
        let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint_bytes,
            cogfabric_jev_model::CognitiveRole::Praxis,
            cogfabric_jev_model::cpu_device(),
        )?;
        anyhow::ensure!(
            loaded.manifest.architecture_id
                == cogfabric::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                && loaded.manifest.architecture_revision == "2"
                && loaded.manifest.observation_schema_id == observation_schema_id
                && loaded.manifest.observation_width == observation_width
                && loaded.manifest.action_schema_id.as_deref() == Some(action_schema_id)
                && loaded.manifest.action_count == action_count
                && loaded.manifest.parameter_count == parameter_count as usize
                && loaded.manifest.training_steps as u64 == expected_updates,
            "Praxis task-dispatch artifact does not match the pinned task contract"
        );
        let artifact_bytes =
            cogfabric_jev_model::encode_jev_artifact_bundle(&manifest_bytes, &checkpoint_bytes)?;
        anyhow::ensure!(
            artifact_bytes.len() <= MAX_CHECKPOINT_BYTES,
            "Bundled Praxis maze-dispatch artifact exceeds the job artifact byte limit"
        );
        let identity = json!({
            "role":"praxis",
            "capability":job.spec.capability,
            "seed":job.spec.seed,
            "dataset_sha256":job.spec.dataset_sha256,
            "train_split_sha256":job.spec.train_split_sha256,
            "validation_split_sha256":job.spec.validation_split_sha256,
            "test_split_sha256":job.spec.test_split_sha256,
        });
        let evaluation_bytes = serde_json::to_vec(&json!({
            "evaluator_id":evaluation_id,
            "evaluator_independent":false,
            "held_out_examples":test_examples.parse::<u32>()?,
            "metric_name":"test_dispatch_accuracy",
            "metric_value":metric_value,
            "validation_dispatch_accuracy":report.get("validation_dispatch_accuracy"),
            "dataset_identity":identity,
            "optimizer_updates":expected_updates,
            "trainer_sha256":runner.sha256,
            "train_action_counts":report.get("train_action_counts"),
            "validation_action_metrics":report.get("validation_action_metrics"),
            "test_action_metrics":report.get("test_action_metrics"),
        }))?;
        let result = TrainingResult {
            artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
            artifact_bytes: artifact_bytes.len() as u64,
            evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
            evaluation_bytes: evaluation_bytes.len() as u64,
            evaluator_id: evaluation_id.into(),
            held_out_examples: test_examples.parse::<u32>()?,
            metric_name: "test_dispatch_accuracy".into(),
            metric_value,
        };
        store.finish_executed_training_job(
            id,
            running.revision,
            result,
            &artifact_bytes,
            &evaluation_bytes,
            &cfg.home.join("training-artifacts"),
        )
    })();
    match completion {
        Ok(job) => Ok(job),
        Err(error) => {
            let _ = store.fail_training_job(id, running.revision, "output_validation_failed");
            Err(error)
        }
    }
}

fn noesis_training_metric_name(role: &str) -> &'static str {
    match role {
        "solver" => "solver_trajectory_success_rate",
        "solver_critic_pair" => "learned_message_selected_success_rate",
        _ => "test_candidate_success_rate",
    }
}

fn noesis_pair_training_evaluation_record(
    test_instances: u32,
    metric_value: f64,
    identity: &Value,
    pair_run_sha256: &str,
    optimizer_updates: u64,
    trainer_sha256: &str,
    pair_communication: &Value,
) -> Result<Vec<u8>> {
    let message_ablations = pair_communication
        .as_array()
        .and_then(|runs| runs.first())
        .and_then(|run| run.get("test"))
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let bytes = serde_json::to_vec(&json!({
        "experiment":"jev_modular_noesis_solver_critic_pair_v1",
        "selected_role":"solver_critic_pair",
        "evaluator_id":"noesis_roles.paired_test_ablation.v1",
        "evaluator_independent":false,
        "held_out_examples":test_instances,
        "metric_name":"learned_message_selected_success_rate",
        "metric_value":metric_value,
        "dataset_identity":identity,
        "pair_run_sha256":pair_run_sha256,
        "optimizer_updates":optimizer_updates,
        "trainer_sha256":trainer_sha256,
        "pair_communication":pair_communication,
        "message_ablations":message_ablations,
    }))?;
    anyhow::ensure!(
        bytes.len() <= cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
        "Pair evaluation evidence exceeds the storage limit"
    );
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisDatasetPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    selected_role: String,
    seeds: Vec<u64>,
    train_instances_per_seed: u32,
    validation_instances_per_seed: u32,
    test_instances_per_seed: u32,
    epochs: u32,
    preparation_optimizer_updates: u32,
    learning_rate: f64,
    dataset_identities: Vec<NoesisRoleDatasetIdentity>,
    #[serde(default)]
    pair_run_sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisRoleDatasetIdentity {
    seed: u64,
    role: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    dataset_sha256: String,
    teacher_model_sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphPathDatasetIdentity {
    seed: u64,
    train_graphs: u32,
    validation_graphs: u32,
    test_graphs: u32,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    dataset_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisWaypointPlannerDatasetIdentity {
    seed: u64,
    train_mazes: u32,
    validation_mazes: u32,
    test_mazes: u32,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    dataset_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisWaypointPlannerPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    seed: u64,
    train_mazes: u32,
    validation_mazes: u32,
    test_mazes: u32,
    epochs: u32,
    learning_rate: f64,
    optimizer_updates: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset: NoesisWaypointPlannerDatasetIdentity,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphCriticDatasetIdentity {
    seed: u64,
    train_graphs: u32,
    validation_graphs: u32,
    test_graphs: u32,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    dataset_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphCriticPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    task_schema_id: String,
    role: String,
    capability: String,
    seed: u64,
    epochs: u32,
    learning_rate: f64,
    planned_updates: usize,
    dataset: NoesisGraphCriticDatasetIdentity,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisGraphPathPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    task_schema_id: String,
    role: String,
    capability: String,
    seed: u64,
    train_graphs: u32,
    validation_graphs: u32,
    test_graphs: u32,
    epochs: u32,
    learning_rate: f64,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset: NoesisGraphPathDatasetIdentity,
}

fn noesis_graph_path_spec_from_preparation(
    report: NoesisGraphPathPreparationReport,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
        NOESIS_GRAPH_EXPLORER_SCHEMA_ID, NOESIS_GRAPH_EXPLORER_TRAINER_ID,
        NOESIS_GRAPH_EXPLORER_TRAINER_REVISION, NOESIS_GRAPH_PATH_PARAMETER_COUNT,
        NOESIS_GRAPH_PATH_SCHEMA_ID, NOESIS_GRAPH_PATH_TRAINER_ID,
        NOESIS_GRAPH_PATH_TRAINER_REVISION, NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
        NOESIS_GRAPH_VERIFIER_SCHEMA_ID, NOESIS_GRAPH_VERIFIER_TRAINER_ID,
        NOESIS_GRAPH_VERIFIER_TRAINER_REVISION, NOESIS_ROLE_ARCHITECTURE_ID,
    };

    let (experiment, role, capability, trainer_id, trainer_revision, schema_id, parameters) =
        if report.role == "solver" {
            (
                "jev_noesis_graph_path_dataset_preparation_v1",
                "solver",
                "path.solve",
                NOESIS_GRAPH_PATH_TRAINER_ID,
                NOESIS_GRAPH_PATH_TRAINER_REVISION,
                NOESIS_GRAPH_PATH_SCHEMA_ID,
                NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            )
        } else if report.role == "explorer" {
            (
                "jev_noesis_graph_explorer_dataset_preparation_v1",
                "explorer",
                "path.explore",
                NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
                NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
            )
        } else {
            (
                "jev_noesis_graph_verifier_dataset_preparation_v1",
                "verifier",
                "path.assess",
                NOESIS_GRAPH_VERIFIER_TRAINER_ID,
                NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
                NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
                NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
            )
        };

    let expected_updates = report
        .epochs
        .checked_mul(report.train_graphs)
        .ok_or_else(|| anyhow!("Graph-path optimizer update count overflow"))?;
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == experiment
            && report.trainer_id == trainer_id
            && report.trainer_revision == trainer_revision
            && report.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.task_schema_id == schema_id
            && report.role == role
            && report.capability == capability
            && report.dataset.seed == report.seed
            && report.dataset.train_graphs == report.train_graphs
            && report.dataset.validation_graphs == report.validation_graphs
            && report.dataset.test_graphs == report.test_graphs
            && report.max_optimizer_updates == expected_updates
            && report.parameter_count == parameters,
        "Dataset-preparation report does not match the pinned graph Solver, Explorer, or Verifier contract"
    );
    let learning_rate_micros = report.learning_rate * 1_000_000.0;
    anyhow::ensure!(
        learning_rate_micros.is_finite()
            && (1.0..=20_000.0).contains(&learning_rate_micros)
            && (learning_rate_micros - learning_rate_micros.round()).abs() < 0.001,
        "Graph-path preparation learning rate cannot be represented by the durable job contract"
    );
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: capability.into(),
        role: role.into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: trainer_id.into(),
        trainer_revision: trainer_revision.into(),
        trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
            train_graphs: report.train_graphs,
            validation_graphs: report.validation_graphs,
            test_graphs: report.test_graphs,
            learning_rate_micros: learning_rate_micros.round() as u32,
            task_schema_id: schema_id.into(),
        }),
        dataset_sha256: report.dataset.dataset_sha256,
        train_split_sha256: report.dataset.train_sha256,
        validation_split_sha256: report.dataset.validation_sha256,
        test_split_sha256: report.dataset.test_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: parameters,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn noesis_waypoint_planner_spec_from_preparation(
    report: NoesisWaypointPlannerPreparationReport,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT, NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
        NOESIS_WAYPOINT_PLANNER_TRAINER_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
    };

    let expected_updates = report
        .epochs
        .checked_mul(report.train_mazes)
        .ok_or_else(|| anyhow!("Waypoint Planner optimizer update count overflow"))?;
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == "jev_noesis_waypoint_planner_dataset_preparation_v1"
            && report.trainer_id == NOESIS_WAYPOINT_PLANNER_TRAINER_ID
            && report.trainer_revision == NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION
            && report.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.task_schema_id == NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
            && report.role == "planner"
            && report.capability == "waypoint.plan"
            && report.dataset.seed == report.seed
            && report.dataset.train_mazes == report.train_mazes
            && report.dataset.validation_mazes == report.validation_mazes
            && report.dataset.test_mazes == report.test_mazes
            && report.optimizer_updates == expected_updates
            && report.max_optimizer_updates == expected_updates
            && expected_updates <= 20_000
            && report.parameter_count == NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
        "Dataset-preparation report does not match the pinned waypoint Planner contract"
    );
    let learning_rate_micros = report.learning_rate * 1_000_000.0;
    anyhow::ensure!(
        learning_rate_micros.is_finite()
            && (10.0..=50_000.0).contains(&learning_rate_micros)
            && (learning_rate_micros - learning_rate_micros.round()).abs() < 0.001,
        "Waypoint Planner preparation learning rate cannot be represented by the durable job contract"
    );
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "waypoint.plan".into(),
        role: "planner".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
        trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisWaypointPlan {
            train_mazes: report.train_mazes,
            validation_mazes: report.validation_mazes,
            test_mazes: report.test_mazes,
            learning_rate_micros: learning_rate_micros.round() as u32,
            task_schema_id: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID.into(),
        }),
        dataset_sha256: report.dataset.dataset_sha256,
        train_split_sha256: report.dataset.train_sha256,
        validation_split_sha256: report.dataset.validation_sha256,
        test_split_sha256: report.dataset.test_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn noesis_waypoint_reflector_spec_from_preparation(
    report: NoesisWaypointReflectorPreparationReport,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT, NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
        NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID, NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
    };

    let expected_updates = report
        .epochs
        .checked_mul(report.train_mazes)
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow!("Waypoint Reflector optimizer update count overflow"))?;
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == "jev_noesis_waypoint_reflector_dataset_preparation_v1"
            && report.trainer_id == NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
            && report.trainer_revision == NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION
            && report.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.task_schema_id == NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
            && report.role == "reflector"
            && report.capability == "waypoint.reflect"
            && report.dataset.seed == report.seed
            && report.dataset.train_mazes == report.train_mazes
            && report.dataset.validation_mazes == report.validation_mazes
            && report.dataset.test_mazes == report.test_mazes
            && report.optimizer_updates == expected_updates
            && report.max_optimizer_updates == expected_updates
            && expected_updates <= 20_000
            && report.parameter_count == NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
        "Dataset-preparation report does not match the pinned waypoint Reflector contract"
    );
    let learning_rate_micros = report.learning_rate * 1_000_000.0;
    anyhow::ensure!(
        learning_rate_micros.is_finite()
            && (10.0..=50_000.0).contains(&learning_rate_micros)
            && (learning_rate_micros - learning_rate_micros.round()).abs() < 0.001,
        "Waypoint Reflector preparation learning rate cannot be represented by the durable job contract"
    );
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "waypoint.reflect".into(),
        role: "reflector".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID.into(),
        trainer_revision: NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisWaypointReflect {
            train_mazes: report.train_mazes,
            validation_mazes: report.validation_mazes,
            test_mazes: report.test_mazes,
            learning_rate_micros: learning_rate_micros.round() as u32,
            task_schema_id: NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID.into(),
        }),
        dataset_sha256: report.dataset.dataset_sha256,
        train_split_sha256: report.dataset.train_sha256,
        validation_split_sha256: report.dataset.validation_sha256,
        test_split_sha256: report.dataset.test_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn noesis_graph_critic_spec_from_preparation(
    report: NoesisGraphCriticPreparationReport,
    requested_capability: &str,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
        NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_CRITIC_TRAINER_ID,
        NOESIS_GRAPH_CRITIC_TRAINER_REVISION, NOESIS_ROLE_ARCHITECTURE_ID,
    };

    let expected_updates = report
        .epochs
        .checked_mul(report.dataset.train_graphs)
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow!("Graph Critic optimizer update count overflow"))?;
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == "jev_noesis_graph_critic_dataset_preparation_v1"
            && report.trainer_id == NOESIS_GRAPH_CRITIC_TRAINER_ID
            && report.trainer_revision == NOESIS_GRAPH_CRITIC_TRAINER_REVISION
            && report.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && report.task_schema_id == NOESIS_GRAPH_CRITIC_SCHEMA_ID
            && report.role == "critic"
            && report.capability == "path.critic"
            && requested_capability == report.capability
            && report.dataset.seed == report.seed
            && (8..=1_000).contains(&report.dataset.train_graphs)
            && (4..=1_000).contains(&report.dataset.validation_graphs)
            && (4..=1_000).contains(&report.dataset.test_graphs)
            && report.planned_updates == expected_updates as usize
            && expected_updates <= 20_000,
        "Dataset-preparation report does not match the pinned graph Critic contract"
    );
    let learning_rate_micros = report.learning_rate * 1_000_000.0;
    anyhow::ensure!(
        learning_rate_micros.is_finite()
            && (1.0..=20_000.0).contains(&learning_rate_micros)
            && (learning_rate_micros - learning_rate_micros.round()).abs() < 0.001,
        "Graph Critic preparation learning rate cannot be represented by the durable job contract"
    );
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "path.critic".into(),
        role: "critic".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_GRAPH_CRITIC_TRAINER_ID.into(),
        trainer_revision: NOESIS_GRAPH_CRITIC_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisGraphCritic {
            train_graphs: report.dataset.train_graphs,
            validation_graphs: report.dataset.validation_graphs,
            test_graphs: report.dataset.test_graphs,
            learning_rate_micros: learning_rate_micros.round() as u32,
            task_schema_id: NOESIS_GRAPH_CRITIC_SCHEMA_ID.into(),
        }),
        dataset_sha256: report.dataset.dataset_sha256,
        train_split_sha256: report.dataset.train_sha256,
        validation_split_sha256: report.dataset.validation_sha256,
        test_split_sha256: report.dataset.test_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisDatasetIdentities {
    generator_id: String,
    generator_revision: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    dataset_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisDatasetPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    observation_schema_id: String,
    action_schema_id: String,
    role: String,
    training_mode: String,
    objective: String,
    curriculum: bool,
    pretrain_epochs: u32,
    seed: u64,
    train_episodes: u32,
    validation_episodes: u32,
    test_episodes: u32,
    epochs: u32,
    learning_rate_micros: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset_identities: PraxisDatasetIdentities,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisMazeDispatchPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    observation_schema_id: String,
    action_schema_id: String,
    role: String,
    seed: u64,
    train_examples: u32,
    validation_examples: u32,
    test_examples: u32,
    epochs: u32,
    learning_rate_micros: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset_identities: PraxisDatasetIdentities,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisGraphDispatchPreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    observation_schema_id: String,
    action_schema_id: String,
    role: String,
    seed: u64,
    train_examples: u32,
    validation_examples: u32,
    test_examples: u32,
    epochs: u32,
    learning_rate_micros: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    train_action_counts: PraxisGraphDispatchActionCounts,
    validation_action_counts: PraxisGraphDispatchActionCounts,
    test_action_counts: PraxisGraphDispatchActionCounts,
    dataset_identities: PraxisDatasetIdentities,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisGraphDispatchActionCounts {
    native_solver: u32,
    solver_critic_pair: u32,
    reject: u32,
}

impl PraxisGraphDispatchActionCounts {
    fn total(&self) -> u64 {
        u64::from(self.native_solver) + u64::from(self.solver_critic_pair) + u64::from(self.reject)
    }

    fn covers_each_action(&self) -> bool {
        self.native_solver > 0 && self.solver_critic_pair > 0 && self.reject > 0
    }
}

fn praxis_maze_dispatch_spec_from_preparation(
    report: PraxisMazeDispatchPreparationReport,
    capability: String,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
        PRAXIS_MAZE_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
        PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };

    let expected_updates = report
        .epochs
        .checked_mul(report.train_examples)
        .ok_or_else(|| anyhow!("Praxis maze-dispatch update count overflow"))?;
    anyhow::ensure!(
        capability == "maze.executor.dispatch.v1"
            && report.format_version == 1
            && report.experiment == "jev_praxis_maze_dispatch_dataset_preparation_v1"
            && report.trainer_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
            && report.trainer_revision == PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
            && report.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.observation_schema_id
                == cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
            && report.action_schema_id == cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID
            && report.role == "praxis"
            && (8..=10_000).contains(&report.train_examples)
            && (4..=10_000).contains(&report.validation_examples)
            && (4..=10_000).contains(&report.test_examples)
            && (1..=100).contains(&report.epochs)
            && (10..=50_000).contains(&report.learning_rate_micros)
            && report.max_optimizer_updates == expected_updates
            && report.parameter_count == PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT
            && report.dataset_identities.generator_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
            && report.dataset_identities.generator_revision == "1",
        "Dataset-preparation report does not match the pinned Praxis maze-dispatch contract"
    );
    let identities = report.dataset_identities;
    let spec = TrainingJobSpec {
        format_version: 2,
        capability,
        role: "praxis".into(),
        architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: PRAXIS_MAZE_DISPATCH_TRAINER_ID.into(),
        trainer_revision: PRAXIS_MAZE_DISPATCH_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::PraxisMazeDispatch {
            train_examples: report.train_examples,
            validation_examples: report.validation_examples,
            test_examples: report.test_examples,
            learning_rate_micros: report.learning_rate_micros,
        }),
        dataset_sha256: identities.dataset_sha256,
        train_split_sha256: identities.train_split_sha256,
        validation_split_sha256: identities.validation_split_sha256,
        test_split_sha256: identities.test_split_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn praxis_graph_dispatch_spec_from_preparation(
    report: PraxisGraphDispatchPreparationReport,
    capability: String,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
        PRAXIS_GRAPH_DISPATCH_TRAINER_ID, PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION,
        PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };

    let expected_updates = report
        .epochs
        .checked_mul(report.train_examples)
        .ok_or_else(|| anyhow!("Praxis graph-dispatch update count overflow"))?;
    anyhow::ensure!(
        capability == "path.executor.dispatch.v1"
            && report.format_version == 1
            && report.experiment == "jev_praxis_graph_path_dispatch_dataset_preparation_v2"
            && report.trainer_id == PRAXIS_GRAPH_DISPATCH_TRAINER_ID
            && report.trainer_revision == PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION
            && report.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.observation_schema_id
                == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
            && report.action_schema_id
                == cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID
            && report.role == "praxis"
            && (8..=10_000).contains(&report.train_examples)
            && (4..=10_000).contains(&report.validation_examples)
            && (4..=10_000).contains(&report.test_examples)
            && (1..=100).contains(&report.epochs)
            && (10..=50_000).contains(&report.learning_rate_micros)
            && report.max_optimizer_updates == expected_updates
            && report.parameter_count == PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT
            && report.dataset_identities.generator_id == PRAXIS_GRAPH_DISPATCH_TRAINER_ID
            && report.dataset_identities.generator_revision == "2"
            && report.train_action_counts.total() == u64::from(report.train_examples)
            && report.validation_action_counts.total() == u64::from(report.validation_examples)
            && report.test_action_counts.total() == u64::from(report.test_examples)
            && report.train_action_counts.covers_each_action()
            && report.validation_action_counts.covers_each_action()
            && report.test_action_counts.covers_each_action(),
        "Dataset-preparation report does not match the pinned Praxis graph-dispatch contract"
    );
    let identities = report.dataset_identities;
    let spec = TrainingJobSpec {
        format_version: 2,
        capability,
        role: "praxis".into(),
        architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: PRAXIS_GRAPH_DISPATCH_TRAINER_ID.into(),
        trainer_revision: PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::PraxisGraphDispatch {
            train_examples: report.train_examples,
            validation_examples: report.validation_examples,
            test_examples: report.test_examples,
            learning_rate_micros: report.learning_rate_micros,
        }),
        dataset_sha256: identities.dataset_sha256,
        train_split_sha256: identities.train_split_sha256,
        validation_split_sha256: identities.validation_split_sha256,
        test_split_sha256: identities.test_split_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn praxis_training_spec_from_preparation(
    report: PraxisDatasetPreparationReport,
    capability: String,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
        PRAXIS_ORCHESTRATION_PARAMETER_COUNT, PRAXIS_ORCHESTRATION_TRAINER_ID,
        PRAXIS_ORCHESTRATION_TRAINER_REVISION,
    };

    let expected_validation = report.train_episodes.min(256) / 2;
    let expected_test = report.train_episodes.min(256) - expected_validation;
    let expected_updates = report
        .epochs
        .checked_mul(report.train_episodes)
        .ok_or_else(|| anyhow!("Praxis update count overflow"))?;
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == "jev_praxis_outcome_orchestration_dataset_preparation_v1"
            && report.trainer_id == PRAXIS_ORCHESTRATION_TRAINER_ID
            && report.trainer_revision == PRAXIS_ORCHESTRATION_TRAINER_REVISION
            && report.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.observation_schema_id
                == cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
            && report.action_schema_id == cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID
            && report.role == "praxis"
            && report.training_mode == "outcome"
            && report.objective == "actor_critic"
            && !report.curriculum
            && report.pretrain_epochs == 0
            && (16..=4096).contains(&report.train_episodes)
            && report.validation_episodes == expected_validation
            && report.test_episodes == expected_test
            && (1..=100).contains(&report.epochs)
            && report.max_optimizer_updates == expected_updates
            && report.parameter_count == PRAXIS_ORCHESTRATION_PARAMETER_COUNT
            && report.dataset_identities.generator_id == "jev_lab.praxis_orchestration_environment"
            && report.dataset_identities.generator_revision == "1",
        "Dataset-preparation report does not match the pinned Praxis contract"
    );
    let identities = report.dataset_identities;
    let spec = TrainingJobSpec {
        format_version: 2,
        capability,
        role: "praxis".into(),
        architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: PRAXIS_ORCHESTRATION_TRAINER_ID.into(),
        trainer_revision: PRAXIS_ORCHESTRATION_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::PraxisOrchestration {
            train_episodes: report.train_episodes,
            validation_episodes: report.validation_episodes,
            test_episodes: report.test_episodes,
            learning_rate_micros: report.learning_rate_micros,
        }),
        dataset_sha256: identities.dataset_sha256,
        train_split_sha256: identities.train_split_sha256,
        validation_split_sha256: identities.validation_split_sha256,
        test_split_sha256: identities.test_split_sha256,
        source,
        license,
        seed: report.seed,
        max_epochs: report.epochs,
        max_updates: expected_updates,
        max_trainable_parameters: PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn noesis_training_spec_from_preparation(
    report: NoesisDatasetPreparationReport,
    capability: String,
    source: String,
    license: String,
    max_wall_seconds: u32,
) -> Result<cogfabric::store::training_jobs::TrainingJobSpec> {
    use cogfabric::store::training_jobs::{
        supports_noesis_single_role_revision, TrainingJobConfig, TrainingJobSpec,
        NOESIS_PAIR_PARAMETER_COUNT, NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_PARAMETER_COUNT,
        NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
    };

    let is_pair = report.selected_role == "solver_critic_pair";
    let supported_revision = if is_pair {
        report.trainer_revision == NOESIS_ROLE_TRAINER_REVISION
    } else {
        supports_noesis_single_role_revision(&report.trainer_revision)
    };
    anyhow::ensure!(
        report.format_version == 1
            && report.experiment == "jev_modular_noesis_dataset_preparation_v1"
            && report.trainer_id == NOESIS_ROLE_TRAINER_ID
            && supported_revision
            && report.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && matches!(
                report.selected_role.as_str(),
                "solver" | "critic" | "explorer" | "planner" | "reflector" | "solver_critic_pair"
            )
            && report.seeds.len() == 1,
        "Dataset-preparation report does not match the pinned Noesis role contract"
    );
    let seed = report.seeds[0];
    let mut identities = report
        .dataset_identities
        .into_iter()
        .filter(|identity| identity.seed == seed && identity.role == report.selected_role);
    let identity = identities
        .next()
        .ok_or_else(|| anyhow!("Dataset-preparation report lacks the selected role identity"))?;
    anyhow::ensure!(
        identities.next().is_none(),
        "Dataset-preparation report has duplicate selected role identities"
    );
    if report.selected_role != "solver" {
        anyhow::ensure!(
            identity.teacher_model_sha256.is_some(),
            "Non-Solver preparation report lacks Solver-teacher lineage"
        );
    }
    let expected_preparation_updates = if report.selected_role == "solver" {
        0
    } else {
        report
            .epochs
            .checked_mul(report.train_instances_per_seed)
            .ok_or_else(|| anyhow!("Preparation update count overflow"))?
    };
    anyhow::ensure!(
        report.preparation_optimizer_updates == expected_preparation_updates,
        "Dataset-preparation update count does not match its role and sizes"
    );
    let learning_rate_micros = report.learning_rate * 1_000_000.0;
    anyhow::ensure!(
        learning_rate_micros.is_finite()
            && (1.0..=20_000.0).contains(&learning_rate_micros)
            && (learning_rate_micros - learning_rate_micros.round()).abs() < 0.001,
        "Dataset-preparation learning rate cannot be represented by the durable job contract"
    );
    let learning_rate_micros = learning_rate_micros.round() as u32;
    let update_multiplier = match report.selected_role.as_str() {
        "solver" => 1,
        "solver_critic_pair" => 3,
        _ => 2,
    };
    let max_updates = report
        .epochs
        .checked_mul(report.train_instances_per_seed)
        .and_then(|updates| updates.checked_mul(update_multiplier))
        .ok_or_else(|| anyhow!("Training optimizer update count overflow"))?;
    let spec = TrainingJobSpec {
        format_version: 2,
        capability,
        role: report.selected_role.clone(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
        trainer_revision: report.trainer_revision,
        trainer_config: Some(if is_pair {
            TrainingJobConfig::NoesisSolverCriticPair {
                train_instances: report.train_instances_per_seed,
                validation_instances: report.validation_instances_per_seed,
                test_instances: report.test_instances_per_seed,
                learning_rate_micros,
                pair_run_sha256: report.pair_run_sha256.clone().ok_or_else(|| {
                    anyhow!("Pair preparation report lacks its pair run identity")
                })?,
                teacher_model_sha256: identity.teacher_model_sha256.clone().ok_or_else(|| {
                    anyhow!("Pair preparation report lacks its Solver teacher identity")
                })?,
            }
        } else {
            anyhow::ensure!(
                report.pair_run_sha256.is_none(),
                "Single-role preparation cannot contain a pair run identity"
            );
            TrainingJobConfig::NoesisRoles {
                train_instances: report.train_instances_per_seed,
                validation_instances: report.validation_instances_per_seed,
                test_instances: report.test_instances_per_seed,
                learning_rate_micros,
            }
        }),
        dataset_sha256: identity.dataset_sha256,
        train_split_sha256: identity.train_split_sha256,
        validation_split_sha256: identity.validation_split_sha256,
        test_split_sha256: identity.test_split_sha256,
        source,
        license,
        seed,
        max_epochs: report.epochs,
        max_updates,
        max_trainable_parameters: if is_pair {
            NOESIS_PAIR_PARAMETER_COUNT
        } else {
            NOESIS_ROLE_PARAMETER_COUNT
        },
        max_wall_seconds,
        max_cuda_vram_bytes: 0,
    };
    spec.validate()?;
    Ok(spec)
}

fn valid_skill_id(id: &str) -> bool {
    id.len() >= 3
        && id.len() <= 101
        && id.bytes().next().is_some_and(|b| b.is_ascii_lowercase())
        && id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"_.-".contains(&c))
}

fn canonical_catalog_pin(path: &Path, expected_sha256: &str) -> Result<PathBuf> {
    anyhow::ensure!(
        expected_sha256.len() == 64
            && expected_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "Catalog SHA-256 must be lowercase hexadecimal"
    );
    let path = fs::canonicalize(path).context("Resolve approved source catalog")?;
    let metadata = fs::symlink_metadata(&path)?;
    anyhow::ensure!(
        metadata.file_type().is_file(),
        "Catalog must be a regular file"
    );
    anyhow::ensure!(metadata.len() <= 65_536, "Catalog exceeds 64 KiB");
    let bytes = fs::read(&path)?;
    anyhow::ensure!(
        cogfabric::store::sha256(&bytes) == expected_sha256,
        "Catalog hash does not match the queued pin"
    );
    let catalog = cogfabric::strict_json::value(&bytes, 65_536)?;
    anyhow::ensure!(
        catalog["format_version"] == 2
            && catalog["catalog_reviewed"] == true
            && catalog["automatic_acquisition_approved"] == true,
        "Queued acquisition requires a reviewed, preapproved version-2 catalog"
    );
    Ok(path)
}

fn acquisition_output_path(cfg: &Config, output_name: &str) -> Result<PathBuf> {
    anyhow::ensure!(
        valid_skill_id(output_name) && output_name.len() <= 96,
        "Acquisition output name must be a bounded registry identifier"
    );
    fs::create_dir_all(&cfg.home)?;
    let home = fs::canonicalize(&cfg.home)?;
    let root = home.join("evolution-acquisitions");
    match fs::symlink_metadata(&root) {
        Ok(metadata) => {
            anyhow::ensure!(
                metadata.file_type().is_dir(),
                "Acquisition root must be a real directory"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::{MetadataExt, PermissionsExt};
                anyhow::ensure!(
                    metadata.uid() == unsafe { libc::geteuid() }
                        && metadata.permissions().mode() & 0o077 == 0,
                    "Acquisition root must be owned by this user and private"
                );
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::DirBuilder::new().mode(0o700).create(&root)?;
        }
        Err(error) => return Err(error.into()),
    }
    let output = root.join(output_name);
    match fs::symlink_metadata(&output) {
        Ok(_) => anyhow::bail!("Acquisition output name is already in use"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(output)
}

async fn run_evolution_acquisition_worker(
    store: &Store,
    worker_id: &str,
    poll_interval_ms: u64,
    once: bool,
    max_jobs: Option<u32>,
) -> Result<Value> {
    anyhow::ensure!(
        (250..=60_000).contains(&poll_interval_ms),
        "Worker poll interval must be from 250 to 60000 milliseconds"
    );
    anyhow::ensure!(
        max_jobs.is_none_or(|limit| (1..=256).contains(&limit)),
        "Worker max-jobs must be from 1 to 256"
    );
    let mut attempted = 0u32;
    let mut completed = 0u32;
    let mut failed = 0u32;
    let mut completed_ids = Vec::new();
    let mut failed_ids = Vec::new();
    loop {
        if let Some(job) =
            cogfabric::evolution::catalog::execute_next_gap_acquisition_job(store, worker_id)
                .await?
        {
            attempted += 1;
            if job.state == "succeeded" {
                completed += 1;
                completed_ids.push(job.id);
            } else {
                failed += 1;
                failed_ids.push(job.id);
            }
            if once || max_jobs.is_some_and(|limit| attempted >= limit) {
                return Ok(json!({
                    "attempted": attempted,
                    "completed": completed,
                    "failed": failed,
                    "completed_job_ids": completed_ids,
                    "failed_job_ids": failed_ids,
                    "idle": false,
                }));
            }
            continue;
        }
        if once {
            return Ok(json!({
                "attempted": attempted,
                "completed": completed,
                "failed": failed,
                "completed_job_ids": completed_ids,
                "failed_job_ids": failed_ids,
                "idle": true,
            }));
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(poll_interval_ms)) => {}
            signal = tokio::signal::ctrl_c() => {
                signal?;
                return Ok(json!({
                    "attempted": attempted,
                    "completed": completed,
                    "failed": failed,
                    "completed_job_ids": completed_ids,
                    "failed_job_ids": failed_ids,
                    "interrupted": true,
                }));
            }
        }
    }
}

fn output<T: Serialize>(value: T, force_json: bool) -> Result<()> {
    if force_json {
        println!("{}", serde_json::to_string_pretty(&value)?)
    } else {
        let value = serde_json::to_value(value)?;
        match value {
            Value::String(s) => println!("{s}"),
            v => println!("{}", serde_json::to_string_pretty(&v)?),
        }
    }
    Ok(())
}

fn gpu_sensor_choice(sensor: Option<&str>) -> cogfabric::gpu::Sensor {
    match sensor {
        Some("nvml") => cogfabric::gpu::Sensor::Nvml,
        _ => cogfabric::gpu::Sensor::NvidiaSmi,
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let result = run_cli().await;
    // Cancellation drops request futures, but their workers still own process
    // and lease cleanup. Keep the runtime alive until bounded reapers finish.
    let agent_cleanup = cogfabric::agent::process::drain_workers().await;
    let collective_cleanup = cogfabric::fabric::worker_cleanup::drain_workers().await;
    result?;
    agent_cleanup?;
    collective_cleanup?;
    Ok(())
}

async fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    if matches!(&cli.command, Command::GpuNvmlWorker) {
        return cogfabric::gpu::nvml::run_worker();
    }
    if let Command::InferenceAudit { id } = &cli.command {
        // Observation must not load executable providers or initialize runtime state.
        let cfg = Config::load(cli.home.clone(), cli.backend.clone())?;
        let store = Store::open_existing_read_only(&cfg.db())?;
        return output(store.inference_audit(id)?, cli.json);
    }
    if !cli.wasm_expert.is_empty() {
        if cli.wasm_expert.len() > 8
            || !matches!(&cli.command, Command::Ask { .. } | Command::Serve { .. })
        {
            bail!("At most eight Wasm expert manifests are supported for ask and serve")
        }
        #[cfg(not(feature = "wasm-experts"))]
        bail!("Wasm experts require a build with the wasm-experts feature");
    }
    if cli.native_lifecycle_policy.is_some() {
        if !cli.approve_native_lifecycle {
            bail!("Native lifecycle policy requires explicit operator approval")
        }
        if !matches!(&cli.command, Command::Ask { .. } | Command::Serve { .. }) {
            bail!("Native lifecycle policy is supported only for ask and serve")
        }
        if cli.typed_module_worker {
            bail!("Set typed_module_worker inside the approved native lifecycle policy")
        }
    }
    if let Command::Evolution {
        action:
            EvolutionAction::QueueGapV2 {
                task,
                capability,
                catalog,
                catalog_sha256,
                output_name,
                skill,
            },
    } = &cli.command
    {
        security::authorize("human-cli", "candidate.prepare")?;
        uuid::Uuid::parse_str(task)?;
        let cfg = Config::load(cli.home.clone(), cli.backend.clone())?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        let gap = cogfabric::gaps::prepare(&store, task, capability)?;
        anyhow::ensure!(
            !gap.available_now,
            "Capability is already available; reuse it before source acquisition"
        );
        let catalog_path = canonical_catalog_pin(catalog, catalog_sha256)?;
        let output_bundle = acquisition_output_path(&cfg, output_name)?;
        let job = store.create_evolution_acquisition_job(
            cogfabric::store::evolution_acquisition_jobs::EvolutionAcquisitionJobSpec {
                task_id: task.clone(),
                capability: capability.clone(),
                gap_event_id: gap.gap_event_id,
                gap_checksum: gap.gap_checksum,
                catalog_path: catalog_path.to_string_lossy().into_owned(),
                catalog_sha256: catalog_sha256.clone(),
                output_bundle: output_bundle.to_string_lossy().into_owned(),
                skill: skill.clone(),
            },
        )?;
        return output(job, cli.json);
    }
    if let Command::Evolution {
        action: EvolutionAction::AcquisitionJobs { task, limit },
    } = &cli.command
    {
        let cfg = Config::load(cli.home.clone(), cli.backend.clone())?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        return output(
            store.list_evolution_acquisition_jobs(task.as_deref(), *limit)?,
            cli.json,
        );
    }
    if let Command::Evolution {
        action:
            EvolutionAction::AcquisitionWorker {
                worker_id,
                poll_interval_ms,
                once,
                max_jobs,
            },
    } = &cli.command
    {
        let cfg = Config::load(cli.home.clone(), cli.backend.clone())?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        return output(
            run_evolution_acquisition_worker(
                &store,
                worker_id,
                *poll_interval_ms,
                *once,
                *max_jobs,
            )
            .await?,
            cli.json,
        );
    }
    if let Command::Evolution {
        action:
            EvolutionAction::AcquireGapV2 {
                task,
                capability,
                catalog,
                catalog_sha256,
                output: output_bundle,
                skill,
            },
    } = &cli.command
    {
        uuid::Uuid::parse_str(task)?;
        anyhow::ensure!(
            !output_bundle.exists(),
            "Acquisition output must be a new directory"
        );
        let cfg = Config::load(cli.home.clone(), cli.backend.clone())?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        let report = cogfabric::evolution::catalog::acquire_gap_v2(
            &store,
            task,
            capability,
            catalog,
            catalog_sha256,
            output_bundle,
            skill,
        )
        .await?;
        return output(report, cli.json);
    }
    if let Command::Candidate {
        action:
            CandidateAction::FetchSources {
                manifest,
                sha256,
                output: directory,
            },
    } = &cli.command
    {
        let acquired = cogfabric::evolution::acquisition::acquire(manifest, sha256).await?;
        return output(&acquired.write(directory)?, cli.json);
    }
    if let Command::Candidate {
        action:
            CandidateAction::DiscoverSources {
                root,
                source,
                license,
                output: directory,
            },
    } = &cli.command
    {
        let draft = cogfabric::evolution::discovery::discover(root, source, license)?;
        return output(&draft.write(directory)?, cli.json);
    }
    if let Command::Candidate {
        action:
            CandidateAction::PrepareSources {
                root,
                manifest,
                sha256,
                output: directory,
            },
    } = &cli.command
    {
        let prepared = cogfabric::evolution::preparation::prepare(root, manifest, sha256)?;
        return output(&prepared.write(directory)?, cli.json);
    }
    if let Command::SecurityCorpusEvaluate { manifest, sha256 } = &cli.command {
        return output(
            cogfabric::security_evaluation::corpus::evaluate_file(manifest, sha256)?,
            cli.json,
        );
    }
    if let Command::WorkflowStudyEvaluate { study, thresholds } = &cli.command {
        return output(
            cogfabric::routing::empirical::evaluate_files(study, thresholds)?,
            cli.json,
        );
    }
    if matches!(
        &cli.command,
        Command::ResidencyApply {
            human_approve: false,
            ..
        }
    ) {
        bail!("Residency plan application requires explicit operator approval")
    }
    if matches!(
        &cli.command,
        Command::ResidencyManagedLoad {
            human_approve: false,
            ..
        } | Command::ResidencyManagedRelease {
            human_approve: false,
            ..
        } | Command::ResidencyManagedResolve {
            human_approve: false,
            ..
        } | Command::ResidencyManagedAbandon {
            human_approve: false,
            ..
        } | Command::ResidencyManagedArchive {
            human_approve: false,
            ..
        } | Command::ResidencyRun {
            human_approve: false,
            ..
        } | Command::ResidencyTaskResolve {
            human_approve: false,
            ..
        }
    ) {
        bail!("Managed residency changes require explicit operator approval")
    }
    if matches!(
        &cli.command,
        Command::ResidencyManagedResolve {
            provider_stop_acknowledged: false,
            ..
        } | Command::ResidencyManagedAbandon {
            provider_stop_acknowledged: false,
            ..
        } | Command::ResidencyTaskResolve {
            provider_stop_acknowledged: false,
            ..
        }
    ) {
        bail!("Managed resolution requires explicit provider-stop acknowledgement")
    }
    if let Command::ResidencyPlan {
        request,
        api_base,
        authenticate,
    } = &cli.command
    {
        let bytes = security::read_regular_bytes(request, 16384)?;
        let request = serde_json::from_value(cogfabric::strict_json::value(&bytes, 16384)?)?;
        return output(
            cogfabric::residency::planning::preview(api_base, *authenticate, &request).await?,
            cli.json,
        );
    }
    let residency_plan = if let Command::ResidencyApply { plan, .. } = &cli.command {
        let bytes = security::read_regular_bytes(plan, 32768)?;
        let plan: cogfabric::residency::planning::Plan =
            serde_json::from_value(cogfabric::strict_json::value(&bytes, 32768)?)?;
        plan.validate()?;
        Some(plan)
    } else {
        None
    };
    if matches!(
        &cli.command,
        Command::ResourceRelease {
            human_approve: false,
            ..
        }
    ) {
        bail!("Resource reconciliation requires explicit provider-stop acknowledgement")
    }
    if matches!(
        &cli.command,
        Command::ResumeTask {
            human_approve: false,
            ..
        }
    ) {
        bail!("Task continuation requires explicit operator approval")
    }
    if let Command::ResumeTask {
        restore_wasm_expert,
        ..
    } = &cli.command
    {
        if restore_wasm_expert.len() > 8 {
            bail!("At most eight original Wasm expert manifests may be restored")
        }
        #[cfg(not(feature = "wasm-experts"))]
        if !restore_wasm_expert.is_empty() {
            bail!("Wasm expert restoration requires a build with the wasm-experts feature")
        }
    }
    let restored_policy: Option<Arc<dyn cogfabric::escalation::EscalationPolicy>> =
        match &cli.command {
            Command::ResumePreview {
                retry_study: Some(study),
                retry_thresholds: Some(thresholds),
                ..
            }
            | Command::ResumeTask {
                retry_study: Some(study),
                retry_thresholds: Some(thresholds),
                ..
            } => Some(Arc::new(cogfabric::escalation::empirical::load_files(
                study, thresholds,
            )?)),
            _ => None,
        };
    if let Command::RetryStudyEvaluate { study, thresholds } = &cli.command {
        return output(
            cogfabric::escalation::empirical::evaluate_files(study, thresholds)?,
            cli.json,
        );
    }
    if let Command::ModuleWorker { socket, host_pid } = &cli.command {
        return cogfabric::fabric::modules::worker_entrypoint(socket, *host_pid).await;
    }
    if let Command::AgentWorker { socket, host_pid } = &cli.command {
        let home = cli
            .home
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Worker requires an explicit home"))?;
        return cogfabric::agent::process::run_worker(home, socket, *host_pid).await;
    }
    if let Command::InferenceWorker { socket, host_pid } = &cli.command {
        let home = cli
            .home
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Worker requires an explicit home"))?;
        return cogfabric::fabric::unix::process::run_worker(home, socket, *host_pid).await;
    }
    if let Command::ArithmeticWorker { socket, host_pid }
    | Command::SqlWorker { socket, host_pid } = &cli.command
    {
        let home = cli
            .home
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Tool worker requires an explicit home"))?;
        return cogfabric::fabric::tools::unix::process::run_worker(
            home,
            socket,
            *host_pid,
            matches!(&cli.command, Command::SqlWorker { .. }),
        )
        .await;
    }
    if matches!(
        &cli.command,
        Command::RecoverAdvisoryResult {
            human_approve: false,
            ..
        }
    ) {
        bail!("Advisory recovery requires explicit operator approval")
    }
    if matches!(
        &cli.command,
        Command::RecoverRevisionResult {
            human_approve: false,
            ..
        }
    ) {
        bail!("Revision recovery requires explicit operator approval")
    }
    // Resolve explicit policy data before creating state or constructing any backend.
    // These immutable bytes are never read again while this host accepts tasks.
    let workflow_router: Option<Arc<dyn cogfabric::routing::ExpertRouter>> = match &cli.command {
        Command::Ask {
            workflow_study: Some(study),
            workflow_thresholds: Some(thresholds),
            ..
        }
        | Command::Serve {
            workflow_study: Some(study),
            workflow_thresholds: Some(thresholds),
        } => Some(Arc::new(cogfabric::routing::empirical::load_files(
            study, thresholds,
        )?)),
        _ => None,
    };
    let verifier_provider: Option<Arc<dyn cogfabric::verification::VerifierProvider>> =
        match (&cli.verifier_wasm, &cli.verifier_wasm_sha256) {
            (Some(path), Some(digest)) => {
                security::authorize("human-cli", "expert.module.evaluate")?;
                #[cfg(feature = "wasm-verifier")]
                {
                    Some(Arc::new(
                        cogfabric::verification::wasm::WasmVerifierProvider::load(
                            path,
                            digest,
                            "wasm.verifier",
                            "1.0.0",
                        )?,
                    ))
                }
                #[cfg(not(feature = "wasm-verifier"))]
                {
                    let _ = (path, digest);
                    bail!("Wasm verifier support requires a build with the wasm-verifier feature")
                }
            }
            (None, None) => None,
            _ => bail!("Wasm verifier requires both a module file and its exact SHA-256 pin"),
        };
    #[cfg(feature = "wasm-experts")]
    let wasm_experts = cli
        .wasm_expert
        .iter()
        .map(|path| cogfabric::fabric::modules::wasm::WasmModule::load_manifest(path))
        .collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "wasm-experts")]
    let restored_wasm_experts = match &cli.command {
        Command::ResumeTask {
            restore_wasm_expert,
            ..
        } if !restore_wasm_expert.is_empty() => Some(
            restore_wasm_expert
                .iter()
                .map(|path| cogfabric::fabric::modules::wasm::WasmModule::load_manifest(path))
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => None,
    };
    let native_lifecycle = cli
        .native_lifecycle_policy
        .as_ref()
        .map(cogfabric::residency::lifecycle::NativeLifecyclePolicy::load)
        .transpose()?;
    let project_draft = if let Command::ProjectPublish { manifest } = &cli.command {
        security::authorize("human-cli", "project.publish")?;
        let bytes = security::read_regular_bytes(manifest, 8192)?;
        let draft: cogfabric::projects::ProjectDraft =
            serde_json::from_value(cogfabric::strict_json::value(&bytes, 8192)?)?;
        draft.validate()?;
        Some(draft)
    } else {
        None
    };
    if let Command::Ask {
        project: Some(reference),
        ..
    } = &cli.command
    {
        cogfabric::projects::Selection::parse(reference)?;
    }
    let cfg = Config::load(cli.home, cli.backend)?;
    if let Command::NativeCandidate { action } = &cli.command {
        cfg.prepare()?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        let value = match action {
            NativeCandidateAction::Register { job_id } => serde_json::to_value(
                store.register_native_candidate(job_id, &cfg.home.join("training-artifacts"))?,
            )?,
            NativeCandidateAction::RegisterPair { job_id } => serde_json::to_value(
                store
                    .register_noesis_pair_candidate(job_id, &cfg.home.join("training-artifacts"))?,
            )?,
            NativeCandidateAction::RegisterGraphPair {
                solver_candidate_id,
                critic_candidate_id,
            } => serde_json::to_value(store.register_graph_noesis_pair_binding(
                solver_candidate_id,
                critic_candidate_id,
                &cfg.home.join("training-artifacts"),
            )?)?,
            NativeCandidateAction::GraphPairs => {
                serde_json::to_value(store.graph_noesis_pair_bindings()?)?
            }
            NativeCandidateAction::SelectGraphPair {
                binding_id,
                expected_current_revision,
                approve,
            } => serde_json::to_value(store.select_graph_noesis_pair_binding(
                binding_id,
                *expected_current_revision,
                *approve,
                &cfg.home.join("training-artifacts"),
            )?)?,
            NativeCandidateAction::RollbackGraphPair {
                selection_id,
                expected_current_revision,
                approve,
            } => serde_json::to_value(store.rollback_graph_noesis_pair_binding_selection(
                selection_id,
                *expected_current_revision,
                *approve,
                &cfg.home.join("training-artifacts"),
            )?)?,
            NativeCandidateAction::CurrentGraphPairSelection => {
                serde_json::to_value(store.current_graph_noesis_pair_binding_selection()?)?
            }
            NativeCandidateAction::GraphPairSelectionHistory => {
                serde_json::to_value(store.graph_noesis_pair_binding_selection_history()?)?
            }
            NativeCandidateAction::GraphPairSelection { selection_id } => {
                serde_json::to_value(store.graph_noesis_pair_binding_selection(selection_id)?)?
            }
            NativeCandidateAction::Pairs => serde_json::to_value(store.noesis_pair_candidates()?)?,
            NativeCandidateAction::SelectPair {
                candidate_id,
                expected_current_revision,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Selecting a Noesis pair candidate requires --approve");
                }
                let candidate = store.noesis_pair_candidate(candidate_id)?;
                serde_json::to_value(store.select_noesis_pair_candidate(
                    candidate_id,
                    candidate.version,
                    &candidate.artifact_sha256,
                    *expected_current_revision,
                    *approve,
                    &cfg.home.join("training-artifacts"),
                )?)?
            }
            NativeCandidateAction::SelectPairFromGap {
                task_id,
                candidate_id,
                expected_current_revision,
                approve,
            } => serde_json::to_value(cogfabric::gaps::select_noesis_pair_candidate_from_gap(
                &store,
                task_id,
                candidate_id,
                *expected_current_revision,
                *approve,
                &cfg.home.join("training-artifacts"),
            )?)?,
            NativeCandidateAction::RollbackPair {
                selection_id,
                expected_current_revision,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Rolling back a Noesis pair selection requires --approve");
                }
                serde_json::to_value(store.rollback_noesis_pair_candidate_selection(
                    selection_id,
                    *expected_current_revision,
                    *approve,
                    &cfg.home.join("training-artifacts"),
                )?)?
            }
            NativeCandidateAction::CurrentPairSelection => {
                serde_json::to_value(store.current_noesis_pair_candidate_selection()?)?
            }
            NativeCandidateAction::PairSelectionHistory => {
                serde_json::to_value(store.noesis_pair_candidate_selection_history()?)?
            }
            NativeCandidateAction::PairSelection { selection_id } => {
                serde_json::to_value(store.noesis_pair_candidate_selection(selection_id)?)?
            }
            NativeCandidateAction::RecordEvaluation {
                candidate_id,
                report,
                evaluator_binary,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Recording a candidate evaluation requires --approve");
                }
                let bytes = security::read_regular_bytes(
                    report,
                    cogfabric::store::native_candidates::MAX_NATIVE_EVALUATION_REPORT_BYTES,
                )?;
                let evaluator_bytes =
                    security::read_regular_bytes(evaluator_binary, 256 * 1024 * 1024)?;
                validate_evaluator_binary_report_binding(&bytes, &evaluator_bytes)?;
                serde_json::to_value(
                    store.record_native_candidate_evaluation(candidate_id, &bytes)?,
                )?
            }
            NativeCandidateAction::RecordGraphOutcomeEvaluation {
                report,
                snapshot,
                map,
                scenarios,
                standalone_solver_bundle,
                pair_solver_bundle,
                critic_bundle,
                pair_contract,
                praxis_bundle,
                evaluator_binary,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Recording a graph outcome evaluation requires --approve");
                }
                use cogfabric::store::graph_outcome_evaluations as graph_outcomes;
                let report_bytes =
                    security::read_regular_bytes(report, graph_outcomes::MAX_REPORT_BYTES)?;
                let snapshot_bytes =
                    security::read_regular_bytes(snapshot, graph_outcomes::MAX_SNAPSHOT_BYTES)?;
                let map_bytes =
                    security::read_regular_bytes(map, graph_outcomes::MAX_SOURCE_BYTES)?;
                let scenario_bytes =
                    security::read_regular_bytes(scenarios, graph_outcomes::MAX_SOURCE_BYTES)?;
                let standalone_solver_bytes = security::read_regular_bytes(
                    standalone_solver_bundle,
                    graph_outcomes::MAX_BUNDLE_BYTES,
                )?;
                let pair_solver_bytes = security::read_regular_bytes(
                    pair_solver_bundle,
                    graph_outcomes::MAX_BUNDLE_BYTES,
                )?;
                let critic_bytes =
                    security::read_regular_bytes(critic_bundle, graph_outcomes::MAX_BUNDLE_BYTES)?;
                let pair_contract_bytes = security::read_regular_bytes(
                    pair_contract,
                    graph_outcomes::MAX_PAIR_CONTRACT_BYTES,
                )?;
                let praxis_bytes =
                    security::read_regular_bytes(praxis_bundle, graph_outcomes::MAX_BUNDLE_BYTES)?;
                let evaluator_bytes = security::read_regular_bytes(
                    evaluator_binary,
                    graph_outcomes::MAX_EVALUATOR_BYTES,
                )?;
                serde_json::to_value(store.record_graph_outcome_evaluation(
                    graph_outcomes::GraphOutcomeEvaluationRecord {
                        report_bytes: &report_bytes,
                        snapshot_bytes: &snapshot_bytes,
                        map_bytes: &map_bytes,
                        scenario_bytes: &scenario_bytes,
                        standalone_solver_bundle: &standalone_solver_bytes,
                        pair_solver_bundle: &pair_solver_bytes,
                        critic_bundle: &critic_bytes,
                        pair_contract_bytes: &pair_contract_bytes,
                        praxis_bundle: &praxis_bytes,
                        evaluator_binary_bytes: &evaluator_bytes,
                        execution_receipt: None,
                    },
                )?)?
            }
            NativeCandidateAction::RunGraphOutcomeEvaluation {
                snapshot,
                map,
                scenarios,
                standalone_solver_bundle,
                pair_solver_bundle,
                critic_bundle,
                pair_contract,
                praxis_bundle,
                evaluator_binary,
                approve,
            } => run_and_record_graph_outcome_evaluation(
                &store,
                GraphOutcomeEvaluationInputs {
                    snapshot,
                    map,
                    scenarios,
                    standalone_solver_bundle,
                    pair_solver_bundle,
                    critic_bundle,
                    pair_contract,
                    praxis_bundle,
                },
                evaluator_binary,
                *approve,
            )?,
            NativeCandidateAction::GraphOutcomeEvaluations { limit } => {
                serde_json::to_value(store.graph_outcome_evaluations(*limit)?)?
            }
            NativeCandidateAction::GraphOutcomeEvaluation { id } => {
                serde_json::to_value(store.graph_outcome_evaluation(id)?)?
            }
            NativeCandidateAction::ExportGraphOutcomeReport { id, output: path } => {
                let evaluation = store.graph_outcome_evaluation(id)?;
                write_new_private_file(path, &evaluation.report_bytes, 0o400)?;
                serde_json::to_value(json!({
                    "id": evaluation.id,
                    "report_sha256": evaluation.report_sha256,
                    "output": path,
                }))?
            }
            NativeCandidateAction::RecordPraxisEvaluation {
                candidate_id,
                report,
                snapshot,
                map,
                scenarios,
                evaluator_binary,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Recording a Praxis evaluation requires --approve");
                }
                let bytes = security::read_regular_bytes(
                    report,
                    cogfabric::store::praxis_candidate_evaluations::MAX_REPORT_BYTES,
                )?;
                let evaluator_bytes = security::read_regular_bytes(
                    evaluator_binary,
                    cogfabric::store::praxis_candidate_evaluations::MAX_EVALUATOR_BYTES,
                )?;
                if let Some(snapshot) = snapshot {
                    let snapshot_bytes = security::read_regular_bytes(
                        snapshot,
                        cogfabric::store::praxis_candidate_evaluations::MAX_EXTERNAL_SNAPSHOT_BYTES,
                    )?;
                    let map_path = map
                        .as_ref()
                        .ok_or_else(|| anyhow!("External snapshot recording requires --map"))?;
                    let scenario_path = scenarios.as_ref().ok_or_else(|| {
                        anyhow!("External snapshot recording requires --scenarios")
                    })?;
                    let map_bytes = security::read_regular_bytes(
                        map_path,
                        cogfabric::store::praxis_candidate_evaluations::MAX_EXTERNAL_SOURCE_FILE_BYTES,
                    )?;
                    let scenario_bytes = security::read_regular_bytes(
                        scenario_path,
                        cogfabric::store::praxis_candidate_evaluations::MAX_EXTERNAL_SOURCE_FILE_BYTES,
                    )?;
                    serde_json::to_value(store.record_external_praxis_candidate_evaluation(
                        cogfabric::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                            candidate_id,
                            report_bytes: &bytes,
                            snapshot_bytes: &snapshot_bytes,
                            map_bytes: &map_bytes,
                            scenario_bytes: &scenario_bytes,
                            evaluator_binary_bytes: &evaluator_bytes,
                            human_approve: *approve,
                            artifact_root: &cfg.home.join("training-artifacts"),
                        },
                    )?)?
                } else {
                    ensure!(
                        map.is_none() && scenarios.is_none(),
                        "--map and --scenarios require --snapshot"
                    );
                    serde_json::to_value(store.record_praxis_candidate_evaluation(
                        candidate_id,
                        &bytes,
                        &evaluator_bytes,
                        *approve,
                        &cfg.home.join("training-artifacts"),
                    )?)?
                }
            }
            NativeCandidateAction::RunPraxisEvaluation {
                candidate_id,
                snapshot,
                map,
                scenarios,
                evaluator_binary,
                approve,
            } => run_and_record_praxis_candidate_evaluation(
                &store,
                &cfg,
                candidate_id,
                evaluator_binary,
                PraxisEvaluationOverrides {
                    snapshot: snapshot.as_deref(),
                    map: map.as_deref(),
                    scenarios: scenarios.as_deref(),
                },
                *approve,
            )?,
            NativeCandidateAction::RunExplorerEvaluation {
                candidate_id,
                snapshot,
                evaluator_binary,
                approve,
            } => run_and_record_graph_explorer_evaluation(
                &store,
                &cfg,
                candidate_id,
                snapshot,
                evaluator_binary,
                *approve,
            )?,
            NativeCandidateAction::RunVerifierEvaluation {
                candidate_id,
                snapshot,
                evaluator_binary,
                approve,
            } => run_and_record_graph_verifier_evaluation(
                &store,
                &cfg,
                candidate_id,
                snapshot,
                evaluator_binary,
                *approve,
            )?,
            NativeCandidateAction::RunWaypointPlannerEvaluation {
                candidate_id,
                snapshot,
                evaluator_binary,
                approve,
            } => run_and_record_waypoint_planner_evaluation(
                &store,
                &cfg,
                candidate_id,
                snapshot,
                evaluator_binary,
                *approve,
            )?,
            NativeCandidateAction::PraxisExternalEvaluation { evaluation_id } => {
                serde_json::to_value(store.external_praxis_candidate_evaluation(evaluation_id)?)?
            }
            NativeCandidateAction::PraxisExternalEvaluations { candidate_id } => {
                serde_json::to_value(store.external_praxis_candidate_evaluations(candidate_id)?)?
            }
            NativeCandidateAction::PraxisExternalEvaluationReport { evaluation_id } => {
                let bytes = store.external_praxis_candidate_evaluation_report(evaluation_id)?;
                use std::io::Write;
                std::io::stdout().write_all(&bytes)?;
                return Ok(());
            }
            NativeCandidateAction::PraxisExternalEvaluationSnapshot { evaluation_id } => {
                let bytes = store.external_praxis_candidate_evaluation_snapshot(evaluation_id)?;
                use std::io::Write;
                std::io::stdout().write_all(&bytes)?;
                return Ok(());
            }
            NativeCandidateAction::PraxisExternalEvaluationSources {
                evaluation_id,
                map_output,
                scenarios_output,
            } => {
                let (map_bytes, scenario_bytes) =
                    store.external_praxis_candidate_evaluation_sources(evaluation_id)?;
                write_new_private_file(map_output, &map_bytes, 0o400)?;
                write_new_private_file(scenarios_output, &scenario_bytes, 0o400)?;
                serde_json::to_value(json!({
                    "map_output": map_output,
                    "scenarios_output": scenarios_output,
                    "map_sha256": format!("{:x}", Sha256::digest(&map_bytes)),
                    "scenario_sha256": format!("{:x}", Sha256::digest(&scenario_bytes)),
                }))?
            }
            NativeCandidateAction::PraxisEvaluation { evaluation_id } => {
                serde_json::to_value(store.praxis_candidate_evaluation(evaluation_id)?)?
            }
            NativeCandidateAction::PraxisEvaluations { candidate_id } => {
                serde_json::to_value(store.praxis_candidate_evaluations(candidate_id)?)?
            }
            NativeCandidateAction::PraxisEvaluationReport { evaluation_id } => {
                let bytes = store.praxis_candidate_evaluation_report(evaluation_id)?;
                use std::io::Write;
                std::io::stdout().write_all(&bytes)?;
                return Ok(());
            }
            NativeCandidateAction::Evaluation { evaluation_id } => {
                serde_json::to_value(store.native_candidate_evaluation(evaluation_id)?)?
            }
            NativeCandidateAction::Evaluations { candidate_id } => {
                serde_json::to_value(store.native_candidate_evaluations(candidate_id)?)?
            }
            NativeCandidateAction::EvaluationReport { evaluation_id } => {
                let bytes = store.native_candidate_evaluation_report(evaluation_id)?;
                use std::io::Write;
                std::io::stdout().write_all(&bytes)?;
                return Ok(());
            }
            NativeCandidateAction::RecordPairEvaluation {
                candidate_id,
                report,
                evaluator_binary,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Recording a pair candidate evaluation requires --approve");
                }
                let report_bytes = security::read_regular_bytes(
                    report,
                    cogfabric::store::noesis_pair_candidates::
                        MAX_NOESIS_PAIR_EVALUATION_REPORT_BYTES,
                )?;
                let evaluator_binary_bytes = security::read_regular_bytes(
                    evaluator_binary,
                    cogfabric::store::noesis_pair_candidates::
                        MAX_NOESIS_PAIR_EVALUATOR_BINARY_BYTES,
                )?;
                serde_json::to_value(store.record_noesis_pair_candidate_evaluation(
                    candidate_id,
                    &report_bytes,
                    &evaluator_binary_bytes,
                    *approve,
                    &cfg.home.join("training-artifacts"),
                )?)?
            }
            NativeCandidateAction::PairEvaluations { candidate_id } => {
                serde_json::to_value(store.noesis_pair_candidate_evaluations(candidate_id)?)?
            }
            NativeCandidateAction::PairEvaluation { evaluation_id } => {
                serde_json::to_value(store.noesis_pair_candidate_evaluation(evaluation_id)?)?
            }
            NativeCandidateAction::PairEvaluationReport { evaluation_id } => {
                let bytes = store.noesis_pair_candidate_evaluation_report(evaluation_id)?;
                use std::io::Write;
                std::io::stdout().write_all(&bytes)?;
                return Ok(());
            }
            NativeCandidateAction::Select {
                candidate_id,
                expected_current_revision,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Selecting a native candidate requires --approve");
                }
                security::authorize("human-cli", "model.select")?;
                let candidate = store
                    .native_model_candidates()?
                    .into_iter()
                    .find(|candidate| candidate.id == *candidate_id)
                    .ok_or_else(|| anyhow!("Unknown native candidate"))?;
                serde_json::to_value(store.select_native_candidate(
                    &candidate.id,
                    &candidate.capability,
                    &candidate.role,
                    candidate.version,
                    &candidate.artifact_sha256,
                    *expected_current_revision,
                    *approve,
                    &cfg.home.join("training-artifacts"),
                )?)?
            }
            NativeCandidateAction::SelectFromGap {
                task_id,
                capability,
                candidate_id,
                expected_current_revision,
                approve,
            } => serde_json::to_value(cogfabric::gaps::select_native_candidate_from_gap(
                &store,
                task_id,
                capability,
                candidate_id,
                *expected_current_revision,
                *approve,
                &cfg.home.join("training-artifacts"),
            )?)?,
            NativeCandidateAction::Rollback {
                selection_id,
                expected_current_revision,
                approve,
            } => {
                if !approve {
                    anyhow::bail!("Rolling back a native selection requires --approve");
                }
                security::authorize("human-cli", "model.select")?;
                let target = store.native_candidate_selection(selection_id)?;
                serde_json::to_value(store.rollback_native_candidate_selection(
                    &target.capability,
                    &target.role,
                    selection_id,
                    *expected_current_revision,
                    *approve,
                    &cfg.home.join("training-artifacts"),
                )?)?
            }
            NativeCandidateAction::CurrentSelection { capability, role } => {
                serde_json::to_value(store.native_candidate_selection_current(capability, role)?)?
            }
            NativeCandidateAction::SelectionHistory { capability, role } => {
                serde_json::to_value(store.native_candidate_selection_history(capability, role)?)?
            }
            NativeCandidateAction::Selection { selection_id } => {
                serde_json::to_value(store.native_candidate_selection(selection_id)?)?
            }
            NativeCandidateAction::List => {
                security::authorize("human-cli", "model.select")?;
                serde_json::to_value(store.native_model_candidates()?)?
            }
        };
        return output(value, cli.json);
    }
    if let Command::TrainingJob { action } = &cli.command {
        let prepared_spec = match action {
            TrainingJobAction::Create { spec } => {
                let bytes = security::read_regular_bytes(
                    spec,
                    cogfabric::store::training_jobs::MAX_JOB_SPEC_BYTES,
                )?;
                let parsed = cogfabric::strict_json::value(
                    &bytes,
                    cogfabric::store::training_jobs::MAX_JOB_SPEC_BYTES,
                )?;
                let spec: cogfabric::store::training_jobs::TrainingJobSpec =
                    serde_json::from_value(parsed)?;
                spec.validate()?;
                Some(spec)
            }
            TrainingJobAction::CreatePrepared {
                report,
                capability,
                source,
                license,
                max_wall_seconds,
            }
            | TrainingJobAction::CreateRequirementFromGap {
                report,
                capability,
                source,
                license,
                max_wall_seconds,
                ..
            } => {
                let bytes = security::read_regular_bytes(
                    report,
                    cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
                )?;
                let parsed = cogfabric::strict_json::value(
                    &bytes,
                    cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
                )?;
                match parsed.get("experiment").and_then(Value::as_str) {
                    Some("jev_noesis_waypoint_planner_dataset_preparation_v1") => {
                        let report: NoesisWaypointPlannerPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_waypoint_planner_spec_from_preparation(
                            report,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_noesis_waypoint_reflector_dataset_preparation_v1") => {
                        let report: NoesisWaypointReflectorPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_waypoint_reflector_spec_from_preparation(
                            report,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_noesis_graph_path_dataset_preparation_v1") => {
                        let report: NoesisGraphPathPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_graph_path_spec_from_preparation(
                            report,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_noesis_graph_explorer_dataset_preparation_v1") => {
                        let report: NoesisGraphPathPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_graph_path_spec_from_preparation(
                            report,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_noesis_graph_verifier_dataset_preparation_v1") => {
                        let report: NoesisGraphPathPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_graph_path_spec_from_preparation(
                            report,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_noesis_graph_critic_dataset_preparation_v1") => {
                        let report: NoesisGraphCriticPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_graph_critic_spec_from_preparation(
                            report,
                            capability,
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_modular_noesis_dataset_preparation_v1") => {
                        let report: NoesisDatasetPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(noesis_training_spec_from_preparation(
                            report,
                            capability.clone(),
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_praxis_outcome_orchestration_dataset_preparation_v1") => {
                        let report: PraxisDatasetPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(praxis_training_spec_from_preparation(
                            report,
                            capability.clone(),
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_praxis_maze_dispatch_dataset_preparation_v1") => {
                        let report: PraxisMazeDispatchPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(praxis_maze_dispatch_spec_from_preparation(
                            report,
                            capability.clone(),
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    Some("jev_praxis_graph_path_dispatch_dataset_preparation_v2") => {
                        let report: PraxisGraphDispatchPreparationReport =
                            serde_json::from_value(parsed)?;
                        Some(praxis_graph_dispatch_spec_from_preparation(
                            report,
                            capability.clone(),
                            source.clone(),
                            license.clone(),
                            *max_wall_seconds,
                        )?)
                    }
                    _ => bail!("Unknown training dataset-preparation report identity"),
                }
            }
            _ => None,
        };
        cfg.prepare()?;
        let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        let artifact_root = cfg.home.join("training-artifacts");
        let runner_root = cfg.home.join("training-runners");
        let value = match action {
            TrainingJobAction::Create { .. } | TrainingJobAction::CreatePrepared { .. } => {
                serde_json::to_value(
                    store
                        .create_training_job(prepared_spec.expect("create spec was preflighted"))?,
                )?
            }
            TrainingJobAction::CreateRequirementFromGap {
                task,
                report,
                approve,
                expected_gap_event_id,
                expected_gap_checksum,
                expected_prepared_report_sha256,
                ..
            } => {
                let spec = prepared_spec.expect("requirement spec was preflighted");
                let report_bytes = security::read_regular_bytes(
                    report,
                    cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
                )?;
                let prepared_report =
                    cogfabric::store::expert_factory::PreparedExpertProfileReport::from_validated_preparation(
                        spec,
                        &report_bytes,
                    )?;
                let proposal = cogfabric::store::expert_factory::resolve_proposal(
                    &store,
                    task,
                    &prepared_report,
                )?;
                if *approve {
                    anyhow::ensure!(
                        expected_gap_event_id == &Some(proposal.gap_event_id)
                            && expected_gap_checksum.as_deref()
                                == Some(proposal.gap_checksum.as_str())
                            && expected_prepared_report_sha256.as_deref()
                                == Some(proposal.prepared_report_sha256.as_str()),
                        "Approving a gap proposal requires its exact event, checksum, and prepared-report hash"
                    );
                    serde_json::to_value(store.create_expert_requirement_from_gap_exact(
                        task,
                        proposal.spec,
                        proposal.gap_event_id,
                        &proposal.gap_checksum,
                    )?)?
                } else {
                    anyhow::ensure!(
                        expected_gap_event_id.is_none()
                            && expected_gap_checksum.is_none()
                            && expected_prepared_report_sha256.is_none(),
                        "Proposal approval pins require --approve"
                    );
                    serde_json::to_value(proposal)?
                }
            }
            TrainingJobAction::CreateFromGap { requirement_id } => serde_json::to_value(
                store.create_training_job_from_expert_requirement(requirement_id)?,
            )?,
            TrainingJobAction::Requirements { capability, limit } => {
                serde_json::to_value(store.expert_requirements(capability.as_deref(), *limit)?)?
            }
            TrainingJobAction::Requirement { id } => {
                serde_json::to_value(store.expert_requirement(id)?)?
            }
            TrainingJobAction::RegisterRunner {
                trainer_id,
                trainer_revision,
                binary,
                approve: true,
            } => {
                let bytes = security::read_regular_bytes(
                    binary,
                    cogfabric::store::training_jobs::MAX_TRAINER_BINARY_BYTES,
                )?;
                validate_training_runner_descriptor(binary, trainer_id, trainer_revision).await?;
                let after_descriptor = security::read_regular_bytes(
                    binary,
                    cogfabric::store::training_jobs::MAX_TRAINER_BINARY_BYTES,
                )?;
                anyhow::ensure!(
                    bytes == after_descriptor,
                    "Training runner changed while its descriptor was checked"
                );
                serde_json::to_value(store.register_training_runner(
                    trainer_id,
                    trainer_revision,
                    &bytes,
                    &runner_root,
                )?)?
            }
            TrainingJobAction::RegisterRunner { .. } => {
                bail!("Registering a native trainer requires --approve")
            }
            TrainingJobAction::Runners => {
                serde_json::to_value(store.training_runners(&runner_root)?)?
            }
            TrainingJobAction::Execute {
                id,
                revision,
                approve: true,
            } => serde_json::to_value(execute_training_job(&store, &cfg, id, *revision).await?)?,
            TrainingJobAction::Execute { .. } => {
                bail!("Executing a native trainer requires --approve")
            }
            TrainingJobAction::List { limit } => {
                serde_json::to_value(store.training_jobs(*limit)?)?
            }
            TrainingJobAction::Show { id } => serde_json::to_value(store.training_job(id)?)?,
            TrainingJobAction::Events { id } => {
                serde_json::to_value(store.training_job_events(id)?)?
            }
            TrainingJobAction::Start { id, revision } => {
                serde_json::to_value(store.start_training_job(id, *revision, &artifact_root)?)?
            }
            TrainingJobAction::Checkpoint {
                id,
                revision,
                step,
                file,
            } => {
                let bytes = security::read_regular_bytes(
                    file,
                    cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
                )?;
                serde_json::to_value(store.checkpoint_training_job(
                    id,
                    *revision,
                    *step,
                    &bytes,
                    &artifact_root,
                )?)?
            }
            TrainingJobAction::Complete {
                id,
                revision,
                artifact,
                evaluation,
            } => {
                let artifact_bytes = security::read_regular_bytes(
                    artifact,
                    cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
                )?;
                let evaluation_bytes = security::read_regular_bytes(
                    evaluation,
                    cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
                )?;
                let report = cogfabric::strict_json::value(
                    &evaluation_bytes,
                    cogfabric::store::training_jobs::MAX_JOB_RESULT_BYTES,
                )?;
                let field = |key: &str| {
                    report
                        .get(key)
                        .ok_or_else(|| anyhow!("Evaluation report is missing {key}"))
                };
                let result = cogfabric::store::training_jobs::TrainingResult {
                    artifact_sha256: format!("{:x}", Sha256::digest(&artifact_bytes)),
                    artifact_bytes: artifact_bytes.len() as u64,
                    evaluation_sha256: format!("{:x}", Sha256::digest(&evaluation_bytes)),
                    evaluation_bytes: evaluation_bytes.len() as u64,
                    evaluator_id: field("evaluator_id")?
                        .as_str()
                        .ok_or_else(|| anyhow!("Evaluation evaluator_id must be text"))?
                        .to_owned(),
                    held_out_examples: u32::try_from(
                        field("held_out_examples")?.as_u64().ok_or_else(|| {
                            anyhow!("Evaluation held_out_examples must be a positive integer")
                        })?,
                    )?,
                    metric_name: field("metric_name")?
                        .as_str()
                        .ok_or_else(|| anyhow!("Evaluation metric_name must be text"))?
                        .to_owned(),
                    metric_value: field("metric_value")?
                        .as_f64()
                        .ok_or_else(|| anyhow!("Evaluation metric_value must be numeric"))?,
                };
                serde_json::to_value(store.finish_training_job(
                    id,
                    *revision,
                    result,
                    &artifact_bytes,
                    &evaluation_bytes,
                    &artifact_root,
                )?)?
            }
            TrainingJobAction::Cancel { id, revision } => {
                serde_json::to_value(store.cancel_training_job(id, *revision)?)?
            }
            TrainingJobAction::Interrupt { id, revision } => {
                serde_json::to_value(store.interrupt_training_job(id, *revision)?)?
            }
            TrainingJobAction::Fail {
                id,
                revision,
                reason_code,
            } => serde_json::to_value(store.fail_training_job(id, *revision, reason_code)?)?,
        };
        return output(&value, cli.json);
    }
    if let Command::ConfigureAgentCollective { enabled } = &cli.command {
        security::authorize("human-cli", "resources.configure")?;
        let mut changed = cfg.clone();
        changed.agent_collective = *enabled;
        changed.save()?;
        return output(
            json!({
                "agent_collective_enabled": changed.agent_collective,
                "running_services_require_restart": true,
                "model_switch": false
            }),
            cli.json,
        );
    }
    if let Command::ConfigureAgentProject { profile, clear } = &cli.command {
        security::authorize("human-cli", "resources.configure")?;
        let mut changed = cfg.clone();
        if *clear {
            changed.agent_project_profile = None;
        } else {
            let reference = profile
                .as_deref()
                .ok_or_else(|| anyhow!("Specify --profile id@version or --clear"))?;
            cogfabric::projects::Selection::parse(reference)?;
            let store = Store::open_existing_read_only(&changed.db())?;
            store.project_profile(reference)?;
            changed.agent_project_profile = Some(reference.to_owned());
        }
        changed.save()?;
        return output(
            json!({
                "agent_project_profile": changed.agent_project_profile,
                "new_sessions_only": true,
                "running_services_require_restart": true
            }),
            cli.json,
        );
    }
    match &cli.command {
        Command::Candidate {
            action:
                CandidateAction::DiscoverRemoteSources {
                    task,
                    capability,
                    catalog,
                    sha256,
                    max_sources,
                    output: directory,
                },
        } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            let draft = cogfabric::evolution::catalog::discover(
                &store,
                task,
                capability,
                catalog,
                sha256,
                *max_sources,
            )?;
            return output(draft.write(directory)?, cli.json);
        }
        Command::StorageStatus => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.storage_stats()?, cli.json);
        }
        Command::StorageCheckpoint => {
            security::authorize("human-cli", "storage.checkpoint")?;
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.checkpoint_wal()?, cli.json);
        }
        Command::ProjectMemoryConflicts { manifest } => {
            security::authorize("human-cli", "project.read")?;
            let bytes = security::read_regular_bytes(
                manifest,
                cogfabric::project_memory::MAX_RECORD_BYTES,
            )?;
            let draft: cogfabric::project_memory::ProjectMemoryDraft = serde_json::from_value(
                cogfabric::strict_json::value(&bytes, cogfabric::project_memory::MAX_RECORD_BYTES)?,
            )?;
            let record = draft.into_record()?;
            return output(
                json!({
                    "format_version": 1,
                    "project_ref": record.project_ref,
                    "revision": record.revision,
                    "scope": "explicit_pairwise_scalar_contradictions_only",
                    "semantic_completeness_proven": false,
                    "published": false,
                    "conflicts": record.conflicts()?
                }),
                cli.json,
            );
        }
        Command::ProjectMemoryPublish { manifest } => {
            security::authorize("human-cli", "project.publish")?;
            let bytes = security::read_regular_bytes(
                manifest,
                cogfabric::project_memory::MAX_RECORD_BYTES,
            )?;
            let draft: cogfabric::project_memory::ProjectMemoryDraft = serde_json::from_value(
                cogfabric::strict_json::value(&bytes, cogfabric::project_memory::MAX_RECORD_BYTES)?,
            )?;
            let record = draft.into_record()?;
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.publish_project_memory(&record)?, cli.json);
        }
        Command::ProjectMemoryPropose { manifest } => {
            security::authorize("human-cli", "project.propose")?;
            let bytes = security::read_regular_bytes(
                manifest,
                cogfabric::project_memory::MAX_RECORD_BYTES,
            )?;
            let draft: cogfabric::project_memory::ProjectMemoryDraft = serde_json::from_value(
                cogfabric::strict_json::value(&bytes, cogfabric::project_memory::MAX_RECORD_BYTES)?,
            )?;
            let record = draft.into_record()?;
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.propose_project_memory(&record)?, cli.json);
        }
        Command::ProjectMemoryProposals => {
            security::authorize("human-cli", "project.read")?;
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.project_memory_proposals()?, cli.json);
        }
        Command::ProjectMemoryProposalShow { id } => {
            security::authorize("human-cli", "project.read")?;
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.project_memory_proposal(id)?, cli.json);
        }
        Command::ProjectMemoryReview { id, decision } => {
            security::authorize("human-cli", "project.review")?;
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                store.review_project_memory_proposal(id, decision == "approve")?,
                cli.json,
            );
        }
        Command::ProjectMemoryPublishProposal { id } => {
            security::authorize("human-cli", "project.publish")?;
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.publish_project_memory_proposal(id)?, cli.json);
        }
        Command::EpisodicMemoryPublish { task, tags } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(store.publish_episodic_memory(task, tags)?, cli.json);
        }
        Command::EpisodicMemorySearch {
            tag,
            status,
            mode,
            limit,
        } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(
                store.search_episodic_memories(
                    tag.as_deref(),
                    status.as_deref(),
                    mode.as_deref(),
                    *limit,
                )?,
                cli.json,
            );
        }
        Command::EpisodicMemoryShow { id } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.episodic_memory(id)?, cli.json);
        }
        Command::EpisodicMemoryRevoke { id, note } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            store.revoke_episodic_memory(id, note)?;
            return output(json!({"revoked":id}), cli.json);
        }
        Command::ProjectMemoryShow { reference } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.project_memories(reference)?, cli.json);
        }
        Command::ProjectMemorySearch {
            query,
            project_refs,
            limit,
        } => {
            security::authorize("human-cli", "project.read")?;
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(
                store.search_project_memories(query, project_refs, *limit)?,
                cli.json,
            );
        }
        Command::ProjectShow { reference } => {
            cogfabric::projects::Selection::parse(reference)?;
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.project_profile(reference)?, cli.json);
        }
        Command::ProjectList => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(store.projects()?, cli.json);
        }
        Command::ProjectPublish { .. } => {
            cfg.prepare()?;
            let store = Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                store.publish_project(project_draft.expect("Validated project draft"))?,
                cli.json,
            );
        }
        _ => {}
    }
    match &cli.command {
        Command::ResidencyRun {
            request,
            human_approve,
        } => {
            let bytes = security::read_regular_bytes(request, 16384)?;
            let request = serde_json::from_value(cogfabric::strict_json::value(&bytes, 16384)?)?;
            let store = Arc::new(Store::open_existing_with_limit(
                &cfg.db(),
                cfg.max_database_bytes,
            )?);
            return output(
                cogfabric::residency::lifecycle::run_with_verifier(
                    cfg.clone(),
                    store,
                    request,
                    *human_approve,
                    verifier_provider.clone(),
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyTaskResolve {
            api_base,
            authenticate,
            task_id,
            human_approve,
            provider_stop_acknowledged,
        } => {
            let store = Arc::new(Store::open_existing_with_limit(
                &cfg.db(),
                cfg.max_database_bytes,
            )?);
            return output(
                cogfabric::residency::lifecycle::resolve_generation(
                    store,
                    api_base,
                    *authenticate,
                    task_id,
                    *human_approve,
                    *provider_stop_acknowledged,
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyManagedLoad {
            api_base,
            authenticate,
            model,
            context_length,
            offload_kv_cache_to_gpu,
            human_approve,
        } => {
            let reservation = cfg
                .resource_admission
                .as_ref()
                .map(|admission| {
                    admission.resident_reservation(cogfabric::backend::InferenceTarget::LocalHttp(
                        cogfabric::backend::ModelTarget {
                            api_base: api_base.clone(),
                            model: model.clone(),
                        },
                    ))
                })
                .transpose()?
                .flatten();
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                cogfabric::residency::managed::load_with_gpu_and_reservation(
                    &store,
                    api_base,
                    *authenticate,
                    model,
                    *context_length,
                    *offload_kv_cache_to_gpu,
                    *human_approve,
                    reservation,
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyManagedRelease {
            api_base,
            authenticate,
            receipt_id,
            human_approve,
        } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                cogfabric::residency::managed::release(
                    &store,
                    api_base,
                    *authenticate,
                    receipt_id,
                    *human_approve,
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyManagedResolve {
            api_base,
            authenticate,
            task_id,
            human_approve,
            provider_stop_acknowledged,
            retire_stale_cohort,
        } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                cogfabric::residency::managed::resolution::resolve(
                    &store,
                    api_base,
                    *authenticate,
                    task_id,
                    cogfabric::residency::managed::resolution::Options {
                        human_approve: *human_approve,
                        provider_stop_acknowledged: *provider_stop_acknowledged,
                        retire_stale_cohort: *retire_stale_cohort,
                    },
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyManagedAbandon {
            api_base,
            authenticate,
            receipt_id,
            human_approve,
            provider_stop_acknowledged,
        } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                cogfabric::residency::managed::abandonment::abandon(
                    &store,
                    api_base,
                    *authenticate,
                    receipt_id,
                    *human_approve,
                    *provider_stop_acknowledged,
                )
                .await?,
                cli.json,
            );
        }
        Command::ResidencyManagedArchive {
            receipt_id,
            human_approve,
        } => {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            return output(
                cogfabric::residency::managed::retirement::archive(
                    &store,
                    receipt_id,
                    *human_approve,
                )?,
                cli.json,
            );
        }
        Command::ResidencyManagedInspect { receipt_id } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(
                cogfabric::residency::managed::inspect(&store, receipt_id)?,
                cli.json,
            );
        }
        Command::ResidencyManagedStatus { api_base } => {
            let store = Store::open_existing_read_only(&cfg.db())?;
            return output(
                cogfabric::residency::managed::list(&store, api_base)?,
                cli.json,
            );
        }
        _ => {}
    }
    if let Command::ResidencyApply {
        api_base,
        authenticate,
        human_approve,
        ..
    } = &cli.command
    {
        let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
        let report = cogfabric::residency::planning::apply(
            &store,
            api_base,
            *authenticate,
            residency_plan.as_ref().expect("Validated plan"),
            *human_approve,
        )
        .await?;
        output(&report, cli.json)?;
        if report["state"] != "completed" {
            bail!("Residency plan interrupted; inspect confirmed and uncertain operations")
        }
        return Ok(());
    }
    if matches!(
        &cli.command,
        Command::ResourceStatus | Command::ResourceRelease { .. }
    ) {
        if let Command::ResourceRelease { id, human_approve } = &cli.command {
            let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
            cogfabric::resource_scheduler::ResourcePool::release_abandoned(
                "human-cli",
                &store,
                id,
                *human_approve,
            )?;
            return output(
                json!({"released":id,"operator_acknowledged_stop":true,"provider_stop_proven":false}),
                cli.json,
            );
        }
        let store = Store::open_existing_read_only(&cfg.db())?;
        return output(
            cogfabric::resource_scheduler::ResourcePool::abandoned_status("human-cli", &store)?,
            cli.json,
        );
    }
    if let Command::ConfigureInputTokens {
        disable,
        max_input_tokens,
        max_context_tokens,
        authenticate,
    } = &cli.command
    {
        security::authorize("human-cli", "inference.tokens.configure")?;
        let mut changed = cfg.clone();
        changed.input_token_admission = if *disable {
            None
        } else {
            Some(cogfabric::token_admission::Settings {
                format_version: 1,
                max_input_tokens: max_input_tokens.context("Missing task input-token ceiling")?,
                max_context_tokens: max_context_tokens
                    .context("Missing per-call context ceiling")?,
                authenticate: *authenticate,
            })
        };
        changed.save()?;
        return output(
            json!({"input_token_admission":changed.input_token_admission,"native_llamacpp_endpoints":true,"running_services_require_restart":true,"weights_attested":false}),
            cli.json,
        );
    }
    if let Command::ConfigureResources {
        configuration,
        disable,
    } = &cli.command
    {
        security::authorize("human-cli", "resources.configure")?;
        let mut changed = cfg.clone();
        changed.resource_admission = if *disable {
            None
        } else {
            let path = configuration
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Resource configuration file required"))?;
            let bytes = security::read_regular_bytes(path, 16_384)?;
            let value = cogfabric::strict_json::value(&bytes, 16_384)?;
            let configuration: cogfabric::resource_scheduler::Configuration =
                serde_json::from_value(value)?;
            configuration.validate()?;
            Some(configuration)
        };
        changed.save()?;
        return output(
            json!({"resource_admission":changed.resource_admission,"running_services_require_restart":true,"physical_limits_enforced":false}),
            cli.json,
        );
    }
    if let Command::ResidencyInspect {
        id,
        api_base,
        authenticate,
    } = &cli.command
    {
        let store = Store::open_existing_read_only(&cfg.db())?;
        return output(
            cogfabric::residency::inspect_operation(&store, id, api_base, *authenticate).await?,
            cli.json,
        );
    }
    if let Command::RestoreDatabase {
        snapshot,
        checksum,
        destination,
        restore_configuration,
        restore_rag_artifacts,
        migrate_schema,
    } = &cli.command
    {
        output(
            &cogfabric::restore::database_with_migration(
                &cfg,
                snapshot,
                checksum,
                destination,
                *restore_configuration,
                *restore_rag_artifacts,
                *migrate_schema,
            )?,
            cli.json,
        )?;
        return Ok(());
    }
    if let Command::Candidate {
        action: CandidateAction::Provenance { id },
    } = &cli.command
    {
        let store = Store::open_existing_read_only(&cfg.db())?;
        return output(
            &cogfabric::evolution::prepared::provenance(&store, id)?,
            cli.json,
        );
    }
    if let Command::NativeResumePreview { id, policy } = &cli.command {
        let policy = cogfabric::residency::lifecycle::NativeLifecyclePolicy::load(policy)?;
        let store = Arc::new(Store::open_existing_read_only(&cfg.db())?);
        let report =
            cogfabric::residency::lifecycle::restoration::inspect(store, id, &policy).await?;
        output(&report, cli.json)?;
        return Ok(());
    }
    if let Command::ResumePreview { id, .. } = &cli.command {
        let store = Store::open_existing_read_only(&cfg.db())?;
        let report = match (restored_policy, verifier_provider.clone()) {
            (Some(policy), Some(provider)) => {
                cogfabric::recovery::continuation::preview_with_restored_policies(
                    &store, id, policy, provider,
                )?
            }
            (Some(policy), None) => {
                cogfabric::recovery::continuation::preview_with_escalation_policy(
                    &store, id, policy,
                )?
            }
            (None, Some(provider)) => {
                cogfabric::recovery::continuation::preview_with_verifier_provider(
                    &store, id, provider,
                )?
            }
            (None, None) => cogfabric::recovery::continuation::preview(&store, id)?,
        };
        output(&report, cli.json)?;
        return Ok(());
    }
    if let Command::ResumeTask {
        id,
        human_approve,
        restore_builtin_worker,
        native_policy,
        ..
    } = &cli.command
    {
        let store = Arc::new(Store::open_existing_with_limit(
            &cfg.db(),
            cfg.max_database_bytes,
        )?);
        let cancel = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        if let Some(path) = native_policy {
            let policy = cogfabric::residency::lifecycle::NativeLifecyclePolicy::load(path)?;
            let runtime = cogfabric::recovery::continuation::RuntimeRestoration {
                escalation_policy: restored_policy,
                verifier: verifier_provider.clone(),
                modules: None,
            };
            let report = cogfabric::recovery::continuation::resume_native_with_runtime(
                store,
                id,
                *human_approve,
                &policy,
                runtime,
                cancel,
            )
            .await?;
            output(&report, cli.json)?;
            return Ok(());
        }
        if *restore_builtin_worker {
            let modules = cogfabric::recovery::continuation::reconstruct_builtin_registry(
                store.clone(),
                id,
                *human_approve,
            )?;
            let runtime = cogfabric::recovery::continuation::RuntimeRestoration {
                escalation_policy: restored_policy,
                verifier: verifier_provider.clone(),
                modules: Some(modules),
            };
            let report = cogfabric::recovery::continuation::resume_with_runtime(
                store,
                id,
                *human_approve,
                runtime,
                cancel,
            )
            .await?;
            output(&report, cli.json)?;
            return Ok(());
        }
        #[cfg(feature = "wasm-experts")]
        if let Some(experts) = restored_wasm_experts {
            let modules = cogfabric::recovery::continuation::reconstruct_wasm_registry(
                store.clone(),
                id,
                *human_approve,
                experts,
            )?;
            let runtime = cogfabric::recovery::continuation::RuntimeRestoration {
                escalation_policy: restored_policy,
                verifier: verifier_provider.clone(),
                modules: Some(modules),
            };
            let report = cogfabric::recovery::continuation::resume_with_runtime(
                store,
                id,
                *human_approve,
                runtime,
                cancel,
            )
            .await?;
            output(&report, cli.json)?;
            return Ok(());
        }
        let report = match (restored_policy, verifier_provider.clone()) {
            (Some(policy), Some(provider)) => {
                cogfabric::recovery::continuation::resume_with_restored_policies(
                    store,
                    id,
                    *human_approve,
                    policy,
                    provider,
                    cancel,
                )
                .await?
            }
            (Some(policy), None) => {
                cogfabric::recovery::continuation::resume_with_escalation_policy(
                    store,
                    id,
                    *human_approve,
                    policy,
                    cancel,
                )
                .await?
            }
            (None, Some(provider)) => {
                cogfabric::recovery::continuation::resume_with_verifier_provider(
                    store,
                    id,
                    *human_approve,
                    provider,
                    cancel,
                )
                .await?
            }
            (None, None) => {
                cogfabric::recovery::continuation::resume(store, id, *human_approve, cancel).await?
            }
        };
        output(&report, cli.json)?;
        return Ok(());
    }
    cfg.prepare()?;
    let store = Arc::new(Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?);
    store::bootstrap(&store)?;
    let engine = Engine::new(cfg.clone(), store.clone());
    let engine = if matches!(&cli.command, Command::Ask { .. } | Command::Serve { .. }) {
        load_selected_native_noesis_candidates(engine, store.as_ref(), &cfg)?
    } else {
        engine
    };
    let engine = match verifier_provider {
        Some(provider) => engine.with_verifier_provider(provider)?,
        None => engine,
    };
    let engine = if cli.typed_module_worker {
        engine.with_builtin_module_worker()?
    } else {
        engine
    };
    #[cfg(feature = "wasm-experts")]
    for module in wasm_experts {
        engine.modules.register(
            Arc::new(module),
            cogfabric::fabric::modules::Limits::default(),
        )?;
    }
    let engine = match workflow_router {
        Some(router) => engine.with_expert_router(router)?,
        None => engine,
    };
    let engine = match native_lifecycle {
        Some(policy) => {
            engine.with_approved_native_lifecycle(policy, cli.approve_native_lifecycle)?
        }
        None => engine,
    };
    let response: Value = match cli.command {
        Command::RetryStudyEvaluate { .. } => {
            bail!("Retry study evaluation must run before runtime initialization")
        }
        Command::TrainingJob { .. } => {
            bail!("Training job management must run before runtime initialization")
        }
        Command::NativeCandidate { .. } => {
            bail!("Native candidate management must run before runtime initialization")
        }
        Command::ModuleWorker { .. }
        | Command::AgentWorker { .. }
        | Command::InferenceWorker { .. }
        | Command::ArithmeticWorker { .. }
        | Command::SqlWorker { .. } => {
            bail!("Worker must run before normal initialization")
        }
        Command::RestoreDatabase { .. } => {
            bail!("Restore must run before workspace initialization")
        }
        Command::WatchTask { id, after } => {
            let mut subscription = service::subscribe_progress(&cfg, &id, after).await?;
            loop {
                let update = tokio::select! {
                    _=tokio::signal::ctrl_c()=>break,
                    update=subscription.receive()=>update?,
                };
                let Some(update) = update else { break };
                if cli.json {
                    println!("{}", serde_json::to_string(&update)?);
                } else {
                    output(&update, false)?;
                }
            }
            return Ok(());
        }
        Command::Diagnostics {
            probe_inference,
            probe_gpu,
            gpu_sensor,
            probe_registered_models,
        } => {
            let mut report =
                cogfabric::diagnostics::diagnose(&cfg, &store, probe_inference).await?;
            report["gpu_telemetry"] = if probe_gpu {
                cogfabric::gpu::sample_with(gpu_sensor_choice(gpu_sensor.as_deref())).await?
            } else {
                serde_json::json!({"status":"not_requested"})
            };
            report["registered_model_discovery"] = if probe_registered_models {
                cogfabric::diagnostics::registered_endpoints(&cfg, &store).await?
            } else {
                serde_json::json!({"status":"not_requested"})
            };
            if report["registered_model_discovery"]["status"] == "failed"
                || report["registered_selection_valid"] == false
                || report["inference_discovery"]["status"] == "failed"
                || report["inference_discovery"]["all_configured_models_advertised"] == false
            {
                output(&report, cli.json)?;
                bail!("Diagnostics found an invalid selection or unavailable configured inference model")
            }
            report
        }
        Command::TaskProgress { id, after, socket } => serde_json::to_value(if socket {
            service::task_progress(&cfg, &id, after).await?
        } else {
            store.progress_since(&id, after)?
        })?,
        Command::CancelTask { id } => {
            json!({"task_id":id,"accepted":service::cancel_task(&cfg,&id).await?})
        }
        Command::StorageStatus | Command::StorageCheckpoint => {
            bail!("Storage maintenance must run before runtime initialization")
        }
        Command::Backup {
            include_rag_artifacts,
        } => serde_json::to_value(cogfabric::backups::create_with_rag(
            &cfg,
            &store,
            include_rag_artifacts,
        )?)?,
        Command::RetentionPreview { before_unix, limit } => {
            serde_json::to_value(store.retention_preview(before_unix, limit)?)?
        }
        Command::RetentionApply {
            plan,
            human_approve,
        } => {
            let bytes = security::read_regular_bytes(&plan, 128000)?;
            let plan: cogfabric::storage::RetentionPlan = serde_json::from_slice(&bytes)?;
            json!({"audit_id":store.apply_retention(&plan,human_approve)?,"deleted_tasks":plan.task_ids.len(),"deleted_events":plan.event_count})
        }
        Command::Models => serde_json::to_value(store.models()?)?,
        Command::ModelRegister { manifest } => {
            serde_json::to_value(store.register_model(&manifest)?)?
        }
        Command::ModelUse { id, version } => {
            let settings =
                store.model_configuration(&cfg, &cogfabric::models::Selection { id, version })?;
            settings.save()?;
            json!({"saved":true,"configuration":settings,"server_weights_attested":false})
        }
        Command::ModelEnable { id, version } => {
            store.set_model_enabled(&cogfabric::models::Selection { id, version }, true)?;
            json!({"enabled":true})
        }
        Command::ModelDisable { id, version } => {
            store.set_model_enabled(&cogfabric::models::Selection { id, version }, false)?;
            json!({"enabled":false})
        }
        Command::RecoverAdvisoryResult { id, human_approve } => {
            store.recover_advisory_result(&id, human_approve)?
        }
        Command::RecoverRevisionResult { id, human_approve } => {
            store.recover_revision_result(&id, human_approve)?
        }
        Command::ResumeLanguagePresentation {
            id,
            human_approve,
            native_policy,
        } => {
            let cancel = async {
                let _ = tokio::signal::ctrl_c().await;
            };
            if let Some(path) = native_policy {
                let policy = cogfabric::residency::lifecycle::NativeLifecyclePolicy::load(path)?;
                cogfabric::recovery::language_presentation::resume_native(
                    store.clone(),
                    &id,
                    human_approve,
                    &policy,
                    cancel,
                )
                .await?
            } else {
                cogfabric::recovery::language_presentation::resume(
                    store.clone(),
                    &id,
                    human_approve,
                    cancel,
                )
                .await?
            }
        }
        Command::RecoverLanguageResult { id } => store.recover_language_result(&id)?,
        Command::RecoverVerifiedResult { id } => store.recover_verified_result(&id)?,
        Command::RecoverTasks => {
            json!({"interrupted_tasks":store.recover_tasks()?,"automatic_replay":false})
        }
        Command::RecoverWorkers => {
            json!({"interrupted_worker_sessions":store.recover_workers()?,"automatic_replay":false,"external_inference_stopped_verified":false})
        }
        Command::WorkerFilesPreview { after, limit } => {
            serde_json::to_value(store.preview_worker_files(after, limit)?)?
        }
        Command::WorkerFilesApply {
            plan,
            human_approve,
        } => {
            let bytes = security::read_regular_bytes(&plan, 256_000)?;
            let plan: cogfabric::recovery::worker_files::CleanupPlan =
                serde_json::from_slice(&bytes)?;
            json!({"removed_directories":store.clean_worker_files(&plan, human_approve)?,"processes_killed":false})
        }
        Command::Init => {
            json!({"home":cfg.home,"version":env!("CARGO_PKG_VERSION"),"skills":store.skills()?.len()})
        }
        Command::Status => {
            json!({"home":cfg.home,"backend":cfg.backend,"model":cfg.model,"inference_process":cfg.inference_process,
            "resource_admission":cfg.resource_admission,"agent_collective_enabled":cfg.agent_collective,
            "agent_project_profile":cfg.agent_project_profile,
            "skills":store.skills()?.len(),"candidates":store.candidates()?.len()})
        }
        Command::ConfigureInputTokens { .. } => {
            bail!("Token admission configuration must run before runtime initialization")
        }
        Command::ConfigureResources { .. } => {
            bail!("Resource configuration must run before initialization")
        }
        Command::ConfigureAgentCollective { .. } => {
            bail!("Agent collective configuration must run before runtime initialization")
        }
        Command::ConfigureAgentProject { .. } => {
            bail!("Agent project configuration must run before runtime initialization")
        }
        Command::ConfigureLocal {
            model,
            api_base,
            role,
            temperature,
            interface_tokens,
            reasoning_effort,
            timeout_seconds,
            parallelism,
            expert_parallelism,
        } => {
            let mut settings = cfg.clone();
            settings.backend = "openai-local".into();
            settings.model_registration = None;
            if let Some(tokens) = interface_tokens {
                settings.interface_tokens = tokens;
            }
            if let Some(effort) = reasoning_effort {
                settings.reasoning_effort = (effort != "default").then_some(effort);
            }
            if let Some(seconds) = timeout_seconds {
                settings.timeout_seconds = seconds;
            }
            if let Some(cap) = parallelism {
                settings.subtask_parallelism = Some(cap as usize);
            }
            if let Some(cap) = expert_parallelism {
                settings.expert_parallelism = Some(cap as usize);
            }
            if let Some(endpoint) = api_base {
                settings.api_base = endpoint;
            }
            if let Some(role) = role {
                settings
                    .role_profiles
                    .insert(role, cogfabric::config::RoleProfile { model, temperature });
            } else {
                settings.model = model;
                settings.temperature = temperature;
            }
            settings.save()?;
            json!({"saved":true,"configuration":settings})
        }
        Command::ConfigureNetwork {
            language_model,
            reasoning_model,
            noesis_only,
            native_only_client,
            roles,
            parallelism,
            expert_parallelism,
        } => {
            let mut bindings = std::collections::BTreeMap::new();
            if roles.len() > 5 {
                bail!("At most five reasoning role overrides are supported");
            }
            for assignment in roles {
                let (role, model) = assignment.split_once('=').ok_or_else(|| {
                    anyhow::anyhow!("Reasoning role binding must have ROLE=MODEL form")
                })?;
                if bindings.insert(role.to_owned(), model.to_owned()).is_some() {
                    bail!("Duplicate reasoning role binding")
                }
            }
            let settings = if noesis_only {
                if !bindings.is_empty() {
                    bail!("Noesis-only mode does not accept reasoning-role model overrides")
                }
                if reasoning_model.is_some() {
                    bail!("Noesis-only mode cannot configure a reasoning model")
                }
                cfg.language_network_noesis_only(
                    language_model,
                    parallelism as usize,
                    expert_parallelism as usize,
                )?
            } else {
                let reasoning_model = match reasoning_model {
                    Some(model) => model,
                    None if native_only_client => {
                        let placeholder = "cogfabric-native-reasoning-disabled";
                        if language_model == placeholder {
                            format!("{placeholder}-placeholder")
                        } else {
                            placeholder.to_owned()
                        }
                    }
                    None => {
                        bail!("A reasoning model is required unless --native-only-client is set")
                    }
                };
                let mut configured = cfg.language_network(
                    language_model,
                    reasoning_model,
                    bindings,
                    parallelism as usize,
                    expert_parallelism as usize,
                )?;
                configured.native_only_client = native_only_client;
                configured
            };
            settings.save()?;
            let routes = [
                "interface",
                "planner",
                "solver",
                "explorer",
                "critic",
                "reflector",
                "synthesizer",
            ]
            .into_iter()
            .map(|role| {
                if settings.native_only_client && !matches!(role, "interface" | "synthesizer") {
                    return Ok(json!({"role":role,"client_route":"disabled"}));
                }
                settings
                    .model_settings(role)
                    .map(|(model, _)| json!({"role":role,"model":model,"client_route":"enabled"}))
            })
            .collect::<Result<Vec<_>>>()?;
            json!({"saved":true,"routes":routes,"parallelism":parallelism,
                "native_only_client":settings.native_only_client,
                "reasoning_mode":if noesis_only {"noesis_only"} else {"model_assisted"},
                "expert_parallelism":expert_parallelism,"client_collective":true,
                "models_loaded":false,"trained_weights_created":false,
                "verification":"Independent compiled kernel; no verifier-model override",
                "active_sessions_reconfigured":false})
        }
        Command::ConfigureClientTool {
            tool,
            schema_sha256,
            schema_file,
            capabilities,
            independent,
            after,
            bindings,
            conditions,
        } => {
            let schema_sha256 = match (schema_sha256, schema_file) {
                (Some(digest), None) => digest,
                (None, Some(path)) => {
                    use std::io::Read;
                    use std::os::unix::fs::OpenOptionsExt;
                    let file = std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                        .open(path)?;
                    if !file.metadata()?.is_file() {
                        bail!("Client schema must be a regular file")
                    }
                    let mut bytes = Vec::new();
                    file.take(32_001).read_to_end(&mut bytes)?;
                    let value = cogfabric::strict_json::value(&bytes, 32_000)?;
                    if !value.is_object() {
                        bail!("Client parameter schema must be a JSON object")
                    }
                    store::sha256(&serde_json::to_vec(&value)?)
                }
                _ => bail!("Provide exactly one client schema file or schema hash"),
            };
            let mut settings = cfg.clone();
            let bindings = bindings
                .into_iter()
                .map(|raw| {
                    let value = cogfabric::strict_json::value(raw.as_bytes(), 2_048)?;
                    Ok(serde_json::from_value::<
                        cogfabric::config::ClientToolInputBinding,
                    >(value)?)
                })
                .collect::<Result<Vec<_>>>()?;
            let conditions = conditions
                .into_iter()
                .map(|raw| {
                    let value = cogfabric::strict_json::value(raw.as_bytes(), 2_048)?;
                    Ok(serde_json::from_value::<
                        cogfabric::config::ClientToolResultCondition,
                    >(value)?)
                })
                .collect::<Result<Vec<_>>>()?;
            settings.client_tool_routes.insert(
                tool.clone(),
                cogfabric::config::ClientToolRoute {
                    schema_sha256,
                    capabilities,
                    independent,
                    after,
                    bindings,
                    conditions,
                },
            );
            settings.save()?;
            json!({"saved":true,"tool":tool,"route":settings.client_tool_routes.get(&tool),
                "permissions_granted":false,"client_execution_authorized":false,
                "active_sessions_reconfigured":false})
        }
        Command::RemoveClientTool { tool } => {
            let mut settings = cfg.clone();
            if settings.client_tool_routes.remove(&tool).is_none() {
                bail!("Client tool route does not exist")
            }
            settings.save()?;
            json!({"removed":true,"tool":tool,"active_sessions_reconfigured":false})
        }
        Command::NativePolicyDraft {
            api_base,
            extra_models,
            context_length,
            offload_kv_cache_to_gpu,
            model_contexts,
            model_kv_placement,
            model_parallel_slots,
            authenticate,
            max_lifecycle_seconds,
        } => {
            let mut contexts = std::collections::BTreeMap::new();
            let mut placements = std::collections::BTreeMap::new();
            let mut parallel_slots = std::collections::BTreeMap::new();
            if model_contexts.len() > 8
                || model_kv_placement.len() > 8
                || model_parallel_slots.len() > 8
            {
                bail!("At most eight model context, placement and parallel overrides are supported")
            }
            for assignment in model_contexts {
                let (model, value) = assignment.rsplit_once('=').ok_or_else(|| {
                    anyhow::anyhow!("Model context override must have MODEL_KEY=NUMBER form")
                })?;
                let value = value.parse::<u32>()?;
                if !(1..=32768).contains(&value)
                    || contexts.insert(model.to_owned(), value).is_some()
                {
                    bail!("Invalid or duplicate model context override")
                }
            }
            for assignment in model_kv_placement {
                let (model, value) = assignment.rsplit_once('=').ok_or_else(|| {
                    anyhow::anyhow!("Model cache override must have MODEL_KEY=BOOL form")
                })?;
                let value = value.parse::<bool>()?;
                if placements.insert(model.to_owned(), value).is_some() {
                    bail!("Duplicate model cache override")
                }
            }
            for assignment in model_parallel_slots {
                let (model, value) = assignment.rsplit_once('=').ok_or_else(|| {
                    anyhow::anyhow!("Model parallel override must have MODEL_KEY=COUNT form")
                })?;
                let value = value.parse::<u32>()?;
                if !(1..=4).contains(&value)
                    || parallel_slots.insert(model.to_owned(), value).is_some()
                {
                    bail!("Invalid or duplicate model parallel override")
                }
            }
            let options = cogfabric::residency::lifecycle::NativePolicyDraftOptions {
                api_base,
                extra_models,
                context_length,
                offload_kv_cache_to_gpu,
                model_contexts: contexts,
                model_kv_placement: placements,
                model_parallel_slots: parallel_slots,
                authenticate,
                max_lifecycle_seconds,
            };
            serde_json::to_value(
                cogfabric::residency::lifecycle::NativeLifecyclePolicy::draft_for_config(
                    &cfg, options,
                )?,
            )?
        }
        Command::ConfigureAuth { enabled } => {
            security::authorize("human-cli", "inference.auth.configure")?;
            let mut settings = cfg.clone();
            settings.inference_auth_scope = enabled.then(|| cfg.api_base.clone());
            settings.save()?;
            json!({"saved":true,"inference_auth_scope":settings.inference_auth_scope,"credential_environment_variable":cogfabric::credentials::ENVIRONMENT_VARIABLE,"credential_stored":false})
        }
        Command::ConfigShow => serde_json::to_value(&cfg)?,
        Command::GpuNvmlWorker => bail!("GPU worker must run before normal initialization"),
        Command::ProjectPublish { .. }
        | Command::ProjectShow { .. }
        | Command::ProjectList
        | Command::ProjectMemoryPublish { .. }
        | Command::ProjectMemoryPropose { .. }
        | Command::ProjectMemoryProposals
        | Command::ProjectMemoryProposalShow { .. }
        | Command::ProjectMemoryReview { .. }
        | Command::ProjectMemoryPublishProposal { .. }
        | Command::ProjectMemoryShow { .. }
        | Command::ProjectMemorySearch { .. }
        | Command::ProjectMemoryConflicts { .. } => {
            bail!("Project commands must run before engine initialization")
        }
        Command::EpisodicMemoryPublish { .. }
        | Command::EpisodicMemorySearch { .. }
        | Command::EpisodicMemoryShow { .. }
        | Command::EpisodicMemoryRevoke { .. } => {
            bail!("Episodic memory commands must run before engine initialization")
        }
        Command::SecurityCorpusEvaluate { .. } => {
            bail!("Security corpus evaluation must precede state initialization")
        }
        Command::WorkflowStudyEvaluate { .. } => {
            bail!("Workflow study inspection must precede state initialization")
        }
        Command::ResidencyPlan { .. }
        | Command::ResidencyApply { .. }
        | Command::ResidencyManagedLoad { .. }
        | Command::ResidencyRun { .. }
        | Command::ResidencyTaskResolve { .. }
        | Command::ResidencyManagedRelease { .. }
        | Command::ResidencyManagedStatus { .. }
        | Command::ResidencyManagedInspect { .. }
        | Command::ResidencyManagedResolve { .. }
        | Command::ResidencyManagedAbandon { .. }
        | Command::ResidencyManagedArchive { .. } => {
            bail!("Residency plans must run before runtime initialization")
        }
        Command::ResourceStatus | Command::ResourceRelease { .. } => {
            bail!("Resource reconciliation must run before initialization")
        }
        Command::ConfigureToolWorker { enabled } => {
            security::authorize("human-cli", "tool.worker.configure")?;
            let mut changed = cfg.clone();
            changed.arithmetic_process = enabled;
            changed.save()?;
            json!({"arithmetic_process":enabled,"sandboxed":false})
        }
        Command::ConfigureSqlWorker { enabled } => {
            security::authorize("human-cli", "tool.worker.configure")?;
            let mut changed = cfg.clone();
            changed.sql_process = enabled;
            changed.save()?;
            json!({"sql_process":enabled,"sandboxed":false})
        }
        Command::ConfigureWorkerLimits {
            clear,
            address_space_bytes,
            cpu_seconds,
        } => {
            security::authorize("human-cli", "workers.limits.configure")?;
            let mut changed = cfg.clone();
            changed.worker_process_limits = if clear {
                None
            } else {
                let limits = cogfabric::process_limits::Limits {
                    address_space_bytes: address_space_bytes
                        .context("Missing address-space bound")?,
                    cpu_seconds: cpu_seconds.context("Missing CPU-seconds bound")?,
                };
                limits.validate()?;
                Some(limits)
            };
            changed.save()?;
            json!({"worker_process_limits":changed.worker_process_limits,"running_services_require_restart":true,"external_provider_limited":false,"sandboxed":false})
        }
        Command::ConfigureWorker { enabled } => {
            security::authorize("human-cli", "inference.worker.configure")?;
            let mut changed = cfg.clone();
            changed.inference_process = enabled;
            changed.save()?;
            json!({"inference_process":enabled,"sandboxed":false})
        }
        Command::ResumePreview { .. } => bail!("Preview must run before runtime initialization"),
        Command::NativeResumePreview { .. } => {
            bail!("Native preview must run before runtime initialization")
        }
        Command::ResumeTask { .. } => bail!("Continuation must run before runtime initialization"),
        Command::ResidencyLoad {
            api_base,
            authenticate,
            model,
            context_length,
            offload_kv_cache_to_gpu,
            human_approve,
        } => {
            cogfabric::residency::mutate(
                &store,
                &api_base,
                authenticate,
                cogfabric::residency::Mutation::Load {
                    model,
                    context_length,
                    offload_kv_cache_to_gpu,
                },
                human_approve,
            )
            .await?
        }
        Command::ResidencyUnload {
            api_base,
            authenticate,
            instance_id,
            human_approve,
        } => {
            cogfabric::residency::mutate(
                &store,
                &api_base,
                authenticate,
                cogfabric::residency::Mutation::Unload { instance_id },
                human_approve,
            )
            .await?
        }
        Command::ResidencyStatus {
            api_base,
            authenticate,
        } => cogfabric::residency::status(&api_base, authenticate).await?,
        Command::ResidencyInspect {
            id,
            api_base,
            authenticate,
        } => cogfabric::residency::inspect_operation(&store, &id, &api_base, authenticate).await?,
        Command::SecurityEval => {
            let report = cogfabric::security_evaluation::run()?;
            let success = report["success"] == true;
            output(report, cli.json)?;
            if !success {
                anyhow::bail!("Security boundary evaluation failed")
            }
            return Ok(());
        }
        Command::SelfTest => {
            let math = engine.run("calc: (7 + 5) * 3", "fast").await?;
            let wire = cogfabric::wire::new_request("calc: 7 * 6".into(), "fast".into());
            let binary = cogfabric::wire::decode(&cogfabric::wire::encode(&wire)?)?;
            json!({"math_ok":math.answer=="36","wire_ok":matches!(binary,cogfabric::wire::Message::Ask{..}),
                "protocol":"flatbuffers/v1","backend":cfg.backend})
        }
        Command::Ask {
            query,
            mode,
            socket,
            conversation,
            project,
            explain,
            ..
        } => {
            let options = cogfabric::language::TaskOptions {
                conversation_ref: conversation,
                project_ref: project,
                explain: explain || cfg.synthesize_results,
            };
            let outcome = if socket {
                tokio::select! {
                    result = service::request_with_options(&cfg, query, mode,options) => result?,
                    _ = tokio::signal::ctrl_c() => bail!("Request cancelled; the service cancels on disconnect"),
                }
            } else {
                engine
                    .run_with_options(&query, &mode, options, async {
                        let _ = tokio::signal::ctrl_c().await;
                    })
                    .await?
            };
            let unsuccessful = matches!(
                outcome.status.as_str(),
                "failed" | "rejected" | "cancelled" | "exhausted"
            );
            let status = outcome.status.clone();
            if unsuccessful {
                if cli.json {
                    output(&outcome, true)?;
                } else {
                    output(&outcome.answer, false)?;
                }
                bail!("Task ended with status: {status}")
            }
            if cli.json {
                serde_json::to_value(outcome)?
            } else {
                json!(outcome.answer)
            }
        }
        Command::Serve { .. } => {
            service::serve(engine).await?;
            return Ok(());
        }
        Command::ServiceStatus => {
            let (active, active_task_id) = service::status(&cfg).await?;
            json!({"active":active,"accepted":true,"active_task_id":active_task_id})
        }
        Command::CancelActive | Command::Stop => {
            let action = match cli.command {
                Command::CancelActive => cogfabric::wire::ControlAction::CancelActive,
                _ => cogfabric::wire::ControlAction::Stop,
            };
            let (active, accepted) = service::control(&cfg, action).await?;
            json!({"active":active,"accepted":accepted})
        }
        Command::Skills => serde_json::to_value(store.skills()?)?,
        Command::Modules { socket } => serde_json::to_value(if socket {
            service::modules(&cfg).await?
        } else {
            engine.broker.discover()?
        })?,
        Command::InferenceModules { socket } => serde_json::to_value(if socket {
            service::inference_modules(&cfg).await?
        } else {
            engine.broker.statuses()?
        })?,
        Command::ToolModules { socket } => serde_json::to_value(if socket {
            service::tool_modules(&cfg).await?
        } else {
            engine.tools.statuses()?
        })?,
        Command::SkillRegister { manifest } => {
            cogfabric::registry::register(&store, &cogfabric::registry::read_manifest(&manifest)?)?
        }
        Command::SkillActivationPlan { changes } => {
            let bytes = security::read_regular_bytes(&changes, 32768)?;
            let changes: Vec<cogfabric::registry::ActivationChange> =
                serde_json::from_value(cogfabric::strict_json::value(&bytes, 32768)?)?;
            cogfabric::registry::activation_plan(&store, &changes)?
        }
        Command::SkillActivationApply {
            changes,
            registry_sha256,
        } => {
            let bytes = security::read_regular_bytes(&changes, 32768)?;
            let changes: Vec<cogfabric::registry::ActivationChange> =
                serde_json::from_value(cogfabric::strict_json::value(&bytes, 32768)?)?;
            cogfabric::registry::apply_activation_plan(&store, &changes, &registry_sha256)?
        }
        Command::SkillActivate { id, version } => {
            cogfabric::registry::activate(&store, &id, &version)?
        }
        Command::SkillDisableSet { ids } => cogfabric::registry::disable_set(&store, &ids)?,
        Command::SkillDisable { id } => cogfabric::registry::disable(&store, &id)?,
        Command::SkillHealth => cogfabric::registry::health(&store)?,
        Command::SkillLookup {
            capability,
            requirement,
        } => cogfabric::registry::lookup(&store, &capability, &requirement)?,
        Command::SkillAdd {
            id,
            description,
            tags,
        } => {
            if !valid_skill_id(&id) || description.trim().is_empty() || description.len() > 500 {
                bail!("Invalid skill ID or description")
            }
            let tags = tags
                .split(',')
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>();
            if tags.is_empty()
                || tags.len() > 32
                || tags.iter().any(|s| {
                    s.len() < 2
                        || s.len() > 40
                        || !s.bytes().all(|c| {
                            c.is_ascii_lowercase() || c.is_ascii_digit() || b"_+-".contains(&c)
                        })
                })
            {
                bail!("Invalid skill tags")
            }
            store.ensure_skill(&id, &description, &tags)?;
            json!({"id":id,"registered":true,"tags":tags})
        }
        Command::Ingest {
            file,
            skill,
            source,
            license,
        } => {
            security::validate_provenance(&source, &license)?;
            let body = security::read_reviewed_document(&file)?;
            if !store.skills()?.iter().any(|s| s.id == skill) {
                bail!("Unknown skill")
            }
            let id = uuid::Uuid::new_v4().to_string();
            let hash = store::sha256(body.as_bytes());
            let document = store::Document {
                id: id.clone(),
                skill_id: skill,
                title: file
                    .file_name()
                    .and_then(|v| v.to_str())
                    .unwrap_or("document")
                    .into(),
                body,
                source,
                license,
            };
            let added = store.add_document(&document)?;
            json!({"added":added,"id":if added{Some(id)}else{None},"sha256":hash})
        }
        Command::IngestReviewedReferences {
            source_root,
            manifest,
            sha256,
            skill,
        } => cogfabric::evolution::knowledge::ingest_reviewed_references(
            &store,
            &skill,
            &source_root,
            &manifest,
            &sha256,
        )?,
        Command::Search { query, skill } => {
            serde_json::to_value(store.search(&query, skill.as_deref(), 10)?)?
        }
        Command::MemoryPublish { task, kind, note } => {
            serde_json::to_value(store.publish_memory(&task, &kind, &note)?)?
        }
        Command::MemorySearch { query } => serde_json::to_value(store.search_memories(&query)?)?,
        Command::MemoryRevoke { id } => {
            store.revoke_memory(&id)?;
            json!({"revoked":id})
        }
        Command::ResolveClientActivation {
            id,
            model,
            human_approve,
            provider_stop_acknowledged,
        } => cogfabric::agent::native_scope::NativeClientScope::acknowledge_stopped_activation(
            store.clone(),
            &cfg,
            &id,
            &model,
            human_approve,
            provider_stop_acknowledged,
        )?,
        Command::Task { id } => store.task(&id)?,
        Command::TaskEvents { id, after } => store.task_events_since(&id, after)?,
        Command::GraphAudit { id } => store.graph_audit(&id)?,
        Command::InferenceAudit { .. } => {
            bail!("Inference audit must run before runtime initialization")
        }
        Command::Bench {
            file,
            mode,
            max_run_seconds,
        } => {
            let report =
                evaluation::benchmark_until(&engine, &file, &mode, max_run_seconds, async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
            if report["complete"] != true {
                output(&report, cli.json)?;
                bail!("Benchmark interrupted or exceeded its run duration")
            }
            report
        }
        Command::Compare {
            file,
            observe_gpu,
            gpu_sensor,
            mode,
            larger_model,
            source,
            license,
            code_revision,
            dataset_sha256,
            held_out,
            workflow_check,
            max_run_seconds,
        } => {
            let report = cogfabric::benchmarking::compare_observed_with_sensor_until(
                &cfg,
                store.clone(),
                cogfabric::benchmarking::Comparison {
                    dataset: &file,
                    mode: &mode,
                    larger: larger_model.as_deref(),
                    review: &cogfabric::benchmarking::Review {
                        source,
                        license,
                        code_revision,
                        expected_dataset_sha256: dataset_sha256,
                        held_out,
                        workflow_check,
                        max_run_seconds,
                    },
                    gpu_observation: observe_gpu.then_some(Default::default()),
                },
                gpu_sensor_choice(gpu_sensor.as_deref()),
                async {
                    let _ = tokio::signal::ctrl_c().await;
                },
            )
            .await?;
            if report["complete"] != true {
                output(&report, cli.json)?;
                bail!("Comparison interrupted before all arms completed")
            }
            report
        }
        Command::CompareProgress {
            file,
            mode,
            plateau_cycles,
            source,
            license,
            code_revision,
            dataset_sha256,
            held_out,
            workflow_check,
            max_run_seconds,
        } => {
            let report = cogfabric::benchmarking::compare_progress_until(
                &cfg,
                store.clone(),
                &file,
                &mode,
                cogfabric::reasoning::progress::Settings { plateau_cycles },
                &cogfabric::benchmarking::Review {
                    source,
                    license,
                    code_revision,
                    expected_dataset_sha256: dataset_sha256,
                    held_out,
                    workflow_check,
                    max_run_seconds,
                },
                async {
                    let _ = tokio::signal::ctrl_c().await;
                },
            )
            .await?;
            if report["complete"] != true {
                output(&report, cli.json)?;
                bail!("Progress comparison interrupted before all arms completed")
            }
            report
        }
        Command::Candidate { action } => match action {
            CandidateAction::CreatePrepared {
                skill,
                bundle,
                report_sha256,
                license,
            } => serde_json::to_value(cogfabric::evolution::prepared::create(
                &cfg,
                &store,
                &skill,
                &bundle,
                &report_sha256,
                &license,
            )?)?,
            CandidateAction::Provenance { .. } => {
                bail!("Provenance inspection must precede runtime initialization")
            }
            CandidateAction::FetchSources { .. } => {
                bail!("Source acquisition must run before runtime initialization")
            }
            CandidateAction::DiscoverRemoteSources { .. } => {
                bail!("Catalog source discovery must precede runtime initialization")
            }
            CandidateAction::DiscoverSources { .. } => {
                bail!("Source discovery must precede runtime initialization")
            }
            CandidateAction::PrepareSources { .. } => {
                bail!("Source preparation must precede runtime initialization")
            }
            CandidateAction::List => serde_json::to_value(store.candidates()?)?,
            CandidateAction::CreateFromGap {
                task,
                capability,
                artifact,
                source,
                license,
            } => serde_json::to_value(cogfabric::evolution::create_from_gap(
                &cfg,
                &store,
                &task,
                &capability,
                &artifact,
                &source,
                &license,
            )?)?,
            CandidateAction::Gaps { task } => cogfabric::gaps::recorded(&store, &task)?,
            CandidateAction::PrepareGap { task, capability } => {
                serde_json::to_value(cogfabric::gaps::prepare(&store, &task, &capability)?)?
            }
            CandidateAction::Create {
                skill,
                kind,
                artifact,
                source,
                license,
            } => serde_json::to_value(cogfabric::evolution::create(
                &cfg, &store, &skill, &kind, &artifact, &source, &license,
            )?)?,
            CandidateAction::Evaluate {
                id,
                suite,
                dataset,
                dataset_source,
                dataset_license,
                held_out,
            } => {
                let review = if suite == "quality" {
                    Some(evaluation::DatasetReview {
                        source: dataset_source
                            .ok_or_else(|| anyhow::anyhow!("Quality requires --dataset-source"))?,
                        license: dataset_license
                            .ok_or_else(|| anyhow::anyhow!("Quality requires --dataset-license"))?,
                        held_out,
                    })
                } else {
                    None
                };
                evaluation::evaluate_reviewed(
                    &store,
                    &id,
                    &suite,
                    dataset.as_deref(),
                    review.as_ref(),
                )?
            }
            CandidateAction::Promote { id, human_approve } => {
                evaluation::promote(&store, &id, human_approve)?
            }
            CandidateAction::Rollback { id, human_approve } => {
                evaluation::rollback(&store, &id, human_approve)?
            }
        },
        Command::Evolution { .. } => {
            bail!("Evolution acquisition must run before general runtime initialization")
        }
    };
    output(response, cli.json)
}

#[cfg(test)]
mod noesis_runner_descriptor_compatibility_tests {
    use super::validate_noesis_runner_descriptor;
    use cogfabric::store::training_jobs::{
        NOESIS_LEGACY_TRAINER_REVISION, NOESIS_ROLE_TRAINER_REVISION,
    };
    use serde_json::json;

    fn descriptor(revision: &str, include_pair: bool) -> serde_json::Value {
        let mut roles = vec!["solver", "critic", "explorer", "planner", "reflector"];
        if include_pair {
            roles.push("solver_critic_pair");
        }
        let mut value = json!({
            "format_version":1,
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":revision,
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "roles":roles,
            "device":"flex-cpu",
            "parameter_count":9912,
            "max_optimizer_updates":20000,
            "max_train_instances":10000,
            "max_evaluation_instances":10000
        });
        if include_pair {
            value["pair_parameter_count"] = json!(19824);
        }
        value
    }

    #[test]
    fn legacy_five_role_descriptor_and_current_pair_descriptor_are_versioned() {
        validate_noesis_runner_descriptor(descriptor(NOESIS_LEGACY_TRAINER_REVISION, false))
            .unwrap();
        validate_noesis_runner_descriptor(descriptor(NOESIS_ROLE_TRAINER_REVISION, true)).unwrap();
        assert!(validate_noesis_runner_descriptor(descriptor(
            NOESIS_LEGACY_TRAINER_REVISION,
            true,
        ))
        .is_err());
        assert!(validate_noesis_runner_descriptor(
            descriptor(NOESIS_ROLE_TRAINER_REVISION, false,)
        )
        .is_err());
    }
}

#[cfg(test)]
mod training_metric_tests {
    use super::{noesis_pair_training_evaluation_record, noesis_training_metric_name};
    use serde_json::{json, Value};

    #[test]
    fn solver_uses_navigation_success_as_its_primary_metric() {
        assert_eq!(
            noesis_training_metric_name("solver"),
            "solver_trajectory_success_rate"
        );
        assert_eq!(
            noesis_training_metric_name("critic"),
            "test_candidate_success_rate"
        );
    }

    #[test]
    fn paired_training_evidence_preserves_candidate_registration_pins() {
        let record = noesis_pair_training_evaluation_record(
            4,
            0.25,
            &json!({"role":"solver_critic_pair","seed":991}),
            &"a".repeat(64),
            24,
            &"b".repeat(64),
            &Value::Array(vec![]),
        )
        .unwrap();
        let record: Value = serde_json::from_slice(&record).unwrap();
        assert_eq!(
            record["experiment"],
            "jev_modular_noesis_solver_critic_pair_v1"
        );
        assert_eq!(record["selected_role"], "solver_critic_pair");
        assert_eq!(record["optimizer_updates"], 24);
        assert!(record["pair_communication"].as_array().unwrap().is_empty());
        assert!(!record["evaluator_independent"].as_bool().unwrap());
    }
}

#[cfg(test)]
mod training_preparation_tests {
    use super::{
        noesis_graph_critic_spec_from_preparation, noesis_graph_path_spec_from_preparation,
        noesis_training_spec_from_preparation, noesis_waypoint_planner_spec_from_preparation,
        noesis_waypoint_reflector_spec_from_preparation,
        praxis_graph_dispatch_spec_from_preparation, praxis_maze_dispatch_spec_from_preparation,
        praxis_training_spec_from_preparation, validate_graph_dispatch_counts,
        validate_graph_dispatch_metrics, NoesisDatasetPreparationReport,
        NoesisGraphCriticPreparationReport, NoesisGraphPathPreparationReport,
        NoesisWaypointPlannerPreparationReport, NoesisWaypointReflectorPreparationReport,
        PraxisDatasetPreparationReport, PraxisGraphDispatchPreparationReport,
        PraxisMazeDispatchPreparationReport,
    };
    use cogfabric::store::training_jobs::TrainingJobConfig;
    use serde_json::json;

    fn graph_path_report() -> NoesisGraphPathPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_noesis_graph_path_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_graph_path",
            "trainer_revision":"0.1.2",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "task_schema_id":"jev.noesis.graph64-shortest-path/v1",
            "role":"solver",
            "capability":"path.solve",
            "seed":48127,
            "train_graphs":8,
            "validation_graphs":4,
            "test_graphs":4,
            "epochs":2,
            "learning_rate":0.001,
            "max_optimizer_updates":16,
            "parameter_count":12731,
            "dataset":{
                "seed":48127,
                "train_graphs":8,
                "validation_graphs":4,
                "test_graphs":4,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    fn waypoint_planner_report() -> NoesisWaypointPlannerPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_noesis_waypoint_planner_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_waypoint_planner",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "task_schema_id":"jev.noesis.grid36-waypoint-planner/v1",
            "role":"planner",
            "capability":"waypoint.plan",
            "seed":17,
            "train_mazes":16,
            "validation_mazes":8,
            "test_mazes":8,
            "epochs":1,
            "learning_rate":0.001,
            "optimizer_updates":16,
            "max_optimizer_updates":16,
            "parameter_count":16564,
            "dataset":{
                "seed":17,
                "train_mazes":16,
                "validation_mazes":8,
                "test_mazes":8,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    fn waypoint_reflector_report() -> NoesisWaypointReflectorPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_noesis_waypoint_reflector_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_waypoint_reflector",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "task_schema_id":"jev.noesis.grid36-waypoint-reflector/v1",
            "role":"reflector",
            "capability":"waypoint.reflect",
            "seed":17,
            "train_mazes":16,
            "validation_mazes":8,
            "test_mazes":8,
            "epochs":1,
            "learning_rate":0.001,
            "optimizer_updates":64,
            "max_optimizer_updates":64,
            "parameter_count":16564,
            "dataset":{
                "seed":17,
                "train_mazes":16,
                "validation_mazes":8,
                "test_mazes":8,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    fn graph_critic_report() -> NoesisGraphCriticPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_noesis_graph_critic_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_graph_critic",
            "trainer_revision":"0.1.1",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "task_schema_id":"jev.noesis.graph64-shortest-path-critic/v1",
            "role":"critic",
            "capability":"path.critic",
            "seed":48128,
            "epochs":2,
            "learning_rate":0.001,
            "planned_updates":64,
            "dataset":{
                "seed":48128,
                "train_graphs":8,
                "validation_graphs":4,
                "test_graphs":4,
                "train_sha256":"a".repeat(64),
                "validation_sha256":"b".repeat(64),
                "test_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    #[test]
    fn graph_critic_preparation_builds_a_strict_four_example_job() {
        let report = graph_critic_report();
        let spec = noesis_graph_critic_spec_from_preparation(
            report,
            "path.critic",
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.capability, "path.critic");
        assert_eq!(spec.max_updates, 64);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs: 8,
                ..
            })
        ));

        assert!(noesis_graph_critic_spec_from_preparation(
            graph_critic_report(),
            "path.solve",
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
        let mut malformed = graph_critic_report();
        malformed.task_schema_id.push_str("-other");
        assert!(noesis_graph_critic_spec_from_preparation(
            malformed,
            "path.critic",
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
    }

    #[test]
    fn graph_path_preparation_builds_a_strict_solver_job() {
        let report = graph_path_report();
        let spec = noesis_graph_path_spec_from_preparation(
            report,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.capability, "path.solve");
        assert_eq!(spec.max_updates, 16);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                ..
            })
        ));

        let mut malformed = graph_path_report();
        malformed.task_schema_id.push_str("-other");
        assert!(noesis_graph_path_spec_from_preparation(
            malformed,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
    }

    #[test]
    fn graph_verifier_preparation_builds_a_strict_advisory_job() {
        let mut report = graph_path_report();
        report.experiment = "jev_noesis_graph_verifier_dataset_preparation_v1".into();
        report.trainer_id = "jev_lab.noesis_graph_verifier".into();
        report.trainer_revision = "0.1.0".into();
        report.task_schema_id = "jev.noesis.graph64-path-verifier/v1".into();
        report.role = "verifier".into();
        report.capability = "path.assess".into();
        report.parameter_count = 11_254;
        let spec = noesis_graph_path_spec_from_preparation(
            report,
            "generated-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.capability, "path.assess");
        assert_eq!(spec.role, "verifier");
        assert_eq!(spec.max_updates, 16);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. })
                if task_schema_id == "jev.noesis.graph64-path-verifier/v1"
        ));

        let mut invalid = graph_path_report();
        invalid.role = "verifier".into();
        assert!(noesis_graph_path_spec_from_preparation(
            invalid,
            "generated-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
    }

    #[test]
    fn waypoint_planner_preparation_builds_a_strict_job_and_rejects_drift() {
        let report = waypoint_planner_report();
        let spec = noesis_waypoint_planner_spec_from_preparation(
            report,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.capability, "waypoint.plan");
        assert_eq!(spec.max_updates, 16);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes: 16,
                ..
            })
        ));

        let mut malformed = waypoint_planner_report();
        malformed.dataset.test_sha256.push('x');
        assert!(noesis_waypoint_planner_spec_from_preparation(
            malformed,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
    }

    #[test]
    fn waypoint_reflector_preparation_pins_candidate_update_multiplier_and_contract() {
        let report = waypoint_reflector_report();
        let spec = noesis_waypoint_reflector_spec_from_preparation(
            report,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.capability, "waypoint.reflect");
        assert_eq!(spec.max_updates, 64);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes: 16,
                ..
            })
        ));

        let mut malformed = waypoint_reflector_report();
        malformed.optimizer_updates = 16;
        assert!(noesis_waypoint_reflector_spec_from_preparation(
            malformed,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .is_err());
    }

    #[test]
    fn graph_explorer_preparation_builds_a_distinct_pinned_job() {
        let mut report = graph_path_report();
        report.experiment = "jev_noesis_graph_explorer_dataset_preparation_v1".into();
        report.trainer_id = "jev_lab.noesis_graph_explorer".into();
        report.trainer_revision = "0.1.0".into();
        report.task_schema_id = "jev.noesis.graph64-path-explorer/v1".into();
        report.role = "explorer".into();
        report.capability = "path.explore".into();
        report.parameter_count = 12_755;
        let spec = noesis_graph_path_spec_from_preparation(
            report,
            "authored-fixture".into(),
            "CC0".into(),
            3600,
        )
        .unwrap();
        assert_eq!(spec.role, "explorer");
        assert_eq!(spec.capability, "path.explore");
        assert_eq!(spec.trainer_id, "jev_lab.noesis_graph_explorer");
        assert_eq!(spec.max_trainable_parameters, 12_755);
        assert!(spec.validate().is_ok());
    }

    fn critic_report() -> NoesisDatasetPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_modular_noesis_dataset_preparation_v1",
            "trainer_id":"jev_lab.noesis_roles",
            "trainer_revision":"0.1.5",
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "selected_role":"critic",
            "seeds":[7],
            "train_instances_per_seed":8,
            "validation_instances_per_seed":4,
            "test_instances_per_seed":4,
            "epochs":1,
            "preparation_optimizer_updates":8,
            "learning_rate":0.001,
            "dataset_identities":[
                {
                    "seed":7,"role":"solver",
                    "train_split_sha256":"a".repeat(64),
                    "validation_split_sha256":"b".repeat(64),
                    "test_split_sha256":"c".repeat(64),
                    "dataset_sha256":"d".repeat(64),
                    "teacher_model_sha256":null
                },
                {
                    "seed":7,"role":"critic",
                    "train_split_sha256":"e".repeat(64),
                    "validation_split_sha256":"f".repeat(64),
                    "test_split_sha256":"1".repeat(64),
                    "dataset_sha256":"2".repeat(64),
                    "teacher_model_sha256":"3".repeat(64)
                }
            ]
        }))
        .unwrap()
    }

    fn praxis_report() -> PraxisDatasetPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_praxis_outcome_orchestration_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_orchestration",
            "trainer_revision":"0.1.4",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.orchestration.simulator/v1",
            "action_schema_id":"jev.praxis.orchestration.action/v1",
            "role":"praxis",
            "training_mode":"outcome",
            "objective":"actor_critic",
            "curriculum":false,
            "pretrain_epochs":0,
            "seed":7,
            "train_episodes":16,
            "validation_episodes":8,
            "test_episodes":8,
            "epochs":2,
            "learning_rate_micros":1000,
            "max_optimizer_updates":32,
            "parameter_count":21849,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_orchestration_environment",
                "generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    fn praxis_maze_dispatch_report() -> PraxisMazeDispatchPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_praxis_maze_dispatch_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_maze_dispatch",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.maze_executor_dispatch/v1",
            "action_schema_id":"jev.praxis.maze_executor_dispatch.action/v1",
            "role":"praxis",
            "seed":827,
            "train_examples":16,
            "validation_examples":8,
            "test_examples":8,
            "epochs":1,
            "learning_rate_micros":1000,
            "max_optimizer_updates":16,
            "parameter_count":6764,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_maze_dispatch",
                "generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    fn praxis_graph_dispatch_report() -> PraxisGraphDispatchPreparationReport {
        serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_praxis_graph_path_dispatch_dataset_preparation_v2",
            "trainer_id":"jev_lab.praxis_graph_path_dispatch",
            "trainer_revision":"0.1.1",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.graph_path_executor_dispatch/v1",
            "action_schema_id":"jev.praxis.graph_path_executor_dispatch.action/v1",
            "role":"praxis",
            "seed":8722,
            "train_examples":32,
            "validation_examples":8,
            "test_examples":8,
            "epochs":2,
            "learning_rate_micros":1000,
            "max_optimizer_updates":64,
            "parameter_count":5516,
            "train_action_counts":{"native_solver":11,"solver_critic_pair":11,"reject":10},
            "validation_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
            "test_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_graph_path_dispatch",
                "generator_revision":"2",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap()
    }

    #[test]
    fn praxis_graph_dispatch_preparation_builds_exact_bounded_job() {
        let spec = praxis_graph_dispatch_spec_from_preparation(
            praxis_graph_dispatch_report(),
            "path.executor.dispatch.v1".into(),
            "authored-fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        assert_eq!(spec.capability, "path.executor.dispatch.v1");
        assert_eq!(spec.max_updates, 64);
        assert_eq!(spec.max_trainable_parameters, 5_516);
        assert_eq!(spec.max_cuda_vram_bytes, 0);
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples: 32,
                validation_examples: 8,
                test_examples: 8,
                ..
            })
        ));
    }

    #[test]
    fn praxis_graph_dispatch_preparation_rejects_contract_or_budget_drift() {
        assert!(praxis_graph_dispatch_spec_from_preparation(
            praxis_graph_dispatch_report(),
            "maze.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut malformed = praxis_graph_dispatch_report();
        malformed.observation_schema_id.push_str("-other");
        assert!(praxis_graph_dispatch_spec_from_preparation(
            malformed,
            "path.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut malformed = praxis_graph_dispatch_report();
        malformed.max_optimizer_updates -= 1;
        assert!(praxis_graph_dispatch_spec_from_preparation(
            malformed,
            "path.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());
    }

    #[test]
    fn graph_dispatch_report_requires_per_action_coverage_and_consistent_accuracy() {
        let metrics = json!([
            {"action":"native_solver","support":2,"correct":1,"accuracy":0.5},
            {"action":"solver_critic_pair","support":1,"correct":1,"accuracy":1.0},
            {"action":"reject","support":1,"correct":0,"accuracy":0.0}
        ]);
        validate_graph_dispatch_metrics(&metrics, 4, 0.5).unwrap();
        assert!(validate_graph_dispatch_metrics(&metrics, 5, 0.5).is_err());

        let mut reordered = metrics.clone();
        reordered[0]["action"] = json!("reject");
        assert!(validate_graph_dispatch_metrics(&reordered, 4, 0.5).is_err());

        let counts = json!({"native_solver":1,"solver_critic_pair":1,"reject":1});
        assert!(validate_graph_dispatch_counts(&counts, 3).is_ok());
        assert!(validate_graph_dispatch_counts(&counts, 4).is_err());
        assert!(validate_graph_dispatch_counts(
            &json!({"native_solver":3,"solver_critic_pair":0,"reject":1}),
            4
        )
        .is_err());
    }

    #[test]
    fn praxis_maze_dispatch_preparation_builds_exact_bounded_job() {
        let spec = praxis_maze_dispatch_spec_from_preparation(
            praxis_maze_dispatch_report(),
            "maze.executor.dispatch.v1".into(),
            "synthetic-generated-fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        assert_eq!(spec.capability, "maze.executor.dispatch.v1");
        assert_eq!(spec.max_updates, 16);
        assert_eq!(spec.max_trainable_parameters, 6_764);
        assert_eq!(spec.max_cuda_vram_bytes, 0);
        assert_eq!(
            spec.trainer_config,
            Some(
                cogfabric::store::training_jobs::TrainingJobConfig::PraxisMazeDispatch {
                    train_examples: 16,
                    validation_examples: 8,
                    test_examples: 8,
                    learning_rate_micros: 1_000,
                }
            )
        );
    }

    #[test]
    fn praxis_maze_dispatch_preparation_rejects_schema_and_budget_drift() {
        assert!(praxis_maze_dispatch_spec_from_preparation(
            praxis_maze_dispatch_report(),
            "praxis.orchestration".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut report = praxis_maze_dispatch_report();
        report.action_schema_id = "jev.praxis.action/unknown".into();
        assert!(praxis_maze_dispatch_spec_from_preparation(
            report,
            "maze.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut report = praxis_maze_dispatch_report();
        report.max_optimizer_updates = 15;
        assert!(praxis_maze_dispatch_spec_from_preparation(
            report,
            "maze.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());
    }

    #[test]
    fn praxis_preparation_report_builds_exact_bounded_job() {
        let spec = praxis_training_spec_from_preparation(
            praxis_report(),
            "praxis.orchestration".into(),
            "authored-fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        assert_eq!(spec.role, "praxis");
        assert_eq!(spec.seed, 7);
        assert_eq!(spec.dataset_sha256, "d".repeat(64));
        assert_eq!(spec.max_updates, 32);
        assert_eq!(spec.max_cuda_vram_bytes, 0);
        assert_eq!(
            spec.trainer_config,
            Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes: 16,
                validation_episodes: 8,
                test_episodes: 8,
                learning_rate_micros: 1_000,
            })
        );
    }

    #[test]
    fn praxis_preparation_report_rejects_split_or_budget_drift() {
        let mut report = praxis_report();
        report.max_optimizer_updates = 31;
        assert!(praxis_training_spec_from_preparation(
            report,
            "praxis.orchestration".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut report = praxis_report();
        report.test_episodes = 7;
        assert!(praxis_training_spec_from_preparation(
            report,
            "praxis.orchestration".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut report = praxis_report();
        report.action_schema_id = "jev.praxis.action/unknown".into();
        assert!(praxis_training_spec_from_preparation(
            report,
            "praxis.orchestration".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());
    }

    #[test]
    fn preparation_report_builds_exact_bounded_critic_job() {
        let spec = noesis_training_spec_from_preparation(
            critic_report(),
            "noesis.critic.navigation".into(),
            "authored-fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        assert_eq!(spec.role, "critic");
        assert_eq!(spec.seed, 7);
        assert_eq!(spec.dataset_sha256, "2".repeat(64));
        assert_eq!(spec.max_updates, 16);
        assert_eq!(spec.max_cuda_vram_bytes, 0);
        assert_eq!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            })
        );
    }

    #[test]
    fn preparation_report_rejects_mismatched_updates_and_ambiguous_seeds() {
        let mut report = critic_report();
        report.preparation_optimizer_updates = 7;
        assert!(noesis_training_spec_from_preparation(
            report,
            "noesis.critic.navigation".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());

        let mut report = critic_report();
        report.seeds.push(8);
        assert!(noesis_training_spec_from_preparation(
            report,
            "noesis.critic.navigation".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());
    }

    #[test]
    fn pair_preparation_pins_dataset_teacher_and_three_times_update_budget() {
        let mut report = critic_report();
        report.trainer_revision =
            cogfabric::store::training_jobs::NOESIS_ROLE_TRAINER_REVISION.into();
        report.selected_role = "solver_critic_pair".into();
        report
            .dataset_identities
            .retain(|identity| identity.role == "critic");
        report.dataset_identities[0].role = "solver_critic_pair".into();
        report.pair_run_sha256 = Some("9".repeat(64));
        let spec = noesis_training_spec_from_preparation(
            report,
            "noesis.solver_critic_pair.maze4x4.v1".into(),
            "authored-fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        assert_eq!(spec.role, "solver_critic_pair");
        assert_eq!(spec.max_updates, 24);
        assert_eq!(
            spec.max_trainable_parameters,
            cogfabric::store::training_jobs::NOESIS_PAIR_PARAMETER_COUNT
        );
        assert!(matches!(
            spec.trainer_config,
            Some(TrainingJobConfig::NoesisSolverCriticPair {
                pair_run_sha256,
                teacher_model_sha256,
                ..
            }) if pair_run_sha256 == "9".repeat(64) && teacher_model_sha256 == "3".repeat(64)
        ));

        let mut missing_pin = critic_report();
        missing_pin.selected_role = "solver_critic_pair".into();
        missing_pin
            .dataset_identities
            .retain(|identity| identity.role == "critic");
        missing_pin.dataset_identities[0].role = "solver_critic_pair".into();
        assert!(noesis_training_spec_from_preparation(
            missing_pin,
            "noesis.solver_critic_pair.maze4x4.v1".into(),
            "authored-fixture".into(),
            "CC0".into(),
            180,
        )
        .is_err());
    }
}

#[cfg(test)]
mod noesis_checkpoint_job_validation_tests {
    use super::validate_noesis_checkpoint_for_job;
    use cogfabric::store::training_jobs::{
        TrainingJob, TrainingJobConfig, TrainingJobSpec, TrainingJobState,
        NOESIS_PAIR_PARAMETER_COUNT, NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_TRAINER_ID,
        NOESIS_ROLE_TRAINER_REVISION, NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
        NOESIS_WAYPOINT_PLANNER_SCHEMA_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
        NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
    };
    use cogfabric_jev_model::training_checkpoint::{
        encode_noesis_training_checkpoint, NoesisTrainingCheckpointMetadata,
        CHECKPOINT_FORMAT_VERSION,
    };

    fn pair_job() -> TrainingJob {
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "noesis.solver_critic_pair.maze4x4.v1".into(),
            role: "solver_critic_pair".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
                pair_run_sha256: "e".repeat(64),
                teacher_model_sha256: "f".repeat(64),
            }),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 2,
            max_updates: 48,
            max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
            max_wall_seconds: 180,
            max_cuda_vram_bytes: 0,
        };
        TrainingJob {
            spec_sha256: cogfabric::store::sha256(&serde_json::to_vec(&spec).unwrap()),
            spec,
            id: "00000000-0000-4000-8000-000000000001".into(),
            state: TrainingJobState::Running,
            revision: 1,
            checkpoint_sha256: None,
            checkpoint_bytes: None,
            checkpoint_step: None,
            result_json: None,
            trainer_sha256: Some("1".repeat(64)),
            expert_requirement: None,
            created: 0.0,
            updated: 0.0,
        }
    }

    fn planner_job() -> TrainingJob {
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.plan".into(),
            role: "planner".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID.into(),
            }),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
            max_wall_seconds: 180,
            max_cuda_vram_bytes: 0,
        };
        TrainingJob {
            spec_sha256: cogfabric::store::sha256(&serde_json::to_vec(&spec).unwrap()),
            spec,
            id: "00000000-0000-4000-8000-000000000002".into(),
            state: TrainingJobState::Running,
            revision: 1,
            checkpoint_sha256: None,
            checkpoint_bytes: None,
            checkpoint_step: Some(8),
            result_json: None,
            trainer_sha256: Some("1".repeat(64)),
            expert_requirement: None,
            created: 0.0,
            updated: 0.0,
        }
    }

    fn checkpoint() -> Vec<u8> {
        let model = b"pair-model-record";
        let optimizer = b"pair-adam-record";
        let metadata = NoesisTrainingCheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            role: "solver_critic_pair".into(),
            seed: 7,
            max_epochs: 2,
            train_instances: 8,
            learning_rate_bits: 0.001f64.to_bits(),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            teacher_model_sha256: Some("f".repeat(64)),
            pair_run_sha256: Some("e".repeat(64)),
            completed_updates: 8,
            planned_updates: 16,
            model_state_sha256: cogfabric::store::sha256(model),
            optimizer_state_sha256: cogfabric::store::sha256(optimizer),
        };
        encode_noesis_training_checkpoint(&metadata, model, optimizer).unwrap()
    }

    fn planner_checkpoint() -> Vec<u8> {
        let model = b"planner-model-record";
        let optimizer = b"planner-adam-record";
        let metadata = NoesisTrainingCheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            role: "planner".into(),
            seed: 17,
            max_epochs: 1,
            train_instances: 16,
            learning_rate_bits: 0.001f64.to_bits(),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            teacher_model_sha256: None,
            pair_run_sha256: None,
            completed_updates: 8,
            planned_updates: 16,
            model_state_sha256: cogfabric::store::sha256(model),
            optimizer_state_sha256: cogfabric::store::sha256(optimizer),
        };
        encode_noesis_training_checkpoint(&metadata, model, optimizer).unwrap()
    }

    #[test]
    fn pair_checkpoint_validation_binds_data_teacher_and_pair_run_separately() {
        let job = pair_job();
        let bytes = checkpoint();
        assert!(validate_noesis_checkpoint_for_job(&job, &bytes).is_ok());

        let mut changed_run = job.clone();
        if let Some(TrainingJobConfig::NoesisSolverCriticPair {
            pair_run_sha256, ..
        }) = changed_run.spec.trainer_config.as_mut()
        {
            *pair_run_sha256 = "9".repeat(64);
        }
        assert!(validate_noesis_checkpoint_for_job(&changed_run, &bytes).is_err());

        let mut changed_data = job;
        changed_data.spec.dataset_sha256 = "8".repeat(64);
        assert!(validate_noesis_checkpoint_for_job(&changed_data, &bytes).is_err());
    }

    #[test]
    fn waypoint_planner_checkpoint_binds_exact_durable_job_identity() {
        let job = planner_job();
        let bytes = planner_checkpoint();
        assert!(validate_noesis_checkpoint_for_job(&job, &bytes).is_ok());

        let mut changed_dataset = job.clone();
        changed_dataset.spec.test_split_sha256 = "9".repeat(64);
        assert!(validate_noesis_checkpoint_for_job(&changed_dataset, &bytes).is_err());

        let mut changed_plan = job;
        changed_plan.spec.max_updates = 32;
        assert!(validate_noesis_checkpoint_for_job(&changed_plan, &bytes).is_err());
    }
}

#[cfg(test)]
mod praxis_checkpoint_job_validation_tests {
    use super::{
        praxis_maze_dispatch_spec_from_preparation, praxis_training_spec_from_preparation,
        validate_praxis_checkpoint_for_job, validate_praxis_maze_dispatch_checkpoint_for_job,
        PraxisMazeDispatchPreparationReport,
    };
    use cogfabric::store::training_jobs::{TrainingJob, TrainingJobState};
    use cogfabric_jev_model::praxis_training_checkpoint::{
        encode_praxis_training_checkpoint, PraxisTrainingCheckpointMetadata,
        CHECKPOINT_FORMAT_VERSION,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};

    #[test]
    fn praxis_checkpoint_must_match_job_spec_and_runner_pin() {
        let report: super::PraxisDatasetPreparationReport = serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_praxis_outcome_orchestration_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_orchestration",
            "trainer_revision":"0.1.4",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.orchestration.simulator/v1",
            "action_schema_id":"jev.praxis.orchestration.action/v1",
            "role":"praxis",
            "training_mode":"outcome",
            "objective":"actor_critic",
            "curriculum":false,
            "pretrain_epochs":0,
            "seed":7,
            "train_episodes":16,
            "validation_episodes":8,
            "test_episodes":8,
            "epochs":2,
            "learning_rate_micros":1000,
            "max_optimizer_updates":32,
            "parameter_count":21849,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_orchestration_environment",
                "generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap();
        let spec = praxis_training_spec_from_preparation(
            report,
            "praxis.orchestration".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        let job_id = "00000000-0000-4000-8000-000000000001".to_owned();
        let spec_hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&spec).unwrap()));
        let runner_hash = "e".repeat(64);
        let model = b"model-state";
        let optimizer = b"optimizer-state";
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let checkpoint = encode_praxis_training_checkpoint(
            &PraxisTrainingCheckpointMetadata {
                format_version: CHECKPOINT_FORMAT_VERSION,
                job_id: job_id.clone(),
                job_spec_sha256: spec_hash.clone(),
                runner_sha256: runner_hash.clone(),
                trainer_id: spec.trainer_id.clone(),
                trainer_revision: spec.trainer_revision.clone(),
                architecture_id: spec.architecture_id.clone(),
                architecture_revision: spec.architecture_revision.clone(),
                seed: spec.seed,
                episodes: 16,
                epochs: 2,
                learning_rate_bits: 0.001_f64.to_bits(),
                dataset_sha256: spec.dataset_sha256.clone(),
                train_split_sha256: spec.train_split_sha256.clone(),
                validation_split_sha256: spec.validation_split_sha256.clone(),
                test_split_sha256: spec.test_split_sha256.clone(),
                completed_updates: 1,
                completed_epoch: 0,
                next_episode: 1,
                planned_updates: 32,
                model_state_sha256: hash(model),
                optimizer_state_sha256: hash(optimizer),
            },
            model,
            optimizer,
        )
        .unwrap();
        let job = TrainingJob {
            id: job_id,
            spec,
            spec_sha256: spec_hash,
            state: TrainingJobState::Running,
            revision: 1,
            checkpoint_sha256: None,
            checkpoint_bytes: None,
            checkpoint_step: None,
            result_json: None,
            trainer_sha256: Some(runner_hash.clone()),
            expert_requirement: None,
            created: 0.0,
            updated: 0.0,
        };

        assert!(validate_praxis_checkpoint_for_job(&job, &runner_hash, &checkpoint).is_ok());
        assert!(validate_praxis_checkpoint_for_job(&job, &"f".repeat(64), &checkpoint).is_err());
    }

    #[test]
    fn praxis_maze_dispatch_checkpoint_must_match_every_durable_pin() {
        let report: PraxisMazeDispatchPreparationReport = serde_json::from_value(json!({
            "format_version":1,
            "experiment":"jev_praxis_maze_dispatch_dataset_preparation_v1",
            "trainer_id":"jev_lab.praxis_maze_dispatch",
            "trainer_revision":"0.1.0",
            "architecture_id":"jev_shared_recurrent_graph_v2",
            "architecture_revision":"2",
            "observation_schema_id":"jev.praxis.maze_executor_dispatch/v1",
            "action_schema_id":"jev.praxis.maze_executor_dispatch.action/v1",
            "role":"praxis","seed":827,
            "train_examples":8,"validation_examples":4,"test_examples":4,
            "epochs":1,"learning_rate_micros":1000,"max_optimizer_updates":8,
            "parameter_count":6764,
            "dataset_identities":{
                "generator_id":"jev_lab.praxis_maze_dispatch","generator_revision":"1",
                "train_split_sha256":"a".repeat(64),
                "validation_split_sha256":"b".repeat(64),
                "test_split_sha256":"c".repeat(64),
                "dataset_sha256":"d".repeat(64)
            }
        }))
        .unwrap();
        let spec = praxis_maze_dispatch_spec_from_preparation(
            report,
            "maze.executor.dispatch.v1".into(),
            "fixture".into(),
            "CC0".into(),
            180,
        )
        .unwrap();
        let job_id = "00000000-0000-4000-8000-000000000001".to_owned();
        let spec_hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&spec).unwrap()));
        let runner_hash = "e".repeat(64);
        let model = b"dispatch-model-state";
        let optimizer = b"dispatch-optimizer-state";
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let checkpoint = encode_praxis_training_checkpoint(
            &PraxisTrainingCheckpointMetadata {
                format_version: CHECKPOINT_FORMAT_VERSION,
                job_id: job_id.clone(),
                job_spec_sha256: spec_hash.clone(),
                runner_sha256: runner_hash.clone(),
                trainer_id: spec.trainer_id.clone(),
                trainer_revision: spec.trainer_revision.clone(),
                architecture_id: spec.architecture_id.clone(),
                architecture_revision: spec.architecture_revision.clone(),
                seed: spec.seed,
                episodes: 8,
                epochs: 1,
                learning_rate_bits: 0.001_f64.to_bits(),
                dataset_sha256: spec.dataset_sha256.clone(),
                train_split_sha256: spec.train_split_sha256.clone(),
                validation_split_sha256: spec.validation_split_sha256.clone(),
                test_split_sha256: spec.test_split_sha256.clone(),
                completed_updates: 5,
                completed_epoch: 0,
                next_episode: 5,
                planned_updates: 8,
                model_state_sha256: hash(model),
                optimizer_state_sha256: hash(optimizer),
            },
            model,
            optimizer,
        )
        .unwrap();
        let job = TrainingJob {
            id: job_id,
            spec,
            spec_sha256: spec_hash,
            state: TrainingJobState::Running,
            revision: 1,
            checkpoint_sha256: None,
            checkpoint_bytes: None,
            checkpoint_step: None,
            result_json: None,
            trainer_sha256: Some(runner_hash.clone()),
            expert_requirement: None,
            created: 0.0,
            updated: 0.0,
        };
        assert!(
            validate_praxis_maze_dispatch_checkpoint_for_job(&job, &runner_hash, &checkpoint)
                .is_ok()
        );
        assert!(validate_praxis_maze_dispatch_checkpoint_for_job(
            &job,
            &"f".repeat(64),
            &checkpoint
        )
        .is_err());
        let mut changed_data = job;
        changed_data.spec.seed += 1;
        assert!(validate_praxis_maze_dispatch_checkpoint_for_job(
            &changed_data,
            &runner_hash,
            &checkpoint
        )
        .is_err());
    }
}

#[cfg(test)]
mod noesis_orphan_recovery_tests {
    use super::recover_orphaned_noesis_training_job;
    use cogfabric::{
        config::Config,
        store::{
            training_jobs::{
                TrainingJobConfig, TrainingJobSpec, NOESIS_ROLE_ARCHITECTURE_ID,
                NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
            },
            Store,
        },
    };
    use cogfabric_jev_model::training_checkpoint::{
        encode_noesis_training_checkpoint, NoesisTrainingCheckpointMetadata,
        CHECKPOINT_FORMAT_VERSION,
    };
    use std::{fs, os::unix::fs::DirBuilderExt};

    #[tokio::test]
    async fn orphan_recovery_waits_for_live_runner_then_adopts_its_checkpoint() {
        let home = std::env::temp_dir().join(format!("cgf-orphan-adopt-{}", uuid::Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&home).unwrap();
        let cfg = Config::load(Some(home.clone()), None).unwrap();
        let store = Store::in_memory().unwrap();
        let runner_root = cfg.home.join("training-runners");
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-test-runner",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job(TrainingJobSpec {
                format_version: 2,
                capability: "noesis.solver.checkpoint_smoke".into(),
                role: "solver".into(),
                architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
                architecture_revision: "2".into(),
                trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
                trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
                trainer_config: Some(TrainingJobConfig::NoesisRoles {
                    train_instances: 8,
                    validation_instances: 4,
                    test_instances: 4,
                    learning_rate_micros: 1_000,
                }),
                dataset_sha256: "a".repeat(64),
                train_split_sha256: "b".repeat(64),
                validation_split_sha256: "c".repeat(64),
                test_split_sha256: "d".repeat(64),
                source: "authored-test".into(),
                license: "CC0".into(),
                seed: 7,
                max_epochs: 2,
                max_updates: 16,
                max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
                max_wall_seconds: 120,
                max_cuda_vram_bytes: 0,
            })
            .unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let run_root = cfg.home.join("training-runs");
        fs::DirBuilder::new().mode(0o700).create(&run_root).unwrap();
        let run_directory = run_root.join(&job.id);
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&run_directory)
            .unwrap();
        let lease = cogfabric::training_supervisor::TrainingRunLease::acquire(
            &run_directory.join("runner.lock"),
            true,
        )
        .unwrap();

        let model_state = b"serialized model fixture";
        let optimizer_state = b"serialized Adam fixture";
        let metadata = NoesisTrainingCheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            role: "solver".into(),
            seed: 7,
            max_epochs: 2,
            train_instances: 8,
            learning_rate_bits: 0.001f64.to_bits(),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            teacher_model_sha256: None,
            pair_run_sha256: None,
            completed_updates: 4,
            planned_updates: 16,
            model_state_sha256: cogfabric::store::sha256(model_state),
            optimizer_state_sha256: cogfabric::store::sha256(optimizer_state),
        };
        let bytes =
            encode_noesis_training_checkpoint(&metadata, model_state, optimizer_state).unwrap();
        fs::write(run_directory.join("training-state.ckpt"), &bytes).unwrap();

        let mut runner_command = tokio::process::Command::new("sleep");
        runner_command.arg("30");
        lease.inherit_by(&mut runner_command);
        let mut runner = runner_command.spawn().unwrap();
        drop(lease);
        assert!(
            recover_orphaned_noesis_training_job(&store, &cfg, &running, running.revision).is_err()
        );
        runner.start_kill().unwrap();
        assert!(!runner.wait().await.unwrap().success());

        let (recovered, lease) =
            recover_orphaned_noesis_training_job(&store, &cfg, &running, running.revision).unwrap();
        assert_eq!(
            recovered.state,
            cogfabric::store::training_jobs::TrainingJobState::Checkpointed
        );
        assert_eq!(recovered.checkpoint_step, Some(4));
        assert_eq!(
            store
                .read_training_checkpoint(&recovered, &cfg.home.join("training-checkpoints"))
                .unwrap(),
            bytes
        );
        drop(lease);
        fs::remove_dir_all(home).unwrap();
    }
}
