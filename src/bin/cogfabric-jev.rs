use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use cogfabric::jev::{self, CognitiveState, JevModel, Role};
use serde::Serialize;
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(
    name = "cogfabric-jev",
    version,
    about = "Train and run provider-independent native Jev models"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train independent smoke-test Praxis and Noesis models and save their artifacts.
    TrainFixture {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 300)]
        epochs: usize,
    },
    /// Run a pair of saved Jev models on a bounded structured cognitive state.
    Run {
        #[arg(long)]
        praxis: PathBuf,
        #[arg(long)]
        noesis: PathBuf,
        #[arg(long)]
        state: PathBuf,
    },
    /// Measure provider-free native inference latency after training both fixture models.
    Benchmark {
        #[arg(long, default_value_t = 1000)]
        cases: usize,
        #[arg(long, default_value_t = 300)]
        epochs: usize,
    },
}

#[derive(Serialize)]
struct BenchmarkReport {
    benchmark: &'static str,
    cases: usize,
    training_epochs: usize,
    training_micros: u128,
    inference_total_micros: u128,
    p50_case_micros: u128,
    p95_case_micros: u128,
    max_case_micros: u128,
    cases_per_second: f64,
    provider_calls: usize,
    correctness: String,
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("cogfabric-jev: {error:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    match Args::parse().command {
        Command::TrainFixture { output, epochs } => {
            let (praxis, noesis, _) = train_pair(epochs)?;
            fs::create_dir_all(&output)?;
            praxis.save(&output.join("praxis.jev.json"))?;
            noesis.save(&output.join("noesis.jev.json"))?;
            println!(
                "Saved independent native Praxis and Noesis model artifacts to {}",
                output.display()
            );
        }
        Command::Run {
            praxis,
            noesis,
            state,
        } => {
            let praxis_model = JevModel::load(&praxis, Role::Praxis)?;
            let noesis_model = JevModel::load(&noesis, Role::Noesis)?;
            let state: CognitiveState = serde_json::from_slice(&fs::read(state)?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &jev::run_collective(praxis_model, noesis_model, state).await?
                )?
            );
        }
        Command::Benchmark { cases, epochs } => {
            if !(1..=100_000).contains(&cases) {
                bail!("Benchmark case count must be between 1 and 100000")
            }
            let (praxis, noesis, training_micros) = train_pair(epochs)?;
            let mut timings = Vec::with_capacity(cases);
            let all = Instant::now();
            for index in 0..cases {
                let case = index % 6;
                let mut features = [0.0; jev::FEATURE_COUNT];
                features[case] = 1.0;
                features[6] = case as f32 / 5.0;
                features[7] = 1.0 - features[6];
                let state = CognitiveState {
                    features,
                    memory: vec![],
                    evidence_ids: vec![format!("benchmark-{index}")],
                    remaining_steps: 8,
                };
                let started = Instant::now();
                let result = jev::run_collective(praxis.clone(), noesis.clone(), state).await?;
                timings.push(started.elapsed().as_micros());
                if result.decisions[0].action_index != case
                    || result.decisions[1].action_index != case
                {
                    bail!(
                        "Native Jev fixture model failed held-in mechanism benchmark case {index}"
                    )
                }
            }
            let inference_total_micros = all.elapsed().as_micros();
            timings.sort_unstable();
            let percentile =
                |p: usize| timings[((timings.len() - 1) * p / 100).min(timings.len() - 1)];
            let report = BenchmarkReport {
                benchmark: "native_jev_fixture_smoke_v1",
                cases,
                training_epochs: epochs,
                training_micros,
                inference_total_micros,
                p50_case_micros: percentile(50),
                p95_case_micros: percentile(95),
                max_case_micros: *timings.last().unwrap_or(&0),
                cases_per_second: cases as f64 * 1_000_000.0 / inference_total_micros.max(1) as f64,
                provider_calls: 0,
                correctness: "all fixture-label cases produced expected role actions; not a general reasoning benchmark".into(),
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

fn train_pair(epochs: usize) -> Result<(JevModel, JevModel, u128)> {
    if !(1..=1_000).contains(&epochs) {
        bail!("Training epochs must be between 1 and 1000")
    }
    let started = Instant::now();
    let mut praxis = JevModel::initialize(Role::Praxis, "praxis.router.v1", 0x4a455650)?;
    praxis.train(&jev::smoke_training_set(Role::Praxis), epochs, 0.08)?;
    let mut noesis = JevModel::initialize(Role::Noesis, "noesis.planner.v1", 0x4a455652)?;
    noesis.train(&jev::smoke_training_set(Role::Noesis), epochs, 0.08)?;
    Ok((praxis, noesis, started.elapsed().as_micros()))
}
